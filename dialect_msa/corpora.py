"""Loaders for dialect->MSA parallel corpora.

Every loader yields records of one shape:
    {"id", "corpus", "dialect", "region", "split", "src", "refs": [str, ...]}
Splits are the corpus's official ones where they exist. See DATA.md for
licences and how to obtain each corpus.
"""
from __future__ import annotations

import csv
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from .arabic import buckwalter_to_arabic, clean_whitespace, match_key

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

# code -> (English name used in prompts, region)
# Regions: MGR Maghreb, EGY Egypt, SDN Sudan, LEV Levant, IRQ Iraq, GLF Gulf, YEM Yemen.
DIALECTS: dict[str, tuple[str, str]] = {
    # MADAR cities
    "RAB": ("Moroccan Arabic (Rabat)", "MGR"), "FES": ("Moroccan Arabic (Fes)", "MGR"),
    "ALG": ("Algerian Arabic (Algiers)", "MGR"), "TUN": ("Tunisian Arabic (Tunis)", "MGR"),
    "SFX": ("Tunisian Arabic (Sfax)", "MGR"), "TRI": ("Libyan Arabic (Tripoli)", "MGR"),
    "BEN": ("Libyan Arabic (Benghazi)", "MGR"), "CAI": ("Egyptian Arabic (Cairo)", "EGY"),
    "ALX": ("Egyptian Arabic (Alexandria)", "EGY"), "ASW": ("Egyptian Arabic (Aswan)", "EGY"),
    "KHA": ("Sudanese Arabic (Khartoum)", "SDN"), "JER": ("Palestinian Arabic (Jerusalem)", "LEV"),
    "AMM": ("Jordanian Arabic (Amman)", "LEV"), "SAL": ("Jordanian Arabic (Salt)", "LEV"),
    "BEI": ("Lebanese Arabic (Beirut)", "LEV"), "DAM": ("Syrian Arabic (Damascus)", "LEV"),
    "ALE": ("Syrian Arabic (Aleppo)", "LEV"), "MOS": ("Iraqi Arabic (Mosul)", "IRQ"),
    "BAG": ("Iraqi Arabic (Baghdad)", "IRQ"), "BAS": ("Iraqi Arabic (Basra)", "IRQ"),
    "DOH": ("Qatari Arabic (Doha)", "GLF"), "MUS": ("Omani Arabic (Muscat)", "GLF"),
    "RIY": ("Saudi Arabic (Riyadh)", "GLF"), "JED": ("Saudi Arabic (Jeddah)", "GLF"),
    "SAN": ("Yemeni Arabic (Sanaa)", "YEM"),
    # PADIC
    "ANN": ("Algerian Arabic (Annaba)", "MGR"), "MOR": ("Moroccan Arabic", "MGR"),
    "SYR": ("Syrian Arabic", "LEV"), "PAL": ("Palestinian Arabic", "LEV"),
    # Dial2MSA-Verified regions, NADI country labels
    "EGY": ("Egyptian Arabic", "EGY"), "GLF": ("Gulf Arabic", "GLF"),
    "LEV": ("Levantine Arabic", "LEV"), "MGR": ("Maghrebi Arabic", "MGR"),
    "JOR": ("Jordanian Arabic", "LEV"), "UAE": ("Emirati Arabic", "GLF"),
}

MADAR_CITY_CODES = {
    "rabat": "RAB", "fes": "FES", "algiers": "ALG", "tunis": "TUN", "sfax": "SFX",
    "tripoli": "TRI", "benghazi": "BEN", "cairo": "CAI", "alexandria": "ALX", "aswan": "ASW",
    "khartoum": "KHA", "jerusalem": "JER", "amman": "AMM", "salt": "SAL", "beirut": "BEI",
    "damascus": "DAM", "aleppo": "ALE", "mosul": "MOS", "baghdad": "BAG", "basra": "BAS",
    "doha": "DOH", "muscat": "MUS", "riyadh": "RIY", "jeddah": "JED", "sanaa": "SAN",
    "msa": "MSA",
}


def dialect_name(code: str) -> str:
    return DIALECTS.get(code, (f"{code} Arabic", ""))[0]


def dialect_region(code: str) -> str:
    return DIALECTS.get(code, ("", "UNK"))[1]


def _record(corpus, dialect, split, idx, src, refs):
    return {
        "id": f"{corpus}-{dialect}-{split}-{idx}",
        "corpus": corpus,
        "dialect": dialect,
        "region": dialect_region(dialect),
        "split": split,
        "src": src,
        "refs": refs,
    }


# --------------------------------------------------------------------- MADAR
def _madar_code(value: str) -> str:
    key = value.strip().lower()
    if key in MADAR_CITY_CODES:
        return MADAR_CITY_CODES[key]
    if key.upper() in DIALECTS or key.upper() == "MSA":
        return key.upper()
    raise ValueError(f"Unknown MADAR city/lang value {value!r}; add it to MADAR_CITY_CODES.")


def _pick(header: list[str], candidates: tuple[str, ...]) -> str | None:
    lower = {h.lower().strip(): h for h in header}
    for c in candidates:
        if c in lower:
            return lower[c]
    return None


_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,،؟?!:؛](?:\s|$|[.,،؟?!:؛\"]))")
_QUOTED = re.compile(r'"\s*([^"]*?)\s*"')


def _madar_text(raw: str) -> str:
    """Undo two artefacts of the MADAR TSVs, on both the dialect and the MSA side.

    1. Sentences containing quotes are stored CSV-escaped: "... "" X "" ." -> ... "X".
    2. The MSA side is tokenized, with a space before every punctuation mark
       ("منذ عام ."), while the dialect side mostly is not, and nor are the other
       corpora. Left as is, a fine-tuned model would gain BLEU by learning that
       spacing, which prompted models can't, so punctuation is attached here.
    """
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] == '"':
        s = s[1:-1].replace('""', '"')
    s = _QUOTED.sub(r'"\1"', s)
    prev = None
    while prev != s:  # repeat for runs like " ؟ !"
        prev, s = s, _SPACE_BEFORE_PUNCT.sub(r"\1", s)
    return clean_whitespace(s)


def load_madar(root: str | Path) -> Iterator[dict]:
    """MADAR Parallel Corpus (Bouamor et al., 2018).

    Written for the v1.1 release (MADAR.Parallel-Corpora-Public-Version1.1-25MAR2021):
    one TSV per city, MADAR_Corpus/MADAR.corpus.<City>.tsv, with columns
    sentID.BTEC, split, lang, sent. The split column follows the MADAR shared task:

      corpus-6-train, corpus-6-dev          -> madar6 train / dev (Doha, Beirut, Cairo,
                                               Tunis, Rabat: 9,000 / 1,000 sentences)
      corpus-6-test-corpus-26-train|dev|test -> madar26 train / dev / test (all 25 cities:
                                               1,600 / 200 / 200 sentences)

    Corpus-6 has no test split of its own: its test set is the Corpus-26 sentences.
    MADAR.corpus.English.index.tsv and French.index.tsv hold IDs only and are skipped.
    """
    root = Path(root)
    files = sorted(root.rglob("*.tsv"))
    if not files:
        raise FileNotFoundError(f"No .tsv files under {root}. Unzip the MADAR download there.")
    rows = []  # (corpus, split, raw split label, sent_id, code, text)
    for path in files:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            header = reader.fieldnames or []
            id_col = _pick(header, ("sentid.btec", "sentid", "id"))
            split_col = _pick(header, ("split",))
            text_col = _pick(header, ("sent", "sentence", "text"))
            lang_col = _pick(header, ("lang", "city", "dialect"))
            if ".index." in path.name.lower() and not text_col:
                continue  # English/French ID lists: the text is not distributed
            if not (id_col and split_col and text_col):
                raise ValueError(
                    f"{path.name}: expected columns like sentID.BTEC, split, lang, sent; got {header}."
                )
            file_city = re.search(r"corpus\.([A-Za-z-]+)\.tsv$", path.name)
            for row in reader:
                label = row[split_col].strip()
                m6 = re.fullmatch(r"corpus-6-(train|dev)", label)
                m26 = re.fullmatch(r"corpus-6-test-corpus-26-(train|dev|test)", label)
                if m6:
                    corpus, split = "madar6", m6.group(1)
                elif m26:
                    corpus, split = "madar26", m26.group(1)
                else:
                    raise ValueError(f"{path.name}: unexpected split value {label!r}.")
                city = row[lang_col] if lang_col else (file_city.group(1) if file_city else "")
                rows.append((corpus, split, label, row[id_col].strip(),
                             _madar_code(city), _madar_text(row[text_col])))
    msa = {(c, s, i): t for c, s, _, i, code, t in rows if code == "MSA"}
    if not msa:
        raise ValueError("No MSA rows found in the MADAR files, so there are no targets.")
    seen = set()
    for corpus, split, _, sent_id, code, text in rows:
        if code == "MSA" or not text:
            continue
        target = msa.get((corpus, split, sent_id))
        if not target or (corpus, code, split, sent_id) in seen:
            continue
        seen.add((corpus, code, split, sent_id))
        yield _record(corpus, code, split, sent_id, text, [target])


# --------------------------------------------------------------------- PADIC
PADIC_COLUMNS = {"ALGIERS": "ALG", "ANNABA": "ANN", "SYRIAN": "SYR",
                 "PALESTINIAN": "PAL", "MOROCCAN": "MOR"}


def _trigrams(text: str) -> set[str]:
    t = f" {match_key(text)} "
    return {t[i:i + 3] for i in range(len(t) - 2)}


def load_padic(xml_path: str | Path, min_overlap: float = 0.3, min_margin: float = 0.1,
               stats: dict | None = None) -> Iterator[dict]:
    """PADIC (Meftouh et al., 2015): one XML file, Buckwalter-transliterated.

    The XML rows are not reliably aligned. In the Syrian, Palestinian and
    Moroccan columns roughly 40% of dialect cells translate the MSA of the
    previous row, and cells are sometimes copied from the row above. So each
    dialect cell is paired with whichever MSA row among (previous, same, next)
    shares the most character trigrams with it, and kept only if that overlap
    is >= min_overlap (about 1% of unrelated pairs reach 0.3), beats the next
    best distinct MSA sentence by >= min_margin, and the lengths are within 2x.
    This keeps precise pairs and drops many correct but lexically distant
    ones, so PADIC scores are biased towards easier sentences.

    PADIC has no official split; prepare_data assigns one by hashing the MSA sentence.
    """
    root = ET.parse(xml_path).getroot()
    rows = [{c.tag: buckwalter_to_arabic(c.text or "") for c in sent} for sent in root]
    msa = [r.get("MODERN-STANDARD-ARABIC", "") for r in rows]
    msa_keys = [match_key(m) for m in msa]
    msa_grams = [_trigrams(m) for m in msa]
    stats = stats if stats is not None else {}
    for tag, code in PADIC_COLUMNS.items():
        counts = stats.setdefault(code, {"kept_same_row": 0, "realigned": 0, "dropped": 0})
        for i, row in enumerate(rows):
            src = row.get(tag, "")
            if not src:
                continue
            g = _trigrams(src)
            best: dict[str, tuple[float, int]] = {}  # distinct MSA key -> (overlap, row)
            for j in (i - 1, i, i + 1):
                if 0 <= j < len(rows) and msa_keys[j]:
                    s = len(g & msa_grams[j]) / max(1, min(len(g), len(msa_grams[j])))
                    if s > best.get(msa_keys[j], (-1.0, j))[0]:
                        best[msa_keys[j]] = (s, j)
            ranked = sorted(best.values(), reverse=True)
            if not ranked:
                continue
            s1, j = ranked[0]
            s2 = ranked[1][0] if len(ranked) > 1 else 0.0
            ratio = len(src) / max(1, len(msa[j]))
            if s1 < min_overlap or s1 - s2 < min_margin or not 0.5 <= ratio <= 2.0:
                counts["dropped"] += 1
                continue
            counts["kept_same_row" if j == i else "realigned"] += 1
            yield _record("padic", code, "unsplit", i, src, [msa[j]])


# --------------------------------------------------------- Dial2MSA-Verified
def _read_lines(path: Path) -> list[str]:
    return [clean_whitespace(l) for l in path.read_text(encoding="utf-8-sig").splitlines()]


def load_dial2msa_verified(root: str | Path) -> Iterator[dict]:
    """Dial2MSA-Verified (Khered et al., 2025): train/dev CSVs, multi-reference test.

    Source text is the authors' cleaned tweet (column cleanedtweet2; the
    cln*_tweet files for test). Test references come from the gold_msa_*_ts{1,2,3}.txt
    files that the authors' own scorer reads. Unpack test.7z into
    <root>/test_extracted first (see data/README.md).
    """
    root = Path(root)
    for d in ("egy", "glf", "lev", "mgr"):
        code = d.upper()
        for split in ("train", "dev"):
            path = root / split / f"{d}_{split}.csv"
            with open(path, encoding="utf-8-sig", newline="") as f:
                for i, row in enumerate(csv.DictReader(f)):
                    src = clean_whitespace(row.get("cleanedtweet2", ""))
                    tgt = clean_whitespace(row.get("msa") or row.get("msa_verified") or "")
                    if src and tgt:
                        yield _record("dial2msa", code, split, row.get("id") or i, src, [tgt])
        test_dir = root / "test_extracted" / "test" / d
        src_files = sorted(test_dir.glob("cln*_tweet_*_ts.txt"))
        ref_files = sorted(test_dir.glob(f"gold_msa_{d}_ts*.txt"))
        if not src_files or not ref_files:
            raise FileNotFoundError(f"Missing test files in {test_dir}; unpack test.7z first.")
        srcs = _read_lines(src_files[0])
        refs = [_read_lines(p) for p in ref_files]
        if any(len(r) != len(srcs) for r in refs):
            raise ValueError(f"{test_dir}: source and reference files differ in length.")
        for i, src in enumerate(srcs):
            yield _record("dial2msa", code, "test", i, src, [r[i] for r in refs if r[i]])


# ------------------------------------------------------------------- generic
def load_generic_tsv(path: str | Path, corpus: str, split: str) -> Iterator[dict]:
    """Any TSV with columns: dialect, source, reference[, reference_2, ...].

    Use this for data that arrives in ad-hoc formats, e.g. the NADI 2023/2024
    MT dev sets from the organizers: convert them to this layout first.
    """
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        ref_cols = [c for c in (reader.fieldnames or []) if c.lower().startswith("reference")]
        if not {"dialect", "source"} <= set(reader.fieldnames or []) or not ref_cols:
            raise ValueError(f"{path}: need columns dialect, source, reference; got {reader.fieldnames}")
        for i, row in enumerate(reader):
            refs = [clean_whitespace(row[c]) for c in ref_cols if row[c] and row[c].strip()]
            src = clean_whitespace(row["source"])
            if src and refs:
                yield _record(corpus, row["dialect"].strip().upper(), split, i, src, refs)


def group_counts(records) -> dict:
    counts: dict = defaultdict(int)
    for r in records:
        counts[(r["corpus"], r["dialect"], r["split"])] += 1
    return dict(counts)
