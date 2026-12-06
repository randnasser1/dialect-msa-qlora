"""Build data/processed/{train,dev,test,test_small}.jsonl from the raw corpora.

    python -m dialect_msa.prepare_data \
        --madar data/raw/madar --padic data/raw/padic/PADIC.xml \
        --dial2msa data/raw/dial2msa-verified --out data/processed

Any source can be left out. Steps:
  1. load each corpus with its official split (PADIC: hash split on the MSA side,
     80/10/10, so one MSA sentence never sits in two splits);
  2. drop exact duplicate (src, ref) pairs within a split;
  3. leakage guard: drop every train pair whose source or reference matches
     (after normalization) any dev or test source or reference, across corpora;
  4. write test_small.jsonl: a fixed sample of at most --small_per_dialect
     sentences per (corpus, dialect), for comparing many systems cheaply.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from .arabic import match_key
from .corpora import load_dial2msa_verified, load_generic_tsv, load_madar, load_padic


def hash_split(key: str, dev_pct: int = 10, test_pct: int = 10) -> str:
    bucket = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 100
    if bucket < test_pct:
        return "test"
    if bucket < test_pct + dev_pct:
        return "dev"
    return "train"


def write_jsonl(path: Path, records) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--madar", help="folder with the unzipped MADAR parallel corpus")
    ap.add_argument("--padic", help="path to PADIC.xml")
    ap.add_argument("--dial2msa", help="Dial2MSA-Verified checkout (with test_extracted/)")
    ap.add_argument("--generic", action="append", default=[], metavar="CORPUS:SPLIT:PATH",
                    help="extra TSV (dialect, source, reference...), e.g. nadi2024:dev:nadi_dev.tsv")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--small_per_dialect", type=int, default=200)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)

    records: list[dict] = []
    padic_alignment: dict = {}
    if args.madar:
        records += list(load_madar(args.madar))
    if args.padic:
        for r in load_padic(args.padic, stats=padic_alignment):
            r["split"] = hash_split(match_key(r["refs"][0]))
            r["id"] = r["id"].replace("-unsplit-", f"-{r['split']}-")
            records.append(r)
    if args.dial2msa:
        records += list(load_dial2msa_verified(args.dial2msa))
    for spec in args.generic:
        corpus, split, path = spec.split(":", 2)
        records += list(load_generic_tsv(path, corpus, split))
    if not records:
        ap.error("no corpus given")

    # 2. exact duplicates within (corpus, dialect, split)
    seen, deduped, n_dup = set(), [], 0
    for r in records:
        key = (r["corpus"], r["dialect"], r["split"], r["src"], tuple(r["refs"]))
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        deduped.append(r)

    # 3. leakage guard
    held_out = set()
    for r in deduped:
        if r["split"] in ("dev", "test"):
            held_out.add(match_key(r["src"]))
            held_out.update(match_key(x) for x in r["refs"])
    held_out.discard("")
    splits: dict[str, list] = defaultdict(list)
    leaked = Counter()
    for r in deduped:
        if r["split"] == "train" and (match_key(r["src"]) in held_out
                                      or any(match_key(x) in held_out for x in r["refs"])):
            leaked[r["corpus"]] += 1
            continue
        splits[r["split"]].append(r)

    # 4. fixed small test sample
    by_group = defaultdict(list)
    for r in splits["test"]:
        by_group[(r["corpus"], r["dialect"])].append(r)
    small = []
    for group in sorted(by_group):
        items = sorted(by_group[group], key=lambda r: r["id"])
        random.Random(f"{args.seed}-{group}").shuffle(items)
        small += items[: args.small_per_dialect]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "test"):
        write_jsonl(out / f"{split}.jsonl", splits[split])
    write_jsonl(out / "test_small.jsonl", small)

    # MADAR's licence requires its notice in every internal copy: copy any
    # licence/readme files that came with the download next to the outputs.
    if args.madar:
        lic_dir = out / "licenses"
        lic_dir.mkdir(exist_ok=True)
        for p in Path(args.madar).rglob("*"):
            if p.is_file() and any(k in p.name.lower() for k in ("license", "licence", "readme")):
                shutil.copy(p, lic_dir / f"madar_{p.name}")

    table = defaultdict(Counter)
    for split, recs in list(splits.items()) + [("test_small", small)]:
        for r in recs:
            table[(r["corpus"], r["dialect"])][split] += 1
    stats = {
        "padic_alignment": padic_alignment,
        "duplicates_removed": n_dup,
        "train_pairs_removed_by_leakage_guard": dict(leaked),
        "counts": {f"{c}/{d}": dict(v) for (c, d), v in sorted(table.items())},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'corpus/dialect':22s} {'train':>7s} {'dev':>6s} {'test':>6s} {'small':>6s}")
    for (c, d), v in sorted(table.items()):
        print(f"{c + '/' + d:22s} {v['train']:7d} {v['dev']:6d} {v['test']:6d} {v['test_small']:6d}")
    print(f"total: train {len(splits['train'])}, dev {len(splits['dev'])}, test {len(splits['test'])}, "
          f"test_small {len(small)}")
    print(f"duplicates removed: {n_dup}; train pairs removed by leakage guard: {dict(leaked)}")
    if padic_alignment:
        print(f"PADIC alignment (see corpora.load_padic): {padic_alignment}")


if __name__ == "__main__":
    main()
