"""Score prediction files with sacreBLEU: BLEU and chrF++, per corpus and dialect.

    python -m dialect_msa.evaluate outputs/preds/*.jsonl --out results

Each prediction file is JSONL with at least: corpus, dialect, refs (list), hyp.
Sentences with several references (Dial2MSA-Verified test) are scored against
all of them. Every score is reported twice: on raw text, and after the light
orthographic normalization in arabic.normalize_arabic (columns *_norm).
chrF++ is the primary metric; BLEU is reported for comparison with prior work.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

from .arabic import normalize_arabic
from .prompts import clean_output


def _ref_streams(refs: list[list[str]]) -> list[list[str | None]]:
    """Transpose per-sentence references into sacreBLEU streams, padding with None."""
    n = max(len(r) for r in refs)
    return [[r[i] if i < len(r) else None for r in refs] for i in range(n)]


def score(hyps: list[str], refs: list[list[str]]) -> dict:
    bleu, chrf = BLEU(), CHRF(word_order=2)
    out = {"n": len(hyps)}
    for suffix, f in (("", lambda s: s), ("_norm", normalize_arabic)):
        h = [f(x or "") for x in hyps]
        r = [[f(x) for x in rs] for rs in refs]
        streams = _ref_streams(r)
        out[f"bleu{suffix}"] = round(bleu.corpus_score(h, streams).score, 2)
        out[f"chrf++{suffix}"] = round(chrf.corpus_score(h, streams).score, 2)
    out["signature_bleu"] = str(bleu.get_signature())
    out["signature_chrf"] = str(chrf.get_signature())
    return out


def load_preds(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def evaluate_file(path: Path, reclean: bool = False) -> list[dict]:
    preds = load_preds(path)
    if reclean:  # re-apply the current clean_output to the saved raw generations
        for p in preds:
            if "raw_output" in p:
                p["hyp"] = clean_output(p["raw_output"])
    groups = defaultdict(list)
    for p in preds:
        groups[(p["corpus"], p["dialect"])].append(p)
    rows = []
    for (corpus, dialect), items in sorted(groups.items()):
        s = score([p["hyp"] for p in items], [p["refs"] for p in items])
        rows.append({"system": path.stem, "corpus": corpus, "dialect": dialect, **s})
    # unweighted mean over the dialects of each corpus
    by_corpus = defaultdict(list)
    for r in rows:
        by_corpus[r["corpus"]].append(r)
    for corpus, rs in sorted(by_corpus.items()):
        avg = {"system": path.stem, "corpus": corpus, "dialect": "AVG", "n": sum(r["n"] for r in rs)}
        for m in ("bleu", "chrf++", "bleu_norm", "chrf++_norm"):
            avg[m] = round(sum(r[m] for r in rs) / len(rs), 2)
        rows.append(avg)
    return rows


def markdown_table(rows: list[dict], metric: str) -> str:
    systems = sorted({r["system"] for r in rows})
    keys = sorted({(r["corpus"], r["dialect"]) for r in rows}, key=lambda k: (k[0], k[1] == "AVG", k[1]))
    cell = {(r["system"], r["corpus"], r["dialect"]): r for r in rows}
    lines = ["| corpus | dialect | n | " + " | ".join(systems) + " |",
             "|---|---|---:|" + "---:|" * len(systems)]
    for corpus, dialect in keys:
        vals, n = [], ""
        for s in systems:
            r = cell.get((s, corpus, dialect))
            vals.append(f"{r[metric]:.2f}" if r else "–")
            n = n or (str(r["n"]) if r else "")
        name = f"**{dialect}**" if dialect == "AVG" else dialect
        lines.append(f"| {corpus} | {name} | {n} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+", help="prediction JSONL files; the file name is the system name")
    ap.add_argument("--out", default="results")
    ap.add_argument("--reclean", action="store_true",
                    help="recompute hyp from raw_output with the current prompts.clean_output "
                         "(for predictions made before a change to it)")
    args = ap.parse_args(argv)

    rows = []
    for p in args.preds:
        rows += evaluate_file(Path(p), reclean=args.reclean)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["system", "corpus", "dialect", "n", "bleu", "chrf++", "bleu_norm", "chrf++_norm"]
    with open(out / "scores.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    sigs = sorted({(r["signature_bleu"], r["signature_chrf"]) for r in rows if "signature_bleu" in r})
    md = ["## chrF++", markdown_table(rows, "chrf++"), "", "## BLEU", markdown_table(rows, "bleu"), "",
          "## chrF++ (normalized orthography)", markdown_table(rows, "chrf++_norm"), "",
          "sacreBLEU signatures: " + "; ".join(f"`{b}`, `{c}`" for b, c in sigs)]
    (out / "scores.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
