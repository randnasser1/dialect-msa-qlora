# data/

Everything in this folder except this file is git-ignored. Licences and download steps are in [../DATA.md](../DATA.md).

```
data/
  raw/
    madar/                  MADAR download, unzipped (with its licence file)
    padic/PADIC.xml
    dial2msa-verified/      git clone, plus test_extracted/ from test.7z
  processed/                written by: python -m dialect_msa.prepare_data
    train.jsonl dev.jsonl test.jsonl
    test_small.jsonl        <= 200 sentences per (corpus, dialect), fixed sample for comparing systems
    stats.json              counts, duplicates removed, leakage-guard and PADIC alignment numbers
    licenses/               licence files copied from the MADAR download
```

Each line of a processed file is one sentence:

```json
{"id": "dial2msa-EGY-test-145", "corpus": "dial2msa", "dialect": "EGY", "region": "EGY",
 "split": "test", "src": "<dialect sentence>", "refs": ["<MSA reference>", "..."]}
```

To train on Kaggle, upload the contents of `processed/` as a **private** Kaggle dataset named `dialect-msa-processed`. If it contains MADAR data, it must stay private, and so must every notebook that reads it.
