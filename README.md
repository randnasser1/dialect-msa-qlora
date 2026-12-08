# Dialectal Arabic → MSA translation with QLoRA

Can a small open LLM (1.5B–7B parameters), fine-tuned cheaply with QLoRA on parallel dialect data, match or beat larger prompted models at translating dialectal Arabic into Modern Standard Arabic? And which dialects benefit most?

Everything here runs on free tools: one Kaggle T4 GPU for prompting and training, and a CPU for data preparation and scoring. No paid APIs.

**Status (December 2026):** the data pipeline and scoring have been run on the real MADAR (v1.1), PADIC and Dial2MSA-Verified data. Training, resuming and generation were smoke-tested on CPU with a tiny model (transformers 5.26, peft 0.22). The 4-bit GPU path and all real model runs are still to do, so the only numbers below are the copy-the-input floor.

## Data

| Corpus | Varieties | Terms |
|---|---|---|
| MADAR parallel corpus | 25 city dialects (incl. Amman, Salt) + MSA | research and evaluation only, by request |
| PADIC | Algiers, Annaba, Syrian, Palestinian, Moroccan + MSA | GPLv3 |
| Dial2MSA-Verified | Egyptian, Gulf, Levantine, Maghrebi tweets, 2–3 references | research only |
| NADI 2023/2024 MT dev sets | Egyptian, Emirati, Jordanian, Palestinian | by request from the organizers |

No corpus text is in this repository. [DATA.md](DATA.md) covers each licence, how to request access, what may and may not be published, and the data problems found and how they are handled: in PADIC, Buckwalter encoding and rows misaligned by one; in MADAR, CSV-escaped quotes and an MSA side tokenized with a space before every punctuation mark, unlike its dialect side.

## Method

- **Baselines.** The copy-source floor, then zero-shot and 5-shot prompting of Qwen2.5-1.5B-Instruct (the model that gets fine-tuned), Qwen2.5-7B-Instruct and the Arabic-centric ALLaM-7B-Instruct-preview, all in 4-bit with greedy decoding. Few-shot examples come from the training split of the same corpus and dialect, and stay fixed per dialect.
- **QLoRA.** 4-bit NF4 base model with double quantization, and LoRA (r = 16) on all linear layers. Mixed precision is fp16 and attention uses PyTorch SDPA, because the T4 supports neither bf16 nor FlashAttention 2. Loss is on the MSA answer only. The fine-tuned model sees exactly the zero-shot prompt the baselines use, so "before" and "after" are directly comparable.
- **Evaluation.** sacreBLEU chrF++ (primary) and BLEU, per corpus and dialect, with all available references. Scores are also reported after light orthographic normalization (hamza forms, alef maksura, ta marbuta, diacritics), since those spellings vary freely in dialectal writing. sacreBLEU signatures are saved with the scores.
- **Held-out data.** Official test splits are used wherever they exist. A leakage guard drops every training pair whose source or reference matches a dev or test sentence after normalization, across corpora. Systems are compared on `test_small.jsonl` (a fixed sample of at most 200 sentences per corpus and dialect); the full test sets are used once, for the final model.

## Results so far

Copy-source floor (the dialect input returned unchanged) on the full test sets:

| Corpus | Dialect | Sentences | BLEU | chrF++ |
|---|---|---:|---:|---:|
| Dial2MSA-Verified | Egyptian | 2,000 | 18.41 | 40.91 |
| | Gulf | 2,000 | 16.32 | 43.54 |
| | Levantine | 2,000 | 8.69 | 35.66 |
| | Maghrebi | 2,000 | 21.18 | 46.58 |
| PADIC | Algiers | 263 | 6.63 | 31.30 |
| | Annaba | 251 | 6.36 | 31.14 |
| | Moroccan | 361 | 5.57 | 33.50 |
| | Palestinian | 512 | 19.08 | 46.49 |
| | Syrian | 447 | 8.50 | 35.77 |
| MADAR-26 | Amman | 200 | 3.65 | 24.91 |
| | Salt | 200 | 3.84 | 24.88 |
| | average of 25 cities | 5,000 | 3.88 | 24.57 |

Dialect and MSA share much of their vocabulary, so doing nothing already scores 16 BLEU on average on Dial2MSA-Verified. On MADAR the same floor is under 4 BLEU, so its spoken-style dialect sentences are much further from their MSA references. Across the 25 MADAR cities, the floor ranges from 0.99 BLEU (Tunis) to 13.97 (Muscat). Any system has to clear this floor, and the error analysis should check that a model isn't just copying its input.

## Running it

**Locally (CPU): data and scoring**
```
pip install -r requirements.txt
# download the corpora as described in DATA.md, then:
python -m dialect_msa.prepare_data --madar data/raw/madar --padic data/raw/padic/PADIC.xml \
    --dial2msa data/raw/dial2msa-verified --out data/processed
python -m dialect_msa.generate --model copy-source --data data/processed/test_small.jsonl \
    --out outputs/preds/copy-source.jsonl
python -m dialect_msa.evaluate outputs/preds/*.jsonl --out results
python -m pytest tests
```

**On Kaggle (T4): prompting and training**
1. Upload the contents of `data/processed/` as a **private** Kaggle dataset named `dialect-msa-processed`.
2. Import [notebooks/01_prompting_baselines.ipynb](notebooks/01_prompting_baselines.ipynb). Set the accelerator to GPU T4, turn Internet on, attach the dataset, and run it.
3. Import [notebooks/02_qlora_train.ipynb](notebooks/02_qlora_train.ipynb). It runs a 30-step timing run first and prints the projected training time and peak GPU memory, then trains, translates the test sample and scores it.

The notebooks clone this repository and call the same modules as the local commands. If the repository is private, download it from GitHub as a ZIP, upload that as a second private Kaggle dataset and attach it; the notebooks use an attached copy instead of cloning, and find both datasets wherever Kaggle mounts them. Training settings live in [configs/](configs/); any value can be overridden with `--set key=value`.

## Layout

```
dialect_msa/
  corpora.py        loaders for MADAR, PADIC, Dial2MSA-Verified and generic TSV
  prepare_data.py   unified JSONL splits, de-duplication, leakage guard, test sample
  prompts.py        prompt format shared by baselines and training, few-shot selection
  generate.py       prompting baselines, adapter inference, copy-source floor
  train_qlora.py    QLoRA fine-tuning sized for one T4
  evaluate.py       sacreBLEU BLEU and chrF++ per corpus and dialect
  hf.py             model loading for a T4 (4-bit NF4, fp16, SDPA), transformers 4.x and 5.x
  arabic.py         Buckwalter conversion, normalization
configs/            training configs for Qwen2.5-1.5B and 7B
notebooks/          Kaggle notebooks
tests/              unit tests (CPU)
```

## Citations

- Bouamor et al. 2018. The MADAR Arabic Dialect Corpus and Lexicon. LREC.
- Meftouh et al. 2015. Machine Translation Experiments on PADIC: A Parallel Arabic DIalect Corpus. PACLIC 29.
- Khered, Benkhedda and Batista-Navarro 2025. Dial2MSA-Verified: A Multi-Dialect Arabic Social Media Dataset for Neural Machine Translation to Modern Standard Arabic. WACL-4.
- Abdul-Mageed et al. 2023, 2024. NADI: The Nuanced Arabic Dialect Identification Shared Task (4th and 5th editions).
- Dettmers et al. 2023. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS.
- Post 2018. A Call for Clarity in Reporting BLEU Scores. WMT.
- Popović 2017. chrF++: words helping character n-grams. WMT.
