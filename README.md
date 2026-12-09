# Dialectal Arabic → MSA translation with QLoRA

Can a small open LLM (1.5B–7B parameters), fine-tuned cheaply with QLoRA on parallel dialect data, match or beat larger prompted models at translating dialectal Arabic into Modern Standard Arabic? And which dialects benefit most?

Everything here runs on free tools: one Kaggle T4 GPU for prompting and training, and a CPU for data preparation and scoring. No paid APIs.

**Status (December 2026):** the data pipeline runs on the real MADAR (v1.1), PADIC and Dial2MSA-Verified data, and the prompting baselines have been run on a Kaggle T4 (results below). QLoRA fine-tuning has so far only been smoke-tested on CPU with a tiny model, and has not yet been run on the GPU.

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

### Prompting baselines

The systems were run on `test_small.jsonl`, 6,800 sentences: the full MADAR-26 test set, plus 200 sentences per dialect from Dial2MSA-Verified and from PADIC. All models ran in 4-bit with greedy decoding, once each. The table shows chrF++ / BLEU averaged over the dialects of each corpus. "Off-target" is the share of outputs that contain no Arabic, contain Chinese, Japanese or Korean, or contain at least three Latin-script words.

| System | Dial2MSA-Verified | MADAR-26 | PADIC | Amman | Salt | Off-target |
|---|---:|---:|---:|---:|---:|---:|
| copy-source (floor) | 42.18 / 16.43 | 24.57 / 3.88 | 35.60 / 9.18 | 24.91 / 3.65 | 24.88 / 3.84 | 0% |
| Qwen2.5-1.5B, 0-shot | 17.45 / 2.67 | 17.87 / 2.92 | 15.97 / 2.18 | 16.62 / 2.36 | 19.74 / 3.42 | 26.2% |
| Qwen2.5-1.5B, 5-shot | 33.09 / 8.97 | 23.80 / 5.18 | 29.47 / 6.58 | 23.17 / 4.81 | 25.50 / 5.88 | 5.9% |
| Qwen2.5-7B, 0-shot | 38.72 / 13.81 | 29.57 / 8.78 | 34.63 / 9.33 | 30.30 / 9.22 | 30.77 / 8.87 | 8.9% |
| Qwen2.5-7B, 5-shot | 38.95 / 13.88 | 30.57 / 9.86 | 33.84 / 9.89 | 31.59 / 10.14 | 31.97 / 10.66 | 10.6% |
| ALLaM-7B, 0-shot | **46.82 / 19.17** | 39.11 / 15.75 | **42.39 / 13.02** | 41.18 / 16.78 | 40.44 / 17.23 | 0% |
| ALLaM-7B, 5-shot | 44.42 / 16.60 | **40.87 / 16.63** | 41.96 / 12.57 | **42.26 / 17.63** | **43.45 / 18.35** | 0% |

- The Arabic-centric ALLaM-7B is the strongest system on every corpus. On MADAR it beats the floor by 14.5 chrF++ points with no examples and 16.3 with five, and none of its outputs are off-target.
- Qwen2.5-1.5B, the model to be fine-tuned, scores below the floor on every corpus average. With no examples, 21.5% of its outputs are in English. Five examples mostly fix the language, but its corpus averages still stay below the floor.
- Qwen2.5-7B clears the floor on MADAR but not on Dial2MSA-Verified or PADIC. About 8–9% of its outputs drift into Chinese, often partway through a sentence.
- Five examples help ALLaM on MADAR (+1.8 chrF++) but hurt it on Dial2MSA-Verified (−2.4).
- Sfax and Tunis are the two hardest MADAR cities for every system, including the floor.
- So for a "yes" to the research question, the fine-tuned Qwen2.5-1.5B has to beat ALLaM-7B: about 41 chrF++ on MADAR and 47 on Dial2MSA-Verified.

These are single runs without confidence intervals. Per-dialect tables, including scores after orthographic normalization, are in [results/baselines/scores.md](results/baselines/scores.md). The predictions themselves contain licensed test sentences, so they are not published.

The table was scored with `python -m dialect_msa.evaluate --reclean`. This re-applies the current output cleaning to the saved raw generations. It was needed because the first version kept introduction lines such as "The sentence in Modern Standard Arabic is:" instead of the translation that followed. The fix changed 24 of the 47,600 outputs, and no average moved by more than 0.2.

### Copy-source floor on the full test sets

The dialect input is returned unchanged:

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
1. Upload the contents of `data/processed/` as a **private** Kaggle dataset named `dialect-msa`.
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
