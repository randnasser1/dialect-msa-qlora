# Data: what can be used, under which terms, and how to get it

Checked in December 2026 against each dataset's own page. This is a reading of published terms, not legal advice. The licence you accept when downloading is the one that binds you. No corpus text is committed to this repository; `data/` is git-ignored.

## Summary

| Corpus | Varieties | Size | Terms | Access | Train and publish scores | Redistribute data | Publish model weights |
|---|---|---|---|---|---|---|---|
| [MADAR parallel corpus](https://camel.abudhabi.nyu.edu/madar-parallel-corpus/) | 25 city dialects + MSA | Corpus-26: 2,000 sentences in 25 cities; Corpus-6: 12,000 sentences in 5 cities | Internal research and evaluation only; © CMU and NYU Abu Dhabi | Google Form linked on the page, then download | Yes | No | Not covered by the licence: ask first |
| [PADIC](https://sourceforge.net/projects/padic/) | Algiers, Annaba, Syrian, Palestinian, Moroccan + MSA | 7,213 aligned rows (17,689 pairs after cleaning, see below) | GPLv3 (SourceForge project licence) | Direct download | Yes | Yes, under GPLv3, with credit | Likely fine with attribution; GPL was written for software, so state the data source clearly |
| [Dial2MSA-Verified](https://github.com/khered20/Dial2MSA-Verified) | Egyptian, Gulf, Levantine, Maghrebi (tweets) | train 23,087 · dev 800 · test 8,000 with 2–3 MSA references each | No licence file. README: "for research purposes only", cite the paper | Public GitHub repository | Yes | No (no licence grants it) | Not covered: ask the authors |
| NADI 2023 / 2024 MT sets | Egyptian, Emirati, Jordanian, Palestinian | dev 400 (100 per dialect) · test 2,000 (500 per dialect) | Licence shown at registration; not public | Registration closed; ask the organizers | Yes, for research | No | n/a (dev/test only) |
| OSACT 2024 dialect→MSA | Gulf, Egyptian, Levantine, Iraqi, Maghrebi | ~1,000 fine-tuning pairs + ~1,900 blind test sentences | No licence found | [CodaLab competition 17118](https://codalab.lisn.upsaclay.fr/competitions/17118); ask the organizers | Unclear | No | Unclear |

**Plan that stays on the safe side:** train and evaluate on all of the above for research, publish scores and the paper, and keep every data file private. Before uploading an adapter trained on MADAR or Dial2MSA-Verified to Hugging Face (needed for the model card and the Spaces demo), get a written yes from the CAMeL Lab and from the Dial2MSA-Verified authors. If the answer is no or doesn't arrive, publish an adapter trained on PADIC only, and keep the others private.

## MADAR parallel corpus

Bouamor et al., *The MADAR Arabic Dialect Corpus and Lexicon*, LREC 2018. The corpus is built on BTEC travel-domain sentences. Corpus-26 has 2,000 sentences translated into the dialects of 25 cities: Aleppo, Alexandria, Algiers, **Amman**, Aswan, Baghdad, Basra, Beirut, Benghazi, Cairo, Damascus, Doha, Fes, Jeddah, Jerusalem, Khartoum, Mosul, Muscat, Rabat, Riyadh, **Salt**, Sanaa, Sfax, Tripoli and Tunis. Corpus-6 has 12,000 sentences for Doha, Beirut, Cairo, Tunis and Rabat. Both include MSA.

**How to get it**
1. Open the [download page](https://camel.abudhabi.nyu.edu/madar-parallel-corpus/) and read the licence at the bottom.
2. Follow the "HERE" link to the Google Form and fill it in. Describe the use honestly, e.g. "non-commercial research on dialect-to-MSA machine translation (fine-tuning and evaluating open LLMs)". Submitting the form counts as accepting the licence.
3. Unzip the download into `data/raw/madar/` and keep the licence file with it. `prepare_data` copies any licence or readme file it finds into `data/processed/licenses/`.

The English and French sides are not distributed (copyright on BTEC). This project doesn't need them.

**What the v1.1 files look like, and how they are used**
- **Files.** `MADAR_Corpus/MADAR.corpus.<City>.tsv` has one file per city plus MSA, with columns `sentID.BTEC`, `split`, `lang` (a city code such as `AMM`) and `sent`. The English and French `.index.tsv` files hold IDs only and are skipped.
- **Windows extraction.** The zip also contains macOS metadata (`__MACOSX/` and a file named `Icon` followed by a carriage return). Windows can't create that file name; skip it, as it isn't data.
- **Splits.** The `split` column follows the MADAR shared task. `corpus-6-train` and `corpus-6-dev` become **madar6** train and dev: 9,000 and 1,000 sentences for Doha, Beirut, Cairo, Tunis and Rabat. `corpus-6-test-corpus-26-train`, `-dev` and `-test` become **madar26** train, dev and test: 1,600, 200 and 200 sentences for all 25 cities. Corpus-6 has no test split of its own. Every sentence ID has the same split in all files, and dialect sentences are paired with MSA by ID.
- **Cleaning.** `corpora._madar_text` fixes two artefacts on both sides of every pair:
  - 455 sentences that contain quotes are stored CSV-escaped (`"... "" X "" ."`).
  - The MSA side is tokenized, with a space before every punctuation mark in all sentences, while 87–95% of dialect sentences have none. Unfixed, a fine-tuned model would gain BLEU just by learning that spacing, which prompted models can't, so punctuation is attached to the preceding word.
- **After processing:** madar26 has 1,583–1,596 train, 200 dev and 200 test pairs per city. madar6 has about 8,900 train and 1,000 dev pairs per city. The madar26 test set (5,000 pairs) is also its part of `test_small.jsonl`.

**What the licence says.** It is "a license to use and copy this dataset and its documentation solely for your internal research and evaluation purposes". It grants no right to sublicense or further distribute, no right to modify the dataset, and no right to assign the licence. The copyright notice must appear in all internal copies. Commercial use goes through CMU's technology transfer office.

**In practice**
- Allowed: training and evaluating models for research, and publishing scores and papers that cite LREC 2018.
- Not allowed: committing MADAR files to GitHub, publishing them on Kaggle or Hugging Face, publishing a Kaggle notebook whose outputs include MADAR sentences, or sharing your copy with someone else (they should request their own).
- Private Kaggle dataset: a dataset only you can see is the closest thing to an internal copy on Kaggle. Keep it private, include the licence file, and keep notebooks that read it private too. To be certain, include this in the question to the CAMeL Lab below.
- Grey area: the licence says nothing about trained model weights, or about quoting a few test sentences in an error analysis. Ask.

**Rules if you also enter a NADI-style evaluation:** NADI 2023 and 2024 allowed only the MADAR *train* split for training, and no MADAR dev or test data. `prepare_data` keeps MADAR's official splits, so training uses train only by default.

**Question to send the CAMeL Lab** (fill in the details; the contact listed on the CAMeL Lab site is the right address):

> Subject: MADAR Parallel Corpus – releasing a fine-tuned model
>
> Dear CAMeL Lab team,
>
> I'm Rand Mansour, an independent researcher with a B.Sc. in AI and Data Science from Princess Sumaya University for Technology. I downloaded the MADAR Parallel Corpus through your form and am using the train split to fine-tune small open LLMs (QLoRA) for dialect-to-MSA translation, for non-commercial research.
>
> 1. May I publish the resulting LoRA adapter weights on Hugging Face, with your copyright notice, a link to the corpus and the LREC 2018 citation, without any corpus text?
> 2. May I quote a small number of MADAR test sentences with model outputs in a paper or README for error analysis?
> 3. Is a private Kaggle dataset, visible only to me, acceptable as an internal copy for training on Kaggle's GPUs?
>
> Thank you,
> Rand Mansour

## PADIC

Meftouh et al., *Machine Translation Experiments on PADIC: A Parallel Arabic DIalect Corpus*, PACLIC 2015. Built in the Algerian TORJMAN project. Licensed **GPLv3** on SourceForge, which allows use, modification and redistribution, provided redistributed copies stay under GPLv3 and credit the source.

**How to get it**
```
mkdir -p data/raw/padic
curl -L -o data/raw/padic/PADIC.xml https://sourceforge.net/projects/padic/files/PADIC.xml/download
```

**Data quality: read this before using PADIC.** These problems were found while building this repo:
- The XML is in **Buckwalter transliteration**, with some Arabic-script letters mixed in. `corpora.load_padic` converts it to Arabic script and keeps Latin acronyms (USB, LMD) as they are.
- There is **no Tunisian column**, although the SourceForge page lists Tunisian. The columns are ALGIERS, ANNABA, SYRIAN, PALESTINIAN, MOROCCAN and MODERN-STANDARD-ARABIC.
- **The rows are not reliably aligned.** In the Syrian, Palestinian and Moroccan columns, 35–43% of dialect cells match the MSA sentence of the *previous* row better than their own (a character-overlap estimate), and about 11% of cells in every column are copies of the cell above. Algiers and Annaba are mostly aligned.

`load_padic` therefore re-aligns every dialect cell. It picks whichever MSA sentence among the previous, same and next rows shares the most character trigrams with the cell. It keeps the pair only if that overlap is at least 0.3 (about 1% of unrelated sentence pairs reach this), beats the next best distinct MSA sentence by 0.1, and the lengths are within a factor of 2. Spot checks of kept pairs, both same-row and re-aligned, showed correct translations. The cost is recall: many correct but lexically distant pairs are dropped, so **PADIC test scores lean towards easier sentences**. Report them separately from the other corpora and mention this.

| | kept (same row) | kept (re-aligned) | dropped |
|---|---:|---:|---:|
| Algiers | 2,186 | 693 | 4,334 |
| Annaba | 1,813 | 970 | 4,430 |
| Syrian | 1,610 | 3,341 | 2,262 |
| Palestinian | 2,441 | 3,189 | 1,583 |
| Moroccan | 846 | 3,104 | 3,263 |

After de-duplication, a hash split on the MSA side (80/10/10, so one MSA sentence never appears in two splits) and the leakage guard, PADIC gives 14,001 train, 1,854 dev and 1,834 test pairs.

## Dial2MSA-Verified

Khered, Benkhedda and Batista-Navarro, *Dial2MSA-Verified: A Multi-Dialect Arabic Social Media Dataset for Neural Machine Translation to Modern Standard Arabic*, WACL-4 (COLING 2025 workshop). It extends Dial2MSA (Mubarak, 2018) with verified translations of tweets.

**Terms.** The repository has no licence file. Its README says: "This corpus is for research purposes only. Please cite the relevant publications if you use Dial2MSA-Verified." So research use with citation is fine. Redistribution and model release are not granted, so ask the authors (a GitHub issue on the repository or the paper's contact address) before publishing weights trained on it.

**How to get it**
```
git clone --depth 1 https://github.com/khered20/Dial2MSA-Verified data/raw/dial2msa-verified
python -c "import py7zr; py7zr.SevenZipFile('data/raw/dial2msa-verified/test.7z').extractall('data/raw/dial2msa-verified/test_extracted')"
```

**Notes on the files**
- Train and dev are CSVs. Their column names differ by dialect (`msa` or `msa_verified`, `tweet` or `cleanedtweet`), but every file has `cleanedtweet2`, the authors' cleaned source, which is the one used here.
- Test sentences have three MSA references (Egyptian, Gulf) or two (Levantine, Maghrebi). The `*_test.csv` files and the `gold_msa_*_ts{1,2,3}.txt` files disagree for many Egyptian and Maghrebi sentences. This repo reads the `.txt` files, because the authors' scorer (`bleu_chrf2.py`) does, so scores stay comparable with the paper. That scorer also Moses-detokenizes text before scoring and this repo does not, so expect small differences.
- 21 Egyptian test tweets also appear in the training data. The leakage guard in `prepare_data` removes them from train, together with other near-duplicates found after normalization (153 Dial2MSA train pairs in total).

## NADI 2023 and 2024 (dialect→MSA subtasks)

NADI 2023 (Subtasks 2 and 3) and NADI 2024 (Subtask 3) evaluated translation of Egyptian, Emirati, **Jordanian** and Palestinian into MSA, on manually translated dev sets (100 sentences per dialect) and test sets (500 per dialect). No training data was released; participants used MADAR's train split. Registration for both editions has closed. The test references do not appear to be public, and the 2024 page states no licence.

- To ask for the dev sets: email the organizers at the address on [nadi.dlnlp.ai](https://nadi.dlnlp.ai/) (ubc.nadi2020@gmail.com). The Jordanian dev set is the most directly relevant one for this project.
- To score on the test set: the CodaLab post-evaluation phases ([2023 open track](https://codalab.lisn.upsaclay.fr/competitions/14648), [2024 Subtask 3](https://codalab.lisn.upsaclay.fr/competitions/18133)), if they are still accepting submissions.
- Convert whatever you receive into a TSV with columns `dialect`, `source`, `reference` and pass it with `--generic nadi2024:dev:path.tsv`.

NADI 2025 moved to speech (dialect ID, ASR, diacritization), so it has no new MT data.

## OSACT 2024 dialect→MSA

The OSACT6 shared task (LREC-COLING 2024) covered Gulf, Egyptian, Levantine, Iraqi and Maghrebi, with a small fine-tuning set and a blind test set ([overview](https://aclanthology.org/2024.osact-1.11/)). No licence is stated on the task page. The data was distributed through [CodaLab](https://codalab.lisn.upsaclay.fr/competitions/17118). Ask the organizers before using it, and don't redistribute it.

## Shared tasks to aim for

- **AlexandriaX 2026** ([site](https://alexandriax.dlnlp.ai), [overview](https://arxiv.org/abs/2609.22796)), at ArabicNLP 2026, was the first shared task on dialectal Arabic MT. Its subtasks are English→13 dialects, cross-dialect translation of banking queries (which includes MSA), and MT error detection, but not dialect→MSA. The Subtask 1 data is on Hugging Face under CC BY-NC 4.0. It is the most likely place for a 2027 dialect MT track, since it is run by the same group as NADI.
- No ArabicNLP 2027 shared-task call had been published in December 2026. Watch the AlexandriaX and NADI sites and the SIGARAB mailing list.

## Avoid

Re-uploads of MADAR or other corpora on Hugging Face or Kaggle that aren't published by the original authors. An uploader can't grant rights they don't hold, whatever licence tag the page shows.
