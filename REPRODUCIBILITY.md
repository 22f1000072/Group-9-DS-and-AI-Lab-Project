# Reproducibility

This file records how the key results can be reproduced and the **verification**: the repository is cloned afresh
into a new environment and only the documentation is followed.

## 1. Key results to reproduce

| # | Result | Reported value | How (stage of `scripts/run_pipeline.sh`) | Needs |
| :---- | :---- | :---- | :---- | :---- |
| K1 | App transcribes the example; glossary fixes the names | TALMASH and LADY VAVASOUR applied; transcript as in §3 below | `quick`, then `app` | nothing (CPU, ~5 min) |
| K2 | Unit tests | 21 pass with the datasets prepared; without them 19 pass and the 2 data checks are skipped | `quick` | nothing |
| K3 | B960_rev WER, test-clean / test-other, greedy | 4.63 / 9.95 % | `data`, then `evaluate_hf` | datasets, 1 GPU |
| K4 | B960_rev WER with the 4-gram LM; final system (ROVER) | 2.97 / 7.01 %; 2.89 / 6.92 % | `data`, `data_m5`, `train`, `evaluate` | datasets, 1 GPU, ~30 GPU-hours |
| K5 | Held-out ESC-50 at 0–5 dB: Model A → final system | 32.58 % → 11.42 % | as K4 | as K4 |
| K6 | Detector AUROC / errors in riskiest 30 % / ECE | 0.892 / 86.5 % / 0.006 | as K4 | as K4 |
| K7 | Glossary v2: spoken-term accuracy off → apply, LibriSpeech noisy / Svarah clean | 58.5 → 82.5 % / 23.1 → 56.7 % | `svarah`, `glossary` | Svarah access, stored logits |

Result files are in git (`experiments/results/*/summary.csv`, `metrics.json`, `milestones/M5_evaluation/tables/`,
`experiments/results/glossary_v2/test_summary.csv`), so a re-run can be compared number by number.

## 2. Steps for the verifier

Use a new directory and a new virtual environment, and only the README and `docs/technical_doc.md`.

```bash
git clone https://github.com/22f1000072/Group-9-DS-and-AI-Lab-Project.git && cd Group-9-DS-and-AI-Lab-Project
python3.14 -m venv ../venv-verify && source ../venv-verify/bin/activate
make install                          # or the pip commands in README "Quick start"
bash scripts/run_pipeline.sh quick    # K1, K2
python app/app.py                    # K1: open http://127.0.0.1:7862, click the white-noise example
```

With a GPU and the data (about 250 GB): `bash scripts/run_pipeline.sh data evaluate_hf` for K3, or, as in the run of
§4, step by step with the published models (about 25 minutes on one L40S once the data is downloaded):

```bash
python scripts/preprocess.py                                               # manifests, test grid (2 min)
python scripts/evaluate.py --model kumargulshan/wav2vec2-base-ls960-noise-robust --name check_B960_rev   # K3 (4 min)
python scripts/dump_logits.py --model kumargulshan/wav2vec2-base-ls960-noise-robust --name check_B960_rev --set dev
python scripts/dump_logits.py --model kumargulshan/wav2vec2-base-ls960-noise-robust --name check_B960_rev --set test
python scripts/decode_words.py --name check_B960_rev --set dev  --decoder lm --lm 4gram --alpha 0.8 --beta 2.0
python scripts/decode_words.py --name check_B960_rev --set test --decoder lm --lm 4gram --alpha 0.8 --beta 2.0   # K4
python scripts/error_detector.py --run check_B960_rev_lm4                                                     # K6
```

Compare `experiments/results/check_*` with the committed `experiments/results/B960_rev*/` files.

## 3. Pre-check by the repository owner (10 December 2026)

Performed by Gulshan Kumar (G.K.) on a copy of the files, before the full run of §4.

* A fresh copy with only the files that go to GitHub (no `data/`, no weights, no caches) was set up in a new directory.
* `python app/setup_assets.py` downloaded the 3-gram LM (OpenSLR 11) and B960_rev (Hugging Face) in 1 min 55 s.
* Tests: 19 passed, 2 failed (`tests/test_shapes.py::test_data_splits_no_overlap`, `::test_data_directory_structure`,
  which looked for a `data/splits/` folder; fixed, see §4, issue 3).
* `scripts/transcribe.py` on `app/examples/librispeech_white_noise_5dB.flac` (8.4 s), output:

  > WOULD IT MADE ME AND THEN I COULD BELIEVE I SHALL NOT ALWAYS HAVE OCCASION FOR IT MY POOR LADY VAVASOUR IS CARRIED TO POWER AND THE GREAT BELLY COULD NOT EXCUSE HER BECAUSE SHE WAS A [PRINTED?] BY SOMEBODY THAT THERE WAS A PLOT AGAINST THE PROTECTOR AND DID NOT DISCOVER IT SHE HAS TOLD NOW ALL THAT WAS TOLD HER BUT VOWS SHE WILL NEVER SAY [FULL?] LENGTH SHE HAD [WE?] SHALL SEE [WHETHER?] HER RESOLUTION AS UNALTERABLE AS THOSE OF MY LADY HAMISH

* The app started and, with the glossary `Talmash, Lady Vavasour, Aniruddha`, applied TALMASH and LADY VAVASOUR and
  reported ANIRUDDHA as not heard.
* A separate zip of only the app's code was unpacked in another directory; the app started and transcribed the
  example from there.
* K3–K6 were verified in Milestone 5: the Hugging Face weights are byte-identical (SHA-256) to the checkpoints, and
  re-decoding the test grid with them gave identical hypotheses.

Issue found and resolved: the test tool `pytest` was not in `requirements.txt`; it is now in `requirements-dev.txt`.

## 4. Fresh-environment reproduction run (10 December 2026)

Performed by Gulshan Kumar (G.K.) in a separate directory and shell on the group's server: a fresh `git clone` of
commit `e515a6d` from GitHub, a **new** virtual environment built with `make install`, its own Hugging Face cache and
processed data; the raw datasets (downloaded earlier with `scripts/download_data2.py`) were linked read-only. Summary in §5. Full record (report, environment, package versions, every step's
log, the scripts used): [experiments/reproducibility/2026-12-10_fresh_clone/](experiments/reproducibility/2026-12-10_fresh_clone/).

**Result: 32 of 32 checks match the reported values.**

| Check | Reported | Reproduced |
| :---- | :---- | :---- |
| K1 example transcript (`scripts/transcribe.py`) | text in §3 | identical |
| Preprocessing: utterances / test conditions / dev rows | 292,367 / 94,503 / 4,000 | identical; `test_conditions.csv` and `valid_eval.csv` byte-identical |
| K3 greedy WER of the **published** B960_rev, all 34 split × condition cells | `experiments/results/B960_rev/summary.csv` | max difference 0.00 points (test-clean / test-other 4.63 / 9.95 %) |
| Greedy WER of the published Model A and Model B, all 34 cells each | `experiments/results/{A_clean,B_noisy}/` | max difference 0.00 points |
| O2: ESC-50 0–5 dB, Model A → Model B | −47.5 % (M4) / −47.4 % (M5) | −47.4 % (38.29 → 20.12 %) |
| K4 B960_rev + 4-gram LM, test-clean / test-other / ESC-50 0–5 dB | 2.97 / 7.01 / 11.75 % | identical |
| K6 detector AUROC / errors in riskiest 30 % / ECE | 0.8923 / 0.8655 / 0.0060 | identical |
| K1 app + glossary through the HTTP API | TALMASH, LADY VAVASOUR applied; ANIRUDDHA not heard | identical |
| K2 tests | 21 with data | 19 + 2 (see issue 3, fixed) |
| Working copy untouched (git status, 611 tracked files, 66,121 raw data files) | unchanged | unchanged |

Times on one L40S: new environment 4 min (+ the kenlm fix), preprocessing 2 min, each model's greedy test grid 4 min,
letter probabilities 4 min, 4-gram LM decoding 2 min, detector 22 s, app check 11 s. Not repeated in this run: the
data download (reused), training (about 30 GPU-hours), ROVER (K4 second part, K5), Svarah and the glossary test (K7)
and the LLM step.

**Issues found and how they were resolved:**

| # | Issue | Resolution |
| :---- | :---- | :---- |
| 1 | `make install` failed: kenlm's source package ships a `kenlm.cpp` that does not compile on Python 3.14 (`too few arguments to function _PyLong_AsByteArray`) | new `scripts/install_kenlm.sh` regenerates it with Cython and installs kenlm; `make install` runs it first. Checked in an empty venv: 43 s |
| 2 | `scripts/evaluate.py` could not download a model that was not cached: `setup_env()` (`src/group9_ds_ai_lab/utils/paths.py`) and `scripts/env.sh` switched Hugging Face to offline mode by default | offline mode is now opt-in (`G9_HF_OFFLINE=1`). Checked: an uncached model downloads through `env.sh` + `setup_env()`. No result changes |
| 3 | 2 tests in `tests/test_shapes.py` always failed on a fresh setup: they looked for `data/splits/`, which no script creates | they now check the real split manifests (no utterance or speaker shared between train, dev and test) and skip when the datasets are not prepared. Checked: 21 pass with data; 19 pass + 2 skipped without |

## 5. Verification

| Field | Entry |
| :---- | :---- |
| Verified by (name, roll no.) | Gulshan Kumar, 22f1000072 |
| Date | 10 December 2026, 21:57–22:59 IST |
| Machine (OS, Python, CPU / GPU) | Ubuntu 26.04.1 LTS (kernel 7.0.0-34); Python 3.14.4; Intel Xeon Platinum 8592+, 128 cores, 498 GB RAM; NVIDIA L40S 46 GB (driver 595.91.07, CUDA 13.0) |
| Commit verified | `e515a6d` (main, after pull request #1) |
| Steps followed | fresh `git clone` from GitHub into a separate directory; new virtual environment with `make install`; `scripts/run_pipeline.sh quick`; `scripts/preprocess.py`; `scripts/evaluate.py` with the published Hugging Face models B960_rev, Model B and Model A; `dump_logits.py`, `decode_words.py` (4-gram LM) and `error_detector.py` for B960_rev; the app started and called through its HTTP API with the glossary; all outputs compared with the committed results (§4) |
| Results reproduced (K1–K7) and do they match? | K1, K2, K3, K4 (B960_rev with the LM), K6 and O2 reproduced: **32 of 32 checks match**, the test grid byte-identical and all WERs identical to the reported values. Not repeated: training, ROVER (K4 second part, K5), Svarah and the glossary test (K7) |
| Issues faced and how they were resolved | (1) kenlm did not build on Python 3.14 → `scripts/install_kenlm.sh` (Cython regeneration), now part of `make install`; (2) uncached Hugging Face models could not be downloaded because offline mode was the default → offline mode is now opt-in (`G9_HF_OFFLINE=1`); (3) two tests looked for a non-existent `data/splits/` → they now check the real split manifests and skip without data. Details in §4 |
| Time taken | about 1 hour: environment 4 min plus the kenlm fix; all evaluation steps 22 min (22:37–22:59) |
| Record | [experiments/reproducibility/2026-12-10_fresh_clone/](experiments/reproducibility/2026-12-10_fresh_clone/) |
| Signature (initials) | G.K. |
