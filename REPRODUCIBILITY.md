# Reproducibility

This file records how the key results can be reproduced and the **independent verification**: a team member who did
not set up the repository clones it afresh and follows only the documentation.

## 1. Key results to reproduce

| # | Result | Reported value | How (stage of `scripts/run_pipeline.sh`) | Needs |
| :---- | :---- | :---- | :---- | :---- |
| K1 | App transcribes the example; glossary fixes the names | TALMASH and LADY VAVASOUR applied; transcript as in §3 below | `quick`, then `app` | nothing (CPU, ~5 min) |
| K2 | Unit tests | 19 pass (+ 2 data checks that pass once the datasets are downloaded) | `quick` | nothing |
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

With a GPU and the data (about 250 GB): `bash scripts/run_pipeline.sh data evaluate_hf` for K3.

## 3. Pre-check by the repository owner (10 December 2026)

Performed by Gulshan Kumar (G.K.), who set up the repository, so this is **not** the independent verification.

* A fresh copy with only the files that go to GitHub (no `data/`, no weights, no caches) was set up in a new directory.
* `python app/setup_assets.py` downloaded the 3-gram LM (OpenSLR 11) and B960_rev (Hugging Face) in 1 min 55 s.
* Tests: 19 passed, 2 failed (`tests/test_shapes.py::test_data_splits_no_overlap`, `::test_data_directory_structure`,
  which check that the datasets have been downloaded; they pass in the full working copy).
* `scripts/transcribe.py` on `app/examples/librispeech_white_noise_5dB.flac` (8.4 s), output:

  > WOULD IT MADE ME AND THEN I COULD BELIEVE I SHALL NOT ALWAYS HAVE OCCASION FOR IT MY POOR LADY VAVASOUR IS CARRIED TO POWER AND THE GREAT BELLY COULD NOT EXCUSE HER BECAUSE SHE WAS A [PRINTED?] BY SOMEBODY THAT THERE WAS A PLOT AGAINST THE PROTECTOR AND DID NOT DISCOVER IT SHE HAS TOLD NOW ALL THAT WAS TOLD HER BUT VOWS SHE WILL NEVER SAY [FULL?] LENGTH SHE HAD [WE?] SHALL SEE [WHETHER?] HER RESOLUTION AS UNALTERABLE AS THOSE OF MY LADY HAMISH

* The app started and, with the glossary `Talmash, Lady Vavasour, Aniruddha`, applied TALMASH and LADY VAVASOUR and
  reported ANIRUDDHA as not heard.
* A separate zip of only the app's code was unpacked in another directory; the app started and transcribed the
  example from there.
* K3–K6 were verified in Milestone 5: the Hugging Face weights are byte-identical (SHA-256) to the checkpoints, and
  re-decoding the test grid with them gave identical hypotheses.

Issue found and resolved: the test tool `pytest` was not in `requirements.txt`; it is now in `requirements-dev.txt`.

## 4. Independent verification (to be completed by the verifying member)

| Field | Entry |
| :---- | :---- |
| Verified by (name, roll no.) | |
| Date | |
| Machine (OS, Python, CPU / GPU) | |
| Commit verified | |
| Steps followed | |
| Results reproduced (K1–K7) and do they match? | |
| Issues faced and how they were resolved | |
| Time taken | |
| Signature (initials) | |
