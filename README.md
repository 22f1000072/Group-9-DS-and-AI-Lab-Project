# Noise-Robust Speech Recognition and Error Detection

**An intelligent audio transcription and verification assistant** · Group 9 · DS-AI Lab, October 2026 term

A transcription assistant for noisy recordings such as interviews. It flags the words most likely to be wrong, links
each flag to its place in the audio so the user replays and corrects only those parts, and, as the project's novelty,
writes the interviewer's own **glossary** of names and terms correctly into the transcript.

| | |
| :---- | :---- |
| **Deployment** | **online demo: [https://huggingface.co/spaces/ChemYukti/clearscribe](https://huggingface.co/spaces/ChemYukti/clearscribe)** (Hugging Face Space); full app locally at `http://127.0.0.1:7862` after the quick start below (see [Deployment](#deployment)) |
| **Models** | 6 trained models on Hugging Face; the app uses [kumargulshan/wav2vec2-base-ls960-noise-robust](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust) |
| **Documentation** | [overview](docs/overview.md) · [technical documentation](docs/technical_doc.md) · [user guide](docs/user_guide.md) · [API](docs/api_doc.md) · [licences](docs/licenses.md) · [reproducibility check](REPRODUCIBILITY.md) |
| **Reports** | [final report](final/final_report.md) · [milestone reports](#milestone-reports) · [contribution log](WORKLOG.md) |

![The app after transcribing a noisy example with a glossary](docs/images/app_result.png)

## Quick start

Linux, Python 3.14, about 3 GB of disk, no GPU needed. A C++ compiler, CMake and Boost headers are needed to build `kenlm` (`make install` does it with `scripts/install_kenlm.sh`).

```bash
git clone https://github.com/22f1000072/Group-9-DS-and-AI-Lab-Project.git && cd Group-9-DS-and-AI-Lab-Project
python3.14 -m venv ../venvs/group9-asr && source ../venvs/group9-asr/bin/activate   # venv OUTSIDE the repository
make install            # kenlm build (scripts/install_kenlm.sh), requirements.txt, pyctcdecode --no-deps, app extras, pytest
export PYTHONPATH=$PWD/src
python app/setup_assets.py      # once: 3-gram LM (OpenSLR) + model (Hugging Face), about 2 min
python app/app.py               # open http://127.0.0.1:7862
```

On a remote server: `ssh -N -L 7862:127.0.0.1:7862 <user>@<server>`, then open http://localhost:7862 (the microphone
works only on `localhost` or `https`). CPU-only machine: install the CPU build of torch first
(`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu`).

**Try it:** type `Talmash`, `Lady Vavasour`, `Aniruddha` in the glossary box, open the *Upload* tab and click the example
`librispeech_white_noise_5dB.flac`. Expected: the transcript ends with *… THOSE OF MY LADY **TALMASH***, with
**LADY VAVASOUR** in green (the model alone wrote HAMISH and VAVASOR), and ANIRUDDHA reported "not heard".

Without the web UI: `python scripts/transcribe.py <audio> --out out/` writes `.txt`, `.srt` and `.json`.

## Overview and key features

Speech recognition loses accuracy in noise, and its errors are silent: a wrong name looks as confident as a right one.

| Feature | Details |
| :---- | :---- |
| Noise-robust recognition | wav2vec 2.0 base fine-tuned by us on LibriSpeech 960 h with noise, reverberation, speed and telephone augmentation |
| Word-error flags | a trained detector gives each word P(wrong); red = likely wrong, amber = check |
| Replay and correct | click a word to hear ±1 s around it; replace, delete, undo; review queue of all flags and changes |
| **Interview glossary (novelty)** | up to 20 names / places / terms typed before the interview are written into the transcript where the audio supports them (apply mode) or proposed (suggest mode); optional aggressive spotting of spelling variants and run-together words |
| Optional LLM step | flagged words (no audio) with the beam search's alternatives go to a free OpenRouter model; only glossary-based fixes are applied automatically |
| Live and upload | microphone (transcribed while you speak) or any audio file |
| Export | TXT, SRT, JSON with every word's time, confidence, risk and every change's source |

## Architecture

```mermaid
flowchart LR
    A["Microphone / audio file"] --> B["Segmenter<br/>6–15 s at pauses"]
    B --> C["wav2vec 2.0 + CTC<br/>B960_rev"]
    C -->|"letter probabilities"| D["Beam search<br/>+ 3-gram KenLM"]
    D -->|"words, times, confidence"| E["Word-error detector"]
    E -->|"flags + replay windows"| H["Review UI · Gradio :7862"]
    G["Glossary"] --> F["Glossary v2:<br/>boosted decode + audio check"]
    C --> F
    D --> F
    F -->|"terms in transcript"| H
    E -. "flagged words" .-> L["Optional LLM"]
    L -. "fixes" .-> H
    H --> X["TXT · SRT · JSON"]
```

Details of each component: [docs/overview.md](docs/overview.md#2-final-architecture) and
[docs/technical_doc.md §4](docs/technical_doc.md#4-model).

## Results

All on held-out test data (LibriSpeech test-clean + test-other, 5,559 utterances × 17 noise conditions; ESC-50 and brown
noise never seen in training). Targets were set in Milestone 1.

| Objective / measure | Target | Result | Met |
| :---- | :---- | :---- | :---- |
| O2: WER cut on **unseen** noise (ESC-50, 0–5 dB), noise-aware vs clean training | ≥ 15 % relative, clean cost ≤ 2 pts | **−47.4 %** (95 % CI −48.2 to −46.7), clean +0.20 pts | ✓ |
| O3: word-error detector | AUROC ≥ 0.75; ≥ 70 % of errors in the riskiest 30 %; ECE ≤ 0.10 | **0.892**; **86.5 %**; **0.006** | ✓ |
| O4: flagged word inside the ±1 s replay window | ≥ 90 % | **99.0 %** (listening check 46 / 50) | ✓ |
| O5: working app, real-time factor on CPU | ≤ 1.0 | **0.05** (CLI) – 0.25 (app with live preview) | ✓ |
| O1 (noise analysis), O6 (reproducibility) | — | WER/CER grid, breakdown SNR; public models, [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | ✓ / see file |
| Final system WER, test-clean / test-other | — | **2.89 % / 6.92 %** | |
| ESC-50 0–5 dB WER: clean-trained Model A → final system | — | 32.58 % → **11.42 %** | |
| Glossary novelty: spoken glossary terms transcribed correctly, LibriSpeech noisy / Indian accents (Svarah) | — | 58.5 → **82.5 %** / 23.1 → **56.7 %** | |
| Indian-accented English (out of domain), WER | — | 31.7 % (29.7 % with the glossary) | limitation |

Full results: [docs/technical_doc.md §7](docs/technical_doc.md#7-evaluation) and the M4 / M5 reports.

## Setup and installation

| Item | Requirement |
| :---- | :---- |
| OS | Linux (tested on Ubuntu); macOS / Windows WSL not tested |
| Python | 3.14 (tested 3.14.4) |
| App hardware | CPU, about 2 GB RAM; a GPU is used if available |
| Training hardware | 1 × NVIDIA L40S (46 GB), CUDA 13.0; about 250 GB disk for the datasets |
| Packages | [`requirements.txt`](requirements.txt) (exact pins), `pyctcdecode==0.5.0` with `--no-deps`, [`app/requirements.txt`](app/requirements.txt), [`requirements-dev.txt`](requirements-dev.txt) (pytest) |
| Shortcuts | [`Makefile`](Makefile): `make install`, `make quick`, `make test`, `make app` |
| Tests | `make test` (or `python -m pytest novelty/interview_glossary/tests novelty/interview_glossary_v2/tests tests`) |

We use `pip` with exact pins; `uv pip install -r requirements.txt` works with the same files. Step-by-step setup:
[docs/technical_doc.md §1](docs/technical_doc.md#1-setup).

## Environment variables and API keys

The app needs **no key**. Only the optional LLM step does.

```bash
mkdir -p ~/DSAI/secrets && cp app/.env.example ~/DSAI/secrets/group9.env && chmod 600 ~/DSAI/secrets/group9.env
# edit it: LLM_PROVIDER=openrouter and OPENROUTER_API_KEY=<key>   (or set G9_ENV_FILE=/path/to/file)
```

Get a free key at [openrouter.ai](https://openrouter.ai) → *Keys* (free models end in `:free`; 50 requests per day).
All variables (`APP_DEVICE`, `APP_LM`, `APP_MODEL`, `APP_PORT`, `APP_SHARE`, `LLM_*`) are explained in
[`app/.env.example`](app/.env.example) and [docs/technical_doc.md §2](docs/technical_doc.md#2-configuration-and-secrets).
Never commit the filled-in file; `.env` is in `.gitignore`.

## Data

| Dataset | Use | Source |
| :---- | :---- | :---- |
| LibriSpeech 960 h | training, dev, test | [openslr.org/12](https://www.openslr.org/12) (Hugging Face `openslr/librispeech_asr`) |
| MUSAN noise + music | training noise | [openslr.org/17](https://www.openslr.org/17) |
| Room impulse responses | reverberation | [openslr.org/28](https://www.openslr.org/28) |
| ESC-50 | **held-out** test noise | [github.com/karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50) |
| LibriSpeech LMs | decoding | [openslr.org/11](https://www.openslr.org/11) |
| Svarah (Indian English) | evaluation only | [huggingface.co/datasets/ai4bharat/Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) (gated) |

```bash
G9_VENV=../venvs/group9-asr source scripts/env.sh
python scripts/download_data2.py --mode download-full --datasets librispeech musan esc50 --models
python scripts/preprocess.py        # QC, text normalisation, manifests, noise banks -> data/processed/
```

Format: 16 kHz mono audio; transcripts upper-case A–Z and apostrophe; manifests with `audio_id, path, text, duration,
speaker_id`; noisy test conditions are mixed on the fly with fixed per-utterance seeds. The datasets are not in the
repository; two sample clips are in [`app/examples/`](app/examples/). Details:
[docs/technical_doc.md §3](docs/technical_doc.md#3-data-pipeline), [docs/data_card.md](docs/data_card.md).

## Training and inference

```bash
bash scripts/run_pipeline.sh train      # Model A, Model B, B460 -> B960_rev -> B960_rev_s2 (+ LM decoding, detector)
python scripts/train.py --config configs/train_B960_rev.yaml     # one run (about 4 h on one L40S)
python scripts/transcribe.py audio.wav --out out/                # inference with the published model
```

### Trained models

Weights are not stored in git; all trained models are public on Hugging Face (load with `Wav2Vec2ForCTC.from_pretrained`):

| Model | Hugging Face | test-clean / test-other WER (4-gram LM) | Training time (1 × L40S) |
|---|---|---|---|
| **B960_rev** (best single model, used by the app) | [kumargulshan/wav2vec2-base-ls960-noise-robust](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust) | 2.97 / 7.01 % | about 4 h (from B460) |
| B960_rev_s2 (seed 7) | [kumargulshan/wav2vec2-base-ls960-noise-robust-seed7](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust-seed7) | 2.97 / 7.06 % | about 4 h |
| B460 | [kumargulshan/wav2vec2-base-ls460-noise-aug](https://huggingface.co/kumargulshan/wav2vec2-base-ls460-noise-aug) | 2.97 / 7.58 % | about 8 h |
| Model B (100 h, noise-augmented) | [kumargulshan/wav2vec2-base-ls100-noise-aug](https://huggingface.co/kumargulshan/wav2vec2-base-ls100-noise-aug) | 3.70 / 8.85 % | 3 h 53 min |
| B2 (100 h, lr 1e-4) | [kumargulshan/wav2vec2-base-ls100-noise-aug-lr1e-4](https://huggingface.co/kumargulshan/wav2vec2-base-ls100-noise-aug-lr1e-4) | 3.67 / 9.18 % | about 4 h |
| Model A (100 h, clean baseline) | [kumargulshan/wav2vec2-base-ls100-clean](https://huggingface.co/kumargulshan/wav2vec2-base-ls100-clean) | 3.69 / 9.04 % | 3 h 53 min |

Final system (ROVER of B960_rev_s2, B960_rev and B460 with the LM): **2.89 % / 6.92 %** on test-clean / test-other and
**11.42 %** on held-out ESC-50 noise at 0–5 dB SNR. Inference: about 15 s per minute of audio in the app on 4 CPU threads.
Retraining guide: [docs/technical_doc.md §12.2](docs/technical_doc.md#122-how-to-retrain-the-model).

## Evaluation and reproducing the results

`scripts/run_pipeline.sh` runs the whole pipeline in order (stages `quick`, `data`, `data_m5`, `train`, `sweep`,
`evaluate`, `evaluate_hf`, `svarah`, `glossary`, `llm`, `app`):

```bash
bash scripts/run_pipeline.sh quick              # no data: assets, tests, example transcription (~5 min)
bash scripts/run_pipeline.sh data evaluate_hf   # M5 evaluation with the published models (needs the datasets, 1 GPU)
```

Metrics: WER and CER (jiwer); detector AUROC, recall in the riskiest 30 %, ECE, Brier; replay-window hit rate;
real-time factor; glossary spoken-term accuracy and unspoken-term rate. The Milestone 5 evaluation is also a notebook,
[`notebooks/M5_evaluation.ipynb`](notebooks/M5_evaluation.ipynb), which gives tables identical to the script. Result
files are in git under `experiments/results/` and `milestones/M5_evaluation/tables/`. Expected values and the
verification record: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Deployment

| Item | Details |
| :---- | :---- |
| Method | **local deployment** (virtual environment) on the group's server or any Linux machine |
| Port / endpoints | 7862: web UI and Gradio HTTP API (`/upload_run`, `/export`, `/glossary_info`, …) — see [docs/api_doc.md](docs/api_doc.md) |
| Other entry points | `scripts/transcribe.py` (command line, no web UI) |
| **Online demo** | **[https://huggingface.co/spaces/ChemYukti/clearscribe](https://huggingface.co/spaces/ChemYukti/clearscribe)**: Hugging Face Space hosted by Parashmani Datta; same model (B960_rev), decoded without the KenLM language model |
| Temporary public link | optional: `APP_SHARE=1 python app/app.py` (gradio.live link) |
| Docker | `app/Dockerfile` (CPU): `docker build -f app/Dockerfile -t g9-asr .` and `docker run -p 7862:7862 g9-asr`; not built by us (no Docker permission on the project server) |

**Online demo and local app:** the online demo at https://huggingface.co/spaces/ChemYukti/clearscribe runs on Hugging Face Spaces and needs no installation. It
uses the same model but decodes without the KenLM language model, so its accuracy is that of the model alone (greedy
4.63 / 9.95 % WER on test-clean / test-other); all evaluated results in this repository are for the full app in `app/`,
which runs locally with the tested instructions above. Hosting the full app (Gradio or Docker Space) on Hugging Face
requires a PRO subscription. **Limitations:** first start downloads about 500 MB and loads the LM in about
1 minute; CPU processing takes about a quarter of the audio's duration; the free LLM tier allows 50 requests per day.

## Project structure

```
├── app/             the application: Gradio UI, live segmenting, review, glossary, LLM jobs, export; examples/,
│                    setup_assets.py, README, Dockerfile, .env.example
├── novelty/         interview_glossary/ (v1) and interview_glossary_v2/ (v2, LLM step, evaluations, tests)
├── src/group9_ds_ai_lab/   package: data, models, training, inference, evaluation, assistant engine
├── scripts/         download, preprocess, train, evaluate, LM decoding, detector, ROVER, transcribe, run_pipeline.sh
├── configs/         one training configuration per model
├── experiments/     training curves (runs/), test metrics and detector (results/); weights on Hugging Face
├── notebooks/       EDA, M4 per-model notebooks, M5 evaluation notebook
├── milestones/      M1–M6 reports (Markdown + PDF)
├── final/           final project report
├── docs/            overview, technical doc, user guide, API, licences, data / model cards, images
├── tests/           unit tests of the core code
└── data/            datasets (git-ignored; data/README.md only)
```

Full tree: [docs/technical_doc.md §11](docs/technical_doc.md#11-repository-structure).

## Troubleshooting, limitations and future work

* Common problems (kenlm build, numpy downgrade, missing LM, microphone, ports, LLM limits):
  [docs/technical_doc.md §10](docs/technical_doc.md#10-troubleshooting).
* **Limitations:** trained on read English audiobooks; Indian-accented speech has about 30 % WER; the glossary is less
  precise on noisy Indian speech (use Suggest mode); evaluation noise is added to read speech, not recorded in interviews.
* **Future work:** fine-tuning on Indian English, per-interview LM adaptation, diarisation and punctuation, HTTPS hosting.
  See [docs/technical_doc.md §12](docs/technical_doc.md#12-limitations-future-work-retraining-and-contact).

## Milestone reports

| Milestone | Report |
|---|---|
| M1 – Problem definition and literature review | [Markdown](milestones/M1_problem_literature/Milestone1_Group9_Submit.md) · [PDF](milestones/M1_problem_literature/Milestone1_Group9_Submit.pdf) |
| M2 – Dataset preparation | [Markdown](milestones/M2_dataset/milestone2_dataset_submission.md) · [PDF](milestones/M2_dataset/Milestone2_Group9_Dataset_Preparation.pdf) |
| M3 – Model architecture | [Markdown](<milestones/M3_architecture/Milestone 3 Report.md>) · [PDF](milestones/M3_architecture/Milestone3_Group9_Architecture_Report.pdf) |
| M4 – Model training and experimentation | [Markdown](milestones/M4_training/Milestone4_Group9_Training_Report.md) · [PDF](milestones/M4_training/Milestone4_Group9_Training_Report.pdf) |
| M5 – Evaluation and analysis | [Markdown](milestones/M5_evaluation/Milestone5_Group9_Evaluation_Report.md) · [PDF](milestones/M5_evaluation/Milestone5_Group9_Evaluation_Report.pdf) |
| M6 – Deployment and reproducibility | [Markdown](milestones/M6_deployment/Milestone6_Group9_Deployment.md) · [PDF](milestones/M6_deployment/Milestone6_Group9_Deployment.pdf) |
| Final project report | [Markdown](final/final_report.md) · [PDF](final/Group9_Final_Report.pdf) |

## Team and contact

| Name | Roll No. |
| :---- | :---- |
| Gulshan Kumar | 22f1000072 |
| Parashmani Datta | 21f2000987 |
| Subhojit Saha | 21f1003945 |

Contribution of each member across all milestones: [WORKLOG.md](WORKLOG.md). Questions: open an issue in this repository.

Licence: code under the [MIT licence](LICENSE); datasets and models keep their own licences ([docs/licenses.md](docs/licenses.md)).
