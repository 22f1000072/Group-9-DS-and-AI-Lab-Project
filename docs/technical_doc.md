# Technical documentation

Group 9 · Noise-robust speech recognition with word-level error flagging · DS-AI Lab, October 2026 term

This document has the full technical details: setup, data pipeline, model, training, evaluation, inference,
deployment and reproducibility. A short overview is in [overview.md](overview.md); using the app is described in
[user_guide.md](user_guide.md); the programmatic interfaces in [api_doc.md](api_doc.md); licences in
[licenses.md](licenses.md); the independent reproduction check in [../REPRODUCIBILITY.md](../REPRODUCIBILITY.md).

**Contents:** 1 Setup · 2 Configuration and secrets · 3 Data pipeline · 4 Model · 5 Training · 6 Inference ·
7 Evaluation · 8 Reproducibility · 9 Deployment · 10 Troubleshooting · 11 Repository structure ·
12 Limitations, future work, retraining and contact

---

## 1. Setup

### 1.1 Requirements

| Item | Requirement |
| :---- | :---- |
| OS | Linux (tested on Ubuntu, kernel 7.0); macOS / Windows (WSL) should work for the app but were not tested |
| Python | **3.14** (tested with 3.14.4); the Dockerfile uses 3.12 |
| Hardware for the app | CPU only is enough: about 2 GB RAM for the model and the LM; real-time factor 0.25 on 4 threads, including the live preview. A GPU is used automatically if one has at least 1.5 GB free. |
| Hardware used for training / evaluation | 1 × NVIDIA L40S (46 GB), CUDA 13.0, 128 CPU cores, 498 GB RAM |
| Disk | about 1 GB for the app (model 380 MB, 3-gram LM 94 MB, packages); about 250 GB for the full datasets (training only) |
| Build tools | C++ compiler, CMake and Boost headers to build `kenlm` |

### 1.2 Virtual environment (outside the repository)

```bash
git clone <repository-url> Group-9-DS-and-AI-Lab-Project && cd Group-9-DS-and-AI-Lab-Project
python3.14 -m venv ../venvs/group9-asr            # keep the venv OUTSIDE the repository
source ../venvs/group9-asr/bin/activate
bash scripts/install_kenlm.sh                     # kenlm from source with a regenerated kenlm.cpp (Python 3.14)
python -m pip install -r requirements.txt          # exact versions of all M4/M5 runs (CUDA 13.0 wheels)
python -m pip install --no-deps pyctcdecode==0.5.0 # declares numpy<2 but works with numpy 2.5.5
python -m pip install --no-deps -r app/requirements.txt   # app extras: rapidfuzz, requests (+ their pins)
```

* On a CPU-only machine, install `torch==2.14.1` from `https://download.pytorch.org/whl/cpu` first, then the remaining requirements, as in `app/Dockerfile`.
* `kenlm` builds from source, and the `kenlm.cpp` in its source package does not compile on Python 3.14. `scripts/install_kenlm.sh` regenerates it with Cython and installs kenlm (about 45 s); `make install` runs it first. It needs a C++ compiler, CMake, Boost, zlib, bz2 and lzma headers (Debian/Ubuntu: `build-essential cmake libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev zlib1g-dev libbz2-dev liblzma-dev`).
* All of the above is `make install`.

### 1.3 Dependencies

* `requirements.txt` pins every package used for training, evaluation and the apps: torch, transformers, librosa, jiwer, scikit-learn, kenlm, gradio and others.
* `app/requirements.txt` adds the app's two extra packages: `rapidfuzz` for spelling distances and `requests` for the LLM HTTP API.
* The optional `anthropic` package is needed only for `LLM_PROVIDER=anthropic`.

Test tools: `python -m pip install --no-deps -r requirements-dev.txt` (pytest). Every install step is also available as
`make install` (see the `Makefile`). We use `pip` + `requirements.txt` with exact pins; `uv` works with the same files
(`uv pip install -r requirements.txt`) but was not used for the reported runs.

---

## 2. Configuration and secrets

The app needs **no secrets**. Only the optional LLM step needs an API key. All settings are environment variables. They can be put in one env file kept **outside the repository**: by default `~/DSAI/secrets/group9.env`, or another path given in `G9_ENV_FILE`.

| Variable | Default | Meaning |
| :---- | :---- | :---- |
| `APP_DEVICE` | `cuda` if available, else `cpu` | where the acoustic model runs |
| `APP_THREADS` | `4` | CPU threads |
| `APP_LM` | `3gram` | `3gram`, `4gram` or `none` (greedy) |
| `APP_MODEL` | `kumargulshan/wav2vec2-base-ls960-noise-robust` | Hugging Face id or local folder |
| `APP_HOST`, `APP_PORT` | `127.0.0.1`, `7862` | address of the web app |
| `APP_SHARE` | `0` | `1` = temporary public gradio.live link |
| `LLM_PROVIDER` | `none` | `openrouter`, `anthropic` or `none` |
| `OPENROUTER_API_KEY` | — | key from openrouter.ai (free account; free models end in `:free`) |
| `LLM_MODEL`, `LLM_FALLBACK` | `nvidia/nemotron-3.5-lightning:free`, `google/gemma-4-31b-it:free` | model, and the model tried when the first is busy |
| `ANTHROPIC_API_KEY` | — | only for `LLM_PROVIDER=anthropic` (paid; default model `claude-opus-5-5`) |
| `G9_ENV_FILE` | `~/DSAI/secrets/group9.env` | where the env file is read from |

**Sample config:** `app/.env.example`, with every variable and the keys left empty.

**Setting up the LLM key (optional):**
1. Create a free account and key at openrouter.ai, under *Keys*. In *Settings → Privacy*, allow free model endpoints.
2. Run:
   ```bash
   mkdir -p ~/DSAI/secrets && cp app/.env.example ~/DSAI/secrets/group9.env && chmod 600 ~/DSAI/secrets/group9.env
   nano ~/DSAI/secrets/group9.env     # LLM_PROVIDER=openrouter, OPENROUTER_API_KEY=<your key>
   ```
3. Restart the app. The LLM checkbox shows the provider and model.
4. Never commit the filled-in file. `.env` files are also in `.gitignore`, and the app never prints the key.

**Free-tier limits** (OpenRouter, December 2026): 20 requests per minute and 50 per day without bought credit. The app sends one request per 3 finished segments that contain flags, so a 30-minute interview uses about 30–50 requests, close to the free daily limit.

---

## 3. Data pipeline

### 3.1 Datasets

| Dataset | Source | Licence | Used for |
| :---- | :---- | :---- | :---- |
| LibriSpeech 960 h (train, dev, test) | huggingface.co/datasets/openslr/librispeech_asr (OpenSLR 12) | CC BY 4.0 | training, dev, test |
| MUSAN (noise, music) | openslr.org/17 | CC BY 4.0 | training noise |
| Room impulse responses | openslr.org/28 | Apache 2.0 | reverberation augmentation (B960_rev) |
| ESC-50 | github.com/karolpiczak/ESC-50 | CC BY-NC 3.0 | **held-out** test noise (never used in training) |
| LibriSpeech LMs (pruned 3-gram, 4-gram) | openslr.org/11 | public domain | beam-search decoding |
| Svarah (Indian-accented English) | AI4Bharat Svarah on Hugging Face | CC BY 4.0 | **evaluation only** (M5 accent report; glossary evaluation here) |

### 3.2 Download and preprocessing

```bash
G9_VENV=../venvs/group9-asr source scripts/env.sh          # venv, PYTHONPATH, HF cache in data/hf_home
python scripts/download_data2.py --mode download-full --datasets librispeech musan esc50 --models
python scripts/preprocess.py                               # QC, 16 kHz manifests, noise banks -> data/processed/
python scripts/preprocess_m5.py                            # 460 h / 960 h manifests, impulse-response banks
python scripts/svarah_evaluate.py --stages prepare         # Svarah (gated on HF: log in, accept terms)
```

**Data format:**
* Audio is 16 kHz mono float32. Transcripts are upper-case A–Z and apostrophe; digits are spelled out for Svarah.
* Manifests are Parquet tables (`audio_id, path, text, duration, speaker_id, …`).
* The test grid (17 conditions) is created on the fly from fixed per-utterance seeds (`cond_seed`), so every model hears exactly the same noisy audio.

Details are in `data/README.md`, `docs/data_card.md` and the Milestone 2 report.

### 3.3 What the app needs

The app needs only three files, and the setup step below downloads them. No dataset is needed to run it.

```bash
python app/setup_assets.py      # 3-gram LM from OpenSLR 11 + the model from Hugging Face; detector is in git
```

### 3.4 Sample data

| Sample | Where |
| :---- | :---- |
| 2 LibriSpeech clips (clean, white noise 5 dB) + reference | `app/examples/` (in git; shown as examples in the app) |
| 8 Indian-accent clips (best / hardest) | `milestones/M5_evaluation/indian_accent/audio_examples/` |
| 30 demo clips (10 sentences × clean / ESC-50 5 dB / white 0 dB) with references and app transcripts | prepared for the demonstration (`M5_demo_upload.zip`, outside the repository; regenerated from LibriSpeech test with fixed seeds) |

### 3.5 Preprocessing steps (training and test data)

From the Milestone 4 report, §1.2 (`scripts/preprocess.py`, 120 CPU processes, outputs in `data/processed/`):

1. **Decoding:** audio is read directly from the downloaded Hugging Face arrow shards, which store the original FLAC bytes. This avoids duplicating 982 h of audio as WAV files.
2. **Quality control on all 292,367 utterances:**
   * 0 decode failures, 0 empty transcripts, 0 duplicate IDs;
   * all files are 16 kHz mono;
   * 0 CTC-infeasible utterances, meaning every transcript fits into the number of frames the model produces (Section 1.3);
   * per-file loudness, clipping, silence and estimated SNR are stored for the EDA.
3. **Text normalisation:** a single function, `data/text.py::normalize_text`, is used for training labels *and* evaluation references:
   * upper-case;
   * keep A–Z, the apostrophe and space;
   * collapse whitespace.
   
   This fixes the M3 inconsistency, where apostrophes were dropped from the data but kept in the vocabulary.
4. **Filtering:** training utterances must be 1–20 s long. Only one utterance (> 20 s) was removed.
5. **Splits:** the official, speaker-disjoint LibriSpeech splits are used. An assertion checks that no utterance ID is shared, and 0 speakers are shared between any two splits.
6. **Noise banks:**
   * MUSAN and ESC-50 are resampled to 16 kHz mono and stored as memory-mapped float16 arrays.
   * MUSAN gets a seeded **file-level 90/10 train/validation split**, so validation noise *recordings* are never trained on.
   * Digitally silent clips are excluded, because an SNR cannot be set on silence.
7. **Noise mixing (`data/noise.py::mix_at_snr`):** the noise is scaled so that the SNR computed over the whole utterance exactly matches the target. No clipping is applied.
   * **Training:** on the fly (a new random noise every epoch). With 20 % probability the audio stays clean; otherwise a random type from {white, pink, MUSAN noise, MUSAN music} is used at SNR ~ U[0, 20] dB.
   * **Validation and test:** fixed and seeded per utterance (CRC32 of id, noise type, SNR), so all models see *identical* noisy audio.
8. **Model input:** each waveform is z-score normalised (zero mean, unit variance), as wav2vec 2.0 expects. Labels are encoded with the 32-symbol vocabulary of `facebook/wav2vec2-base-960h`.

---

## 4. Model

### 4.1 Acoustic model (wav2vec 2.0 base + CTC)

| Component | Details | Parameters | Trained? |
| :---- | :---- | ----: | :---- |
| CNN feature encoder | 7 temporal conv layers (512 ch, kernels 10,3,3,3,3,2,2 / strides 5,2,2,2,2,2,2) → one 512-d frame per **20 ms** | 4,200,448 | frozen |
| Feature projection | LayerNorm + linear 512 → 768, dropout | (in Transformer count) | yes |
| Positional conv embedding | grouped conv (kernel 128, 16 groups) | | yes |
| Transformer encoder | 12 layers, 768 hidden, 12 heads, FFN 3,072, LayerDrop | 90,171,264 | yes |
| CTC head (new) | dropout + linear 768 → 32 tokens (blank, `\|` word delimiter, A–Z, `'`, special tokens) | 24,608 | yes |
| **Total** | | **94,396,320** | 90,195,872 trainable |

* **Initialisation:** `facebook/wav2vec2-base`, which is self-supervised on 960 h of LibriSpeech audio and has **never seen transcripts**. We train the CTC head from scratch.
* **Decoding:** greedy CTC: take the most likely token per frame, merge repeats, drop blanks, and split words at `|`.
* **Word confidence and timestamps (for O3/O4):** for every output word we record:
  * `conf_min`, the minimum per-frame max-posterior over the frames that emit the word;
  * `conf_mean`, the mean of the same values;
  * the start and end times (frame index × 20 ms).

### 4.2 The complete system

* **Language model:** pruned 3-gram (app) or 4-gram (evaluation) KenLM from OpenSLR 11, in a pyctcdecode beam search
  (width 50, α 0.8, β 2.0; chosen on dev in M5).
* **Word-error detector:** a gradient-boosted classifier (scikit-learn) on 14 features per word (mean / minimum
  posterior and logit over the word's frames, length in characters, duration, characters per second, unigram
  log-probability, first / last word, the utterance's mean / minimum confidence and length, confidence relative to
  the utterance), trained on dev-set words labelled by
  alignment with the reference (`scripts/error_detector.py`). Output: P(word is wrong). AUROC 0.892, ECE 0.006.
* **Replay window:** word start − 1 s to word end + 1 s.
* **Final evaluated system (M4/M5):** ROVER of three models (B960_rev_s2, B960_rev, B460) with the 4-gram LM. The app
  uses the single best model B960_rev with the 3-gram LM (within 0.1–0.5 WER points, three times cheaper).
* **Interview glossary v2 (novelty)** and **optional LLM step**: see 4.3.

### 4.3 Interview glossary v2 and the LLM step

The acoustic model runs **once** per segment. Its letter probabilities are decoded twice:
* the standard beam search (the evaluated system);
* a beam search in which the glossary's rare words get a score bonus (*hotwords*, weight 8). Names the LM has never seen are scored like ordinary rare words instead of getting the unknown-word penalty.

Where the two decodes disagree on a term, the term is a candidate. Every candidate is then checked **against the audio**: the CTC log-likelihood of the term must be close to that of the words it replaces, on the same frames. Terms the speaker never said fail this check.

**New in v2:**

1. **Apply mode.** Candidates that pass the check are written into the working transcript at once, shown in green. Undo turns a change back into a suggestion. In v1, nothing changed until the user accepted each one.
2. **Aggressive spotting** (optional switch). Each term is also searched for directly in the letter probabilities, wherever the transcript's spelling is roughly close to it:
   * **Spelling variants:** Indian names are pronounced and spelled in many ways (GULSHAN ~ GULSAN ~ GOLSHAN, HASANA ~ HASAN, VILAS ~ WILAS), so each variant is scored. The term is always written the way the user typed it.
   * **Acronyms:** a term typed in capitals is also matched as spoken letters (EPFO ~ "E P F O", "E PEE EF O").
   * **Words the model ran together:** on Indian speech the model often merges words (HINDEFILM, MICROSOFTMONEY). The term is also tried as the start or end of a longer word, with the rest kept as its own word (HINDEFILM → HINDI FILM).
   * A spotted term is used only if it explains the audio better than the transcribed words, by a margin.
3. **Optional LLM step** (§6.4).

---

## 5. Training

### 5.1 Recipe and commands

```bash
bash scripts/pipeline/run_main.sh        # reference + Model A (clean) + Model B (noise), 36k steps each
bash scripts/pipeline/run_sweep.sh       # hyper-parameter sweep (7 runs × 8k steps)
bash scripts/pipeline/run_followup.sh    # B460 (80k steps) -> B960_rev (40k) -> B960_rev_s2, LM decoding, detector
python scripts/error_detector.py         # the word-error detector (dev-set words)
```

* **Recipe:** CTC loss, AdamW (β 0.9 / 0.98, weight decay 0.005), linear warm-up and decay, bf16, frozen CNN encoder, batches of 640 s of audio.
* **Augmentation:** noise at 0–20 dB SNR (white, pink, MUSAN), plus reverberation, speed and telephone band for B960_rev.
* **Time:** B960_rev took about 3.8 h on one L40S.
* Configurations are in `configs/train_<run>.yaml`, and training curves in `experiments/runs/<run>/`.

### 5.2 Full training setup (Milestone 4 report §1.4)

The configuration is in `configs/train_A_clean.yaml` and `configs/train_B_noisy.yaml`. The two files are identical except for the noise-augmentation keys. The training loop is `scripts/train.py`.

| Item | Setting |
| :---- | :---- |
| Loss | CTC (blank = 0), computed with the **true unpadded** frame counts per utterance, mean over the batch of loss / target length, `zero_infinity` |
| Evaluation metrics | WER and CER (jiwer). Checkpoint selection uses **mean dev WER of clean + noisy**. Word-error AUROC of confidence is reported for O3. |
| Optimizer | AdamW, β = (0.9, 0.98), ε = 1e-8, weight decay 0.005 (none on biases / norms), fused CUDA kernel |
| Learning rate | peak **5e-5**, linear warm-up over 8 % of steps (2,880), then linear decay to 0 |
| Batch size | dynamic: **≤ 640 s of padded audio per step** (≤ 64 utterances); length-bucketed batches give ≈ 605 batches/epoch, ≈ 47 utterances per batch |
| Steps / epochs | **36,000 optimizer steps ≈ 59.5 epochs** of the 100 h set |
| Regularisation | time masking p = 0.4 (span 10 frames), feature masking p = 0.1 (span 64), LayerDrop 0.1, attention/hidden dropout 0.1, frozen CNN encoder |
| Gradient handling | clip global norm at 1.0; skip the update if the norm is non-finite |
| Precision | bfloat16 autocast; loss and log-softmax in float32; TF32 matmuls |
| Validation | every 2,000 steps on the 4,000-row dev set (≈ 10 s per evaluation); `best/` saved on improvement, `last/` + optimizer state every 2,000 steps |
| Seed | 42 (data order, noise and initialisation of the new head) |
| Hardware | 1 × NVIDIA **L40S** (46 GB; peak use 10.9 GB), 128 CPU cores (28 data-loader workers decode FLAC and mix noise), 498 GB RAM |
| Speed / time | 0.377 s per step, ≈ 1,580 s of audio per second; **3 h 53 min per 36k-step run** |
| Software | PyTorch 2.14 (CUDA 13.0), transformers 5.23, jiwer 4.0; exact versions in `requirements.txt` |

The follow-up runs of Section 5 use the same recipe with these differences: B2 lr 1e-4; B460 464 h, lr 1e-4, 80k steps (≈ 28 epochs, ≈ 8 h); B960_rev 960 h, starts from B460, lr 5e-5, 5 % warm-up, 40k steps (≈ 6.8 epochs, ≈ 4 h, peak memory 14.8 GB).

The recipe follows the published wav2vec 2.0 base 100 h fine-tuning setup, with slightly milder masking and LayerDrop. We picked it before the sweep: a 60-step smoke test checked memory and throughput first. Section 2 then tests how sensitive the result is to each choice.

### 5.3 Trained models

| Run | Starts from | Training data | Augmentation | Steps (≈ epochs) | lr | Best dev WER (avg) |
| :---- | :---- | :---- | :---- | ----: | ----: | ----: |
| B (M4) | wav2vec2-base | train-clean-100 (100 h) | noise, SNR 0–20 dB | 36k (≈ 59.5) | 5e-5 | 13.32 % |
| B2 | wav2vec2-base | train-clean-100 | as B | 36k (≈ 59.5) | **1e-4** (from the sweep) | 13.06 % |
| **B460** | wav2vec2-base | train-clean-100 + 360 (464 h) | as B | 80k (≈ 28.4) | 1e-4 | 10.71 % |
| **B960_rev** | **B460 best** | all 960 h (incl. train-other-500) | as B **+ simulated-room reverb (p 0.3), speed 0.9/1.1 (p 0.3), telephone band-limit (p 0.1)** | 40k (≈ 6.8) | 5e-5 | **9.87 %** |
| B960_rev_s2 | B460 best | as B960_rev | as B960_rev, seed 7 | 40k (≈ 6.8) | 5e-5 | 9.95 % |

* **More labelled data** (B460) gave the largest single gain. It is a fresh fine-tune of wav2vec2-base; B2's higher learning rate was carried over.
* **B960_rev continues training from B460** instead of starting over: in about 4 GPU-hours it adds the harder `train-other-500` speakers and three new distortions (reverberation, speed, telephone band). Training reverb uses *simulated* rooms; the reverb test uses *real measured* rooms only, so it remains a held-out condition.
* Every run used the same batch size (≤ 640 s of audio per step), masking, LayerDrop and fixed-step schedule as Model B; `best/` is the checkpoint with the lowest mean dev WER.

All six trained models are on Hugging Face (`kumargulshan/*`, links in the [README](../README.md#trained-models));
the weights were verified to be byte-identical (SHA-256) to the server checkpoints.

---

## 6. Inference

### 6.1 Steps

* **Acoustic model:** 16 kHz audio, normalised, through wav2vec 2.0. Long audio is processed in 30 s windows with 2 s of context.
* **Decoding:** log-softmax gives letter probabilities, then pyctcdecode runs a beam search (width 50) with the 3-gram KenLM (α 0.8, β 2.0). This gives words with frame times and confidence.
* **Detector:** 14 features per word go into the gradient-boosted detector, which gives P(wrong). A word is flagged at ≥ 0.5, and its replay window is word ± 1 s.
* **Glossary v2:** see §4.3.
* **LLM:** see §6.3.

### 6.2 Model checkpoints

* All trained models are public on Hugging Face (README, *Trained models*). The app downloads `kumargulshan/wav2vec2-base-ls960-noise-robust` (B960_rev) on first use. A local folder can be given with `APP_MODEL`.
* M5 §3.8 verified that the Hugging Face weights are identical to the server checkpoints (6 of 6 SHA-256 matches).
* The detector (`experiments/results/B960_rev_lm3/error_detector/model.joblib`, 1 MB) and the glossary settings (`experiments/results/glossary_v2/dev_choice.json`) are in git.

### 6.3 The optional LLM step

**What the LLM is given:**
* the segment's words, with the flagged ones marked by index;
* for each flagged word, up to 4 alternatives that the beam search placed at the same time (from the top-10 beams), and any glossary term spotted there;
* the glossary.

**What it must do:** reply in JSON, choosing for each flagged word *keep*, one of the alternatives, a glossary term, or (marked "free") another word.

**How replies are handled:**
* Replies are validated: only flagged indices are accepted, and the source is re-checked.
* Busy free models are retried, then the fallback model is used. On any failure the transcript is unaffected.
* Free reasoning models are called with reasoning switched off. Otherwise they spend every token thinking and return no answer.

### 6.4 Expected runtime and outputs

| Task | Hardware | Time |
| :---- | :---- | :---- |
| App: upload of 58 s of speech, no glossary / glossary / + aggressive spotting | CPU, 4 threads | 14.2 / 14.6 / 15.1 s (real-time factor 0.25; segment processing alone 0.08–0.10) |
| Command line (`scripts/transcribe.py`), 2-minute recording | CPU, 4 threads | about 6 s (RTF 0.05; int8: 0.034), M5 §3.4 |
| Live microphone, 1 s chunk | GPU | about 30 ms per chunk on average |
| LLM request (3 segments) | OpenRouter free model | about 2–16 s, in the background |
| Glossary v2 evaluation (all of §9.2) | 96 CPU processes | about 10 min |
| Full M5 evaluation (`scripts/m5_evaluate.py`) | L40S + CPU | hours (see the M5 report §1.3) |

---

## 7. Evaluation

### 7.1 Core system (Milestone 5, unchanged)

* **Test grid:** 5,559 LibriSpeech test utterances × 17 conditions (clean; white, pink, MUSAN and **held-out** ESC-50 / brown noise at 0–20 dB).
* **Metrics:** WER and CER (jiwer); AUROC, recall in the riskiest 30 % of words, ECE and Brier for the detector; replay-window hit rate; real-time factor.

| Result | Value |
| :---- | ----: |
| Final system WER, test-clean / test-other | 2.89 % / 6.92 % |
| Held-out ESC-50 at 0–5 dB: Model A (clean training) → final system | 32.58 % → 11.42 % |
| Detector AUROC / errors in the riskiest 30 % / ECE | 0.892 / 86.5 % / 0.006 |
| Flags whose word lies in the ±1 s window | 99.0 % (listening check 46 / 50) |
| Indian-accented English (Svarah), final system | 31.74 % WER (accent is out of the training domain) |

All six M1 objectives are met (M5 §7.4). Reproduce with `python scripts/m5_evaluate.py --source local|hf` (or the notebook `notebooks/M5_evaluation.ipynb`).

### 7.2 Glossary v2 (novelty)

**Evaluation data:** held-out test sets only; nothing is retrained. The scorer reuses the stored model outputs of B960_rev.

* **LibriSpeech test:** 5,559 utterances in 7 conditions (clean, ESC-50 and brown noise at 0/5/10 dB), 38,913 clips (75 h), with the **same per-clip glossaries as v1**.
* **Svarah:** Indian-accented, evaluation only. The 115 speaker profiles were split 30 / 70 % (seed 0): 34 profiles for dev, 81 for test. That gives 4,653 test clips in each of clean, ESC-50 5 dB and ESC-50 0 dB.
* **Glossaries:** every clip gets 20 terms. Up to 2 are rare words it actually contains (LM log10 p < −5 or unknown: names, places, unusual words). The rest are not spoken: rare words from other speakers or chapters, and Indian names.

**Metrics:**
* spoken-term accuracy (spoken glossary-term occurrences transcribed correctly);
* unspoken-term rate (clip-term pairs where an unspoken term appears);
* WER;
* suggestion precision (changes that reduce the clip's word errors);
* changes per minute.

**Settings:**
* Chosen on **dev only**, by a rule fixed before the grid was run: unspoken-term rate ≤ 0.1 %, precision ≥ 95 % and WER ≤ off on both dev sets, then the highest spoken-term accuracy.
* The rule **rejected spotting**: on Indian speech even v1's precision is 94 %, below the bar. So the default is apply mode with the v1 candidates, and spotting is an opt-in switch.
* Its setting (margin 1 nat, spelling distance 0.3) was chosen afterwards on dev, so its test numbers are **exploratory**.

| Test condition | Spoken-term accuracy: off → **apply** → aggressive | WER: off → apply → aggressive | Unspoken-term rate, apply / aggressive | Precision, apply / aggressive |
| :---- | :---- | :---- | :---- | :---- |
| LibriSpeech clean | 63.9 → **86.7** → 87.2 % | 5.22 → **4.26** → 4.25 % | 0.009 / 0.020 % | 98.2 / 96.9 % |
| LibriSpeech unseen noise (ESC-50 + brown, 0–10 dB) | 58.5 → **82.5** → 83.2 % | 7.89 → **6.90** → 6.89 % | 0.021 / 0.032 % | 96.8 / 95.4 % |
| LibriSpeech ESC-50 0 dB (hardest) | 47.0 → **72.9** → 73.8 % | 15.06 → **14.02** → 14.00 % | 0.074 / 0.084 % | 91.3 / 90.3 % |
| **Svarah clean** (Indian accents) | 23.1 → **56.7** → 58.9 % | 32.74 → **29.71** → 29.52 % | 0.028 / 0.031 % | 94.8 / 94.2 % |
| **Svarah ESC-50 0–5 dB** | 12.7 → **40.6** → 42.1 % | 50.85 → **48.51** → 48.41 % | 0.212 / 0.229 % | 80.5 / 80.1 % |

**Paired bootstrap 95 % CIs** (1,000 resamples by clip):
* Gain in spoken-term accuracy, apply vs off: LibriSpeech **+22.7 to +25.0 pts**; Svarah **+28.7 to +31.0 pts**.
* Aggressive spotting vs apply: LibriSpeech **+0.5 to +0.8 pts**; Svarah **+1.5 to +2.0 pts**.

**Other measurements:**
* About 1.4 changes per minute on LibriSpeech and 3.5 on Svarah.
* The glossary adds about 30–70 ms of decoding per clip, and aggressive spotting another 130–210 ms (single process).

### 7.3 Optional LLM step

**Data:** 200 Svarah test clips (clean) and 200 LibriSpeech noisy clips (ESC-50 5 dB), each with at least one flagged word, sampled with seed 0, with the glossaries of §9.2. Model: `nvidia/nemotron-3.5-lightning:free`, 20 clips per request.

| Policy | Svarah dev, 40 clips: WER | Svarah test, 200 clips: WER | LibriSpeech ESC-50 5 dB, 200 clips: WER |
| :---- | ----: | ----: | ----: |
| No LLM | 45.08 % | 38.01 % | 15.81 % |
| Apply every LLM fix | 44.04 % | 38.13 % | **17.68 %** |
| Apply only fixes that choose a glossary term (**app default**) | 44.30 % | **37.69 %** | **15.66 %** |

* **Glossary fixes are reliable:** every LLM fix that chose a glossary term was right (3 / 3 dev, 8 / 8 and 6 / 6 test).
* **Other fixes are not:** fixes that chose a beam alternative or deleted a word were as often wrong as right on Svarah (33 vs 38) and mostly wrong on LibriSpeech (12.6 % right, 35.7 % wrong).
* **Dev pointed the other way:** the small dev set favoured applying every fix, but the 10× larger test sets did not. We therefore keep the reviewer in the loop: only glossary-based fixes are applied, and all others are suggestions in the review queue. This was the design principle before the evaluation.
* **Free models we could not use:** `google/gemma-4-31b-it:free` was rate-limited upstream, and `nvidia/nemotron-3-ultra-550b-a55b:free` timed out (> 90 s), during our runs.

### 7.4 Reproduce

```bash
export PYTHONPATH=src:novelty/interview_glossary_v2
python novelty/interview_glossary_v2/eval_v2.py run --data svarah --set dev       # and: --data librispeech --set dev
python novelty/interview_glossary_v2/eval_v2.py grid                              # -> dev_grid.csv, dev_choice.json
python novelty/interview_glossary_v2/eval_v2.py run --data svarah --set test      # and librispeech test
python novelty/interview_glossary_v2/eval_v2.py report [--spot]                   # -> test_summary[_spot].csv
python novelty/interview_glossary_v2/llm_eval.py prepare && python novelty/interview_glossary_v2/llm_eval.py run
python novelty/interview_glossary_v2/llm_eval.py score                            # -> llm/llm_summary.csv
```

Results are in `experiments/results/glossary_v2/`. The stored model outputs come from `scripts/dump_logits.py` and `scripts/svarah_evaluate.py`.

### 7.5 Limitations of the evaluation

* **Simulated glossaries.** The glossaries are built from the references: rare words that are actually spoken, plus distractors. A real interviewer's list will contain more common words and more unspoken terms.
* **Optimistic upper bound.** "Apply" counts every applied change; a reviewer undoing wrong ones would do better.
* **Indian speech in noise is the weak spot:** precision falls to 74–88 % and unspoken terms appear in up to 0.3 % of clip-term pairs. Use Suggest mode for such recordings.
* **Synthetic noise.** The noise is added to read speech, not recorded in real interviews.
* **Svarah speaker split.** Svarah has no speaker ids; speakers were approximated by their profile (115 profiles vs 117 speakers in the dataset paper), so two speakers sharing a profile stay together.
* **Small LLM test.** The LLM was tested with one free model, 400 clips and a single run. Free models change and can be unavailable, and the results may differ for paid models.

---

## 8. Reproducibility

### 8.1 One script for the whole pipeline

`scripts/run_pipeline.sh` runs the major steps in the correct order; each stage is resumable and can be run alone
(the `Makefile` has the same targets):

| Stage | What | Needs | Time (our hardware) |
| :---- | :---- | :---- | :---- |
| `quick` | model + LM download, unit tests, transcription of the example | nothing else | about 5 min, CPU |
| `data` | download LibriSpeech 960 h, MUSAN, ESC-50; QC, manifests, noise banks | about 250 GB disk | several hours (network) |
| `data_m5` | 460 h / 960 h manifests, room-impulse-response banks | OpenSLR 28 + 4-gram LM | not timed separately (CPU) |
| `train` | Models A, B, reference; B460 → B960_rev → B960_rev_s2; LM decoding; detector | 1 GPU (≥ 16 GB) | about 25–30 GPU-hours (4 h per 36k / 40k-step run, 8 h for B460) |
| `sweep` | hyper-parameter sweep (optional) | 1 GPU | about 6 h |
| `evaluate` | ROVER + full Milestone 5 evaluation (tables, figures) | trained runs | hours (CPU-heavy LM decoding) |
| `evaluate_hf` | M5 evaluation re-decoding with the **published** Hugging Face models | `data` only | about 4 min of GPU per model for the greedy grid, plus CPU analysis |
| `svarah` | Indian-accent evaluation | Svarah access | not timed separately (GPU inference of 9.6 h of audio + CPU LM decoding) |
| `glossary` | glossary v2: dev grid → settings → test | `svarah` + dumped logits | about 10 min for the test scoring (96 CPU processes), plus the dev runs |
| `llm` | LLM step evaluation | OpenRouter key | about 25 free requests |
| `app` | start the app | `quick` | — |

```bash
G9_VENV=../venvs/group9-asr bash scripts/run_pipeline.sh quick            # minimal check
G9_VENV=../venvs/group9-asr bash scripts/run_pipeline.sh data evaluate_hf # key results without training
```

Seeds are fixed everywhere (training 42 / 7, test-noise per utterance, bootstrap 0, Svarah split 0); no path in the
code is specific to our server (all paths are relative to the repository, set in `src/group9_ds_ai_lab/utils/paths.py`).

### 8.2 Clone → setup → run → test

```bash
git clone <repository-url> Group-9-DS-and-AI-Lab-Project && cd Group-9-DS-and-AI-Lab-Project
# environment: §1.2
G9_VENV=../venvs/group9-asr source scripts/env.sh
python app/setup_assets.py                                              # model + LM
python -m pytest novelty/interview_glossary/tests novelty/interview_glossary_v2/tests tests   # unit tests
python scripts/transcribe.py app/examples/librispeech_white_noise_5dB.flac --out out_example
python app/app.py                                                       # http://127.0.0.1:7862
```

### 8.3 Minimal working example

The two-line example in §9.2 (`setup_assets.py`, then `transcribe.py` on the example file) needs no dataset and no GPU.

### 8.4 Verified on a clean setup

On 10 December 2026, a fresh copy of the repository was made in a new directory. It contained only the files that go to GitHub (597 files, 125 MB, including the app code): no `data/`, no model weights, no caches. The steps of §8.2 were then run in it:
* the model and the LM were downloaded from Hugging Face and OpenSLR into the empty `data/`;
* the unit tests passed (results in §8.5);
* the example was transcribed;
* the app started on a separate port and transcribed an uploaded file through its HTTP API.

A second, complete run with a **new** environment and all evaluation steps is recorded in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) (32 of 32 checks matched).

### 8.5 Clean-setup results

| Step | Result |
| :---- | :---- |
| `setup_assets.py` into an empty `data/` | 3-gram LM downloaded from OpenSLR 11, model from Hugging Face, detector found in git: **1 min 55 s** (454 MB) |
| Unit tests (`novelty/…/tests`, `tests/`) | **19 passed, 2 skipped** without data (the 2 data checks in `tests/test_shapes.py` skip until the datasets are prepared); **21 passed** with the data |
| `scripts/transcribe.py` on the example (34 s, white noise at 5 dB) | 8.4 s in total, including model loading; output below |
| `app/app.py` + an upload through its HTTP API, glossary `Talmash, Lady Vavasour, Aniruddha` | app up after about 10 s; **TALMASH** (the model alone wrote HAMISH) and **LADY VAVASOUR** (model: VAVASOR) applied; ANIRUDDHA (not spoken) reported "not heard" |

Command-line output (flagged words in brackets), against the reference in `app/examples/reference.txt`:

> WOULD IT MADE ME AND THEN I COULD BELIEVE I SHALL NOT ALWAYS HAVE OCCASION FOR IT MY POOR LADY VAVASOUR IS CARRIED TO POWER AND THE GREAT BELLY COULD NOT EXCUSE HER BECAUSE SHE WAS A [PRINTED?] BY SOMEBODY THAT THERE WAS A PLOT AGAINST THE PROTECTOR AND DID NOT DISCOVER IT SHE HAS TOLD NOW ALL THAT WAS TOLD HER BUT VOWS SHE WILL NEVER SAY [FULL?] LENGTH SHE HAD [WE?] SHALL SEE [WHETHER?] HER RESOLUTION AS UNALTERABLE AS THOSE OF MY LADY HAMISH

Most errors are flagged: ACQUAINTED → PRINTED, FROM WHENCE → FULL LENGTH. HAMISH is the name the glossary fixes in the app.

The verification run (fresh clone, new environment, 32 of 32 checks matching) is recorded in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md).

---

## 9. Deployment

### 9.1 Running the application

#### Step by step

```bash
source ../venvs/group9-asr/bin/activate && export PYTHONPATH=$PWD/src
python app/setup_assets.py                 # once
python app/app.py                          # -> "Running on local URL: http://127.0.0.1:7862"
```

On a remote server, tunnel the port from your own computer. The browser allows the microphone only on `localhost` or `https`.

```bash
ssh -N -L 7862:127.0.0.1:7862 <user>@<server>      # then open http://localhost:7862
```

#### All services

| Command | What | Port |
| :---- | :---- | :---- |
| `python app/app.py` | **the app**: transcription, flags, replay, glossary v2, optional LLM | 7862 |
| `python scripts/transcribe.py <audio> --out <dir>` | command line, no web UI: writes `.txt`, `.srt`, `.json` | — |

The Gradio app also serves an HTTP API. For example, with `gradio_client`:

```python
from gradio_client import Client, handle_file
c = Client("http://127.0.0.1:7862/")
r = c.predict(handle_file("app/examples/librispeech_white_noise_5dB.flac"),
              "Talmash\nLady Vavasour",                              # glossary
              "Apply: write glossary terms into the transcript", False, False, 0.5,  # mode, spotting, LLM, threshold
              api_name="/upload_run")
```

### 9.2 Example input and expected output

**Input:** an Indian-accented Svarah clip (8.8 s). Glossary: `Hasana, Hoysala, Neeladri Road, Aniruddha` (the last two are not spoken).

| | Transcript |
| :---- | :---- |
| Reference | OUR DISTRICT **HASANA** WAS THE LAND OF THE GREAT **HOYSALA** DYNASTY WHO RULED OVER THIS REGION FROM ELEVENTH TO FOURTEENTH CENTURY CE |
| Model alone | WE DISTRICT **ARSENE** WAS THE LAND OF THE GREAT **ISOLA** DYNASTY WHO RULED OVER THIS REASON FROM LEVANT TO FOURTEENTH CENTURIES |
| App, apply mode | WE DISTRICT **HASANA** WAS THE LAND OF THE GREAT **HOYSALA** DYNASTY WHO RULED OVER THIS REASON FROM LEVANT TO FOURTEENTH CENTURIES |

The two glossary terms are applied (green), with audio-check scores of +2.7 and +3.2. The unspoken terms are reported as "not heard", and WE is flagged for checking (risk 53 %).

The JSON export lists every word with its start and end time, confidence, risk and replay window, and every change with its kind (`diff`, `near`, `spot`, `llm`), status and audio score.

**Command-line example** (white noise at 5 dB, the example in git):

```bash
python scripts/transcribe.py app/examples/librispeech_white_noise_5dB.flac --out out_example
```

This writes `out_example/librispeech_white_noise_5dB.{txt,srt,json}`. The TXT is the transcript with flagged words in `[brackets?]`; §8.5 shows the exact output.

### 9.3 Deployment details

| Item | Details |
| :---- | :---- |
| Method | **local** (virtual environment) on the project server, reached through an SSH tunnel; optional temporary public link (`APP_SHARE=1`) |
| Online demo | [https://huggingface.co/spaces/ChemYukti/clearscribe](https://huggingface.co/spaces/ChemYukti/clearscribe) (Hugging Face Space, hosted by Parashmani Datta; same model, no KenLM LM) |
| Ports / endpoints | 7862: the web UI and its Gradio API (`/upload_run`, `/live_chunk`, `/export`, …) |
| Access | `ssh -N -L 7862:127.0.0.1:7862 <user>@<server>` → http://localhost:7862 (the microphone needs `localhost` or `https`) |
| Docker | `app/Dockerfile` (CPU; `docker build -f app/Dockerfile -t g9-asr-final .` then `docker run -p 7862:7862 [--env-file …] g9-asr-final`). **Not built on the project server, which gives no Docker permission**; the tested route is §2 / §5. |
| Concurrency | up to 4 browser sessions share one model; model calls are serialised with a lock, and each session keeps its own transcript |
| Data kept | none on the server: audio and glossary live in the browser session only, until export |

**Hosting limitations and constraints:**
* **CPU-only hosting:** the app is usable (RTF 0.25 including the live preview), but long uploads take about a quarter of their duration.
* **Memory:** the 3-gram LM (94 MB as ARPA) loads in about 1 minute at start-up. A KenLM binary would load faster.
* **Free LLM tier:** 50 requests per day, and busy free models fail or slow down at times. The app falls back to no LLM.
* **Microphone:** only works over `https` or `localhost`. A public deployment needs TLS, or `APP_SHARE=1` for a temporary link.
* **Online demo:** https://huggingface.co/spaces/ChemYukti/clearscribe, a Hugging Face Space hosted by Parashmani Datta. It uses the same model but decodes without the KenLM language model, so its accuracy is that of the model alone; the evaluated results are for the full app. Hosting the full app as a Gradio or Docker Space requires a Hugging Face PRO subscription.

---

## 10. Troubleshooting

| Problem | Fix |
| :---- | :---- |
| `pip` fails or downgrades numpy because of pyctcdecode | install it separately: `pip install --no-deps pyctcdecode==0.5.0` |
| `kenlm` does not build (`too few arguments to function _PyLong_AsByteArray`) | run `bash scripts/install_kenlm.sh` (regenerates `kenlm.cpp` with Cython); install a C++ compiler, CMake and the Boost, zlib, bz2, lzma headers first |
| `FileNotFoundError: …3-gram.pruned.1e-7.arpa` | run `python app/setup_assets.py` (tries 4 OpenSLR mirrors) |
| `ModuleNotFoundError: group9_ds_ai_lab` | run from the repository root with `export PYTHONPATH=$PWD/src` (or `source scripts/env.sh`) |
| `ModuleNotFoundError: rapidfuzz` / `requests` | `pip install --no-deps -r app/requirements.txt` |
| Microphone does not start | open the app through `localhost` (SSH tunnel) or `https`; allow the microphone in the browser |
| Port already in use | `APP_PORT=7870 python app/app.py` |
| GPU out of memory / shared GPU | the app falls back to CPU when < 1.5 GB is free; or force `APP_DEVICE=cpu` |
| Slow start (about 1 min) | the ARPA LM is parsed at start; build a KenLM binary or use `APP_LM=none` for a quick test |
| LLM box greyed out | no key found: check `~/DSAI/secrets/group9.env` (or `G9_ENV_FILE`) and `LLM_PROVIDER=openrouter` |
| "busy upstream (429)" / time-out | a free model's shared pool is busy: the app retries, then uses `LLM_FALLBACK`; or choose another `:free` model |
| "free-tier limit … reached" | 50 free requests per day used: the app continues without the LLM; buy credit or wait a day |
| Free model returns empty answers | reasoning models need reasoning off (done in `llm_correct.py`); otherwise choose a non-reasoning model |
| `OSError: We couldn't connect to 'https://huggingface.co'` | offline mode is on: unset `HF_HUB_OFFLINE` / `G9_HF_OFFLINE` (the project only goes offline when `G9_HF_OFFLINE=1`) |
| Hugging Face download blocked | download once elsewhere and set `APP_MODEL=/path/to/model` |

---

## 11. Repository structure

```
Group-9-DS-and-AI-Lab-Project/
├── README.md, requirements.txt, LICENSE, WORKLOG.md
├── src/group9_ds_ai_lab/          reusable code: data, models, training, inference/decoding, evaluation,
│   └── assistant/engine.py        the transcription engine (model + LM + detector + replay windows)
├── scripts/                       entry points: download, preprocess, train, evaluate, dump_logits, error_detector,
│   └── pipeline/                  resumable run queues;  transcribe.py (CLI), m5_evaluate.py, svarah_evaluate.py
├── configs/                       train_<run>.yaml per trained model
├── app/                           THE APP: app.py, app_session.py, core/ (session, ui, bridge), glossary_ext/,
│                                  setup_assets.py, examples/, README.md, .env.example, requirements.txt, Dockerfile
├── novelty/
│   ├── interview_glossary/        glossary v1: method, assistant, evaluation, tests
│   └── interview_glossary_v2/     glossary v2: glossary_v2.py (variants, spotting, selection), assistant_v2.py,
│                                  llm_correct.py (LLM step), eval_v2.py, llm_eval.py, tests/
├── experiments/                   runs/<run>/ (training curves), results/ (metrics, detector, glossary, glossary_v2)
├── milestones/M1…M6/              milestone reports
├── notebooks/                     M4 and M5 notebooks
├── docs/                          architecture, data card, model card, reproducibility, slides
├── data/                          datasets, caches (git-ignored; only data/README.md is tracked)
└── tests/                         unit tests of the core code
```

---

## 12. Limitations, future work, retraining and contact

### 12.1 Known limitations and future improvements

**Known gaps:**
* **Accents.** WER on Indian-accented speech is 31.7 %, about 11 × LibriSpeech. The glossary fixes names but not the vowel and T/D confusions of ordinary words; that needs fine-tuning on Indian English. A speaker-split fine-tune on Svarah plus Indian English corpora was planned and left out of this milestone.
* **Glossary in noisy Indian speech.** Precision is lower (74–88 %); Suggest mode is the safer choice there.
* **The LLM** helps only through the glossary with the free model we could use. Its other fixes are too unreliable to apply automatically, and free models are rate-limited and change over time.
* **Privacy.** Free LLM endpoints may log prompts. The LLM is off by default, receives only flagged words of segments (no audio), and should stay off for confidential interviews unless a provider with suitable terms is configured.
* **Deployment.** Docker was not built on the project server; the online demo runs without the LM, and the full app with the LM is not hosted publicly yet.
* **Real interviews.** Evaluation still uses read speech with added noise.

**Potential enhancements:**
1. Fine-tune B960_rev on Indian English (speaker-split), offered as an "Indian accent" model option.
2. **Per-interview LM adaptation**: add the glossary and a short topic description to the n-gram LM for the session.
3. LLM rescoring of the n-best list, instead of word-by-word fixes, with a stronger (paid or local) model.
4. Speaker diarisation (interviewer vs interviewee) and punctuation.
5. Hosting with TLS (Docker on a cloud VM), so the microphone works for remote users.
6. A study with real noisy interviews and interviewers' own glossaries.

### 12.2 How to retrain the model

1. Prepare the data: `bash scripts/run_pipeline.sh data data_m5` (§3).
2. Copy a configuration, e.g. `configs/train_B960_rev.yaml` → `configs/train_my_run.yaml`, and change `name`, the
   data (`train_manifest`), the starting point (`init_from`: a Hugging Face id or a `best/` folder), the learning rate,
   steps or augmentation probabilities. Any key can also be overridden on the command line:
   `python scripts/train.py --config configs/train_my_run.yaml --set lr=2e-5 --set max_steps=5000`.
3. Train: `python scripts/train.py --config configs/train_my_run.yaml` (resume with `--resume`; quick test with
   `--smoke`). The best checkpoint (lowest mean dev WER, clean + noisy) is saved in `experiments/runs/my_run/best/`.
4. Evaluate: `python scripts/evaluate.py --model experiments/runs/my_run/best --name my_run`, then
   `scripts/dump_logits.py`, `scripts/decode_words.py` and `scripts/error_detector.py` as in §5.1.
5. Use it in the app: `APP_MODEL=experiments/runs/my_run/best python app/app.py`.

New data must have 16 kHz mono audio and transcripts normalised with `group9_ds_ai_lab.data.text.normalize_text`
(upper-case A–Z, apostrophe, space), in a manifest with the same columns as `data/processed/manifests/train_960.csv`.

### 12.3 Contact

| Name | Roll No. | Role |
| :---- | :---- | :---- |
| Gulshan Kumar | 22f1000072 | code, models, app, documentation (main contact) |
| Parashmani Datta | 21f2000987 | report review, code review, listening check |
| Subhojit Saha | 21f1003945 | report review, code review |

For questions, open an issue in the GitHub repository or write to the team.
