**Noise-Robust Speech Recognition and Error Detection**

**An Intelligent Audio Transcription and Verification Assistant**

Final Project Report · **Group 9**

Course: DS-AI Lab (Data Science and AI Lab) · Term: October 2026 · Submission: 10 December 2026

| Name | Roll No. |
| :---- | :---- |
| Gulshan Kumar | 22f1000072 |
| Parashmani Datta | 21f2000987 |
| Subhojit Saha | 21f1003945 |

Repository: [github.com/22f1000072/Group-9-DS-and-AI-Lab-Project](https://github.com/22f1000072/Group-9-DS-and-AI-Lab-Project) ·
Models: [huggingface.co/kumargulshan](https://huggingface.co/kumargulshan)

---

## Abstract

Automatic speech recognition (ASR) loses accuracy in noisy places such as streets, markets and vehicles, and its
errors are silent: a wrong name or number is written as fluently and confidently as a correct one, so users re-listen
to entire recordings. We built a transcription assistant that is robust to noise, flags the words most likely to be
wrong and links each flag to its place in the audio, so that only those parts need to be checked. A self-supervised
wav2vec 2.0 base model was fine-tuned with a CTC head on LibriSpeech with on-the-fly noise, reverberation, speed and
telephone augmentation, decoded with an n-gram language model, and combined with a gradient-boosted word-error detector.
On held-out test data the final system reaches 2.89 % / 6.92 % word error rate (WER) on test-clean / test-other and
11.42 % on environmental noise never seen in training at 0–5 dB SNR, against 32.58 % for the same model trained on
clean speech. Noise-aware training cut WER on unseen noise by 47 % relative at a cost of 0.2 points on clean speech.
The detector reaches AUROC 0.892 with calibration error 0.006; reviewing the riskiest 30 % of words catches 86.5 % of
all errors, and the ±1 s replay window contains the flagged word for 99 % of flags. As a novelty, an interview glossary
lets the user type expected names before recording; the app writes them into the transcript when the audio supports
them, raising correctly transcribed glossary terms from 58.5 % to 82.5 % in noise and from 23.1 % to 56.7 % on
Indian-accented speech. The system is deployed as a local Gradio application that runs on a CPU, with all six trained
models public on Hugging Face and a documented, reproducible pipeline.

**Keywords:** speech recognition, noise robustness, wav2vec 2.0, CTC, confidence estimation, calibration, human-in-the-loop transcription

---

## 1. Introduction

### 1.1 Problem statement

ASR accuracy drops sharply on the recordings people actually make outside a studio: street interviews, market surveys,
recordings in vehicles. Modern recognisers also produce fluent text when they are wrong. A journalist whose interviewee
said *"prices went up fifteen percent"* may receive *"fifty percent"* without any warning. Because errors are invisible,
users verify transcripts by listening to the whole recording, which removes most of the time ASR was meant to save.

### 1.2 Motivation

The users we target (journalists, qualitative researchers, survey and field-data teams) need transcripts they can
trust, often on small budgets and without sending sensitive interviews to cloud services. They do not need a perfect
recogniser; they need to know **where** the transcript is likely wrong and to get from a doubtful word to the exact
moment in the audio quickly.

### 1.3 Objectives

The objectives and their targets were fixed in Milestone 1:

| # | Objective | Target |
| :---- | :---- | :---- |
| O1 | Measure how noise type and level degrade accuracy | WER / CER grid and WER-vs-SNR curves per noise type, breakdown SNR |
| O2 | Noise-aware training that generalises to **unseen** noise | ≥ 15 % relative WER reduction at 0–5 dB on held-out noise, clean cost ≤ 2 points |
| O3 | Word-level error detection | AUROC ≥ 0.75, ≥ 70 % of errors in the riskiest 30 % of words, ECE ≤ 0.10 |
| O4 | Replay window around each flag | ≥ 90 % of sampled flags contain the target word within ±1 s |
| O5 | Working application | full workflow; real-time factor ≤ 1 on a CPU for recordings up to 2 minutes |
| O6 | Reproducibility | a teammate reproduces the results from the README; public weights |

Milestone 6 added a novelty: an **interview glossary** for the names and rare words that remained the largest source
of errors.

### 1.4 Report structure

Section 2 reviews the literature (Milestone 1). Section 3 covers the data and methodology (Milestones 2–3), Section 4
model development and tuning (Milestone 4), Section 5 the evaluation (Milestone 5) and Section 6 the deployment and the
novelty (Milestone 6). Section 7 traces how the project changed across milestones, and Section 8 concludes.

---

## 2. Literature Review

**Classical and deep-learning ASR.** Early systems combined hidden Markov models, Gaussian mixtures, a pronunciation
lexicon and an n-gram language model, with signal-processing front ends for noise; the Aurora framework [13] made noise
evaluation systematic by mixing noise into clean speech at fixed SNRs, which we follow. Connectionist Temporal
Classification (CTC) [1] lets a network predict one character or a blank per frame without frame-level alignment and
exposes a probability and a time for every emitted character, which we use for confidence and replay.
Self-supervised models such as wav2vec 2.0 [2], HuBERT [3] and WavLM [4] are pretrained on unlabelled audio and
fine-tuned with CTC on small labelled sets; wav2vec 2.0 base with 100 h of labels reaches 6.1 / 13.3 % WER on
LibriSpeech test-clean / test-other without a language model and about 3.4 / 8.0 % with a 4-gram model [2].
Whisper [5] is trained on 680,000 h of weakly supervised audio and is far more robust across datasets, but it decodes
autoregressively, can hallucinate fluent text [12] and does not provide calibrated word-level confidence.

**Noise robustness.** Training on noise-augmented data is cheap and effective [7, 14]; models trained on one corpus
transfer poorly to others unless reverberation and noise are added [7], and robustness benchmarks show that results
on a single clean test set overstate real performance [8]. Speech enhancement front ends (spectral subtraction [10],
RNNoise [15], DeepFilterNet [16], Demucs [17]) are judged by perceptual metrics, and their artefacts can hurt
recognition more than the remaining noise [9]. We therefore chose noise-aware training over a denoising front end.

**Confidence estimation and calibration.** Word confidence has long been studied through posteriors, acoustic and LM
scores and learned classifiers [20]; modern neural networks are often over-confident and need calibration [21];
attention-based models need separate confidence modules [22]. Few studies measure **how much review effort** a
confidence score saves, which is the question that matters for a transcription tool.

**Tools and gaps.** Commercial tools (Otter.ai, Trint, Descript) and cloud APIs offer polished editing but closed
models, little or no reliable uncertainty display, subscription costs and cloud upload; open models such as Whisper and
WhisperX [6] give accurate text and timestamps but no review workflow or calibrated uncertainty. The gaps we addressed:
(1) no visible, calibrated uncertainty; (2) robustness reported as a single clean number instead of per noise type and
SNR on **held-out** noise; (3) no fast path from a doubtful word back to the audio; (4) cost and privacy of cloud tools.

---

## 3. Dataset and Methodology

### 3.1 Datasets

| Dataset | Size used | Role |
| :---- | :---- | :---- |
| LibriSpeech [27] train (clean-100, clean-360, other-500) | 960.7 h, 281k utterances | training (100 h for Models A / B, 464 h and 960 h for the follow-up models) |
| LibriSpeech dev-clean + dev-other | 5,567 utterances; 2,000 × {clean, noisy} for checkpoint selection | validation, speaker-disjoint |
| LibriSpeech test-clean + test-other | 5,559 utterances, 10.7 h | test, speaker-disjoint |
| MUSAN [25] noise and music | 6.2 h noise, 42.6 h music (file-level 90 / 10 train / validation split) | training noise |
| Synthetic white and pink noise | generated | training and test ("seen" noise types) |
| Synthetic brown noise, **ESC-50** [11] (2,000 environmental clips) | generated; 2.8 h | **test only** (held-out noise types) |
| OpenSLR 28 room impulse responses [28] | simulated rooms (training), real rooms (test) | reverberation |
| Svarah [29] Indian-accented English | 9.6 h, 117 speakers | evaluation only (accent and glossary) |

Milestone 2 checked availability, licences (CC BY 4.0 except ESC-50, CC BY-NC 3.0) and quality. The full-data quality
control (Milestone 4) found 0 decode failures, 0 empty transcripts, 0 duplicate ids and 0 CTC-infeasible utterances in
292,367 utterances; all audio is 16 kHz mono. LibriSpeech is read audiobook speech, mostly US and UK accents, which we
recorded as a bias from the start and later measured on Indian-accented speech.

### 3.2 Preprocessing

1. Audio is read directly from the Hugging Face Arrow shards (original FLAC bytes), which avoided duplicating 982 h of
   audio as WAV.
2. One text normaliser for training labels and evaluation references: upper-case, A–Z, apostrophe, space.
3. Training utterances are 1–20 s long (one utterance removed).
4. Official speaker-disjoint splits; an assertion checks that no id or speaker is shared between splits.
5. Noise banks: MUSAN and ESC-50 resampled to 16 kHz, stored as memory-mapped float16 arrays; digitally silent clips
   removed, because an SNR cannot be set on silence.
6. Mixing: the noise is scaled so that the SNR over the whole utterance matches the target exactly. **Training** mixes
   on the fly (20 % clean; otherwise white, pink, MUSAN noise or music at SNR uniform in 0–20 dB). **Validation and
   test** are mixed with a fixed seed per utterance, noise type and SNR, so every model hears identical noisy audio.
7. Waveforms are z-normalised; labels use the 32-symbol vocabulary of wav2vec 2.0.

The test grid has 17 conditions: clean, and white, pink, brown and ESC-50 noise at 20, 10, 5 and 0 dB, giving 94,503
utterance-conditions and 1.78 million reference words.

### 3.3 Model architecture (Milestone 3)

| Component | Details | Parameters |
| :---- | :---- | ----: |
| CNN feature encoder (frozen) | 7 temporal convolutions → one 512-d frame per 20 ms | 4.2 M |
| Transformer encoder | 12 layers, 768 hidden, 12 heads, LayerDrop | 90.2 M |
| CTC head (new) | linear 768 → 32 symbols (blank, word delimiter, A–Z, apostrophe) | 0.02 M |

wav2vec 2.0 with CTC fits the problem for four reasons established in Milestone 3: it learns from raw audio, so it can
adapt to noise; self-supervised pretraining transfers well to limited labels; CTC gives a posterior for every 20 ms
frame, from which word confidence and word times follow without a separate aligner; and it is non-autoregressive, so
inference is fast on a CPU. Its limitations are the conditional independence of CTC outputs (spelling errors in noise),
which we addressed with an n-gram LM, and the absence of digits and punctuation.

### 3.4 The complete method

The model is implemented with Hugging Face Transformers [19]; decoding uses the pyctcdecode beam search [26] with a
KenLM n-gram model [18]; the app is built with Gradio [24].

```
audio
  -> wav2vec 2.0 + CTC            letter posteriors, 20 ms x 32 symbols
  -> beam search + n-gram LM      words, times, confidence
  -> word-error detector          P(wrong) per word (14 features, gradient boosting) -> flags
  -> replay window                word start - 1 s ... word end + 1 s
  -> [M6] interview glossary      boosted beam search + audio check -> names written into the transcript
```

### 3.5 Metrics

WER and CER (corpus level, jiwer); relative WER reduction with paired bootstrap 95 % confidence intervals (1,000
resamples by utterance); breakdown SNR (where WER reaches twice the clean WER); for the detector AUROC, recall in the
riskiest 30 % of words, F1, expected calibration error (ECE) and Brier score; the replay-window hit rate; and the
real-time factor (processing time / audio duration).

---

## 4. Model Development and Hyperparameter Tuning

### 4.1 Training recipe

CTC loss with the true frame counts, AdamW (β 0.9 / 0.98, weight decay 0.005), peak learning rate 5e-5 with 8 % linear
warm-up and linear decay, batches of at most 640 s of padded audio (about 47 utterances), time masking p 0.4, feature
masking p 0.1, LayerDrop 0.1, frozen CNN, gradient clipping at 1.0, bfloat16, seed 42, validation every 2,000 steps on
the fixed clean + noisy dev set, and selection of the checkpoint with the lowest mean dev WER. A 36k-step run on
100 h (≈ 60 epochs) took 3 h 53 min on one NVIDIA L40S.

### 4.2 Model A versus Model B (the controlled comparison for O2)

Models A and B differ only in the noise augmentation. Figure 1 shows their training curves.

![Training curves of Model A (clean) and Model B (noise-augmented)](../milestones/M4_training/figures/fig1_training_curves_A_vs_B.png)

*Figure 1. Training loss and dev WER of Model A (clean training) and Model B (noise-augmented). Model B's dev WER on
noisy audio falls far below Model A's while its clean dev WER stays close.*

| Test-clean + test-other pooled, greedy | Model A | Model B | Change |
| :---- | ----: | ----: | ----: |
| clean speech | 9.43 % | 9.62 % | +0.19 pts |
| held-out ESC-50, 0–5 dB | 38.29 % | 20.12 % | −47.5 % relative |
| white noise (seen type), 0–5 dB | 71.53 % | 29.09 % | −59.3 % relative |

**Why it worked.** Noise mixed into every epoch at random SNRs forces the Transformer to rely on speech cues that
survive noise instead of fine spectral detail. Because the noise is different in every epoch, the model cannot memorise
it, which is why the gain carries over to ESC-50 sounds it never heard. The clean cost is small because 20 % of the
training audio stays clean.

### 4.3 Hyperparameter sweep

Seven 8,000-step runs each changed one setting of the Model B recipe; decisions used the dev set only.

| Run | Change | Mean dev WER (clean + noisy) | Δ |
| :---- | :---- | ----: | ----: |
| base | lr 5e-5, strong masking, 640 s batches, 20 % clean, SNR 0–20 dB | 17.13 % | — |
| lr 1e-4 | higher learning rate | 15.39 % | −1.74 |
| lr 2e-5 | lower learning rate | 24.26 % | +7.12 |
| light masking | time mask 0.05, no feature mask, LayerDrop 0.05 | 14.82 % | −2.31 |
| batch 320 s | half the audio per step | 18.70 % | +1.56 |
| 50 % clean | more clean audio | 17.12 % | −0.01 |
| SNR −5–20 dB | harder noise | 17.38 % | +0.25 |

![Mean dev WER of the sweep runs after 8,000 steps](../milestones/M4_training/figures/fig3_hparam_sweep_bar.png)

*Figure 2. Hyperparameter sweep: mean dev WER after 8,000 steps.*

**Interpretation.** The learning rate mattered most: 2e-5 had not left the CTC "blank phase" by step 2,000. Light
masking looked best but its training loss was 3.6× lower than the base for only 2.3 points of dev gain, a sign of
overfitting, so strong masking was kept for long runs. A full-length check (B2, 36k steps, lr 1e-4) gave only 0.26
points on dev and ±0.3 on test: **the learning rate changed how fast the model converged, not where it ended.** The
training data mattered far more.

### 4.4 More data, more distortions, system combination

| Run | Starts from | Data | Augmentation | Steps | Best mean dev WER |
| :---- | :---- | :---- | :---- | ----: | ----: |
| B | wav2vec2-base | 100 h | noise | 36k | 13.32 % |
| B460 | wav2vec2-base | 464 h | noise | 80k | 10.71 % |
| **B960_rev** | B460 | 960 h | noise + simulated reverb + speed + telephone band | 40k | **9.87 %** |
| B960_rev_s2 | B460 | 960 h | as B960_rev, seed 7 | 40k | 9.95 % |

Continuing from B460 instead of starting again let B960_rev use all 960 h in about 4 GPU-hours. Frame-level averaging
of two CTC models failed (their character spikes fall on different frames), so models were combined at the word level
with ROVER [23], which helped only for systems of similar quality (B960_rev_s2 + B960_rev + B460).

| WER, 4-gram LM | Model B | B460 | B960_rev | **Final (ROVER)** |
| :---- | ----: | ----: | ----: | ----: |
| test-clean | 3.70 | 2.97 | 2.97 | **2.89** |
| test-other | 8.85 | 7.58 | 7.01 | **6.92** |
| ESC-50 0–5 dB (held out) | 15.09 | 12.66 | 11.75 | **11.42** |
| real-room reverberation (held out, greedy) | 20.18 | 17.89 | 12.56 | — |

The final system's 2.89 % on test-clean is below the published wav2vec 2.0 base 100 h result with an LM (3.4 %) [2].
Data quantity gave the largest single gain (B → B460: −14 to −20 % in every condition), and each targeted distortion
helped where it was aimed: simulated reverberation in training cut WER in **real** measured rooms from 20.2 % to 12.6 %.

---

## 5. Evaluation and Analysis

### 5.1 Degradation under noise (O1)

![WER versus SNR for all models](../milestones/M5_evaluation/figures/m5_fig1_wer_vs_snr_all_models.png)

*Figure 3. WER versus SNR for every model and noise type (test-clean + test-other).*

Brown noise is almost harmless (5.0 % WER at 0–5 dB against 4.9 % clean), because 97.5 % of its energy lies below
300 Hz, under most speech cues. White noise is the hardest (18.0 %), then pink (13.6 %) and ESC-50 (11.4 %): white
noise covers 2–8 kHz, where consonants are distinguished. The breakdown SNR on ESC-50 moved from 11.0 dB (Model A) to
3.1 dB (B960_rev). Continuous broadband sounds (sea waves, vacuum cleaner, rain) are the hardest ESC-50 classes.

### 5.2 Noise-aware training on unseen noise (O2)

On ESC-50 at 0–5 dB with greedy decoding, Model B reduces WER by **47.4 %** relative to Model A (paired bootstrap 95 %
CI −48.2 to −46.7 %) at a clean cost of 0.20 points (CI +0.07 to +0.31), meeting O2 by a wide margin. The confidence
intervals of every main gain (noise training, more data, LM, ROVER) exclude zero; the two training seeds differ by less
than 0.2 points.

### 5.3 Error detection and review effort (O3)

The trained detector (gradient boosting on 14 features: CTC confidence and logits, length, duration, speaking rate,
unigram probability, position and utterance context) reaches AUROC 0.892 and ECE 0.006 over all 17 conditions, and
AUROC 0.86–0.90 in every single condition.

![Review-effort curve: errors caught versus share of words reviewed](../milestones/M5_evaluation/figures/g5_review_effort_curve.png)

*Figure 4. Review effort: share of all errors caught when the user reviews the riskiest X % of words. Reviewing 30 %
catches 86.5 % of errors with the detector, 80.8 % with raw confidence and 29.9 % with random flagging.*

### 5.4 Replay window (O4) and speed (O5)

99.0 % of all 59,696 flags have the target word inside the ±1 s window, and in a manual listening check of 50 sampled
flags the target word was heard in 46 (92 %). On 4 CPU threads the command-line tool runs at a real-time factor of
0.05 (about 6 s for a 2-minute recording).

### 5.5 Error analysis

* **Substitutions dominate**; deletions grow fastest as the SNR falls.
* **Rare words and names**: 87.9 % of words outside the LM vocabulary are wrong, which motivated the glossary.
* **Short utterances** are the hardest: their WER is about 1.7× that of utterances longer than 12 s, because the LM
  and self-attention get little context.
* **The flags catch every kind of error:** in the riskiest 30 % of words they catch 92.0 % of substitutions of words
  outside the LM vocabulary (mostly names), 89.4 % of number words, 88.0 % of function words and 95.7 % of deletions
  (through a flagged neighbour).

![Error types by condition](../milestones/M5_evaluation/figures/m5_fig2_error_types.png)

*Figure 5. Substitution, deletion and insertion rates by condition.*

### 5.6 Indian-accented English

The unchanged system was evaluated on Svarah. WER is 31.74 % on clean speech, about 11 times its LibriSpeech WER, and
44.76 % with ESC-50 at 5 dB. Every training improvement still helped, and the error flags still work (AUROC 0.870,
replay finds the error 94.2 % of the time). 98.7 % of Indian names, places and acronyms unknown to the LM were
recognised wrongly. This is a domain gap of the training data (read US / UK audiobooks), not of the method.

### 5.7 Reproducibility check

The six Hugging Face models are byte-identical to the server checkpoints (SHA-256), and re-decoding the full test grid
with the downloaded B960_rev reproduced all 94,503 hypotheses exactly. The evaluation script and notebook produce
identical tables.

---

## 6. Deployment and Documentation

### 6.1 The application

The final app (`app/`, Gradio, port 7862) supports a live microphone (cut at pauses into 6–15 s segments, each
transcribed as soon as it ends) and file upload. It uses B960_rev with the pruned 3-gram LM, which is within 0.1–0.5
WER points of ROVER at a third of the cost, the detector and the replay window. Words are coloured by risk; clicking a
word replays ±1 s of audio and allows replace, delete and undo; a review queue lists every flag and change; results are
exported as TXT, SRT and JSON.

![The final app after transcribing a noisy example with a glossary](../docs/images/app_result.png)

*Figure 6. The application after transcribing the white-noise example with the glossary "Talmash, Lady Vavasour,
Aniruddha". The glossary wrote TALMASH and LADY VAVASOUR (green; the model alone heard HAMISH and VAVASOR) and did not
insert the unspoken ANIRUDDHA. Amber words are flagged for checking; purple items are LLM suggestions.*

### 6.2 Novelty: the interview glossary

Names were the clearest remaining failure. An interviewer usually knows them in advance, so the user types up to 20
terms before recording. The acoustic model runs once per segment; its letter posteriors are decoded twice, once
normally and once with the glossary's rare words boosted in the beam search (hotwords) and unknown names scored as
ordinary rare words. Where the two decodes differ on a term, the term must pass an **audio check**: its CTC
log-likelihood on the same frames must be close to that of the words it replaces, which rejects terms that were never
spoken. Version 2 writes accepted terms directly into the transcript (apply mode, undoable), adds spelling variants of
Indian names, letter-by-letter acronyms and terms hidden inside words the model ran together (optional aggressive
spotting), and an optional LLM step that sees only flagged words with the beam search's alternatives.

Settings were chosen on dev data only, with a rule fixed before the grid: unspoken-term rate ≤ 0.1 %, precision ≥ 95 %
and WER no worse than without the glossary on both dev sets. The rule rejected aggressive spotting as a default (on
Indian speech even v1's precision was 94 %), so spotting is an opt-in switch.

| Held-out test condition | Spoken glossary terms correct: off → apply | WER: off → apply | Precision of changes |
| :---- | :---- | :---- | ----: |
| LibriSpeech clean | 63.9 → **86.7 %** | 5.22 → 4.26 % | 98.2 % |
| LibriSpeech unseen noise (0–10 dB) | 58.5 → **82.5 %** | 7.89 → 6.90 % | 96.8 % |
| Svarah (Indian accents), clean | 23.1 → **56.7 %** | 32.74 → 29.71 % | 94.8 % |
| Svarah, ESC-50 0–5 dB | 12.7 → **40.6 %** | 50.85 → 48.51 % | 80.5 % |

Paired bootstrap 95 % CIs of the gain are +22.7 to +25.0 points on LibriSpeech and +28.7 to +31.0 on Svarah; unspoken
terms were written in 0.02–0.2 % of clip-term pairs; the glossary adds about 3 % processing time. The LLM step (a free
OpenRouter model) was evaluated on 400 test clips: fixes that chose a glossary term were right in all 17 cases, while
its other fixes were as often wrong as right, and applying them raised WER from 15.81 % to 17.68 % on noisy
LibriSpeech. The dev set (40 clips) had pointed the other way. The app therefore applies only glossary-based LLM fixes
and leaves the rest as suggestions for the reviewer.

### 6.3 Deployment choice

The app is deployed **locally** (a Python virtual environment on any Linux machine or the group's GPU server, reached in
the browser, through an SSH tunnel when remote), with a temporary public link option and a CPU Dockerfile. An **online demo** runs on Hugging Face Spaces at
https://huggingface.co/spaces/ChemYukti/clearscribe (hosted by Parashmani Datta): the same model without the KenLM language model, so its
accuracy is that of the model alone; hosting the full app as a Gradio or Docker Space requires a Hugging Face PRO
subscription. On 4 CPU threads the app processes a minute of audio in about
15 s including the live preview.

### 6.4 Documentation and reproducibility

The repository has a README with quick start, results and deployment details; `docs/` with an overview, technical
documentation, a user guide with screenshots, an API description with a real request and response, and licences;
`scripts/run_pipeline.sh`, a single script that runs every stage in order (data, training, evaluation, novelty, app);
pinned package versions; and `REPRODUCIBILITY.md` with the expected key results and the verification record. A fresh
clone in a new environment, following only the documentation, reproduced every checked result exactly (32 of 32
checks: the test grid byte for byte, all three published models in all 34 conditions, the LM results and the
detector); the three issues it found (the kenlm build on Python 3.14, Hugging Face offline mode, two outdated tests)
were fixed.

---

## 7. How the Project Evolved

| Milestone | Plan at the time | What changed, and why |
| :---- | :---- | :---- |
| M1 | greedy CTC, raw confidence as the detector, ESC-50 split 80 / 20 between training and test | **LM decoding** was added (M4–M5) because CTC spelling errors dominated in noise; **a trained detector** replaced raw confidence because noise training made raw confidence rank errors worse (AUROC 0.879 vs 0.908); **ESC-50 became fully held out** so that robustness is measured on truly unseen noise, with MUSAN used for training noise instead |
| M2 | 100-sample streaming EDA | full-data QC and EDA of all 982 h in M4; the MUSAN figures in M2 were corrected to the measured content |
| M3 | started from `wav2vec2-base-960h` (already fine-tuned on all of LibriSpeech) with 13,000 offline noisy samples; all noise types in train and test | switched to the self-supervised `wav2vec2-base`, because the 960h model had already been fine-tuned on all of LibriSpeech, including our training data, which made clean results optimistic and hid the effect of our own training; on-the-fly augmentation replaced offline copies; held-out noise types; one text normaliser for labels and references |
| M4 | Models A and B on 100 h | more data (464 h, 960 h) and reverb / speed / telephone augmentation once O2 was met, lowering WER by 21–24 % everywhere |
| M5 | evaluate the assistant | added Indian-accented speech, which revealed the accent and name gap |
| M6 | deployment | the interview glossary addresses names without retraining; the LLM step was restricted after the test showed its free-form fixes were unreliable |

---

## 8. Conclusion and Future Work

### 8.1 Conclusion

All six Milestone 1 objectives were met. Noise-aware fine-tuning of a 95 M-parameter wav2vec 2.0 model generalised to
noise it never heard (−47 % WER on ESC-50 at 0–5 dB for a 0.2-point clean cost), and more data, targeted distortions,
an n-gram LM and system combination brought the final system to 2.89 / 6.92 % on test-clean / test-other and 11.42 %
on held-out noise. A small gradient-boosted detector turned the model's outputs into calibrated word-level risk
(AUROC 0.892, ECE 0.006) that saves real review effort: reviewing 30 % of the words catches 86.5 % of the errors. The
interview glossary showed that a user's prior knowledge can fix the hardest words, names, without retraining. The
broader lesson is that a modest model becomes a useful tool when it is honest about its uncertainty and puts the user
one click away from the evidence.

### 8.2 Limitations

* **Domain:** trained and mainly tested on read audiobook English; Indian-accented speech has about 30 % WER, and
  conversational speech was not evaluated with references.
* **Synthetic noise:** test noise is mixed into read speech, not recorded in real interviews; brown noise proved
  uninformative.
* **Glossary evaluation:** glossaries were simulated from the references; precision falls to about 80 % on noisy
  Indian speech.
* **LLM step:** one free model, 400 clips, a single run; free models change and are rate-limited.
* **Resources:** one shared GPU limited the number of seeds and the size of the sweep; the full app with the LM is not hosted publicly (the online demo runs without the LM).
* **Verification scope:** the fresh-clone verification reproduced the evaluation with the published models; repeating
  the full training needs the 250 GB of data and about 30 GPU-hours and was not repeated.

### 8.3 Future work

1. Fine-tune on Indian English with a speaker-disjoint split, offered as an accent option in the app.
2. Per-interview language-model adaptation from the glossary and a short topic description.
3. Rescoring of the n-best list with a stronger LLM instead of word-by-word fixes.
4. Speaker diarisation and punctuation.
5. HTTPS hosting so that remote users can use the microphone.
6. A user study with real noisy interviews and the interviewers' own glossaries.

---

## References

1. A. Graves, S. Fernández, F. Gomez, J. Schmidhuber. Connectionist Temporal Classification. ICML, 2006.
2. A. Baevski, H. Zhou, A. Mohamed, M. Auli. wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. NeurIPS, 2020.
3. W.-N. Hsu et al. HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units. IEEE/ACM TASLP, 2021.
4. S. Chen et al. WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing. IEEE JSTSP, 2022.
5. A. Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision. ICML, 2023.
6. M. Bain, J. Huh, T. Han, A. Zisserman. WhisperX: Time-Accurate Speech Transcription of Long-Form Audio. Interspeech, 2023.
7. T. Likhomanenko et al. Rethinking Evaluation in ASR: Are Our Models Robust Enough? Interspeech, 2021.
8. M. A. Shah et al. Speech Robust Bench: A Robustness Benchmark for Speech Recognition. arXiv:2403.07937, 2024.
9. K. Iwamoto et al. How Bad Are Artifacts?: Analyzing the Impact of Speech Enhancement Errors on ASR. Interspeech, 2022.
10. S. F. Boll. Suppression of Acoustic Noise in Speech Using Spectral Subtraction. IEEE TASSP, 1979.
11. K. J. Piczak. ESC: Dataset for Environmental Sound Classification. ACM Multimedia, 2015.
12. A. Koenecke et al. Careless Whisper: Speech-to-Text Hallucination Harms. ACM FAccT, 2024.
13. H.-G. Hirsch, D. Pearce. The Aurora Experimental Framework for the Performance Evaluation of Speech Recognition Systems under Noisy Conditions. ISCA ITRW ASR2000, 2000.
14. D. S. Park et al. SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition. Interspeech, 2019.
15. J.-M. Valin. A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement. IEEE MMSP, 2018.
16. H. Schröter et al. DeepFilterNet: A Low Complexity Speech Enhancement Framework for Full-Band Audio Based on Deep Filtering. ICASSP, 2022.
17. A. Défossez, G. Synnaeve, Y. Adi. Real Time Speech Enhancement in the Waveform Domain. Interspeech, 2020.
18. K. Heafield. KenLM: Faster and Smaller Language Model Queries. WMT, 2011.
19. T. Wolf et al. Transformers: State-of-the-Art Natural Language Processing. EMNLP (System Demonstrations), 2020.
20. H. Jiang. Confidence Measures for Speech Recognition: A Survey. Speech Communication, 2005.
21. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. On Calibration of Modern Neural Networks. ICML, 2017.
22. Q. Li et al. Confidence Estimation for Attention-Based Sequence-to-Sequence Models for Speech Recognition. ICASSP, 2021.
23. J. G. Fiscus. A Post-Processing System to Yield Reduced Word Error Rates: ROVER. IEEE ASRU, 1997.
24. A. Abid et al. Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild. arXiv:1906.02569, 2019.
25. D. Snyder, G. Chen, D. Povey. MUSAN: A Music, Speech, and Noise Corpus. arXiv:1510.08484, 2015.
26. Kensho Technologies. pyctcdecode: CTC beam search decoder with language model and hotword support. github.com/kensho-technologies/pyctcdecode.
27. V. Panayotov, G. Chen, D. Povey, S. Khudanpur. LibriSpeech: An ASR Corpus Based on Public Domain Audio Books. ICASSP, 2015.
28. T. Ko, V. Peddinti, D. Povey, M. Seltzer, S. Khudanpur. A Study on Data Augmentation of Reverberant Speech for Robust Speech Recognition. ICASSP, 2017.
29. T. Javed et al. Svarah: Evaluating English ASR Systems on Indian Accents. Interspeech, 2023.

---

## Appendix

### A. Trained models

| Model | Hugging Face | test-clean / test-other WER (4-gram LM) |
| :---- | :---- | :---- |
| B960_rev (used by the app) | kumargulshan/wav2vec2-base-ls960-noise-robust | 2.97 / 7.01 % |
| B960_rev_s2 | kumargulshan/wav2vec2-base-ls960-noise-robust-seed7 | 2.97 / 7.06 % |
| B460 | kumargulshan/wav2vec2-base-ls460-noise-aug | 2.97 / 7.58 % |
| Model B | kumargulshan/wav2vec2-base-ls100-noise-aug | 3.70 / 8.85 % |
| B2 | kumargulshan/wav2vec2-base-ls100-noise-aug-lr1e-4 | 3.67 / 9.18 % |
| Model A | kumargulshan/wav2vec2-base-ls100-clean | 3.69 / 9.04 % |

### B. Milestone reports and documentation

Milestone reports M1–M6 are in `milestones/` (Markdown and PDF). Setup, data pipeline, training, evaluation, inference,
deployment and retraining are documented in `docs/technical_doc.md`; using the app in `docs/user_guide.md`; the API in
`docs/api_doc.md`; licences in `docs/licenses.md`; reproduction in `REPRODUCIBILITY.md`.

### C. Contributions

| Name | Roll No. | Contribution |
| :---- | :---- | :---- |
| Gulshan Kumar | 22f1000072 | problem statement and repository; data pipeline, full-data preprocessing and EDA; training of all models and the sweep; evaluation, LM decoding, ROVER, detector, Indian-accent evaluation; glossary novelty, LLM step and the final app; documentation and reports |
| Parashmani Datta | 21f2000987 | literature and references (M1); preprocessing skeleton, data quality and EDA (M2); O4 listening check (M5); online demo on Hugging Face Spaces (M6); review of reports and code (M4–M6) |
| Subhojit Saha | 21f1003945 | literature compilation (M1); data card, reproducibility documentation, splits and synthetic data (M2); review of reports and code (M4–M6) |

The detailed log is in `WORKLOG.md`. All members have read this report and agree to its submission.
