# Project overview

**Noise-Robust Speech Recognition and Error Detection: an intelligent audio transcription and verification assistant**

Group 9 · DS-AI Lab, October 2026 term · Gulshan Kumar (22f1000072), Parashmani Datta (21f2000987), Subhojit Saha (21f1003945)

## 1. Objective

Speech recognition loses accuracy in noisy places (streets, markets, vehicles), and its errors are **silent**: a wrong
name or number looks as confident as a right one, so users re-listen to whole recordings. We set out to:

1. make a speech recogniser robust to noise, including noise types it never saw in training;
2. **flag the words most likely to be wrong**, with a calibrated probability;
3. link every flag to its place in the audio, so the user replays and corrects **only those parts**;
4. deliver this as a usable application (live microphone and upload) that runs on a CPU.

The **novelty** of the final milestone is an **interview glossary**: the interviewer types the names, places and terms
they expect before the interview, and the app writes them correctly into the transcript when the audio supports them.
Names were the weakest point: in our Indian-accent evaluation, 98.7 % of the Indian names, places and acronyms that
the language model does not know were recognised wrongly.

## 2. Final architecture

```mermaid
flowchart LR
    A["Microphone or audio file<br/>(any format, resampled to 16 kHz)"] --> B["Segmenter<br/>6–15 s cut at pauses"]
    B --> C["wav2vec 2.0 base + CTC<br/>B960_rev (our model, Hugging Face)"]
    C -->|"letter probabilities<br/>20 ms × 32 symbols"| D["Beam search (50)<br/>+ 3-gram KenLM"]
    D -->|"words, times, confidence"| E["Word-error detector<br/>(gradient boosting, 14 features)"]
    E -->|"P(wrong), flags,<br/>±1 s replay windows"| H["Review UI<br/>(Gradio, port 7862)"]
    G["Glossary typed<br/>before the interview"] --> F
    C --> F["Glossary v2 (novelty):<br/>boosted beam search,<br/>audio check, spotting"]
    D --> F
    F -->|"terms written into<br/>the transcript, undoable"| H
    E -. "flagged words + beam<br/>alternatives (no audio)" .-> L["Optional LLM<br/>(OpenRouter free model)"]
    L -. "fixes: glossary ones applied,<br/>others suggested" .-> H
    H --> X["Export<br/>TXT · SRT · JSON"]
```

| Component | Code | Role |
| :---- | :---- | :---- |
| Acoustic model | Hugging Face `kumargulshan/wav2vec2-base-ls960-noise-robust` | wav2vec 2.0 base fine-tuned on LibriSpeech 960 h with noise, reverberation, speed and telephone augmentation |
| Decoder | `src/group9_ds_ai_lab/assistant/engine.py` (pyctcdecode + KenLM) | words with times and confidence |
| Word-error detector | `experiments/results/B960_rev_lm3/error_detector/model.joblib`, `scripts/error_detector.py` | probability that each word is wrong |
| Glossary v2 | `novelty/interview_glossary_v2/` (on top of v1 in `novelty/interview_glossary/`) | names and terms into the transcript |
| LLM step | `novelty/interview_glossary_v2/llm_correct.py` | optional fixes of flagged words |
| App | `app/`: `app.py` (UI), `app_session.py`, `core/` (segmenting, history, export), `glossary_ext/` | web interface and HTTP API |

The project's development path: M1 problem and literature → M2 data (LibriSpeech, MUSAN, ESC-50) → M3 architecture →
M4 training (Model A clean vs Model B noise-augmented, then 460 h and 960 h models) → M5 evaluation (LM decoding,
ROVER, detector, replay check, Indian accents) → M6 deployment and the glossary novelty.

## 3. Results (held-out test data)

| Target (from Milestone 1) | Result | Met? |
| :---- | :---- | :---- |
| O1: measure how noise type and level degrade accuracy | WER and CER for 8 systems × 17 conditions; breakdown SNR (WER = 2 × clean) on ESC-50: 11.0 dB (Model A) → 3.1 dB (B960_rev) | yes |
| O2: ≥ 15 % relative WER cut at 0–5 dB on **held-out** noise, clean cost ≤ 2 pts | Model B vs A on ESC-50: −47.4 % (95 % CI −48.2 to −46.7), clean +0.20 pts; final system 11.42 % (Model A 32.58 %) | yes |
| O3: detector AUROC ≥ 0.75, ≥ 70 % of errors in the riskiest 30 % of words, ECE ≤ 0.10 | AUROC **0.892**, **86.5 %**, ECE **0.006**; beats raw confidence (80.8 %) and random (29.9 %) | yes |
| O4: ≥ 90 % of sampled flags inside the ±1 s replay window | **99.0 %** of all 59,696 flags; **46 / 50** heard in the manual listening check | yes |
| O5: working app, real-time factor ≤ 1 on CPU | Gradio app + command line; RTF 0.05 (CLI) to 0.25 (app with live preview), 4 threads | yes |
| O6: a teammate reproduces the results from the README | code, configs, seeds, 6 public models; fresh-clone check done; teammate verification in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) | see REPRODUCIBILITY.md |
| Final system WER, test-clean / test-other | **2.89 % / 6.92 %** (wav2vec 2.0 BASE 100 h paper: 3.4 / 8.0 % with LM) | — |
| Novelty: spoken glossary terms transcribed correctly | LibriSpeech noisy **58.5 → 82.5 %**; Indian-accented (Svarah) **23.1 → 56.7 %** | — |
| Indian-accented English (out of domain) | WER 31.7 % (29.7 % with the glossary) | known limitation |

Details: [technical_doc.md §7](technical_doc.md#7-evaluation), the Milestone 4 and 5 reports in `milestones/`.

## 4. Deployment

| Item | Details |
| :---- | :---- |
| Method | local deployment (Python virtual environment) on the group's GPU server or any Linux machine; reached in the browser |
| Address | `http://127.0.0.1:7862` (web UI and Gradio HTTP API); on a remote server through an SSH tunnel |
| **Online demo** | [https://huggingface.co/spaces/ChemYukti/clearscribe](https://huggingface.co/spaces/ChemYukti/clearscribe): Hugging Face Space hosted by Parashmani Datta; same model, decoded without the KenLM LM |
| Temporary public link | optional, `APP_SHARE=1` (gradio.live) |
| Container | `app/Dockerfile` (CPU image); not built on the project server, which gives no Docker permission |
| Hardware | CPU only is enough (about 2 GB RAM); a GPU is used if available |
| Full app online | not hosted yet: a Gradio or Docker Space on Hugging Face requires a PRO subscription; the evaluated results are for the full app |

Setup in five commands: see the [README quick start](../README.md#quick-start). Using the app:
[user_guide.md](user_guide.md). API: [api_doc.md](api_doc.md).

## 5. Limitations, future work, retraining, contact

* **Limitations:** trained on read English audiobooks; Indian-accented speech has about 30 % WER; the glossary is less
  precise on noisy Indian speech (use Suggest mode); the free LLM tier is limited to 50 requests per day; evaluation
  noise is added to read speech, not recorded in real interviews.
* **Future work:** fine-tuning on Indian English, per-interview LM adaptation, speaker diarisation and punctuation,
  hosting with TLS, a study with real interviews.
* **Retraining:** [technical_doc.md §12.2](technical_doc.md#122-how-to-retrain-the-model).
* **Contact:** [technical_doc.md §12.3](technical_doc.md#123-contact), or open an issue in the GitHub repository.
