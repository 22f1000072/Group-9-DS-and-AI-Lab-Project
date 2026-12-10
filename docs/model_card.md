# Model card: B960_rev (wav2vec 2.0 base, noise-robust)

| Item | Details |
| :---- | :---- |
| Model | [kumargulshan/wav2vec2-base-ls960-noise-robust](https://huggingface.co/kumargulshan/wav2vec2-base-ls960-noise-robust) (Apache 2.0) |
| Architecture | wav2vec 2.0 base (95 M parameters: 7-layer CNN encoder, frozen; 12-layer Transformer) + character CTC head (32 symbols) |
| Initialisation | `facebook/wav2vec2-base` (self-supervised on LibriSpeech audio) → Model B460 (464 h) → B960_rev |
| Training data | LibriSpeech 960 h, with on-the-fly noise (white, pink, MUSAN noise and music, SNR 0–20 dB, 20 % clean), simulated-room reverberation (p 0.3), speed 0.9 / 1.1 (p 0.3), telephone band-limit (p 0.1) |
| Training | CTC loss, AdamW, lr 5e-5, 5 % warm-up, 40k steps (≈ 6.8 epochs), ≤ 640 s of audio per batch, bf16, 1 × L40S, about 4 h; config `configs/train_B960_rev.yaml` |
| Selection | lowest mean WER on a fixed clean + noisy LibriSpeech dev set |

## Evaluation (held-out test data)

| Condition | WER, greedy | WER, 4-gram LM |
| :---- | ----: | ----: |
| test-clean / test-other | 4.63 / 9.95 % | 2.97 / 7.01 % |
| ESC-50 noise (never seen), 0–5 dB, pooled | — | 11.75 % |
| real-room reverberation (held out) | 12.56 % | — |
| Indian-accented English (Svarah, all 9.6 h), clean | 39.20 % | 32.25 % (out of domain) |

With the project's word-error detector, AUROC 0.892 and 86.5 % of errors in the riskiest 30 % of words.
Protocol and all conditions: [technical_doc.md §7](technical_doc.md#7-evaluation), Milestone 4 and 5 reports.

## Intended use and limits

* **Intended:** English transcription of speech recorded in noise, with human review of flagged words (the app).
* **Out of scope:** unreviewed transcription for decisions about people, other languages, overlapping speakers, music.
* **Limitations:** trained on read audiobooks (US / UK accents, one speaker); conversational speech and strong accents
  are less accurate (Indian English about 30 % WER); no punctuation or casing; numbers are written as words.
* **Risks:** errors in names and numbers can change meaning; the app highlights likely errors but cannot catch all of
  them (about 13.5 % of errors fall outside the riskiest 30 % of words).
