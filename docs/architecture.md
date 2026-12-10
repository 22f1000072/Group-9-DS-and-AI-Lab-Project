# Architecture

The architecture is described, with a diagram, in [overview.md §2](overview.md#2-final-architecture) (final system and
app) and in [technical_doc.md §3–§6](technical_doc.md#3-data-pipeline) (data pipeline, model, training, inference).
The Milestone 3 report has the original design
([`milestones/M3_architecture`](../milestones/M3_architecture/)).

**Data flow, in short:**
download (LibriSpeech, MUSAN, ESC-50, RIRs) → `scripts/preprocess.py` (QC, text normalisation, manifests, noise
banks) → `scripts/train.py` (on-the-fly noise / reverb / speed / telephone augmentation, CTC fine-tuning) →
`scripts/evaluate.py`, `dump_logits.py`, `decode_words.py` (greedy and LM decoding on 17 fixed test conditions) →
`scripts/error_detector.py` (word-error detector) → `scripts/rover.py` (system combination) →
`scripts/m5_evaluate.py` (all evaluation tables) → models published on Hugging Face → `app/` (inference engine
`src/group9_ds_ai_lab/assistant/engine.py` + glossary v2 + optional LLM) for users.
