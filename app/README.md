# app: the transcription assistant (final application)

The application of Group 9 (the only app in this repository): noise-robust transcription with word-error flags and replay, plus the
**interview glossary v2** (novelty) and an **optional LLM correction** step. No retraining: it uses the final model
`B960_rev` from Hugging Face, the project's 3-gram LM and word-error detector.

```
audio ─► wav2vec 2.0 (B960_rev) ─► letter probabilities (20 ms frames × 32 symbols)
      ─► beam search + 3-gram LM ─► words + times + confidence
      ─► word-error detector ─► flags (red / amber) + replay windows (±1 s)
      ─► glossary v2: boosted decode + audio check ─► terms written INTO the transcript (green), undoable
      ─► optional LLM: flagged words + beam alternatives + glossary ─► fixes (purple), undoable
```

| Feature | What it does |
|---|---|
| Live / Upload | Microphone (segments of 6–15 s cut at pauses, transcribed while you speak) or any audio file. |
| Glossary (novelty) | Up to 20 names / places / terms typed **before** recording. **Apply** mode writes the terms the audio supports into the transcript (each change can be undone); **Suggest** mode only proposes them. |
| Aggressive spotting | Optional (experimental): also searches the letter probabilities for each term and its spelling variants (Indian names: GULSHAN ~ GULSAN, HASANA ~ HASAN; acronyms EPFO = "E P F O"), including words the model ran together (HINDEFILM → HINDI FILM). |
| LLM correction | Optional. Only flagged words are sent, with the alternatives the beam search considered and the glossary. Runs in the background; fixes appear in purple. Only fixes that choose a glossary term are applied by themselves; all others wait in the review queue (on the test clips they were as often wrong as right). Off when no key is set, on time-out, or when the free limit is reached. |
| Review | Click any word to replay ±1 s; Replace / Delete / Revert-undo; review queue of all changes and flags. |
| Export | TXT, SRT, JSON (every word, its risk, every change with its source), the recording (live mode). |

## Run

From the repository root, in the project environment (see the [README quick start](../README.md#quick-start)):

```bash
python -m pip install --no-deps -r app/requirements.txt   # extras (rapidfuzz, requests)
export PYTHONPATH=$PWD/src
python app/setup_assets.py                                 # once: LM + model download
python app/app.py                                          # http://127.0.0.1:7862
```

On a remote server: `ssh -N -L 7862:127.0.0.1:7862 <user>@<server>`, then open http://localhost:7862
(the microphone works only on localhost or https).

LLM (optional): copy `app/.env.example` **outside the repository** (default `~/DSAI/secrets/group9.env`, or set
`G9_ENV_FILE`), set `LLM_PROVIDER=openrouter` and your `OPENROUTER_API_KEY`. Free models have a limit of 50 requests
per day; the app sends one request per 3 finished segments.

## Files

All app code is in this folder. It imports the project's speech engine from `src/group9_ds_ai_lab/` and the glossary
method from `novelty/` (project code, not copied).

| File | Role |
|---|---|
| `app.py` | Gradio interface (port 7862): layout, buttons, review actions, export |
| `app_session.py` | apply mode, word-wise review of glossary / LLM changes, LLM jobs, views |
| `core/session.py` | session state: live segmenting at pauses, words, edit / undo history, review queue, export |
| `core/ui.py` | shared UI helpers: model settings, audio loading, export files, examples, launch |
| `core/bridge.py` | where the engine comes from (`src/group9_ds_ai_lab/assistant/engine.py`, `novelty/interview_glossary/`) |
| `glossary_ext/session.py` | glossary state per session: suggestions, accept / reject, status per term |
| `setup_assets.py` | downloads the 3-gram LM (OpenSLR 11) and the model (Hugging Face) |
| `examples/` | 2 LibriSpeech test clips (clean, white noise 5 dB) + reference, shown as examples in the app |
| `.env.example`, `requirements.txt`, `Dockerfile` | configuration template, extra packages, container recipe (CPU) |
| `../novelty/interview_glossary_v2/` | the method: `glossary_v2.py`, `assistant_v2.py` (engine), `llm_correct.py` (LLM step), evaluations, tests |
