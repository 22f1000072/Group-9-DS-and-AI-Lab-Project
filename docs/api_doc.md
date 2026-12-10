# API documentation

The project has three programmatic interfaces. None of them needs an API key; only the optional LLM step does.

| Interface | Use it for | Entry point |
| :---- | :---- | :---- |
| 1. HTTP API of the web app | transcribe a file from another program while the app runs | `python app/app.py` → `http://127.0.0.1:7862/` |
| 2. Command line | batch transcription without a web UI | `python scripts/transcribe.py` |
| 3. Python API | use the engine inside your own code | `group9_ds_ai_lab.assistant.engine.Assistant`, `GlossaryAssistantV2` |

All examples were run on 10 December 2026 against the final app; the outputs shown are real.

---

## 1. HTTP API of the web app (Gradio)

The app (`app/app.py`) serves its own HTTP API on the same port as the web page. The full, machine-readable list is at
`http://127.0.0.1:7862/gradio_api/info`, and a page with ready-made snippets opens from the **"Use via API"** link at the
bottom of the app.

**Base URL:** `http://127.0.0.1:7862/` (local; on a remote server, tunnel the port first:
`ssh -N -L 7862:127.0.0.1:7862 <user>@<server>`). There is no authentication: the app listens on `127.0.0.1` only by default.

### Endpoints

| Endpoint | Inputs | Returns | Purpose |
| :---- | :---- | :---- | :---- |
| **`/upload_run`** | `path` (audio file), `gloss` (str, one term per line), `mode` (str), `spot` (bool), `llm` (bool), `thr` (float) | 8 outputs (below) | transcribe one file with the glossary |
| `/export` | `thr` (float) | list of files | TXT, SRT, JSON of the current session |
| `/glossary_info` | `text` (str) | markdown | check a glossary before recording (which terms are new to the LM) |
| `/live_start`, `/live_chunk`, `/live_stop` | microphone chunks (used by the browser) | as `/upload_run` | live transcription |
| `/do_accept`, `/do_reject`, `/do_replace`, `/do_delete`, `/do_revert` | the current selection (browser state) + `thr` | updated views | review actions in the browser |
| `/rethreshold` | `thr` (float) | updated highlights | change flag sensitivity |

Parameter values for `/upload_run`:

| Parameter | Values | Default |
| :---- | :---- | :---- |
| `mode` | `"Apply: write glossary terms into the transcript"` or `"Suggest only (review each one)"` | Apply |
| `spot` | `true` = aggressive name spotting (experimental) | `false` |
| `llm` | `true` = optional LLM correction (only if a key is configured on the server) | `true` if a key is set |
| `thr` | 0.1–0.9, risk above which a word is flagged | 0.5 |

Accepted audio: any format `soundfile`/`librosa` can read (wav, flac, mp3, ogg, m4a), any sample rate (resampled to
16 kHz mono). Recommended length: up to about 30 minutes per request.

### Sample request (Python, `gradio_client`)

```python
from gradio_client import Client, handle_file

c = Client("http://127.0.0.1:7862/")
hl, queue, final, stats, boosted, gloss_status, llm_status, status = c.predict(
    handle_file("app/examples/librispeech_white_noise_5dB.flac"),
    "Talmash\nLady Vavasour\nAniruddha",                  # glossary
    "Apply: write glossary terms into the transcript",    # mode
    False,                                                # aggressive spotting
    False,                                                # LLM
    0.5,                                                  # flag threshold
    api_name="/upload_run")
print(final)
files = c.predict(0.5, api_name="/export")                # same session -> transcript.json / .srt / .txt
```

### Sample response (shortened)

| Output | Example value |
| :---- | :---- |
| `final` (str) | `WOULD IT BE HAD MADE ME AND THEN I COULD BELIEVE … MY POOR LADY VAVASOUR WAS CARRIED TO THE POWER … THOSE OF MY LADY TALMASH` |
| `hl` (list) | `[{"token": "WOULD ", "class_or_confidence": null}, {"token": "BE ", "class_or_confidence": "check"}, …]` — one item per word; class = `likely wrong`, `check`, `glossary applied`, `glossary suggestion`, `LLM fix`, `LLM suggestion`, `edited` or none |
| `queue` (table) | headers `ref, time, type, heard, suggestion, score, status`; rows such as `["s1", "0:32.44", "glossary", "HAMISH", "TALMASH", "audio -1.1", "applied"]` and `["w38", "0:13.91", "flag", "ACQUINTED", "", "risk 97 %", "to check"]` |
| `stats` (markdown) | `Audio 0:33.85 · words 88 · flagged 5 · glossary 2 in transcript · 0 to review · edits 0 · segments 5 · real-time factor 0.02` |
| `gloss_status` (markdown) | `TALMASH: 🟢 HAMISH → TALMASH at 0:32.44 · applied` / `LADY VAVASOUR: 🟢 … applied` / `ANIRUDDHA: ⚪ not heard` |
| `status` (markdown) | `Done. Click any word to replay and edit it.` |

The model alone wrote HAMISH and VAVASOR; the glossary corrected both, and the unspoken term ANIRUDDHA was not inserted.

### Export format (`/export` → `transcript.json`)

```json
{
  "text": "WOULD IT BE HAD MADE ME …",
  "duration_s": 33.85,
  "threshold": 0.5,
  "settings": {"model": "kumargulshan/wav2vec2-base-ls960-noise-robust", "lm": "3gram", "beam": 50,
               "alpha": 0.8, "beta": 2.0, "replay_s": 1.0, "...": "..."},
  "words": [{"word": "WOULD", "start": 0.52, "end": 0.68, "conf": 0.9963, "p_error": 0.0161,
             "original": null, "deleted": false, "glossary": false, "accepted": null}, "..."],
  "glossary": ["TALMASH", "LADY VAVASOUR", "ANIRUDDHA"],
  "standard_transcript": "… LADY VAVASOR … MY LADY HAMISH",
  "boosted_transcript": "…",
  "glossary_status": [{"term": "TALMASH", "in_standard": [], "suggestions": [1], "partial": []}, "..."],
  "glossary_suggestions": [{"id": 0, "standard": "LADY VAVASOR", "suggested": "LADY VAVASOUR", "kind": "diff",
                            "start": 8.21, "end": 9.05, "support": -3.014, "status": "accepted", "...": "..."}],
  "mode": "apply", "aggressive_spotting": false, "llm": false, "llm_requests": 0, "llm_fixes": 0
}
```

`transcript.srt` has subtitle blocks of up to 12 words split at pauses; `transcript.txt` is the final
text; `transcript_standard_no_glossary.txt` is the model's transcript without the glossary, for comparison.

### Errors and limits

* A request without audio returns an error message ("Choose an audio file first."); a clip under 0.3 s returns
  "The recording is too short.".
* Up to 4 sessions run at once; model calls are serialised, so parallel requests queue.
* With `llm=true`, LLM fixes arrive in the background; the free OpenRouter tier allows 50 requests per day.

---

## 2. Command line (`scripts/transcribe.py`)

```bash
export PYTHONPATH=$PWD/src
python scripts/transcribe.py <audio> [<audio> ...] [--out DIR] [--threshold 0.5] [--lm 3gram|4gram|none]
                             [--model HF_ID_OR_DIR] [--threads 4] [--int8] [--device cpu|cuda]
```

Example and output (flagged words in brackets):

```bash
python scripts/transcribe.py app/examples/librispeech_white_noise_5dB.flac --out out_example
# -> out_example/librispeech_white_noise_5dB.txt / .srt / .json
```

```
WOULD IT MADE ME AND THEN I COULD BELIEVE I SHALL NOT ALWAYS HAVE OCCASION FOR IT MY POOR LADY VAVASOUR IS CARRIED TO
POWER … SHE WAS A [PRINTED?] BY SOMEBODY … BUT VOWS SHE WILL NEVER SAY [FULL?] LENGTH SHE HAD [WE?] SHALL SEE …
```

(Same 34 s clip as above. The command line decodes it in 30 s windows, the app in segments cut at pauses, so a few words differ.)

---

## 3. Python API

```python
import sys; sys.path[:0] = ["src", "novelty/interview_glossary_v2"]   # run from the repository root
from group9_ds_ai_lab.assistant.engine import Assistant          # model + LM + detector (no glossary)

A = Assistant(lm="3gram", device="cpu")                          # downloads B960_rev from Hugging Face once
t = A.transcribe("app/examples/librispeech_clean.flac")   # path or (array, sr=...)
for w in t.words[:3]:
    print(w.word, w.start, w.end, round(w.p_error, 3), w.flagged)
# WOULD 0.54 0.68 0.013 False
# IT 0.74 0.8 0.025 False
# WOULD 0.86 1.02 0.115 False
print(t.to_txt(), t.to_srt(), t.to_json())                       # flagged words as [WORD?] / WORD? in the SRT

from assistant_v2 import GlossaryAssistantV2                      # + interview glossary v2 (the novelty)
G = GlossaryAssistantV2(lm="3gram", device="cpu")
r = G.transcribe("app/examples/librispeech_white_noise_5dB.flac", glossary="Talmash\nLady Vavasour")
print([(s["standard"], s["suggested"]) for s in r.suggestions])   # [('HAMISH', 'TALMASH')]
```

`r.text` is the model's standard transcript; `r.suggestions` are the glossary changes that passed the audio check
(the app's apply mode writes them into the working copy, `app/app_session.py`).

The exact method names and arguments are in the docstrings of `src/group9_ds_ai_lab/assistant/engine.py` and
`novelty/interview_glossary_v2/assistant_v2.py`; the app (`app/app_session.py`) is the reference user of both.

### Hugging Face models

All six trained models load with plain `transformers` (no project code needed):

```python
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
m = Wav2Vec2ForCTC.from_pretrained("kumargulshan/wav2vec2-base-ls960-noise-robust")
p = Wav2Vec2Processor.from_pretrained("kumargulshan/wav2vec2-base-ls960-noise-robust")
```
