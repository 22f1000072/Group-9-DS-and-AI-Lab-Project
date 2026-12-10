"""UI pieces shared by both apps: model loading, word replay / edit handlers, export, launch."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import soundfile as sf

from core import session as ss

from core.bridge import EXAMPLES  # noqa: E402  (example recordings; location depends on the app variant)

COLORS = {"likely wrong": "#f4a3a3", "check": "#f8d48a", "edited": "#7fd1c7", "listening…": "#e6e6e6"}
CSS = ".legend-note{font-size:13px;color:#555}"


def device() -> str:
    d = os.environ.get("APP_DEVICE")
    if d:
        return d
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    free, _ = torch.cuda.mem_get_info()
    if free < 1.5e9:  # a shared GPU that is nearly full: use the CPU (real-time factor ~0.05 with 4 threads)
        print(f"Only {free / 1e9:.1f} GB free on the GPU: running on the CPU.")
        return "cpu"
    return "cuda"


def model_kwargs() -> dict:
    """Assistant settings from the environment. The model is downloaded from Hugging Face unless APP_MODEL is set."""
    from core.bridge import HUB_MODEL
    lm = os.environ.get("APP_LM", "3gram")
    return {"model": os.environ.get("APP_MODEL") or HUB_MODEL, "lm": None if lm == "none" else lm,
            "threads": int(os.environ.get("APP_THREADS", "4")), "device": device()}


def clip(S, a, b):
    x = ss.audio(S, a, b)
    return (ss.SR, (np.clip(x, -1, 1) * 32767).astype(np.int16)) if len(x) else None


def word_selection(S, w):
    """(selection, correction text, replay clip, info) for a clicked word."""
    a, b = max(w["start"] - ss.REPLAY_S, 0), min(w["end"] + ss.REPLAY_S, ss.duration(S))
    info = (f"**{w['word']}** at {ss.fmt(w['start'])} · risk {100 * w['p_error']:.0f} %"
            + (f" · originally **{w['original']}**, corrected to **{ss.edited_text(S, w['id'])}**" if w["original"] else "")
            + (f" · added when you corrected **{ss.word(S, w['added_to'])['original']}**"
               if w.get("added_to") is not None and ss.word(S, w["added_to"]) else "")
            + f" · playing {ss.fmt(a)}–{ss.fmt(b)}. Type the correction below (empty = delete).")
    return {"kind": "word", "id": w["id"]}, (ss.edited_text(S, w["id"]) or w["word"]), clip(S, a, b), info


NOTHING = (None, gr.update(), None, gr.update())


def clicked(evt: gr.SelectData, ids):
    """Index of the clicked HighlightedText item -> id (None if not a word)."""
    if evt is None or evt.index is None:
        return None
    k = evt.index if isinstance(evt.index, int) else evt.index[0]
    return ids[k] if k < len(ids) else None


def queue_ref(q, evt: gr.SelectData):
    if q is None or len(q) == 0 or evt.index is None:
        return None
    r = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    return str(q.iloc[r]["ref"])


def require(S, sel, need, msg):
    if S is None or not sel or sel["kind"] != need:
        raise gr.Error(msg)


def load_upload(path):
    from core.bridge import load_audio
    if not path:
        raise gr.Error("Choose an audio file first.")
    x = load_audio(path)
    if len(x) < 0.3 * ss.SR:
        raise gr.Error("The recording is too short.")
    return x


def add_chunk(S, chunk):
    from core.bridge import load_audio
    if chunk is not None:
        sr, y = chunk
        if y is not None and len(y):
            ss.append_audio(S, load_audio(y, sr))


def export_files(S, texts: dict, json_text: str):
    """Write transcript files (+ the recording in live mode) to a temp folder and return their paths."""
    if S is None or not S["words"]:
        raise gr.Error("Nothing to export yet.")
    d = Path(tempfile.mkdtemp(prefix="g9_app_"))
    for name, txt in {"transcript.txt": ss.final_text(S) + "\n", "transcript.srt": ss.to_srt(S),
                      "transcript.json": json_text, **texts}.items():
        (d / name).write_text(txt)
    files = [str(f) for f in sorted(d.glob("transcript*"))]
    if S["source"] == "microphone":
        sf.write(d / "recording.wav", ss.audio(S), ss.SR, subtype="PCM_16")
        files.append(str(d / "recording.wav"))
    return files


def examples(up, extra_label=""):
    ex = [p for p in (EXAMPLES / "librispeech_white_noise_5dB.flac", EXAMPLES / "librispeech_clean.flac") if p.exists()]
    if ex:
        gr.Examples([[str(p)] for p in ex], inputs=[up],
                    label="Examples (LibriSpeech test-other, white noise 5 dB / clean)" + extra_label)


def launch(demo, default_port: int):
    demo.queue(default_concurrency_limit=4).launch(
        server_name=os.environ.get("APP_HOST", "127.0.0.1"), server_port=int(os.environ.get("APP_PORT", default_port)),
        share=os.environ.get("APP_SHARE", "0") == "1", css=CSS)
