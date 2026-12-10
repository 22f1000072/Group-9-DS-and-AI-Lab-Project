"""Session logic shared by both apps (standard and glossary). No UI code, no glossary code.

A session holds the audio recorded so far and the transcript built from it:
  * audio arrives in chunks (microphone, every ~1 s) or all at once (uploaded file)
  * it is cut into segments at pauses between words (6-15 s); each finished segment is transcribed right away by the
    noise-robust model (+ LM and word-error detector), so work starts while the speaker is still talking
  * the not-yet-finished tail is shown as a fast greedy preview ("listening ...")
  * the reviewer can replay any word and edit / delete / revert it
The session is a plain dict (numpy arrays + lists), so it can live in a gr.State.
Extensions (the glossary app) pass `transcribe_kw` and an `on_segment` hook to commit() / process().
"""
from __future__ import annotations

import json
import threading

import numpy as np

from core.bridge import greedy_words

SR = 16000
FRAME = 320                  # 20 ms
MIN_SEG_S, MAX_SEG_S = 6.0, 15.0
PAUSE_S = 0.3
CTX_L, CTX_R = 4.0, 1.0       # context (s) decoded around each segment; only the segment's own words are kept
# (chosen on 20 one-minute noisy recordings from test-other: live WER 13.97 % vs 14.26 % decoding the whole file)
REPLAY_S = 1.0
LOCK = threading.Lock()      # one model call at a time (the model is shared by all browser sessions)


# ------------------------------------------------------------------------------------------ audio buffer
def new_session() -> dict:
    return {"buf": np.zeros(SR * 60, np.float32), "n": 0, "committed": 0, "words": [], "partial": "",
            "partial_at": 0, "next_id": 0, "segments": 0, "proc_s": 0.0, "stopped": False, "source": None}


def append_audio(S: dict, x: np.ndarray) -> None:
    """Append 16 kHz mono float32 audio (amortised O(1): the buffer doubles when full)."""
    n = S["n"] + len(x)
    if n > len(S["buf"]):
        nb = np.zeros(max(n, 2 * len(S["buf"])), np.float32)
        nb[: S["n"]] = S["buf"][: S["n"]]
        S["buf"] = nb
    S["buf"][S["n"]:n] = x
    S["n"] = n


def audio(S: dict, a: float = 0.0, b: float | None = None) -> np.ndarray:
    i, j = int(a * SR), S["n"] if b is None else min(int(b * SR), S["n"])
    return S["buf"][max(i, 0):j]


def duration(S: dict) -> float:
    return S["n"] / SR


def find_cut(S: dict, final: bool = False) -> int | None:
    """Sample index where the next segment ends, or None if more audio is needed.
    Cuts in the middle of the first pause (>= 0.3 s of low energy) after 6 s; forces a cut at the quietest
    point of the last 5 s once 15 s are pending (noisy audio may have no clear pause)."""
    c, n = S["committed"], S["n"]
    pend = n - c
    if final:
        return n if pend > 0 else None
    if pend < MIN_SEG_S * SR:
        return None
    x = S["buf"][c:n]
    nf = len(x) // FRAME
    e = 10 * np.log10(np.mean(x[: nf * FRAME].reshape(nf, FRAME).astype(np.float64) ** 2, axis=1) + 1e-10)
    lo, hi = np.percentile(e, 10), np.percentile(e, 90)
    quiet = e < lo + 0.3 * (hi - lo)
    need = int(PAUSE_S / 0.02)
    f = 0
    while f < nf:
        if not quiet[f]:
            f += 1
            continue
        g = f
        while g + 1 < nf and quiet[g + 1]:
            g += 1
        mid = (f + g) // 2
        if g - f + 1 >= need and mid * 0.02 >= MIN_SEG_S:
            return c + mid * FRAME
        f = g + 1
    if pend >= MAX_SEG_S * SR:
        a, b = int((MAX_SEG_S - 5) / 0.02), int(MAX_SEG_S / 0.02)
        k = a + int(np.argmin(np.convolve(e[a:b], np.ones(5) / 5, mode="same")))
        return c + k * FRAME
    return None


# ------------------------------------------------------------------------------------------ transcription
def commit(S: dict, A, cut: int, thr: float, transcribe_kw: dict | None = None, on_segment=None) -> bool:
    """Transcribe audio [committed, cut) and append its words (global times).
    The model sees CTX_L s before and up to CTX_R s after the segment, so words at the cut keep their context;
    a word belongs to the segment whose span contains the word's centre.
    on_segment(S, seg) lets an extension use the same transcription (seg: tr, own, ids, off, lo, hi, prev_last)."""
    c = S["committed"]
    S["committed"] = cut
    if cut - c < 0.25 * SR:
        return False
    a, b = max(c - int(CTX_L * SR), 0), min(cut + int(CTX_R * SR), S["n"])
    with LOCK:
        tr = A.transcribe(S["buf"][a:b].copy(), threshold=thr, **(transcribe_kw or {}))
    off = a / SR
    lo, hi = (c - a) / SR, (cut - a) / SR
    own = [lo <= (w.start + w.end) / 2 < hi for w in tr.words]
    S["proc_s"] += sum(tr.timings_s.values())
    S["segments"] += 1
    prev_last = S["words"][-1]["id"] if S["words"] else None
    ids = []
    for w, keep in zip(tr.words, own):
        if not keep:
            ids.append(None)
            continue
        S["words"].append({"id": S["next_id"], "word": w.word, "start": round(w.start + off, 3),
                           "end": round(w.end + off, 3), "conf": w.conf, "p_error": w.p_error,
                           "original": None, "deleted": False})
        ids.append(S["next_id"])
        S["next_id"] += 1
    if on_segment is not None:
        on_segment(S, {"tr": tr, "own": own, "ids": ids, "off": off, "lo": lo, "hi": hi, "prev_last": prev_last})
    return True


def preview(S: dict, A) -> list[dict]:
    """Fast greedy pass over the audio not yet in a finished segment: sets the live preview text and returns
    its words (times relative to the start of the pending audio)."""
    c, n = S["committed"], S["n"]
    if n - c < 0.4 * SR:
        S["partial"] = ""
        return []
    e = min(n, c + int((MAX_SEG_S + 3) * SR))  # an uploaded file: look at most 18 s ahead
    with LOCK:
        lp = A.log_probs(S["buf"][c:e].copy())
    S["partial"], words = greedy_words(A._norm(lp))
    S["partial_at"] = n
    S["view_s"] = (e - c) / SR
    return words


def find_cut_ctc(S: dict, words: list[dict]) -> int | None:
    """Cut between two words, using the model's own word timings (robust in noise, where loudness-based pause
    detection fails): the first gap of >= 0.25 s after 6 s that is not at the still-growing end; after 15 s of
    pending audio, the widest gap before 15 s (or the energy-based fallback if there is none)."""
    c, n = S["committed"], S["n"]
    pend = min((n - c) / SR, S.get("view_s", np.inf))
    if pend < MIN_SEG_S:
        return None
    gaps = [(words[i + 1]["start"] - words[i]["end"], (words[i]["end"] + words[i + 1]["start"]) / 2)
            for i in range(len(words) - 1)]
    for g, mid in gaps:
        if g >= 0.25 and MIN_SEG_S <= mid <= pend - max(0.8, CTX_R):
            return c + int(mid * SR)
    if words and pend - words[-1]["end"] >= 0.8 and words[-1]["end"] >= MIN_SEG_S:  # speaker stopped talking
        return c + int((words[-1]["end"] + 0.3) * SR)
    if pend >= MAX_SEG_S:
        inside = [(g, mid) for g, mid in gaps if 2.0 <= mid <= MAX_SEG_S]
        if inside:
            return c + int(max(inside)[1] * SR)
        if not words:
            return c + int(MAX_SEG_S * SR)
        return find_cut(S)
    return None


def process(S: dict, A, thr: float, final: bool = False, max_segments: int = 1, transcribe_kw=None,
            on_segment=None) -> int:
    """Commit up to `max_segments` finished segments; returns how many were committed."""
    k = 0
    while k < max_segments:
        if final:
            cut = S["n"] if S["n"] > S["committed"] else None
        else:
            cut = find_cut_ctc(S, preview(S, A))
        if cut is None:
            break
        commit(S, A, cut, thr, transcribe_kw, on_segment)
        k += 1
    if final:
        S["partial"] = ""
    elif k:
        preview(S, A)
    return k


# ------------------------------------------------------------------------------------------ review / editing
def _pos(S, wid):
    for i, w in enumerate(S["words"]):
        if w["id"] == wid:
            return i
    return None


def word(S, wid):
    i = _pos(S, wid)
    return None if i is None else S["words"][i]


def _added_to(S, wid) -> list:
    """Words that a manual edit of `wid` added after it (when one word was corrected into several)."""
    return [w for w in S["words"] if w.get("added_to") == wid]


def _drop_added(S, wid) -> None:
    for w in _added_to(S, wid):
        _drop_added(S, w["id"])
        S["words"].remove(w)


def edit_word(S, wid, text: str) -> None:
    """Correct a word. Several words of text become separate words (each clickable), sharing the
    original word's time span; an empty text deletes the word."""
    w = word(S, wid)
    if w is None:
        return
    parts = str(text or "").split()
    if w.get("added_to") is not None and not parts:  # a word added by an earlier edit: just remove it
        _drop_added(S, wid)
        S["words"].remove(w)
        return
    _drop_added(S, wid)
    if w["original"] is None:
        w["original"] = w["word"]
        w["span"] = (w["start"], w["end"])
    a, b = w.get("span") or (w["start"], w["end"])
    if not parts:
        w["deleted"] = True
    else:
        n, step = len(parts), (b - a) / len(parts)
        w["word"], w["deleted"], w["start"], w["end"] = parts[0], False, a, a + step
        at = _pos(S, wid) + 1
        extra = []
        for k, t in enumerate(parts[1:], 1):
            extra.append({"id": S["next_id"], "word": t, "start": a + k * step, "end": a + (k + 1) * step,
                          "conf": None, "p_error": 0.0, "original": None, "deleted": False, "added_to": wid})
            S["next_id"] += 1
        S["words"][at:at] = extra
    if w["word"] == w["original"] and not w["deleted"] and not _added_to(S, wid):
        w["original"] = None
        w["start"], w["end"] = w.pop("span", (w["start"], w["end"]))


def revert_word(S, wid) -> None:
    """Undo a manual edit. On a word that an edit added, removes just that word."""
    w = word(S, wid)
    if w is None:
        return
    if w.get("added_to") is not None:
        _drop_added(S, wid)
        S["words"].remove(w)
        return
    _drop_added(S, wid)
    if w["original"] is not None:
        w["word"], w["original"] = w["original"], None
        w["start"], w["end"] = w.pop("span", (w["start"], w["end"]))
    w["deleted"] = False


def edited_text(S, wid) -> str:
    """The full correction of a word: the word plus any words its edit added."""
    w = word(S, wid)
    if w is None or w["deleted"]:
        return ""
    return " ".join([w["word"]] + [edited_text(S, x["id"]) for x in _added_to(S, wid)]).strip()


def final_text(S) -> str:
    return " ".join(w["word"] for w in S["words"] if not w["deleted"])


def label(w, thr) -> str | None:
    if w["original"] is not None or w.get("added_to") is not None:
        return "edited"
    if w["p_error"] >= max(thr, 0.7):
        return "likely wrong"
    if w["p_error"] >= thr:
        return "check"
    return None


def highlighted(S, thr, label_fn=None) -> tuple[list, list]:
    """(HighlightedText value, word id for each item; None for the live preview)."""
    label_fn = label_fn or (lambda w: label(w, thr))
    out, ids = [], []
    for w in S["words"]:
        if w["deleted"]:
            continue
        out.append((w["word"] + " ", label_fn(w)))
        ids.append(w["id"])
    if S["partial"]:
        out.append((S["partial"].lower() + " …", "listening…"))
        ids.append(None)
    return out, ids


QUEUE_COLS = ["ref", "time", "type", "heard", "suggestion", "score", "status"]


def word_rows(S, thr, skip=frozenset()) -> list[tuple]:
    """(time, row) for flagged and edited words, for the review queue."""
    rows = []
    for w in S["words"]:
        if w["id"] in skip or w.get("accepted") is not None or w.get("added_to") is not None:
            continue
        if w["p_error"] >= thr or w["original"] is not None:
            st = "deleted" if w["deleted"] else ("edited" if w["original"] is not None else "to check")
            rows.append((w["start"], [f"w{w['id']}", fmt(w["start"]), "flag" if w["p_error"] >= thr else "edit",
                                      w["original"] or w["word"],
                                      "" if w["original"] is None else ("-" if w["deleted"] else edited_text(S, w["id"])),
                                      f"risk {100 * w['p_error']:.0f} %", st]))
    return rows


def queue_rows(S, thr) -> list[list]:
    return [r for _, r in sorted(word_rows(S, thr), key=lambda t: t[0])]


def fmt(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


def stats(S, thr, extra: str = "") -> str:
    vis = [w for w in S["words"] if not w["deleted"]]
    nf = sum(w["p_error"] >= thr for w in vis)
    rtf = S["proc_s"] / max(S["committed"] / SR, 1e-9)
    return (f"**Audio** {fmt(duration(S))} · **words** {len(vis)} · **flagged** {nf} · {extra}"
            f"**edits** {sum(w['original'] is not None for w in S['words'])} · **segments** {S['segments']} · "
            f"real-time factor {rtf:.2f}")


def to_srt(S, max_words=12, max_gap=0.8) -> str:
    lines, cur = [], []
    for w in (w for w in S["words"] if not w["deleted"]):
        if cur and (len(cur) >= max_words or w["start"] - cur[-1]["end"] > max_gap):
            lines.append(cur)
            cur = []
        cur.append(w)
    if cur:
        lines.append(cur)

    def ts(t):
        ms = int(round(t * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    return "\n".join(f"{i}\n{ts(ws[0]['start'])} --> {ts(ws[-1]['end'])}\n{' '.join(w['word'] for w in ws)}\n"
                     for i, ws in enumerate(lines, 1))


def to_dict(S, thr, settings: dict, word_keys=()) -> dict:
    keys = ("word", "start", "end", "conf", "p_error", "original", "deleted") + tuple(word_keys)
    return {"text": final_text(S), "duration_s": round(duration(S), 3), "threshold": thr, "settings": settings,
            "words": [{**{k: w.get(k) for k in keys}, "added_by_edit_of": w.get("added_to")} for w in S["words"]]}


def to_json(S, thr, settings: dict) -> str:
    return json.dumps(to_dict(S, thr, settings), indent=2, default=float)
