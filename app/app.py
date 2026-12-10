"""Final app (Milestone 6): noise-robust transcription assistant + interview glossary v2 + optional LLM correction.

Pipeline per finished segment (live microphone or uploaded file):
  audio -> wav2vec 2.0 (B960_rev, from Hugging Face) -> letter probabilities -> beam search + 3-gram LM -> words
        -> word-error detector (flags + replay windows)
        -> glossary v2 (terms entered BEFORE recording): boosted decode + audio check, written INTO the transcript
           in "apply" mode (undo turns a change back into a suggestion); optional aggressive spotting
        -> optional LLM step (OpenRouter free model or Claude API): flagged words + beam alternatives + glossary;
           fixes shown in purple, undoable
Without a glossary and without the LLM the transcript is exactly the project's standard system.

    python app/app.py          # http://127.0.0.1:7862  (from the repository root)
"""
import sys
from pathlib import Path

import gradio as gr
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (HERE, REPO / "novelty" / "interview_glossary_v2"):
    sys.path.insert(0, str(p))
from core import session as ss  # noqa: E402  (segments, history, export)
from core import ui  # noqa: E402
from glossary_ext import session as gs  # noqa: E402
import app_session as s3  # noqa: E402
from assistant_v2 import GlossaryAssistantV2  # noqa: E402
import llm_correct as L  # noqa: E402

A = GlossaryAssistantV2(**ui.model_kwargs())
C = L.LLMCorrector()
COLORS = {**ui.COLORS, "glossary applied": "#b6e3b6", "glossary suggestion": "#9cc3f5", "glossary term": "#d9c8f5",
          "LLM fix": "#cfa9f2", "LLM suggestion": "#ecdcfb"}
COLORS_B = {"glossary suggestion": "#9cc3f5", "weak suggestion": "#d6e6fb", "glossary accepted": "#b6e3b6",
            "rejected": "#dddddd", "differs": "#f3ecc8"}
MODES = {"Apply: write glossary terms into the transcript": "apply", "Suggest only (review each one)": "suggest"}


def _setup(S, gloss):
    S["terms"] = A.parse_glossary(gloss)[0] if (gloss or "").strip() else []
    S["glossary"] = [t.text for t in S["terms"]]


def _new(mode, spot, llm, gloss, source):
    S = s3.new_session(MODES.get(mode, "apply"), spot, llm and C.enabled)
    S["source"] = source
    _setup(S, gloss)
    return S


def views(S, thr):
    if S is None:
        return [], [], pd.DataFrame(columns=ss.QUEUE_COLS), "", "", [], [], "", ""
    hl, ids = s3.highlighted(S, thr)
    hb, bids = gs.boosted_highlighted(S) if S["terms"] else ([("(no glossary)", None)], [None])
    return (hl, ids, pd.DataFrame(s3.queue_rows(S, thr), columns=ss.QUEUE_COLS), ss.final_text(S), s3.stats(S, thr),
            hb, bids, "#### Glossary status (this recording)\n" + s3.glossary_status_md(S), S.get("llm_status", ""))


def glossary_info(text):
    if not (text or "").strip():
        return "No glossary: standard transcription."
    terms, warn = A.parse_glossary(text)
    parts = []
    for t in terms:
        new = [w for w in t.words if w not in A.unigram_logp]
        parts.append(f"`{t.text}`" + (f" (new to the LM: {', '.join(new)})" if new else ""))
    msg = f"**{len(terms)}/20 terms ready:** " + ", ".join(parts)
    return msg + ("\n\n" + "\n".join(f"⚠ {w}" for w in warn) if warn else "")


def _step(S, thr, final=False):
    s3.send_llm(S, C, thr, force=final)
    s3.collect_llm(S, C, timeout=60.0 if final else 0.0)


# ------------------------------------------------------------------------------------------ live / upload
def live_start(gloss, mode, spot, llm):
    return _new(mode, spot, llm, gloss, "microphone"), None, "Recording… finished sentences appear after each pause."


def live_chunk(chunk, S, gloss, mode, spot, llm, thr):
    if S is None:
        S = _new(mode, spot, llm, gloss, "microphone")
    ui.add_chunk(S, chunk)
    if S["committed"] == 0:  # settings can still change until the first segment is transcribed
        _setup(S, gloss)
    s3.process(S, A, thr, final=S["stopped"], max_segments=4 if S["stopped"] else 1)
    _step(S, thr)
    return (S,) + views(S, thr)


def live_stop(S, thr):
    if S is None:
        return (S,) + views(S, thr) + ("",)
    S["stopped"] = True
    s3.process(S, A, thr, final=True, max_segments=1000)
    _step(S, thr, final=True)
    return (S,) + views(S, thr) + ("Recording finished. Click any word to replay and edit it.",)


def upload_run(path, gloss, mode, spot, llm, thr):
    x = ui.load_upload(path)
    S = _new(mode, spot, llm, gloss, Path(path).name)
    ss.append_audio(S, x)
    while s3.process(S, A, thr, final=False, max_segments=1):
        _step(S, thr)
        yield (S,) + views(S, thr) + (f"Transcribing… {ss.fmt(S['committed'] / ss.SR)} of {ss.fmt(ss.duration(S))}",)
    s3.process(S, A, thr, final=True, max_segments=1000)
    if S["llm"]:
        yield (S,) + views(S, thr) + ("Transcript ready; waiting for the LLM…",)
    _step(S, thr, final=True)
    yield (S,) + views(S, thr) + ("Done. Click any word to replay and edit it.",)


# ------------------------------------------------------------------------------------------ review
def _select_sugg(S, sid):
    s = S["suggestions"][sid]
    a, b = max(s["start"] - ss.REPLAY_S, 0), min(s["end"] + ss.REPLAY_S, ss.duration(S))
    what = s3.kind_name(s)
    st = "applied automatically (Revert / undo removes it)" if s.get("auto") and s["status"] == "accepted" else s["status"]
    extra = ""
    if s.get("kind") == "llm":
        extra = f" · LLM source: {s.get('source')}" + (" (outside the alternatives: check it)" if s.get("source") == "free" else "")
    elif s.get("strength") == "weak":
        extra = " · ⚠ weak: failed the audio check; accept only if the replay clearly says it"
    if s.get("n_parts", 1) > 1:
        extra += (f" · word {s['part']} of {s['n_parts']} of **{s['group_text'][1]}** (Accept / Reject / Undo act on "
                  "this word only; click the whole-term row in the queue to act on all its words)")
    info = (f"**{what}** at {ss.fmt(s['start'])}: model wrote **{s['standard'] or '(nothing)'}** → "
            f"**{s['suggested'] or '(delete)'}** · {st}{extra} · playing {ss.fmt(a)}–{ss.fmt(b)}.")
    return {"kind": "sugg", "id": sid}, s["suggested"], ui.clip(S, a, b), info


def _select_group(S, gid):
    parts = s3.group_parts(S, gid)
    t0, t1 = min(p["start"] for p in parts), max(p["end"] for p in parts)
    a, b = max(t0 - ss.REPLAY_S, 0), min(t1 + ss.REPLAY_S, ss.duration(S))
    std, sug = parts[0]["group_text"]
    words = " · ".join(f"{p['standard'] or '(nothing)'} → {p['suggested'] or '(delete)'} ({s3._status(p)})" for p in parts)
    info = (f"**Whole term** {sug} at {ss.fmt(t0)}: model wrote **{std}** · {s3.group_status(S, gid)} · words: {words}"
            f" · playing {ss.fmt(a)}–{ss.fmt(b)}. Accept / Reject / Undo act on **all** its words.")
    return {"kind": "group", "id": gid}, sug, ui.clip(S, a, b), info


def _sugg_of_word(S, w):
    if w.get("accepted") is not None:
        return w["accepted"]
    return gs.pending_of(S).get(w["id"])


def select_word(S, ids, evt: gr.SelectData):
    if S is None:
        return ui.NOTHING
    wid = ui.clicked(evt, ids)
    if wid is None:
        return None, gr.update(), None, "Still listening: this part is not transcribed yet."
    w = ss.word(S, wid)
    sid = _sugg_of_word(S, w)
    return _select_sugg(S, sid) if sid is not None else ui.word_selection(S, w)


def select_boost(S, bids, evt: gr.SelectData):
    if S is None:
        return ui.NOTHING
    bid = ui.clicked(evt, bids)
    if bid is None:
        return ui.NOTHING
    s = gs.suggestion_of_boosted(S, bid)
    if s is not None:
        return _select_group(S, s["group"]) if s.get("n_parts", 1) > 1 else _select_sugg(S, s["id"])
    w = S["boosted"][bid]
    a, b = max(w["start"] - ss.REPLAY_S, 0), min(w["end"] + ss.REPLAY_S, ss.duration(S))
    return None, gr.update(), ui.clip(S, a, b), f"Boosted decode: **{w['word']}** · playing {ss.fmt(a)}–{ss.fmt(b)}."


def select_row(S, q, evt: gr.SelectData):
    ref = ui.queue_ref(q, evt) if S is not None else None
    if not ref:
        return ui.NOTHING
    if ref.startswith("g"):
        return _select_group(S, int(ref[1:]))
    if ref.startswith("s"):
        return _select_sugg(S, int(ref[1:]))
    w = ss.word(S, int(ref[1:]))
    return ui.word_selection(S, w) if w else (None, gr.update(), None, "That word is no longer in the transcript.")


def _act(S, sel, thr, fn, need):
    if need == "sugg" and sel and sel.get("kind") == "group":
        need = "group"
    if S is None or not sel or sel.get("kind") != need:
        # not an error: show a short hint and leave everything as it is
        if S is None:
            msg = "Transcribe a recording first."
        elif not sel:
            msg = "Click a word in the transcript or a row in the review queue first."
        elif need in ("sugg", "group"):
            msg = ("This word has no glossary / LLM suggestion to accept or reject. To correct it, type the right "
                   "word in the box and press Replace (or press Delete).")
        else:
            msg = "Click a word in the transcript first."
        gr.Info(msg)
        return (S,) + views(S, thr)
    fn()
    return (S,) + views(S, thr)


def _edit_target(S, sel):
    """The word id a typed correction applies to, when a glossary / LLM change is selected:
    an applied change -> its (first) new word; a pending or rejected one -> it is rejected, then the model's word."""
    parts = s3.group_parts(S, sel["id"]) if sel["kind"] == "group" else [S["suggestions"][sel["id"]]]
    for p in parts:
        if p["status"] == "accepted":
            ids = [i for i in p.get("new_ids", []) if ss.word(S, i) is not None]
            if ids:
                return ids[0]
    for p in parts:
        if p["status"] == "pending":
            s3.reject(S, p["id"])
        ids = [i for i in p["word_ids"] if ss.word(S, i) is not None]
        if ids:
            return ids[0]
    return None


def do_replace(S, sel, text, thr):
    if S is not None and sel and sel.get("kind") in ("sugg", "group"):
        # whole term selected: the typed text replaces all its words (first word gets the text, the others are removed)
        subs = ([{"kind": "sugg", "id": p["id"]} for p in s3.group_parts(S, sel["id"])] if sel["kind"] == "group"
                else [sel])
        targets = [w for w in (_edit_target(S, x) for x in subs) if w is not None]
        if not targets:
            gr.Info("This change has no word to edit; click a word in the transcript instead.")
        for k, wid in enumerate(targets):
            ss.edit_word(S, wid, text if k == 0 else "")
        return (S,) + views(S, thr)
    return _act(S, sel, thr, lambda: ss.edit_word(S, sel["id"], text), "word")


def do_delete(S, sel, thr):
    return do_replace(S, sel, "", thr)


def do_revert(S, sel, thr):
    if sel and sel.get("kind") == "group":
        return _act(S, sel, thr, lambda: s3.undo_group(S, sel["id"]), "sugg")
    if sel and sel.get("kind") == "sugg":
        return _act(S, sel, thr, lambda: s3.undo(S, sel["id"]), "sugg")
    return _act(S, sel, thr, lambda: ss.revert_word(S, sel["id"]), "word")


def do_accept(S, sel, thr):
    if sel and sel.get("kind") == "group":
        return _act(S, sel, thr, lambda: s3.accept_group(S, sel["id"]), "sugg")
    def fn():
        if S["suggestions"][sel["id"]]["status"] == "rejected":
            S["suggestions"][sel["id"]]["status"] = "pending"
        s3.accept(S, sel["id"])
    return _act(S, sel, thr, fn, "sugg")


def do_reject(S, sel, thr):
    if sel and sel.get("kind") == "group":
        return _act(S, sel, thr, lambda: s3.reject_group(S, sel["id"]), "sugg")
    return _act(S, sel, thr, lambda: s3.reject(S, sel["id"]), "sugg")


def rethreshold(S, thr):
    hl, ids, q, _, st, *_ = views(S, thr)
    return hl, ids, q, st


def export(S, thr):
    extra = {}
    if S and S["terms"]:
        extra = {"transcript_standard_no_glossary.txt": " ".join(w["word"] for w in S["standard"]) + "\n"}
    settings = {**A.settings, "llm": C.describe()}
    return ui.export_files(S, extra, s3.to_json(S, thr, settings) if S else "")


# ------------------------------------------------------------------------------------------ layout
with gr.Blocks(title="Transcription assistant (final)") as demo:
    gr.Markdown("# Noise-robust transcription assistant · interview glossary · optional LLM\n"
                "1. Type the **names, places and terms** you expect (before you start). 2. Record or upload. "
                "Glossary terms the audio supports go **into the transcript** (green); risky words are highlighted "
                "(red / amber); LLM fixes are purple. Click any word to replay it (±1 s) and correct it.")
    S, ids, bids, sel = gr.State(None), gr.State([]), gr.State([]), gr.State(None)
    with gr.Row():
        with gr.Column(scale=1, min_width=330):
            gloss = gr.Textbox(label="Glossary for this interview (optional, max 20): one per line", lines=5,
                               placeholder="Gulshan Kumar\nNeeladri Road\nEPFO")
            gloss_md = gr.Markdown("No glossary: standard transcription.", elem_classes="legend-note")
            mode = gr.Radio(list(MODES), value=list(MODES)[0], label="Glossary mode")
            spot = gr.Checkbox(value=False, label="Aggressive name spotting (experimental: finds more names, a few more wrong ones)")
            llm = gr.Checkbox(value=C.enabled, interactive=C.enabled, label="LLM correction of flagged words",
                              info=C.describe())
            thr = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Flag sensitivity (risk threshold)",
                            info="Lower = more words highlighted (and sent to the LLM).")
            with gr.Tabs():
                with gr.Tab("🎙 Live"):
                    mic = gr.Audio(sources=["microphone"], streaming=True, type="numpy", label="Microphone")
                with gr.Tab("📁 Upload"):
                    up = gr.Audio(sources=["upload"], type="filepath", label="Audio file (wav, flac, mp3, …)")
                    run = gr.Button("Transcribe", variant="primary")
                    ui.examples(up, ". Try the glossary: Talmash, Lady Vavasour, Aniruddha")
            status = gr.Markdown()
            llm_md = gr.Markdown()
            stats = gr.Markdown()
        with gr.Column(scale=2):
            hl = gr.HighlightedText(label="Transcript (working copy): click a word to replay / edit / undo",
                                    color_map=COLORS, show_legend=True, combine_adjacent=False)
            info = gr.Markdown()
            replay = gr.Audio(label="Replay", autoplay=True, interactive=False)
            with gr.Row():
                edit = gr.Textbox(label="Correction for the selected word", scale=3)
                b_rep = gr.Button("Replace", scale=1)
                b_del = gr.Button("Delete", scale=1)
                b_rev = gr.Button("Revert / undo", scale=1)
            with gr.Accordion("Glossary details: status per term and the boosted decode", open=False):
                gstat = gr.Markdown("No glossary.")
                hl_b = gr.HighlightedText(label="Glossary-boosted decode (for comparison)", color_map=COLORS_B,
                                          show_legend=True, combine_adjacent=False)
    with gr.Row():
        with gr.Column(scale=3):
            queue = gr.Dataframe(headers=ss.QUEUE_COLS, label="Review queue: glossary / LLM changes and flagged words. "
                                 "Click a row to replay and select it: a 'whole term' row selects all its words, "
                                 "a '└ word' row only that word", interactive=False, wrap=True)
            with gr.Row():
                b_acc = gr.Button("✔ Accept selected (word or whole term)", variant="primary")
                b_rej = gr.Button("✘ Reject selected")
        with gr.Column(scale=2):
            final = gr.Textbox(label="Final transcript", lines=8, interactive=False)
            b_exp = gr.Button("Export TXT / SRT / JSON (+ recording)")
            files = gr.File(label="Downloads", file_count="multiple")

    out = [S, hl, ids, queue, final, stats, hl_b, bids, gstat, llm_md]
    gloss.change(glossary_info, [gloss], [gloss_md])
    mic.start_recording(live_start, [gloss, mode, spot, llm], [S, sel, status])
    mic.stream(live_chunk, [mic, S, gloss, mode, spot, llm, thr], out, stream_every=1.0, time_limit=3 * 3600,
               concurrency_limit=4)
    mic.stop_recording(live_stop, [S, thr], out + [status])
    run.click(upload_run, [up, gloss, mode, spot, llm, thr], out + [status])
    hl.select(select_word, [S, ids], [sel, edit, replay, info])
    hl_b.select(select_boost, [S, bids], [sel, edit, replay, info])
    queue.select(select_row, [S, queue], [sel, edit, replay, info])
    b_rep.click(do_replace, [S, sel, edit, thr], out)
    edit.submit(do_replace, [S, sel, edit, thr], out)
    b_del.click(do_delete, [S, sel, thr], out)
    b_rev.click(do_revert, [S, sel, thr], out)
    b_acc.click(do_accept, [S, sel, thr], out)
    b_rej.click(do_reject, [S, sel, thr], out)
    thr.release(rethreshold, [S, thr], [hl, ids, queue, stats])
    b_exp.click(export, [S, thr], [files])

if __name__ == "__main__":
    ui.launch(demo, 7862)
