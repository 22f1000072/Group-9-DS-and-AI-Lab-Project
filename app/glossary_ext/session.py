"""Glossary additions to the shared session (novelty). Uses core/session.py unchanged:
the same segmentation, transcription and editing; this module only adds what the glossary needs.

  * transcript A (standard decoding, the working copy) and transcript B (glossary-boosted decoding)
  * suggestions where they disagree on a glossary term (strong = passed the audio check, weak = did not)
  * accept / reject / undo of a suggestion, per-term glossary status, extra queue rows and export fields
The glossary is entered per recording and never stored.
"""
from __future__ import annotations

import difflib
import json

import numpy as np

from core import session as ss
from core.bridge import glossary_parts


def new_session() -> dict:
    S = ss.new_session()
    S.update({"suggestions": [], "glossary": [], "terms": [],
              "standard": [],   # transcript A as decoded (no glossary), never edited
              "boosted": []})   # transcript B: {"id", "word", "start", "end", "diff"}
    return S


def on_segment(S: dict, seg: dict) -> None:
    """Hook for core.session.commit(): store A and B for this segment and its suggestions (global times)."""
    tr, own, ids, off, lo, hi = seg["tr"], seg["own"], seg["ids"], seg["off"], seg["lo"], seg["hi"]
    for w, i in zip(tr.words, ids):
        if i is not None:
            x = ss.word(S, i)
            x["glossary"], x["accepted"] = w.glossary, None
    S["standard"] += [{"word": w.word, "start": round(w.start + off, 3), "end": round(w.end + off, 3)}
                      for w, keep in zip(tr.words, own) if keep]
    bw = tr.boosted if S["terms"] else []
    diff = set()
    sm = difflib.SequenceMatcher(a=[w.word for w in tr.words], b=[w["word"] for w in bw], autojunk=False)
    for tag, _, _, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            diff.update(range(j1, j2))
    bids = []
    for j, w in enumerate(bw):
        if not (lo <= (w["start"] + w["end"]) / 2 < hi):
            bids.append(None)
            continue
        bids.append(len(S["boosted"]))
        S["boosted"].append({"id": len(S["boosted"]), "word": w["word"], "start": round(w["start"] + off, 3),
                             "end": round(w["end"] + off, 3), "diff": j in diff})
    for s, strength in [(x, "strong") for x in tr.suggestions] + [(x, "weak") for x in tr.weak_suggestions]:
        span = own[s["std_start"]:s["std_end"]]
        mid = (s["start"] + s["end"]) / 2
        if (span and not all(span)) or not (lo <= mid < hi):
            continue  # belongs to the neighbouring segment
        S["suggestions"].append({
            "id": len(S["suggestions"]), "strength": strength,
            "b_ids": [i for i in bids[s["bst_start"]:s["bst_end"]] if i is not None],
            "word_ids": ids[s["std_start"]:s["std_end"]],
            "after_id": next((i for i in reversed(ids[:s["std_start"]]) if i is not None), seg["prev_last"]),
            "standard": s["standard"], "suggested": s["suggested"], "terms": s["terms"],
            "kind": s.get("kind", "diff"), "dist": s.get("dist", 0.0),
            "words": [{**w, "start": round(w["start"] + off, 3), "end": round(w["end"] + off, 3)} for w in s["words"]],
            "start": round(s["start"] + off, 3), "end": round(s["end"] + off, 3), "support": s["support"],
            "status": "pending", "replaced": None})


def process(S, A, thr, final=False, max_segments=1) -> int:
    return ss.process(S, A, thr, final, max_segments, transcribe_kw={"glossary": S["terms"] or None},
                      on_segment=on_segment)


# ------------------------------------------------------------------------------------------ suggestions
def pending_of(S) -> dict:
    """word id -> pending suggestion id (strong suggestions only: weak ones are shown in transcript B)."""
    return {wid: s["id"] for s in S["suggestions"] if s["status"] == "pending" and s.get("strength") != "weak"
            for wid in s["word_ids"]}


def accept(S, sid) -> None:
    s = S["suggestions"][sid]
    if s["status"] != "pending":
        return
    ids = set(s["word_ids"])
    for w in S["words"]:  # words added by manual edits of the replaced words go too
        if w.get("added_to") in ids:
            ids.add(w["id"])
    pos = [p for p in (ss._pos(S, i) for i in ids) if p is not None]
    if pos:
        at = min(pos)
    else:
        a = ss._pos(S, s["after_id"]) if s["after_id"] is not None else -1
        at = (a if a is not None else -1) + 1
    s["replaced"] = [S["words"][p] for p in sorted(pos)]
    for p in sorted(pos, reverse=True):
        del S["words"][p]
    new = []
    for w in s["words"]:
        new.append({"id": S["next_id"], "word": w["word"], "start": w["start"], "end": w["end"], "conf": None,
                    "p_error": 0.0, "glossary": True, "original": None, "deleted": False, "accepted": sid})
        S["next_id"] += 1
    S["words"][at:at] = new
    s["status"], s["new_ids"] = "accepted", [w["id"] for w in new]


def reject(S, sid) -> None:
    if S["suggestions"][sid]["status"] == "pending":
        S["suggestions"][sid]["status"] = "rejected"


def undo(S, sid) -> None:
    """Put an accepted / rejected suggestion back to pending (restores the standard words)."""
    s = S["suggestions"][sid]
    if s["status"] == "accepted":
        pos = [p for p in (ss._pos(S, i) for i in s.get("new_ids", [])) if p is not None]
        at = min(pos) if pos else len(S["words"])
        for p in sorted(pos, reverse=True):
            del S["words"][p]
        S["words"][at:at] = s["replaced"] or []
    s["status"], s["replaced"] = "pending", None


# ------------------------------------------------------------------------------------------ views
def label(w, thr, pend) -> str | None:
    base = ss.label(w, thr)
    if base == "edited":
        return base
    if w.get("accepted") is not None:
        return "glossary accepted"
    if w["id"] in pend:
        return "glossary suggestion"
    if base:
        return base
    return "glossary term" if w.get("glossary") else None


def highlighted(S, thr):
    pend = pending_of(S)
    return ss.highlighted(S, thr, lambda w: label(w, thr, pend))


def boosted_highlighted(S) -> tuple[list, list]:
    """Transcript B as (HighlightedText value, boosted-word id per item)."""
    sug = {b: s for s in S["suggestions"] for b in s.get("b_ids", [])}
    out, ids = [], []
    for w in S["boosted"]:
        s = sug.get(w["id"])
        if s is not None:
            lab = {"accepted": "glossary accepted", "rejected": "rejected"}.get(
                s["status"], "weak suggestion" if s.get("strength") == "weak" else "glossary suggestion")
        else:
            lab = "differs" if w["diff"] else None
        out.append((w["word"] + " ", lab))
        ids.append(w["id"])
    return out, ids


def suggestion_of_boosted(S, bid):
    return next((s for s in S["suggestions"] if bid in s.get("b_ids", [])), None)


def glossary_status(S) -> list[dict]:
    """For every term: where transcript A already has it, the suggestions made for it, and words of the term that
    transcript B heard without completing the term."""
    G, _ = glossary_parts()
    a = [w["word"] for w in S["standard"]]
    b = [w["word"] for w in S["boosted"]]
    out = []
    for t in S["terms"]:
        n = len(t.words)
        found = [S["standard"][k]["start"] for k in G.term_in(a, t)]
        sugg = [s for s in S["suggestions"] if t.text in s["terms"]]
        covered = {i for k in G.term_in(b, t) for i in range(k, k + n)}
        spans = [(x["start"] - 0.05, x["end"] + 0.05) for x in sugg]
        part = [(S["boosted"][i]["start"], S["boosted"][i]["word"]) for i, w in enumerate(b)
                if w in t.words and i not in covered and (w in t.boost or n == 1)
                and not any(x <= S["boosted"][i]["start"] <= y for x, y in spans)]
        out.append({"term": t.text, "in_standard": found, "suggestions": sugg, "partial": part})
    return out


def glossary_status_md(S) -> str:
    if not S or not S["terms"]:
        return "No glossary."
    G, _ = glossary_parts()
    lines = []
    for g in glossary_status(S):
        bits = []
        if g["in_standard"]:
            bits.append("✅ already in the standard transcript at " + ", ".join(ss.fmt(x) for x in g["in_standard"]))
        for s in g["suggestions"]:
            if s.get("strength") == "weak":
                bits.append(f"🟦 weak suggestion at {ss.fmt(s['start'])}: {s['standard'] or '(nothing)'} → {s['suggested']} "
                            f"(audio check {s['support']:+.1f}, limit −{G.DEFAULT_MAX_COST:g}) · {s['status']}")
            else:
                how = " (close spelling)" if s.get("kind") == "near" else ""
                bits.append(f"🔵 suggestion{how} at {ss.fmt(s['start'])}: {s['standard'] or '(nothing)'} → "
                            f"{s['suggested']} · {s['status']}")
        if g["partial"]:
            bits.append("◐ partly heard in B (not the full term): " +
                        ", ".join(f"{w} at {ss.fmt(x)}" for x, w in g["partial"][:5]))
        if not bits:
            bits.append("⚪ not heard")
        lines.append(f"**{g['term']}**: " + " · ".join(bits))
    return "\n\n".join(lines)


def queue_rows(S, thr) -> list[list]:
    """Review queue: strong glossary suggestions + flagged / edited words, in time order."""
    rows = []
    for s in S["suggestions"]:
        if s.get("strength") == "weak" and s["status"] == "pending":
            continue  # weak candidates are shown in transcript B and the glossary status, not in the queue
        sup = s["support"]
        rows.append((s["start"], [f"s{s['id']}", ss.fmt(s["start"]), "glossary", s["standard"] or "(nothing)",
                                  s["suggested"], f"audio {sup:+.1f}" if isinstance(sup, (int, float)) and np.isfinite(sup) else "",
                                  s["status"]]))
    rows += ss.word_rows(S, thr, skip=set(pending_of(S)))
    return [r for _, r in sorted(rows, key=lambda t: t[0])]


def stats(S, thr) -> str:
    np_ = sum(s["status"] == "pending" and s.get("strength") != "weak" for s in S["suggestions"])
    nw = sum(s["status"] == "pending" and s.get("strength") == "weak" for s in S["suggestions"])
    return ss.stats(S, thr, f"**glossary suggestions** {np_} to review · {nw} weak · ")


def to_json(S, thr, settings: dict) -> str:
    d = ss.to_dict(S, thr, settings, word_keys=("glossary", "accepted"))
    d.update({"glossary": S["glossary"],
              "standard_transcript": " ".join(w["word"] for w in S["standard"]),
              "boosted_transcript": " ".join(w["word"] for w in S["boosted"]),
              "glossary_status": [{**g, "suggestions": [s["id"] for s in g["suggestions"]]} for g in glossary_status(S)],
              "glossary_suggestions": [{k: v for k, v in s.items() if k != "replaced"} for s in S["suggestions"]]})
    return json.dumps(d, indent=2, default=float)
