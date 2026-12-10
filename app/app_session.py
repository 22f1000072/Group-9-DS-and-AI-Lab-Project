"""Session logic of the final app (glossary v2 + optional LLM). No UI code.

Built on the shared session (core/session.py) and the glossary session (glossary_ext/session.py), which are imported
and not changed. Adds:
  * mode "apply": glossary suggestions that pass the audio check are written into the transcript at once (each can be
    undone, which turns it back into a suggestion); mode "suggest": v1 behaviour (nothing changes until accepted)
  * aggressive spotting switch (experimental)
  * optional LLM step: flagged words of finished segments (+ their n-best alternatives and the glossary) are sent in
    the background; the replies become "LLM" suggestions (applied by themselves only when they choose a glossary term)
  * word-wise review: a glossary suggestion that changes several words (GOSHEN COME -> GULSHAN KUMAR) is split into one
    part per changed word, so each word can be accepted / rejected / undone on its own; the whole term keeps a group
    row to accept or reject all its parts at once
"""
from __future__ import annotations

import difflib
import json
from concurrent.futures import ThreadPoolExecutor, wait as _wait

from core import session as ss
from glossary_ext import session as gs

EXEC = ThreadPoolExecutor(max_workers=2)
LLM_SEGMENTS_PER_CALL = 3     # live / upload: send when this many finished segments with flags are waiting


def new_session(mode="apply", spot=False, llm=False) -> dict:
    S = gs.new_session()
    S.update({"mode": mode, "spot": bool(spot), "llm": bool(llm), "llm_queue": [], "llm_jobs": [],
              "llm_sent": 0, "llm_fixes": 0, "llm_status": ""})
    return S


def split_parts(S: dict, s: dict) -> None:
    """Split a multi-word suggestion into word-level parts (in place: the suggestion becomes part 1, the other parts
    are appended). Words that stay the same are not parts; replacements of equal length are paired word by word;
    anything else (e.g. one word -> two words) stays one part."""
    ids = list(s["word_ids"])
    a = s["standard"].split()
    new = s["words"]
    if len(a) != len(ids) or len(a) + len(new) < 3:
        return
    parts = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=[w["word"] for w in new], autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and i2 - i1 == j2 - j1:
            parts += [(i1 + k, i1 + k + 1, j1 + k, j1 + k + 1) for k in range(i2 - i1)]
        else:
            parts.append((i1, i2, j1, j2))
    if len(parts) < 2:
        return
    gid, full = s["id"], dict(s)
    s["group"], s["group_text"] = gid, (full["standard"], full["suggested"])
    for k, (i1, i2, j1, j2) in enumerate(parts):
        p = s if k == 0 else {**full, "id": len(S["suggestions"]), "b_ids": []}
        ws = [ss.word(S, i) for i in ids[i1:i2]]
        times = [(w["start"], w["end"]) for w in ws if w] + [(w["start"], w["end"]) for w in new[j1:j2]]
        p.update({"group": gid, "group_text": (full["standard"], full["suggested"]), "part": k + 1,
                  "n_parts": len(parts), "word_ids": ids[i1:i2], "words": new[j1:j2],
                  "standard": " ".join(a[i1:i2]), "suggested": " ".join(w["word"] for w in new[j1:j2]),
                  "after_id": ids[i1 - 1] if i1 > 0 else full["after_id"],
                  "start": min(t for t, _ in times) if times else full["start"],
                  "end": max(t for _, t in times) if times else full["end"]})
        if k:
            S["suggestions"].append(p)


def group_parts(S, gid) -> list[dict]:
    return [s for s in S["suggestions"] if s.get("group") == gid] or [S["suggestions"][gid]]


def accept(S, sid) -> None:
    """gs.accept, but an insertion whose anchor word was itself replaced by another accepted part is placed after that
    part's new words (not at the start of the transcript)."""
    s = S["suggestions"][sid]
    aid = s.get("after_id")
    if not s["word_ids"] and aid is not None and ss.word(S, aid) is None:
        for o in S["suggestions"]:
            if aid in o["word_ids"] and o["status"] == "accepted" and o.get("new_ids"):
                s["after_id"] = o["new_ids"][-1]
                break
    gs.accept(S, sid)


def undo(S, sid) -> None:
    gs.undo(S, sid)


def reject(S, sid) -> None:
    if S["suggestions"][sid]["status"] == "accepted":
        gs.undo(S, sid)
    gs.reject(S, sid)


def accept_group(S, gid) -> None:
    for p in group_parts(S, gid):
        if p["status"] != "accepted":
            if p["status"] == "rejected":
                p["status"] = "pending"
            accept(S, p["id"])


def reject_group(S, gid) -> None:
    for p in reversed(group_parts(S, gid)):
        reject(S, p["id"])


def undo_group(S, gid) -> None:
    for p in reversed(group_parts(S, gid)):
        undo(S, p["id"])


def on_segment(S: dict, seg: dict) -> None:
    n0 = len(S["suggestions"])
    gs.on_segment(S, seg)
    for w, i in zip(seg["tr"].words, seg["ids"]):
        if i is not None and ss.word(S, i) is not None:
            ss.word(S, i)["alts"] = list(getattr(w, "alts", []) or [])
    for s in list(S["suggestions"][n0:]):
        if s.get("strength") == "strong":
            split_parts(S, s)
    if S["mode"] == "apply":
        for s in S["suggestions"][n0:]:
            if s.get("strength") == "strong" and s["status"] == "pending":
                accept(S, s["id"])
                s["auto"] = True
    if S["llm"]:
        S["llm_queue"].append([i for i in seg["ids"] if i is not None])


def process(S, A, thr, final=False, max_segments=1) -> int:
    return ss.process(S, A, thr, final, max_segments,
                      transcribe_kw={"glossary": S["terms"] or None, "spot": True if S["spot"] else None},
                      on_segment=on_segment)


# ------------------------------------------------------------------------------------------ LLM step
def send_llm(S, C, thr, force=False) -> None:
    """Send the waiting segments' flagged words to the LLM in the background (one request)."""
    if not S["llm"] or C is None or not C.enabled or not S["llm_queue"]:
        return
    if len(S["llm_queue"]) < LLM_SEGMENTS_PER_CALL and not force:
        return
    segs, maps = [], {}
    for ids in S["llm_queue"]:
        ws = [w for w in (ss.word(S, i) for i in ids) if w is not None and not w["deleted"]]
        flags = {k: {"alts": w.get("alts", []), "risk": float(w["p_error"]), "spotted": []}
                 for k, w in enumerate(ws) if w["p_error"] >= thr and w["original"] is None and w.get("accepted") is None}
        if flags:
            sid = len(maps)
            maps[sid] = [w["id"] for w in ws]
            segs.append({"id": sid, "words": [w["word"] for w in ws], "flags": flags})
    S["llm_queue"] = []
    if segs:
        S["llm_jobs"].append((EXEC.submit(C.correct, segs, list(S["glossary"])), maps))
        S["llm_sent"] += 1
        S["llm_status"] = f"LLM: request {S['llm_sent']} sent ({sum(len(s['flags']) for s in segs)} flagged words)…"


def collect_llm(S, C, timeout: float = 0.0) -> None:
    """Turn finished LLM replies into suggestions (applied at once in apply mode, except 'free' ones)."""
    if not S.get("llm_jobs"):
        return
    if timeout:
        _wait([f for f, _ in S["llm_jobs"]], timeout=timeout)
    left = []
    for fut, maps in S["llm_jobs"]:
        if not fut.done():
            left.append((fut, maps))
            continue
        try:
            fixes = fut.result()
        except Exception as e:  # never break the transcript because of the LLM
            S["llm_status"] = f"LLM failed: {type(e).__name__}"
            continue
        for f in fixes:
            ids = maps.get(f["seg"])
            if not ids or f["i"] >= len(ids):
                continue
            w = ss.word(S, ids[f["i"]])
            if w is None or w["deleted"] or w["word"] != f["old"] or w["original"] is not None:
                continue  # the reviewer changed it meanwhile
            sid = len(S["suggestions"])
            tw = f["new"].split()
            step = (w["end"] - w["start"]) / max(len(tw), 1)
            pos = ss._pos(S, w["id"])
            S["suggestions"].append({
                "id": sid, "strength": "strong", "b_ids": [], "word_ids": [w["id"]],
                "after_id": S["words"][pos - 1]["id"] if pos else None,
                "standard": w["word"], "suggested": f["new"], "terms": [], "kind": "llm", "source": f["source"],
                "dist": 0.0, "words": [{"word": t, "start": round(w["start"] + k * step, 3),
                                        "end": round(w["start"] + (k + 1) * step, 3)} for k, t in enumerate(tw)],
                "start": w["start"], "end": w["end"], "support": float("nan"), "status": "pending", "replaced": None})
            S["llm_fixes"] += 1
            # only LLM fixes that choose a glossary term are applied by themselves (17 / 17 right on dev + test clips);
            # other LLM fixes were as often wrong as right (llm_eval.py), so they wait for the reviewer
            if S["mode"] == "apply" and f["source"] == "glossary":
                gs.accept(S, sid)
                S["suggestions"][sid]["auto"] = True
        S["llm_status"] = f"LLM: {S['llm_fixes']} fixes so far · {C.status if C else ''}"
    S["llm_jobs"] = left
    if left:
        S["llm_status"] = f"LLM: waiting for {len(left)} reply(ies)… · {S['llm_fixes']} fixes so far"


# ------------------------------------------------------------------------------------------ views
def label(S, w, thr, pend) -> str | None:
    base = ss.label(w, thr)
    if base == "edited":
        return base
    acc = w.get("accepted")
    if acc is not None:
        s = S["suggestions"][acc]
        return "LLM fix" if s.get("kind") == "llm" else "glossary applied"
    if w["id"] in pend:
        s = S["suggestions"][pend[w["id"]]]
        return "LLM suggestion" if s.get("kind") == "llm" else "glossary suggestion"
    if base:
        return base
    return "glossary term" if w.get("glossary") else None


def highlighted(S, thr):
    pend = gs.pending_of(S)
    return ss.highlighted(S, thr, lambda w: label(S, w, thr, pend))


def kind_name(s) -> str:
    if s.get("kind") == "llm":
        return "LLM" + (" (free)" if s.get("source") == "free" else "")
    return {"spot": "glossary (spotted)", "near": "glossary (close spelling)"}.get(s.get("kind"), "glossary")


def _status(s) -> str:
    return "applied" if s["status"] == "accepted" and s.get("auto") else s["status"]


def group_status(S, gid) -> str:
    st = {_status(p) for p in group_parts(S, gid)}
    return st.pop() if len(st) == 1 else "partly: " + ", ".join(sorted(st))


def queue_rows(S, thr) -> list[list]:
    """Rows: whole-term row (ref g<id>) + one row per changed word (ref s<id>, shown as '└ word') for split
    suggestions; one row per other suggestion; then flagged / edited words. Time order."""
    rows = []
    for s in S["suggestions"]:
        if s.get("strength") == "weak" and s["status"] == "pending":
            continue
        sup = s["support"]
        score = f"audio {sup:+.1f}" if isinstance(sup, (int, float)) and sup == sup and abs(sup) != float("inf") else ""
        if s.get("group") is not None and s.get("n_parts", 1) > 1:
            gid = s["group"]
            if s["id"] == gid:  # the whole term, once
                std, sug = s["group_text"]
                t0 = min(p["start"] for p in group_parts(S, gid))
                rows.append((t0, 0, [f"g{gid}", ss.fmt(t0), kind_name(s) + " · whole term", std or "(nothing)",
                                     sug, score, group_status(S, gid)]))
            rows.append((min(p["start"] for p in group_parts(S, gid)), s["part"],
                         [f"s{s['id']}", ss.fmt(s["start"]), f"  └ word {s['part']}/{s['n_parts']}",
                          s["standard"] or "(nothing)", s["suggested"] or "(delete)", "", _status(s)]))
            continue
        rows.append((s["start"], 0, [f"s{s['id']}", ss.fmt(s["start"]), kind_name(s), s["standard"] or "(nothing)",
                                     s["suggested"] or "(delete)", score, _status(s)]))
    rows += [(t, 0, r) for t, r in ss.word_rows(S, thr, skip=set(gs.pending_of(S)))]
    return [r for *_, r in sorted(rows, key=lambda t: (t[0], t[1]))]


def glossary_status_md(S) -> str:
    """Per term: where the standard transcript already has it, and its changes (split terms counted once)."""
    if not S or not S["terms"]:
        return "No glossary."
    a = [w["word"] for w in S["standard"]]
    from core.bridge import glossary_parts
    G, _ = glossary_parts()
    lines = []
    for t in S["terms"]:
        bits = []
        found = [S["standard"][k]["start"] for k in G.term_in(a, t)]
        if found:
            bits.append("✅ already heard by the model at " + ", ".join(ss.fmt(x) for x in found))
        seen = set()
        for s in S["suggestions"]:
            if t.text not in s["terms"] or s.get("kind") == "llm":
                continue
            gid = s.get("group", s["id"])
            if gid in seen:
                continue
            seen.add(gid)
            std, sug = s.get("group_text") or (s["standard"], s["suggested"])
            st = group_status(S, gid) if s.get("group") is not None else _status(s)
            icon = {"applied": "🟢", "accepted": "🟢", "rejected": "⚪"}.get(st, "🔵")
            weak = " (weak: failed the audio check)" if s.get("strength") == "weak" else ""
            bits.append(f"{icon} {std or '(nothing)'} → {sug} at {ss.fmt(s['start'])} · {st}{weak}")
        lines.append(f"**{t.text}**: " + (" · ".join(bits) if bits else "⚪ not heard"))
    return "\n\n".join(lines)


def stats(S, thr) -> str:
    g = [s for s in S["suggestions"] if s.get("kind") != "llm"]
    applied = sum(s["status"] == "accepted" for s in g)
    pend = sum(s["status"] == "pending" and s.get("strength") != "weak" for s in g)
    llm = f"**LLM fixes** {S['llm_fixes']} · " if S.get("llm") else ""
    return ss.stats(S, thr, f"**glossary** {applied} in transcript · {pend} to review · " + llm)


def to_json(S, thr, settings: dict) -> str:
    d = json.loads(gs.to_json(S, thr, settings))
    d.update({"mode": S["mode"], "aggressive_spotting": S["spot"], "llm": S["llm"], "llm_requests": S["llm_sent"],
              "llm_fixes": S["llm_fixes"]})
    return json.dumps(d, indent=2, default=float)
