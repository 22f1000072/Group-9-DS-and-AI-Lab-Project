"""Evaluate the optional LLM correction step (novelty v2) on held-out clips, from the stored model outputs.

Per clip (final model B960_rev, 3-gram LM, beam 50 - the app's system):
  words + confidence from the best beam, error risk from the project's word-error detector, flagged = risk >= 0.5,
  alternatives = what the other beams (top 10) placed at a flagged word's time, glossary terms spotted there (v2),
  and the clip's 20-term glossary (the same glossaries as eval_v2.py).
The LLM gets only that (no audio); its fixes are validated (flagged words only) and applied.
Data (no tuning on them): Svarah TEST speakers, clean (Indian accents) and LibriSpeech test-other+clean, ESC-50 5 dB.
Free-tier friendly: 20 clips per request.

  python novelty/interview_glossary_v2/llm_eval.py prepare                 # build the inputs (no LLM calls)
  python novelty/interview_glossary_v2/llm_eval.py compare                  # 3 free models on 40 Svarah DEV clips
  python novelty/interview_glossary_v2/llm_eval.py run --model <id>         # the test clips (about 20 requests)
  python novelty/interview_glossary_v2/llm_eval.py score
Outputs -> experiments/results/glossary_v2/llm/
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v2 as EV  # noqa: E402
import glossary as G  # noqa: E402
import glossary_eval as E1  # noqa: E402
import glossary_v2 as V  # noqa: E402
import llm_correct as L  # noqa: E402
from group9_ds_ai_lab.assistant.engine import DETECTORS, Assistant  # noqa: E402

OUT = EV.OUT / "llm"
BATCH = 20
FREE_MODELS = ["google/gemma-4-31b-it:free", "nvidia/nemotron-3-ultra-550b-a55b:free",
               "nvidia/nemotron-3.5-lightning:free"]


def lite_assistant(decoder, ulp):
    """The engine's decoding + detector code without loading the acoustic model (outputs are stored)."""
    import joblib
    A = Assistant.__new__(Assistant)
    det = joblib.load(DETECTORS["3gram"])
    A.detector, A.features, A.unigram_logp, A.decoder, A.beam = det["model"], det["features"], ulp, decoder, 50
    return A


def clip_item(A, lp, aid, text, spoken, unspoken, thr=0.5):
    beams = A.decoder.decode_beams(lp, beam_width=50)
    words = []
    for w, (s, e) in (beams[0].text_frames if hasattr(beams[0], "text_frames") else beams[0][2]):
        seg = lp[s:max(e, s + 1)]
        pmax, am = np.exp(seg.max(-1)), seg.argmax(-1)
        keep = (am != 0) & (am != 4)
        v = pmax[keep] if keep.any() else pmax
        words.append({"word": w, "start": s * 0.02, "end": e * 0.02, "s": s, "e": e,
                      "conf_min": float(v.min()), "conf_mean": float(v.mean())})
    p = A.risk(words)
    flagged = {i: (w["s"], w["e"]) for i, (w, pe) in enumerate(zip(words, p)) if pe >= thr}
    alts = L.nbest_alternatives(beams[:10], flagged, {i: words[i]["word"] for i in flagged})
    terms, _ = G.parse_glossary(spoken + unspoken, A.unigram_logp)
    spots = V.spot(words, terms, lp)
    flags = {}
    for i in flagged:
        sp = sorted({s.suggested for s in spots if s.std_start <= i < s.std_end and s.support >= 0})
        flags[i] = {"alts": alts[i], "risk": round(float(p[i]), 3), "spotted": sp}
    return {"id": aid, "ref": text, "words": [w["word"] for w in words], "flags": flags,
            "glossary": [t.text for t in terms]}


def prepare(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    items = {}
    for data, split, cond, n in (("svarah", "test", "clean", 200), ("librispeech", "test", "esc50_5_dB", 200),
                                 ("svarah", "dev", "clean", 40)):
        jobs = EV.load(data, split)
        A = lite_assistant(EV._G["decoder"], EV._G["ulp"])
        for logp, off, m, gl in jobs:
            m = m[m.condition == cond]
            if m.empty:
                continue
            EV._G.update(logp=logp, off=off)
            out = []
            for k in rng.permutation(len(m)):
                r = m.iloc[k]
                it = clip_item(A, EV.utt_logp(r.row), r.audio_id, r.text, *gl[r.audio_id])
                if it["flags"]:
                    it["data"], it["condition"] = data, cond
                    out.append(it)
                if len(out) >= n:
                    break
            items[f"{data}_{split}_{cond}"] = out
            print(data, split, cond, len(out), "clips with flags", flush=True)
    json.dump(items, open(OUT / "inputs.json", "w"))


def call(model, items, tag):
    C = L.LLMCorrector(provider="openrouter", model=model, fallback="")
    if not C.enabled:
        raise SystemExit("no OpenRouter key: set it in the env file (see llm_correct.py)")
    res = []
    for b in range(0, len(items), BATCH):
        segs = [{"id": k + b, "words": it["words"], "flags": {int(i): f for i, f in it["flags"].items()},
                 "glossary": it["glossary"]} for k, it in enumerate(items[b:b + BATCH])]
        t0 = time.time()
        fixes = C.correct(segs, None)
        res.append({"batch": b, "fixes": fixes, "status": C.status, "seconds": round(time.time() - t0, 1),
                    "reply": getattr(C, "last_reply", None)})
        print(tag, model, b, C.status, len(fixes), "fixes", flush=True)
        if C.limit_hit:
            break
        time.sleep(4)  # free tier: 20 requests per minute
    json.dump(res, open(OUT / f"replies_{tag}_{model.replace('/', '_').replace(':', '_')}.json", "w"), indent=1)
    return res


def apply_fixes(words, fixes):
    out = list(words)
    for f in sorted(fixes, key=lambda f: -f["i"]):
        out[f["i"]:f["i"] + 1] = f["new"].split()
    return out


POLICIES = {"all": None, "glossary_only": {"glossary"}}  # which LLM fixes are applied automatically


def score_items(items, res, policy="all"):
    rows = []
    fixes = {}
    keep = POLICIES[policy]
    for r in res:
        for f in r["fixes"]:
            if keep is None or f["source"] in keep:
                fixes.setdefault(f["seg"], []).append(f)
    for k, it in enumerate(items):
        fx = fixes.get(k, [])
        e0 = E1.edits(it["ref"], it["words"])
        e1 = E1.edits(it["ref"], apply_fixes(it["words"], fx))
        good = sum(E1.edits(it["ref"], apply_fixes(it["words"], [f])) < e0 for f in fx)
        bad = sum(E1.edits(it["ref"], apply_fixes(it["words"], [f])) > e0 for f in fx)
        rows.append({"id": it["id"], "n_ref": len(it["ref"].split()), "n_flags": len(it["flags"]), "edits_off": e0,
                     "edits_llm": e1, "n_fix": len(fx), "fix_good": good, "fix_bad": bad,
                     "fix_free": sum(f["source"] == "free" for f in fx),
                     "answered": any(k - r["batch"] in range(BATCH) and r["fixes"] is not None and r["reply"]
                                     for r in res)})
    return pd.DataFrame(rows)


def summary(d):
    d = d[d.answered]
    return {"clips": len(d), "flags": int(d.n_flags.sum()), "wer_off_%": 100 * d.edits_off.sum() / d.n_ref.sum(),
            "wer_llm_%": 100 * d.edits_llm.sum() / d.n_ref.sum(), "fixes": int(d.n_fix.sum()),
            "fixes_right_%": 100 * d.fix_good.sum() / max(d.n_fix.sum(), 1),
            "fixes_wrong_%": 100 * d.fix_bad.sum() / max(d.n_fix.sum(), 1), "free_fixes": int(d.fix_free.sum())}


def compare(a):
    items = json.load(open(OUT / "inputs.json"))["svarah_dev_clean"][:40]
    rows = []
    for m in FREE_MODELS:
        res = call(m, items, "dev")
        rows.append({"model": m, **summary(score_items(items, res)),
                     "seconds_per_request": np.mean([r["seconds"] for r in res])})
    t = pd.DataFrame(rows)
    t.round(2).to_csv(OUT / "dev_model_comparison.csv", index=False)
    print(t.round(2).to_string(index=False))


def run(a):
    inp = json.load(open(OUT / "inputs.json"))
    for key in ("svarah_test_clean", "librispeech_test_esc50_5_dB"):
        call(a.model, inp[key], key)


def dev(a):
    """The chosen model on the 40 Svarah DEV clips (2 requests): used to choose the policy, not the test clips."""
    call(a.model, json.load(open(OUT / "inputs.json"))["svarah_dev_clean"][:40], "dev")


def score(a):
    inp = json.load(open(OUT / "inputs.json"))
    rows = []
    for f in sorted(OUT.glob("replies_*.json")):
        tag = f.stem.split("_", 1)[1]
        key = "dev" if tag.startswith("dev_") else next(k for k in inp if tag.startswith(k))
        model = tag[len(key) + 1:]
        items = inp[key] if key != "dev" else inp["svarah_dev_clean"][:40]
        for pol in POLICIES:
            rows.append({"data": key, "model": model, "policy": pol,
                         **summary(score_items(items, json.load(open(f)), pol))})
    t = pd.DataFrame(rows)
    t.round(2).to_csv(OUT / "llm_summary.csv", index=False)
    print(t.round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "compare", "dev", "run", "score"])
    ap.add_argument("--model", default="nvidia/nemotron-3.5-lightning:free")
    a = ap.parse_args()
    {"prepare": prepare, "compare": compare, "dev": dev, "run": run, "score": score}[a.stage](a)


if __name__ == "__main__":
    main()
