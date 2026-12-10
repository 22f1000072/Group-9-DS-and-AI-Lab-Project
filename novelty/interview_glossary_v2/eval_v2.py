"""Evaluate the glossary v2 (spotting + variants + apply mode) against glossary off and v1, without retraining.

Uses the stored CTC log-probabilities of the final model B960_rev (no acoustic model is run):
  librispeech : data/processed/logits/B960_rev/{dev,test}.npz with the SAME per-clip glossaries as the v1 evaluation
                (experiments/results/glossary/B960_rev_lm3_{dev,test}_glossaries.json)
  svarah      : data/processed/svarah/logits/B960_rev__<condition>.npz (Indian-accented English, evaluation only).
                Speakers are identified by their profile (gender, age, language, state, district, education, job;
                115 profiles) and split 30 % dev / 70 % test (seed 0), so settings are never chosen on test speakers.
                Glossaries are built exactly like v1's: up to 2 rare words of the clip (LM log10 p < -5 or unknown:
                names, places) + unspoken rare words of OTHER speakers + Indian names, 20 terms in total.
Transcripts compared (all with the 3-gram LM, beam 50):
  off : standard decoding;  v1 : off + every v1 suggestion applied (v1 settings);  v2 : off + v2 applied (apply mode)
Metrics as in v1: spoken-term accuracy, unspoken-term rate, WER, suggestions per minute, suggestion precision.

  python novelty/interview_glossary_v2/eval_v2.py run   --data svarah --set dev          # decode + candidates (cached)
  python novelty/interview_glossary_v2/eval_v2.py grid                                    # choose spot settings on dev
  python novelty/interview_glossary_v2/eval_v2.py report                                  # test results with the choice
Outputs -> experiments/results/glossary_v2/
"""
import argparse
import itertools
import json
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import glossary_v2 as V  # noqa: E402  (puts src/ and the v1 folder on sys.path)
import glossary as G  # noqa: E402
import glossary_eval as E1  # noqa: E402  (v1 evaluation helpers: rare words, Indian names, scoring helpers)
from group9_ds_ai_lab.assistant.engine import LMS, _arpa_unigrams, _ctc_labels  # noqa: E402
from group9_ds_ai_lab.utils.paths import EVAL, PROCESSED  # noqa: E402

OUT = EVAL / "glossary_v2"
CACHE = PROCESSED / "glossary_v2_cache"   # large decoded candidates (~1.2 GB): under data/, which git ignores
SPECIAL = (1, 2, 3)
SV_CONDS = {"dev": ["clean", "esc50_5_dB"], "test": ["clean", "esc50_5_dB", "esc50_0_dB"]}
LS_CONDS = {"test": [("clean", None), ("esc50", 0), ("esc50", 5), ("esc50", 10), ("brown", 0), ("brown", 5), ("brown", 10)]}
V1_SEL = dict(max_cost=4.0, near_dist=0.1, near_cost=16.0)  # v1 (current) chosen settings
GRID = {"spot_margin": [1.0, 2.0, 3.0, 4.0, 6.0], "spot_dist": [0.3, 0.4, 0.5]}
RULE = ("among settings with unspoken-term rate <= 0.1 %, suggestion precision >= 95 % and WER <= off on BOTH dev sets "
        "(LibriSpeech dev, Svarah dev speakers): the highest mean spoken-term accuracy; within 1 pt of it, the highest "
        "mean precision (rule fixed before running the grid, same as v1)")
_G = {}


# ------------------------------------------------------------------------------------------ data
def svarah_profiles(meta):
    k = ["gender", "age_group", "primary_language", "state", "district", "education", "job_category", "occupation_domain"]
    return meta[k].astype(str).agg("|".join, axis=1)


def svarah_split(meta):
    prof = svarah_profiles(meta)
    u = sorted(prof.unique())
    rng = np.random.default_rng(0)
    dev = set(np.array(u)[rng.permutation(len(u))[: int(round(0.3 * len(u)))]])
    return np.where(prof.isin(dev), "dev", "test"), prof


def svarah_glossaries(meta, prof, ulp, size=20, seed=0):
    """clip id -> (spoken, unspoken): same construction as v1 (E1.build_glossaries), speaker profile = 'chapter'."""
    pool = {}
    for text, p in zip(meta.text, prof):
        pool.setdefault(p, set()).update(E1.rare_words(text, ulp))
    profs = sorted(pool)
    out = {}
    for uid, text, p in zip(meta.utt_id, meta.text, prof):
        rng = np.random.default_rng(E1.G_seed(uid, seed))
        spoken = E1.rare_words(text, ulp)[:2]
        ref = set(text.split())
        cand, tries = [], 0
        while len(cand) < 12 and tries < 1000:
            tries += 1
            c = profs[int(rng.integers(len(profs)))]
            if c == p or not pool[c]:
                continue
            w = sorted(pool[c])[int(rng.integers(len(pool[c])))]
            if w not in ref and w not in cand:
                cand.append(w)
        ind = [G.normalize_text(x) for x in (E1.INDIAN[k] for k in rng.permutation(len(E1.INDIAN)))]
        ind = [x for x in ind if not set(x.split()) & ref][: size - len(spoken) - len(cand)]
        out[uid] = (spoken, cand + ind)
    return out


def load(data, split):
    """-> list of (logp, offsets, meta rows for those clips, glossary dict)."""
    words, ulp = _arpa_unigrams(LMS["3gram"])
    _G["ulp"] = ulp
    jobs = []
    if data == "svarah":
        meta = pd.read_parquet(PROCESSED / "svarah" / "meta.parquet")
        sp, prof = svarah_split(meta)
        gl = svarah_glossaries(meta, prof, ulp)
        keep = np.flatnonzero(sp == split)
        for cond in SV_CONDS[split]:
            z = np.load(PROCESSED / "svarah" / "logits" / f"B960_rev__{cond}.npz")
            m = meta.iloc[keep][["utt_id", "text", "duration"]].rename(columns={"utt_id": "audio_id"}).copy()
            m["condition"], m["row"], m["speaker"] = cond, keep, prof.iloc[keep].to_numpy()
            jobs.append((z["logp"], z["offsets"], m, gl))
    else:
        d = PROCESSED / "logits" / "B960_rev"
        meta = pd.read_parquet(d / f"{split}_meta.parquet")
        z = np.load(d / f"{split}.npz")
        raw = json.load(open(EVAL / "glossary" / f"B960_rev_lm3_{split}_glossaries.json"))
        gl = {k: (v["spoken"], v["unspoken"]) for k, v in raw.items()}
        keep = np.ones(len(meta), bool)
        if split in LS_CONDS:
            keep[:] = False
            for nt, snr in LS_CONDS[split]:
                keep |= (meta.noise_type.eq(nt) & (meta.snr_db.eq(snr) if snr is not None else True)).to_numpy()
        idx = np.flatnonzero(keep & meta.audio_id.isin(gl.keys()).to_numpy())
        m = meta.iloc[idx][["audio_id", "text", "duration", "noise_type", "snr_db"]].copy()
        m["condition"] = m.noise_type + m.snr_db.map(lambda s: "" if pd.isna(s) else f"_{int(s)}_dB")
        m["row"], m["speaker"] = idx, meta.speaker_id.iloc[idx].to_numpy()
        jobs.append((z["logp"], z["offsets"], m.drop(columns=["noise_type", "snr_db"]), gl))
    from pyctcdecode import build_ctcdecoder
    _G["decoder"] = build_ctcdecoder(_ctc_labels(), str(LMS["3gram"]), unigrams=words, alpha=0.8, beta=2.0)
    return jobs


def utt_logp(r):
    lp = _G["logp"][_G["off"][r]:_G["off"][r + 1]].astype(np.float32)
    lp[:, SPECIAL] = -1e4
    return lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)


def work(k):
    if not _G.get("threads_set"):
        import torch
        torch.set_num_threads(1)
        _G["threads_set"] = True
    r, aid = _G["rows"][k], _G["ids"][k]
    lp = utt_logp(r)
    dec = _G["decoder"]
    t0 = time.perf_counter()
    std = E1.spans_to_words(G._frames(dec.decode_beams(lp, beam_width=50)[0]))
    t_std = time.perf_counter() - t0
    spoken, unspoken = _G["gloss"][aid]
    terms, _ = G.parse_glossary(spoken + unspoken, _G["ulp"])
    t0 = time.perf_counter()
    bst = E1.spans_to_words(G.boosted_beam(dec, lp, terms, beam=50, weight=8.0, oov_logp=-5.0))
    c1 = G.candidates(std, bst, terms, lp, split=True, near=True)
    t_v1 = time.perf_counter() - t0
    t0 = time.perf_counter()
    c2 = V.spot(std, terms, lp)
    t_spot = time.perf_counter() - t0
    return {"k": k, "std": [w["word"] for w in std], "c1": c1, "c2": c2, "t_std": t_std, "t_v1": t_v1, "t_spot": t_spot}


def run(a):
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    for logp, off, m, gl in load(a.data, a.set):
        cond = m.condition.iloc[0] if m.condition.nunique() == 1 else "all"
        f = CACHE / (f"smoke_{a.data}_{a.set}_{cond}.pkl" if a.limit else f"{a.data}_{a.set}_{cond}.pkl")
        if f.exists() and not a.force:
            print("exists", f)
            continue
        if a.limit:
            m = m.iloc[:: max(len(m) // a.limit, 1)][: a.limit]
        _G.update(logp=logp, off=off, rows=m.row.to_numpy(), ids=m.audio_id.to_numpy(), gloss=gl)
        t0 = time.time()
        res = [None] * len(m)
        with mp.get_context("fork").Pool(a.workers) as pool:
            for j, r in enumerate(pool.imap_unordered(work, range(len(m)), chunksize=4)):
                res[r["k"]] = r
                if (j + 1) % 2000 == 0:
                    print(f"  {j + 1}/{len(m)} {time.time() - t0:.0f} s", flush=True)
        pickle.dump({"meta": m.reset_index(drop=True), "gloss": {k: gl[k] for k in m.audio_id}, "res": res},
                    open(f, "wb"))
        print(f"{a.data} {a.set} {cond}: {len(m)} clips in {time.time() - t0:.0f} s -> {f}", flush=True)


# ------------------------------------------------------------------------------------------ scoring
def score(c, p):
    """Per-clip rows for off / v1 / v2 (p: v2 selection settings)."""
    rows = []
    ulp = _G.get("ulp") or _arpa_unigrams(LMS["3gram"])[1]
    _G["ulp"] = ulp
    for (_, m), r in zip(c["meta"].iterrows(), c["res"]):
        spoken, unspoken = c["gloss"][m.audio_id]
        k1, _ = G.select(r["c1"], **V1_SEL)
        k2, _ = V.select(r["c1"] + r["c2"], **V1_SEL, **p)
        e_off = E1.edits(m.text, r["std"])
        ref = m.text.split()
        row = {"audio_id": m.audio_id, "condition": m.condition, "speaker": m.speaker, "dur": m.duration,
               "n_ref": len(ref), "n_unspoken": len(unspoken), "t_std": r["t_std"], "t_v1": r["t_v1"],
               "t_spot": r["t_spot"], "spk_oov": sum(t not in ulp for t in spoken)}
        for name, sugs in (("v1", k1), ("v2", k2)):
            good = [s for s in sugs if E1.edits(m.text, V.apply(r["std"], [s])) < e_off]
            row[f"n_sug_{name}"], row[f"n_good_{name}"] = len(sugs), len(good)
            row[f"n_spot_{name}"] = sum(s.kind == "spot" for s in sugs)
        hyps = {"off": r["std"], "v1": V.apply(r["std"], k1), "v2": V.apply(r["std"], k2)}
        for name, h in hyps.items():
            row[f"spk_ref_{name}"] = sum(E1.count_term(ref, t) for t in spoken)
            row[f"spk_ok_{name}"] = sum(min(E1.count_term(ref, t), E1.count_term(h, t)) for t in spoken)
            row[f"unspk_in_{name}"] = sum(E1.count_term(h, t) > 0 for t in unspoken)
            row[f"edits_{name}"] = e_off if name == "off" else E1.edits(m.text, h)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(d):
    o = {"clips": len(d), "hours": d.dur.sum() / 3600, "spoken_terms": int(d.spk_ref_off.sum())}
    for n in ("off", "v1", "v2"):
        o[f"spoken_acc_{n}_%"] = 100 * d[f"spk_ok_{n}"].sum() / max(d[f"spk_ref_{n}"].sum(), 1)
        o[f"unspoken_rate_{n}_%"] = 100 * d[f"unspk_in_{n}"].sum() / max(d.n_unspoken.sum(), 1)
        o[f"wer_{n}_%"] = 100 * d[f"edits_{n}"].sum() / d.n_ref.sum()
    for n in ("v1", "v2"):
        o[f"precision_{n}_%"] = 100 * d[f"n_good_{n}"].sum() / max(d[f"n_sug_{n}"].sum(), 1)
        o[f"changes_per_min_{n}"] = 60 * d[f"n_sug_{n}"].sum() / d.dur.sum()
    o["spot_share_v2_%"] = 100 * d.n_spot_v2.sum() / max(d.n_sug_v2.sum(), 1)
    o["ms_per_clip_v1"] = 1000 * d.t_v1.mean()
    o["ms_per_clip_v2"] = 1000 * (d.t_v1 + d.t_spot).mean()
    return o


def caches(data, split):
    return [pickle.load(open(f, "rb")) for f in sorted(CACHE.glob(f"{data}_{split}_*.pkl"))]


def scored(data, split, p, jobs=8):
    key = (data, split)
    if _G.get("cs_key") != key:  # load once; forked workers share it (no pickling of the cache per task)
        _G["cs"], _G["cs_key"] = caches(data, split), key
    _G["ulp"] = _G.get("ulp") or _arpa_unigrams(LMS["3gram"])[1]
    with mp.get_context("fork").Pool(jobs) as pool:
        parts = pool.starmap(_score_part, [(ci, p, i, jobs) for ci in range(len(_G["cs"])) for i in range(jobs)])
    return pd.concat(parts, ignore_index=True)


def _score_part(ci, p, i, n):
    c = _G["cs"][ci]
    sub = {"meta": c["meta"].iloc[i::n], "gloss": c["gloss"], "res": c["res"][i::n]}
    return score(sub, p)


def grid(a):
    rows = []
    for data, (sm, sd) in itertools.product(("librispeech", "svarah"),
                                            itertools.product(GRID["spot_margin"], GRID["spot_dist"])):
        p = {"spot_margin": sm, "spot_dist": sd}
        if True:
            s = summarize(scored(data, "dev", p, a.workers))
            rows.append({"data": data, **p, **s})
            print(data, p, {k: round(v, 3) for k, v in s.items() if k.endswith("v2_%") or k.startswith("wer")}, flush=True)
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "dev_grid.csv", index=False)
    ok = g.assign(ok=(g["unspoken_rate_v2_%"] <= 0.1) & (g["precision_v2_%"] >= 95) & (g["wer_v2_%"] <= g["wer_off_%"]))
    agg = ok.groupby(["spot_margin", "spot_dist"]).agg(ok=("ok", "all"), acc=("spoken_acc_v2_%", "mean"),
                                                        prec=("precision_v2_%", "mean")).reset_index()
    cand = agg[agg.ok]
    if cand.empty:
        print("no setting meets the rule; spotting is switched off")
        choice = {"spot_margin": float("inf"), "spot_dist": 0.0, "use_spot": False}
    else:
        top = cand.acc.max()
        best = cand[cand.acc >= top - 1].sort_values(["prec", "acc"], ascending=False).iloc[0]
        choice = {"spot_margin": float(best.spot_margin), "spot_dist": float(best.spot_dist), "use_spot": True}
    choice["rule"] = RULE
    json.dump(choice, open(OUT / "dev_choice.json", "w"), indent=2)
    print("choice", choice)


def bootstrap(d, a_col, b_col, ref_col, n=1000, seed=0):
    g = d.groupby("audio_id")[[a_col, b_col, ref_col]].sum()
    g = g[g[ref_col] > 0]
    x, y, r = g[a_col].to_numpy(), g[b_col].to_numpy(), g[ref_col].to_numpy()
    rng = np.random.default_rng(seed)
    v = [100 * (y[k].sum() - x[k].sum()) / r[k].sum() for k in (rng.integers(len(g), size=len(g)) for _ in range(n))]
    return [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]


SPOT_EXPLORATORY = {**V.SPOT_AGGRESSIVE, "use_spot": True}  # the app's optional "aggressive" switch (see glossary_v2)


def report(a):
    ch = json.load(open(OUT / "dev_choice.json"))
    p = {k: ch[k] for k in ("spot_margin", "spot_dist", "use_spot")}
    sfx = ""
    if a.spot:
        p, sfx = dict(SPOT_EXPLORATORY), "_spot"
    out = {"settings": {"v1": V1_SEL, "v2": {**V1_SEL, **p}}, "rule": ch["rule"] if not a.spot else
           "exploratory: " + SPOT_EXPLORATORY.__repr__()}
    tabs = []
    for data in ("librispeech", "svarah"):
        d = scored(data, "test", p, a.workers)
        d.to_parquet(OUT / f"{data}_test_clips{sfx}.parquet", index=False)
        noisy = d[d.condition != "clean"]
        for name, part in (("all", d), ("clean", d[d.condition == "clean"]), ("noisy", noisy)):
            tabs.append({"data": data, "subset": name, **summarize(part)})
        for cond, part in d.groupby("condition"):
            tabs.append({"data": data, "subset": cond, **summarize(part)})
        out[data] = {"spoken_acc_gain_v2_vs_off_CI": bootstrap(d, "spk_ok_off", "spk_ok_v2", "spk_ref_off"),
                     "spoken_acc_gain_v2_vs_v1_CI": bootstrap(d, "spk_ok_v1", "spk_ok_v2", "spk_ref_off")}
    t = pd.DataFrame(tabs)
    t.round(3).to_csv(OUT / f"test_summary{sfx}.csv", index=False)
    json.dump(out, open(OUT / f"test_metrics{sfx}.json", "w"), indent=2)
    cols = ["data", "subset", "clips", "spoken_terms", "spoken_acc_off_%", "spoken_acc_v1_%", "spoken_acc_v2_%",
            "unspoken_rate_v1_%", "unspoken_rate_v2_%", "wer_off_%", "wer_v1_%", "wer_v2_%", "precision_v1_%",
            "precision_v2_%", "changes_per_min_v2", "ms_per_clip_v2"]
    print(t[cols].round(2).to_string(index=False))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "grid", "report"])
    ap.add_argument("--data", choices=["svarah", "librispeech"], default="svarah")
    ap.add_argument("--set", choices=["dev", "test"], default="dev")
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--spot", action="store_true", help="report: the exploratory spotting setting")
    a = ap.parse_args()
    {"run": run, "grid": grid, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
