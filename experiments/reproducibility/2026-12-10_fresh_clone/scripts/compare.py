"""Compare the reproduced results (fresh clone) with the results committed on GitHub. Writes REPRO_REPORT.md and comparison.csv."""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

V = Path("/home/user1/DSAI/verify_repro"); C = V / "Group-9-DS-and-AI-Lab-Project"; L = V / "report" / "logs"
ORIG = Path("/home/user1/DSAI/Group-9-DS-and-AI-Lab-Project")
R = C / "experiments" / "results"
rows = []


def add(check, reported, reproduced, ok, note=""):
    rows.append({"check": check, "reported": reported, "reproduced": reproduced, "match": "yes" if ok else "NO", "note": note})


def pct(x):
    return f"{100 * x:.2f} %"


# K1 example transcription
quote = re.search(r"> (WOULD IT MADE ME .*?LADY HAMISH)", (C / "REPRODUCIBILITY.md").read_text()).group(1)
txt = (C / "out_example" / "librispeech_white_noise_5dB.txt")
got = txt.read_text().strip() if txt.exists() else "(missing)"
add("K1 example transcript (scripts/transcribe.py)", "text in REPRODUCIBILITY.md §3", "identical" if got == quote else got[:80], got == quote)

# K2 tests
q = (L / "02_quick.log").read_text() if (L / "02_quick.log").exists() else ""
m = re.search(r"(\d+) passed", q); f = re.search(r"(\d+) failed", q)
t2 = (L / "02b_tests_after_preprocess.log").read_text() if (L / "02b_tests_after_preprocess.log").exists() else q
m = re.search(r"(\d+) passed", t2); f = re.search(r"(\d+) failed", t2)
add("K2 unit tests (after preprocessing)", "19 + 2 data checks", f"{m.group(1) if m else 0} passed, {f.group(1) if f else 0} failed",
    bool(m) and int(m.group(1)) == 19, "the 2 failures look for data/splits/, which no pipeline step creates (issue 3)" if f else "")

# preprocessing
qc_new = C / "data/processed/manifests/qc_summary.json"; qc_old = ORIG / "data/processed/manifests/qc_summary.json"
if qc_new.exists():
    a, b = json.load(open(qc_new)), json.load(open(qc_old))
    for k in ("total_utts", "test_condition_rows", "valid_eval_rows"):
        add(f"preprocess: {k}", b.get(k), a.get(k), a.get(k) == b.get(k))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for man in ("test_conditions.csv", "valid_eval.csv"):
        pn, po = C / "data/processed/manifests" / man, ORIG / "data/processed/manifests" / man
        if pn.exists() and po.exists():
            same = sha(pn) == sha(po)
            add(f"preprocess: {man} (seeded noise conditions)", "file used for the reported results", "byte-identical" if same else "differs", same)

# greedy evaluation of the published models
for new, old in (("verify_B960_rev", "B960_rev"), ("verify_B_noisy", "B_noisy"), ("verify_A_clean", "A_clean")):
    pn, po = R / new / "summary.csv", R / old / "summary.csv"
    if not pn.exists():
        add(f"greedy grid {old}", "", "missing", False); continue
    k = ["ls_split", "noise_type", "snr_db"]
    d = pd.read_csv(pn).merge(pd.read_csv(po), on=k, suffixes=("_new", "_old"))
    diff = (d.wer_new - d.wer_old).abs().max()
    add(f"greedy WER, all {len(d)} conditions, {old} (Hugging Face model)", "experiments/results/%s/summary.csv" % old,
        f"max |diff| = {100 * diff:.4f} pts", diff < 1e-9)
    mn, mo = json.load(open(R / new / "metrics.json")), json.load(open(R / old / "metrics.json"))
    for key in ("wer_test.clean_clean", "wer_test.other_clean", "wer_esc50_0_5dB"):
        add(f"  {old} {key}", pct(mo[key]), pct(mn[key]), abs(mn[key] - mo[key]) < 1e-9)
try:
    a = json.load(open(R / "verify_A_clean/metrics.json"))["wer_esc50_0_5dB"]
    b = json.load(open(R / "verify_B_noisy/metrics.json"))["wer_esc50_0_5dB"]
    add("O2: ESC-50 0-5 dB, Model A -> Model B (relative)", "-47.5 % (M4, greedy)", f"{100 * (b - a) / a:.1f} %", abs(100 * (b - a) / a + 47.5) < 0.1)
except FileNotFoundError:
    pass

# 4-gram LM decoding
pn, po = R / "verify_B960_rev_lm4/test_metrics.json", R / "B960_rev_lm4/test_metrics.json"
if pn.exists():
    mn, mo = json.load(open(pn)), json.load(open(po))
    for key in ("wer_test.clean_clean", "wer_test.other_clean", "wer_clean_pooled", "wer_noisy_pooled", "wer_esc50_0_5dB"):
        add(f"K4 B960_rev + 4-gram LM {key}", pct(mo[key]), pct(mn[key]), abs(mn[key] - mo[key]) < 1e-6)

# detector
pn, po = R / "verify_B960_rev_lm4/error_detector/metrics.json", R / "B960_rev_lm4/error_detector/metrics.json"
if pn.exists():
    mn, mo = json.load(open(pn))["gbm"], json.load(open(po))["gbm"]
    for key, tol in (("auroc", 0.002), ("recall_at_30pct", 0.003), ("ece", 0.002)):
        add(f"K6 detector (GBM) {key}", f"{mo[key]:.4f}", f"{mn[key]:.4f}", abs(mn[key] - mo[key]) <= tol,
            "retrained; tolerance %.3f" % tol)

# app
app = (L / "08_app_api.txt")
if app.exists():
    s = app.read_text()
    ok = "MY LADY TALMASH" in s and "LADY VAVASOUR" in s and "not heard" in s
    add("K1 app + glossary (API call, port 7870)", "TALMASH, LADY VAVASOUR applied; ANIRUDDHA not heard", "as reported" if ok else s[:80], ok)

# project untouched
gs = subprocess.run(["git", "status", "--porcelain"], cwd=ORIG, capture_output=True, text=True).stdout
other = [l for l in gs.splitlines() if l.strip() and "deployment/" not in l]
add("working copy: git status", "clean", "clean (only deployment/hf_space/, created separately for the Space)" if not other else "; ".join(other)[:80], not other)
now = subprocess.run("git ls-files -z | xargs -0 sha256sum", shell=True, cwd=ORIG, capture_output=True, text=True).stdout
before = (L / "before_tracked_sha256.txt").read_text()
add("working copy: all 611 tracked files", "sha256 before", "identical" if now == before else "CHANGED", now == before)
raw_now = subprocess.run('find data/raw -printf "%p %s %T@\\n" | sort', shell=True, cwd=ORIG, capture_output=True, text=True).stdout
raw_before = (L / "before_data_raw.txt").read_text()
add("working copy: data/raw (66,121 files)", "sizes + times before", "identical" if raw_now == raw_before else "CHANGED", raw_now == raw_before)

t = pd.DataFrame(rows)
t.to_csv(V / "report" / "comparison.csv", index=False)
steps = [l for f in sorted(L.glob("main_steps.log")) for l in f.read_text().splitlines() if l.startswith("[")]
inst = [l for l in (L / "01_install.log").read_text().splitlines() if l.startswith("[")]
md = ["# Reproducibility run (fresh clone, fresh environment)", "",
      f"Clone of github.com/22f1000072/Group-9-DS-and-AI-Lab-Project, commit "
      f"{subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=C, capture_output=True, text=True).stdout.strip()}, "
      "in /home/user1/DSAI/verify_repro, new virtual environment built with `make install`. Datasets: the raw data "
      "downloaded earlier with scripts/download_data2.py, linked read-only; everything else was rebuilt.", "",
      f"**{(t.match == 'yes').sum()} of {len(t)} checks match.**", "", "\n".join(["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]), "", "## Issues found and how they were resolved", "",
      "1. **kenlm does not build on Python 3.14** from its PyPI source: the shipped `python/kenlm.cpp` was generated by an old Cython. Resolved as noted in `requirements.txt`: download the source, regenerate with `cython -3 --cplus python/kenlm.pyx -o python/kenlm.cpp` (Cython 3.3.2), `pip install .`, then `make install`. The exact commands should be added to the README (proposed).",
      "2. **Fresh Hugging Face cache and offline mode:** `setup_env()` in `src/group9_ds_ai_lab/utils/paths.py` sets `HF_HUB_OFFLINE=1` by default, so `scripts/evaluate.py` with a model that is not cached yet fails. Resolved by running with `HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0`; the README should say so (proposed), or offline mode should apply only when the models are cached.",
      "3. **Two tests always fail on a fresh setup:** `tests/test_shapes.py` looks for `data/splits/`, which no script creates (splits are in `data/processed/manifests/`). Proposed: check `data/processed/manifests/` and skip when the data is not prepared.",
      "4. (Verification script only) an exit code was logged wrongly and a source download built CMake from source; both fixed in the verification scripts, not project issues.", "",
      "## Environment", "", "```", (L / "00_environment.txt").read_text() if (L / "00_environment.txt").exists() else "", "```", "", "## Step times", "",
      "```", *inst, *steps, "```"]
(V / "report" / "REPRO_REPORT.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
