"""Interview glossary v2 (novelty, no retraining): glossary terms go INTO the transcript.

Builds on the v1 method (novelty/interview_glossary/glossary.py, imported and not changed):
v1 decodes twice (standard A + glossary-boosted B) and only *suggests* terms where A and B differ.
v2 adds:
  1. spelling variants  - Indian names are spelled and pronounced in many ways (GULSHAN ~ GULSAN ~ GOLSHAN,
                          HASANA ~ HASAN, VILAS ~ WILAS). Each term gets variants from sound rules; every variant
                          is scored against the audio, and the term is always written as the user typed it.
  2. acronyms           - a term typed in capitals (EPFO, OTP) is also matched as spoken letters (E P F O,
                          "EE PEE EF OH").
  3. spotting           - the term is searched for directly in the model's letter probabilities (CTC):
                          for every stretch of 1..n+2 transcript words whose spelling is roughly close to the term,
                          the CTC log-likelihood of the term (best variant) is compared with that of the words the
                          beam search chose, on the same frames. If the term explains the audio better by a margin,
                          it is a candidate - even when the beam search never produced it.
  4. apply mode         - the selected candidates are written into the working transcript directly (each one can be
                          undone); "suggest" mode keeps the v1 behaviour (nothing changes until accepted).
Candidates from v1 (diff / near) and v2 (spot) are pooled; overlaps are resolved by the audio score.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (_HERE.parents[1] / "src", _HERE.parent / "interview_glossary"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import glossary as G  # noqa: E402  (v1 method, unchanged)
from group9_ds_ai_lab.data.text import BLANK_ID, DELIM_ID, VOCAB  # noqa: E402

FRAME_SEC = G.FRAME_SEC
# defaults (chosen on the dev splits with eval_v2.py --grid; see experiments/results/glossary_v2/)
DEFAULTS = {"weight": G.DEFAULT_WEIGHT, "oov_logp": G.DEFAULT_OOV_LOGP, "max_cost": G.DEFAULT_MAX_COST,
            "near_dist": G.DEFAULT_NEAR_DIST, "near_cost": G.DEFAULT_NEAR_COST,
            "spot_margin": 2.0, "spot_dist": 0.5}
# optional "aggressive" spotting (app switch): the pre-fixed dev rule (precision >= 95 % on both dev sets) rejected
# spotting, because on Indian speech even v1 stays below 95 %; this setting has the highest Svarah-dev spoken-term
# accuracy with unspoken-term rate <= 0.1 % on both dev sets, chosen after that, so its results are exploratory
SPOT_AGGRESSIVE = {"spot_margin": 1.0, "spot_dist": 0.3}
MAX_VARIANTS = 12            # per word
SPOT_MAX_DIST = 0.7          # loosest spelling prefilter for spotting candidates (selection uses spot_dist)
SPOT_MIN_LETTERS = 4

# substitutions that keep (roughly) the same sound in Indian / English spellings; applied one at a time
_VAR_RULES = [("SH", "S"), ("S", "SH"), ("TH", "T"), ("T", "TH"), ("DH", "D"), ("D", "DH"), ("BH", "B"),
              ("KH", "K"), ("GH", "G"), ("PH", "F"), ("V", "W"), ("W", "V"), ("EE", "I"), ("I", "EE"),
              ("OO", "U"), ("U", "OO"), ("AA", "A"), ("A", "E"), ("E", "A"), ("I", "E"), ("E", "I"), ("O", "U"),
              ("U", "O"), ("Y", "I"), ("C", "K"), ("K", "C"), ("J", "Z"), ("Z", "J"), ("T", "D"), ("D", "T")]
_LETTER_NAMES = {"A": "A", "B": "BEE", "C": "SEE", "D": "DEE", "E": "E", "F": "EF", "G": "GEE", "H": "AITCH",
                 "I": "I", "J": "JAY", "K": "KAY", "L": "EL", "M": "EM", "N": "EN", "O": "O", "P": "PEE",
                 "Q": "QUEUE", "R": "AR", "S": "ES", "T": "TEE", "U": "YOU", "V": "VEE", "W": "DOUBLE YOU",
                 "X": "EX", "Y": "WHY", "Z": "ZED"}


# ------------------------------------------------------------------------------------------ variants
def word_variants(w: str, k: int = MAX_VARIANTS) -> list[str]:
    """Spellings of one word that sound about the same (the word itself excluded), most likely first."""
    out = []

    def add(v):
        v = re.sub(r"[^A-Z']", "", v)
        if v and v != w and v not in out and len(v) >= 2:
            out.append(v)
    if len(w) >= 4 and w.endswith("A"):  # final schwa: HASANA ~ HASAN, RAMA ~ RAM
        add(w[:-1])
    add(re.sub(r"(.)\1+", r"\1", w))   # doubled letters: PATTABHIRAM ~ PATABHIRAM
    for a, b in _VAR_RULES:
        if a not in w:
            continue
        add(w.replace(a, b))           # every occurrence
        for m in re.finditer(a, w):    # one occurrence at a time
            add(w[:m.start()] + b + w[m.end():])
        if len(out) >= 3 * k:
            break
    return out[:k]


def is_acronym(original: str, word: str) -> bool:
    o = re.sub(r"[^A-Za-z]", "", original)
    return 2 <= len(word) <= 6 and (o.isupper() or not re.search(r"[AEIOU]", word))


def term_forms(term) -> list[str]:
    """Letter sequences the audio may match for a term: the term, one-word-changed variants, acronym letters."""
    forms = [term.text]
    for i, w in enumerate(term.words):
        for v in word_variants(w):
            forms.append(" ".join(term.words[:i] + (v,) + term.words[i + 1:]))
    if len(term.words) == 1 and is_acronym(term.original, term.words[0]):
        forms.append(" ".join(term.words[0]))
        forms.append(" ".join(_LETTER_NAMES[c] for c in term.words[0] if c in _LETTER_NAMES))
    seen, out = set(), []
    for f in forms:
        if f not in seen:
            seen.add(f)
            out.append(f)
    return out


# ------------------------------------------------------------------------------------------ batched CTC scores
def _ids(text: str) -> list[int]:
    return [DELIM_ID if c == " " else VOCAB.get(c, 3) for c in text.strip()]


def ctc_batch(lp: np.ndarray, windows: list[tuple[int, int]], texts: list[str]) -> np.ndarray:
    """log P(text | frames a..b) for many (window, text) pairs in one CTC call. lp: [T, 32] log-probabilities."""
    import torch
    import torch.nn.functional as F
    n = len(texts)
    if n == 0:
        return np.zeros(0)
    lens = np.array([b - a for a, b in windows])
    T = int(max(lens.max(), 1))
    x = np.zeros((T, n, lp.shape[1]), np.float32)
    for k, (a, b) in enumerate(windows):
        x[: b - a, k] = lp[a:b]
    tg = [_ids(t) for t in texts]
    tl = np.array([len(t) for t in tg])
    flat = torch.tensor([i for t in tg for i in t], dtype=torch.long)
    loss = F.ctc_loss(torch.from_numpy(x), flat, torch.from_numpy(lens), torch.from_numpy(tl), blank=BLANK_ID,
                      reduction="none", zero_infinity=False)
    v = -loss.numpy().astype(np.float64)
    v[~np.isfinite(v)] = -np.inf
    return v


# ------------------------------------------------------------------------------------------ spotting
def spot(std: list[dict], terms: list, lp: np.ndarray, max_dist: float = SPOT_MAX_DIST, pad: int = 3,
         forms: dict | None = None) -> list:
    """Spotting candidates (kind 'spot'): stretches of the standard transcript where a glossary term (or one of its
    variants) explains the audio frames better than the transcribed words. support = best form - standard (nats)."""
    words = [w["word"] for w in std]
    T = lp.shape[0]
    cand = []   # (term, i, L, dist)
    for t in terms:
        fl = [G._letters(f.split()) for f in (forms or {}).get(t.text) or term_forms(t)]
        tl = fl[0]
        if len(tl) < SPOT_MIN_LETTERS and not (len(t.words) == 1 and len(tl) >= 2 and len(fl) > 1):
            continue
        n = len(t.words)
        for i in range(len(words)):
            for L in range(1, n + 3):
                if i + L > len(words):
                    break
                if G._find(words, t.words, i - n + 1, i + L + n - 1):
                    continue  # the term is already there
                sl = G._letters(words[i:i + L])
                if not (0.5 <= len(sl) / max(len(tl), 1) <= 2.0):
                    continue
                d = min(G.spelling_distance(sl, f) for f in fl)
                if d <= max_dist:
                    cand.append((t, i, L, d, "", ""))
        # split spotting: accented speech often runs words together (HINDEFILM = HINDI FILM, MICROSOFTMONEY);
        # try the term as the start or the end of one longer transcript word, the rest kept as its own word
        for i, w in enumerate(words):
            if t.text in w or len(w) < len(tl) + 2:
                continue
            for p in range(max(len(tl) - 2, 2), min(len(tl) + 3, len(w) - 1)):
                for pre, rest, side in ((w[:p], w[p:], "pre"), (w[-p:], w[:-p], "suf")):
                    if len(rest) < 2:
                        continue
                    d = min(G.spelling_distance(pre, f) for f in fl)
                    if d <= min(max_dist, 0.4):
                        cand.append((t, i, 1, d, rest, side))
    if not cand:
        return []
    fr = lambda w: int(round(w / FRAME_SEC))  # noqa: E731

    def with_rest(text, rest, side):
        return text if not rest else (f"{text} {rest}" if side == "pre" else f"{rest} {text}")
    windows, texts, owner = [], [], []
    for k, (t, i, L, d, rest, side) in enumerate(cand):
        a = max(fr(std[i]["start"]) - pad, 0)
        b = min(fr(std[i + L - 1]["end"]) + pad + 1, T)
        if b - a < 2:
            continue
        flist = (forms or {}).get(t.text) or term_forms(t)
        windows.append((a, b))
        texts.append(" ".join(words[i:i + L]))
        owner.append((k, "std"))
        for f in flist:
            windows.append((a, b))
            texts.append(with_rest(f, rest, side))
            owner.append((k, f))
    ll = ctc_batch(lp, windows, texts)
    best, base = {}, {}
    for (k, f), v in zip(owner, ll):
        if f == "std":
            base[k] = v
        elif v > best.get(k, (-np.inf, None))[0]:
            best[k] = (v, f)
    out = []
    for k, (t, i, L, d, rest, side) in enumerate(cand):
        if k not in base or k not in best:
            continue
        sup = best[k][0] - base[k]
        if not np.isfinite(sup):
            sup = -np.inf if not np.isfinite(best[k][0]) else np.inf
        t0, t1 = std[i]["start"], std[i + L - 1]["end"]
        tw = with_rest(t.text, rest, side).split()
        step = (t1 - t0) / len(tw)
        ws = [{"word": w, "start": round(t0 + j * step, 3), "end": round(t0 + (j + 1) * step, 3)} for j, w in enumerate(tw)]
        out.append(G.Suggestion(i, i + L, " ".join(words[i:i + L]), " ".join(tw), ws, [t.text], round(t0, 3), round(t1, 3),
                                round(float(sup), 3) if np.isfinite(sup) else float(sup), -1, -1, "spot", round(d, 4)))
    # one candidate per (term, place): keep the best-supported span among overlapping ones
    out.sort(key=lambda c: -np.nan_to_num(c.support, neginf=-1e9, posinf=1e9))
    kept = []
    for c in out:
        if not any(c.terms == x.terms and c.std_start < x.std_end and x.std_start < c.std_end for x in kept):
            kept.append(c)
    return kept


# ------------------------------------------------------------------------------------------ selection
def select(cands: list, max_cost=DEFAULTS["max_cost"], near_dist=DEFAULTS["near_dist"],
           near_cost=DEFAULTS["near_cost"], spot_margin=DEFAULTS["spot_margin"], spot_dist=DEFAULTS["spot_dist"],
           use_spot: bool = True):
    """(kept, weak). v1 rules for diff / near; spot candidates need support >= spot_margin and spelling distance
    <= spot_dist. Overlaps: diff first, then the best audio score."""
    def ok(c):
        if c.kind == "spot":
            return use_spot and np.isfinite(c.support) and c.support >= spot_margin and c.dist <= spot_dist
        if np.isnan(c.support):
            return c.kind == "diff" or c.dist <= near_dist
        if c.kind == "diff":
            return c.support >= -max_cost
        return c.dist <= near_dist and c.support >= -near_cost
    good = sorted((c for c in cands if ok(c)),
                  key=lambda c: (c.kind != "diff", -np.nan_to_num(c.support, nan=0.0, posinf=1e9, neginf=-1e9)))
    kept, used = [], []

    def overlaps(c, spans):
        a0, a1 = c.std_start, max(c.std_end, c.std_start + 1)
        return any(a0 < y and x < a1 for x, y in spans)
    for c in good:
        if not overlaps(c, used):
            kept.append(c)
            used.append((c.std_start, max(c.std_end, c.std_start + 1)))
    weak = [c for c in cands if c.kind == "diff" and not ok(c) and not overlaps(c, used)]
    return sorted(kept, key=lambda c: c.start), sorted(weak, key=lambda c: c.start)


def candidates(std, bst, terms, lp, forms=None):
    """All candidates: v1 (diff + near, from the two decodes) + v2 spotting."""
    return G.candidates(std, bst, terms, lp, split=True, near=True) + spot(std, terms, lp, forms=forms)


def find_suggestions(std, bst, terms, lp, **params):
    p = {**DEFAULTS, **params}
    return select(candidates(std, bst, terms, lp),
                  **{k: p[k] for k in ("max_cost", "near_dist", "near_cost", "spot_margin", "spot_dist")})


def apply(words: list[str], sugs) -> list[str]:
    """Write the selected candidates into a word list (apply mode)."""
    out = list(words)
    for s in sorted(sugs, key=lambda s: -s.std_start):
        out[s.std_start:s.std_end] = s.suggested.split()
    return out
