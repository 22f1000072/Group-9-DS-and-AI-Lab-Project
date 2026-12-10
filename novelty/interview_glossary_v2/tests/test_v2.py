"""Unit tests for glossary v2 and the LLM step (no model, no network).
Run from the repository root: python -m pytest novelty/interview_glossary_v2/tests"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import glossary_v2 as V  # noqa: E402
import glossary as G  # noqa: E402
import llm_correct as L  # noqa: E402
from group9_ds_ai_lab.data.text import VOCAB  # noqa: E402


def test_word_variants_cover_indian_spellings():
    v = V.word_variants("GULSHAN")
    assert "GULSAN" in v and "GOLSHAN" in v and "GULSHAN" not in v
    assert "HASAN" in V.word_variants("HASANA")          # final schwa
    assert "WILAS" in V.word_variants("VILAS")
    assert len(V.word_variants("RAJARAJESWARI")) <= V.MAX_VARIANTS


def test_term_forms_acronym_and_canonical_first():
    t = G.parse_glossary(["EPFO"])[0][0]
    f = V.term_forms(t)
    assert f[0] == "EPFO" and "E P F O" in f and "E PEE EF O" in f
    t2 = G.parse_glossary(["Neeladri Road"])[0][0]
    assert V.term_forms(t2)[0] == "NEELADRI ROAD" and not any(x == "N E E L A D R I" for x in V.term_forms(t2))


def _lp_for(text, T=None, p=0.9):
    """Log-probabilities whose best path spells `text` (one frame per symbol, blanks between)."""
    ids = []
    for c in text:
        ids += [VOCAB["|"] if c == " " else VOCAB[c], 0]
    T = T or len(ids)
    lp = np.full((T, 32), np.log((1 - p) / 31), np.float32)
    for t, i in enumerate(ids[:T]):
        lp[t, i] = np.log(p)
    return lp


def test_ctc_batch_matches_v1_loglik():
    lp = _lp_for("HASANA WAS")
    w = [(0, len(lp)), (0, 12), (2, len(lp))]
    texts = ["HASANA WAS", "HASANA", "ASANA WAS"]
    got = V.ctc_batch(lp, w, texts)
    ref = [G.ctc_loglik(lp[a:b], t) for (a, b), t in zip(w, texts)]
    assert np.allclose(got, ref, atol=1e-3)


def test_spot_finds_term_the_beam_spelled_wrong():
    lp = _lp_for("HOYSALA DYNASTY")
    std = [{"word": "ISOLA", "start": 0.0, "end": 0.26}, {"word": "DYNASTY", "start": 0.3, "end": 0.6}]
    terms, _ = G.parse_glossary(["Hoysala", "Aniruddha"])
    c = V.spot(std, terms, lp)
    best = max((x for x in c if x.terms == ["HOYSALA"]), key=lambda x: x.support)
    assert best.std_start == 0 and best.support > 0
    assert not any(x.terms == ["ANIRUDDHA"] and x.support > 0 for x in c)
    kept, _ = V.select(c, spot_margin=0.0, spot_dist=0.7)
    assert V.apply([w["word"] for w in std], kept)[:1] == ["HOYSALA"]


def test_select_without_spot_equals_v1():
    s = G.Suggestion(0, 1, "ISOLA", "HOYSALA", [], ["HOYSALA"], 0.0, 0.3, 3.0, -1, -1, "spot", 0.2)
    d = G.Suggestion(2, 3, "ARSENE", "HASANA", [], ["HASANA"], 0.5, 0.8, 1.0, 2, 3, "diff", 0.0)
    k_v1, _ = G.select([d])
    k_v2, _ = V.select([d, s], use_spot=False)
    assert [x.suggested for x in k_v1] == [x.suggested for x in k_v2] == ["HASANA"]


def test_llm_reply_validation():
    segs = [{"id": 0, "words": ["WE", "DISTRICT", "ARSENE"], "glossary": ["HASANA"],
             "flags": {2: {"alts": ["ARSENAL"], "risk": 0.7, "spotted": []}}}]
    reply = 'sure: {"fixes": [{"seg": 0, "i": 2, "new": "Hasana", "source": "glossary"},' \
            '{"seg": 0, "i": 0, "new": "OUR", "source": "free"}, {"seg": 5, "i": 1, "new": "X"}]}'
    fx = L.parse_reply(reply, segs)
    assert fx == [{"seg": 0, "i": 2, "old": "ARSENE", "new": "HASANA", "source": "glossary"}]  # unflagged / unknown dropped
    assert L.parse_reply("no json here", segs) == []


def test_llm_off_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(L, "ENV_FILE", tmp_path / "missing.env")
    c = L.LLMCorrector(provider="openrouter")
    assert not c.enabled and c.correct([{"id": 0, "words": ["A"], "flags": {0: {"alts": [], "risk": 0.9}}}], []) == []


def test_nbest_alternatives():
    class B:
        def __init__(self, tf):
            self.text_frames = tf
    beams = [B([("ARSENE", (10, 20))]), B([("ARSENAL", (10, 21))]), B([("ARSENE", (10, 20))]), B([("A", (10, 12)), ("SENA", (13, 20))])]
    alts = L.nbest_alternatives(beams, {0: (10, 20)}, {0: "ARSENE"})
    assert alts[0] == ["ARSENAL", "A SENA"]
