"""GlossaryAssistantV2: the project's assistant + glossary v2 (spotting, variants, apply mode) + n-best alternatives
for flagged words (input of the optional LLM step). Extends v1's GlossaryAssistant, which is not changed.

transcribe() output is v1's GlossaryTranscript, with
  * suggestions from v1 (diff / near) and v2 (spot) selected by glossary_v2.select (kind tells which)
  * every word carrying `alts`: other words the beam search placed at its time (filled for flagged words)
Without a glossary the words are exactly the project's standard transcript.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import glossary_v2 as V  # noqa: F401  (sets sys.path for src/ and the v1 folder)
import glossary as G
import llm_correct as L
from glossary_assistant import GlossaryAssistant, GlossaryTranscript, GWord
from group9_ds_ai_lab.assistant.engine import load_audio
from group9_ds_ai_lab.data.text import BLANK_ID, DELIM_ID
from group9_ds_ai_lab.utils.paths import SAMPLE_RATE

FRAME_SEC = V.FRAME_SEC


@dataclass
class GWord2(GWord):
    alts: list = field(default_factory=list)   # n-best alternatives (flagged words only)


class GlossaryAssistantV2(GlossaryAssistant):
    def __init__(self, model=None, **kw):
        super().__init__(model=model, **kw)
        self.v2_params = dict(V.DEFAULTS)
        try:  # settings chosen on the dev sets (eval_v2.py grid), if available
            import json
            from group9_ds_ai_lab.utils.paths import EVAL
            ch = json.load(open(EVAL / "glossary_v2" / "dev_choice.json"))
            self.v2_params.update({k: ch[k] for k in ("spot_margin", "spot_dist") if k in ch})
            self.use_spot = bool(ch.get("use_spot", True))
        except (OSError, ValueError, KeyError):
            self.use_spot = True

    def _words_from_beam(self, lpn, beam) -> list[dict]:
        tf = beam.text_frames if hasattr(beam, "text_frames") else beam[2]
        words = []
        for w, (s, e) in tf:
            seg = lpn[s:max(e, s + 1)]
            pmax, am = np.exp(seg.max(-1)), seg.argmax(-1)
            keep = (am != BLANK_ID) & (am != DELIM_ID)
            v = pmax[keep] if keep.any() else pmax
            words.append({"word": w, "start": s * FRAME_SEC, "end": e * FRAME_SEC, "f0": s, "f1": e,
                          "conf_min": float(v.min()), "conf_mean": float(v.mean())})
        return words

    def transcribe(self, audio, sr: int | None = None, threshold: float | None = None, glossary=None,
                   spot: bool | None = None):
        """spot: None = the dev-chosen default; True = aggressive spotting (V.SPOT_AGGRESSIVE); False = off."""
        thr = self.threshold if threshold is None else threshold
        t = {}
        t0 = time.perf_counter()
        x = load_audio(audio, sr)
        t["load_audio"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        lp = self.log_probs(x)
        t["acoustic_model"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        lpn = self._norm(lp)
        if self.decoder is None:
            raw, beams = self._decode(lpn, normalized=True), []
        else:
            beams = self.decoder.decode_beams(lpn, beam_width=self.beam)
            raw = self._words_from_beam(lpn, beams[0])   # identical to Assistant._decode (best beam)
        t["decoding"] = time.perf_counter() - t0
        terms, suggestions, weak, bst = [], [], [], []
        if glossary and self.decoder is not None:
            t0 = time.perf_counter()
            terms = glossary if all(isinstance(g, G.Term) for g in glossary) else self.parse_glossary(glossary)[0]
            if terms:
                bst = self._decode_boosted(lpn, terms)
                p = dict(self.v2_params)
                use_spot = self.use_spot if spot is None else bool(spot)
                if spot:
                    p.update(V.SPOT_AGGRESSIVE)
                cands = G.candidates(raw, bst, terms, lpn, split=True, near=True)
                if use_spot:
                    cands += V.spot(raw, terms, lpn)
                suggestions, weak = V.select(cands, max_cost=p["max_cost"], near_dist=p["near_dist"],
                                             near_cost=p["near_cost"], spot_margin=p["spot_margin"],
                                             spot_dist=p["spot_dist"], use_spot=use_spot)
                ws = [w["word"] for w in raw]
                for term in terms:
                    for k in G.term_in(ws, term):
                        for j in range(k, k + len(term.words)):
                            raw[j]["glossary"] = True
            t["glossary"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        pe = self.risk(raw)
        t["error_detector"] = time.perf_counter() - t0
        alts = {}
        if beams:
            fl = {i: (w["f0"], w["f1"]) for i, (w, q) in enumerate(zip(raw, pe)) if q >= thr}
            alts = L.nbest_alternatives(beams[:10], fl, {i: raw[i]["word"] for i in fl})
        dur = len(x) / SAMPLE_RATE
        words = [GWord2(w["word"], round(w["start"], 3), round(w["end"], 3), round(w["conf_mean"], 4), round(float(q), 4),
                        bool(q >= thr), round(max(w["start"] - self.replay_s, 0.0), 3),
                        round(min(w["end"] + self.replay_s, dur), 3), bool(w.get("glossary", False)), alts.get(i, []))
                 for i, (w, q) in enumerate(zip(raw, pe))]

        def sdict(s):
            d = s.to_dict()
            d["replay_start"] = round(max(s.start - self.replay_s, 0.0), 3)
            d["replay_end"] = round(min(s.end + self.replay_s, dur), 3)
            return d
        settings = {**self.settings, "threshold": thr}
        if terms:
            settings["glossary_v2"] = {**self.glossary_params, **self.v2_params, "use_spot": self.use_spot}
        return GlossaryTranscript(" ".join(w.word for w in words), words, round(dur, 3),
                                  {k: round(v, 4) for k, v in t.items()}, settings,
                                  [x.text for x in terms], [sdict(s) for s in suggestions],
                                  [{"word": w["word"], "start": round(w["start"], 3), "end": round(w["end"], 3)} for w in bst],
                                  [sdict(s) for s in weak])
