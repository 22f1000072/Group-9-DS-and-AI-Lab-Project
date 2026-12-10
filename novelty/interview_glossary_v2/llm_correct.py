"""Optional LLM correction AFTER the speech model (novelty v2). The app works the same without it.

What the LLM sees (never the audio, never confident words):
  * the transcript of a segment, with the words the error detector flagged marked by their index
  * for each flagged word: the alternatives the beam search itself considered at that time (n-best) and any
    glossary term spotted there
  * the user's glossary
What it may do: for each flagged word, keep it or replace it by one of its alternatives / a glossary term; a word
from outside those lists is allowed only when the context clearly needs it and is marked "free" (shown for review).
Every change is a suggestion with its source; the app shows it in purple and it can be undone.

Providers (chosen in the env file, see .env.example):
  LLM_PROVIDER=openrouter  OPENROUTER_API_KEY=...  LLM_MODEL=google/gemma-4-31b-it:free  LLM_FALLBACK=...
  LLM_PROVIDER=anthropic   ANTHROPIC_API_KEY=...   LLM_MODEL=claude-opus-5-5   (needs `pip install anthropic`)
  LLM_PROVIDER=none (or no key)  -> the step is switched off
The env file is read from $G9_ENV_FILE or ~/DSAI/secrets/group9.env (kept outside the repository).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

ENV_FILE = Path(os.environ.get("G9_ENV_FILE", Path.home() / "DSAI" / "secrets" / "group9.env"))
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM = """You correct speech-recognition errors in English transcripts of interviews, often with Indian speakers.
You receive one or more segments. In each, some words are FLAGGED as possibly wrong; each flagged word comes with
alternatives that the recogniser itself considered, and the interviewer's glossary of expected names/places/terms.
Rules:
- Only consider the flagged words (by index). Never change any other word.
- For each flagged word: keep it, or replace it with ONE of its alternatives or a glossary term, choosing what makes
  the sentence correct and natural. A replacement may be several words (e.g. a glossary term) or empty (delete).
- Use a word that is not in the alternatives or the glossary only if the context makes it clearly necessary; then set
  "source": "free". Otherwise "source" is "alt" or "glossary".
- If unsure, keep the word (do not list it).
Reply with JSON only, no prose: {"fixes": [{"seg": <segment id>, "i": <word index>, "new": "<replacement>", "source": "alt|glossary|free"}]}"""


def load_env(path: Path | None = None) -> None:
    """Read KEY=VALUE lines into os.environ (existing variables win). Values are never printed."""
    p = Path(path or ENV_FILE)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _segment_text(seg: dict, own_glossary: bool = False) -> str:
    lines = [f"Segment {seg['id']}:"]
    if own_glossary:
        lines.append("  glossary: " + (", ".join(seg.get("glossary") or []) or "(none)"))
    lines.append(" ".join(f"{w}" if i not in seg["flags"] else f"[{i}:{w}]" for i, w in enumerate(seg["words"])))
    for i, f in sorted(seg["flags"].items()):
        alts = ", ".join(f["alts"]) or "-"
        gl = f" | glossary spotted here: {', '.join(f['spotted'])}" if f.get("spotted") else ""
        lines.append(f"  flagged {i} '{seg['words'][i]}' (risk {f['risk']:.0%}): alternatives {alts}{gl}")
    return "\n".join(lines)


def build_prompt(segs: list[dict], glossary: list[str] | None) -> str:
    """glossary=None: every segment carries its own glossary (batched evaluation of different recordings)."""
    if glossary is None:
        return "\n\n".join(_segment_text(s, own_glossary=True) for s in segs)
    g = ", ".join(glossary) if glossary else "(none)"
    return f"Glossary: {g}\n\n" + "\n\n".join(_segment_text(s) for s in segs)


def parse_reply(text: str, segs: list[dict]) -> list[dict]:
    """Robust JSON extraction + validation: only flagged indices; source checked against the lists."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    by_id = {str(s["id"]): s for s in segs}
    out = []
    for f in data.get("fixes", []) if isinstance(data, dict) else []:
        try:
            seg, i = by_id.get(str(f["seg"])), int(f["i"])
        except (KeyError, TypeError, ValueError):
            continue
        if seg is None or i not in seg["flags"]:
            continue
        new = re.sub(r"[^A-Z' ]", "", str(f.get("new", "")).upper()).strip()
        new = re.sub(r"\s+", " ", new)
        if new == seg["words"][i]:
            continue
        fl = seg["flags"][i]
        src = "alt" if new in fl["alts"] else ("glossary" if new in seg.get("glossary", []) or new in fl.get("spotted", [])
                                                else ("delete" if not new else "free"))
        out.append({"seg": seg["id"], "i": i, "old": seg["words"][i], "new": new, "source": src})
    return out


class LLMCorrector:
    def __init__(self, provider: str | None = None, model: str | None = None, fallback: str | None = None,
                 timeout: float = 45.0):
        load_env()
        self.provider = (provider or os.environ.get("LLM_PROVIDER") or "none").lower()
        default = {"openrouter": "google/gemma-4-31b-it:free", "anthropic": "claude-opus-5-5"}.get(self.provider)
        self.model = model or os.environ.get("LLM_MODEL") or default
        self.fallback = fallback if fallback is not None else os.environ.get("LLM_FALLBACK") or None
        self.timeout = timeout
        key = {"openrouter": "OPENROUTER_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}.get(self.provider)
        self.enabled = bool(key and os.environ.get(key)) or (self.provider == "anthropic" and _anthropic_available())
        self.status = "ready" if self.enabled else "off (no LLM provider / key configured)"
        self.calls, self.failures, self.last_model = 0, 0, None
        self.limit_hit = False

    def describe(self) -> str:
        if not self.enabled:
            return "LLM correction: off"
        fb = f", fallback {self.fallback}" if self.fallback else ""
        return f"LLM correction: {self.provider} · {self.model}{fb} · {self.status}"

    # -------------------------------------------------------------------------------------- providers
    def _openrouter(self, model: str, prompt: str) -> str:
        import requests
        r = requests.post(OPENROUTER_URL, timeout=self.timeout, headers={
            "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json",
            "X-Title": "Group 9 transcription assistant"},
            # reasoning off: free reasoning models otherwise spend every token thinking and return no answer
            json={"model": model, "temperature": 0, "max_tokens": 3000, "reasoning": {"enabled": False},
                  "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]})
        if r.status_code == 429:
            try:
                err = r.json().get("error", {})
            except ValueError:
                err = {}
            text = json.dumps(err).lower()
            if "upstream" in text or "provider" in text:  # the free model's shared pool is busy: retry later
                raise RuntimeError("busy upstream (429)")
            raise RuntimeError("rate limit: " + str(err.get("message", ""))[:80])  # this account's own limit
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        return msg.get("content") or ""

    def _anthropic(self, model: str, prompt: str) -> str:
        import anthropic
        client = anthropic.Anthropic(timeout=self.timeout)
        resp = client.messages.create(model=model, max_tokens=4000, system=SYSTEM,
                                      output_config={"effort": "low"},
                                      messages=[{"role": "user", "content": prompt}])
        if resp.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in resp.content if b.type == "text")

    def complete(self, prompt: str, retries: int = 1, wait: float = 8.0) -> str | None:
        """One completion; a busy free model is retried after `wait` s, then the fallback model is tried."""
        if not self.enabled or self.limit_hit:
            return None
        for model in [self.model] + ([self.fallback] if self.fallback else []):
            for attempt in range(retries + 1):
                try:
                    self.calls += 1
                    t0 = time.time()
                    out = (self._openrouter if self.provider == "openrouter" else self._anthropic)(model, prompt)
                    self.last_model, self.last_s = model, time.time() - t0
                    self.status = f"ok ({model}, {self.last_s:.1f} s)"
                    return out
                except Exception as e:  # network, timeout, busy model, bad reply: retry, then the fallback, then off
                    self.failures += 1
                    self.status = f"failed ({model}: {type(e).__name__}: {str(e)[:70]})"
                    if str(e).startswith("rate limit"):
                        self.limit_hit = True
                        self.status = "free-tier limit of this key reached: LLM correction paused"
                        return None
                    if "busy" in str(e) and attempt < retries:
                        time.sleep(wait)
                        continue
                    break
        return None

    def correct(self, segs: list[dict], glossary: list[str] | None) -> list[dict]:
        """segs: [{"id", "words": [...], "flags": {i: {"alts": [...], "risk": p, "spotted": [...]}}, "glossary"}].
        glossary=None: each segment has its own "glossary". Returns validated fixes ([] when off or failed)."""
        segs = [s for s in segs if s["flags"]]
        if not segs:
            return []
        for s in segs:
            if glossary is not None:
                s["glossary"] = glossary
        self.last_prompt = build_prompt(segs, glossary)
        reply = self.complete(self.last_prompt)
        self.last_reply = reply
        return parse_reply(reply, segs) if reply else []


def _anthropic_available() -> bool:
    try:
        import anthropic  # noqa: F401
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
    except ImportError:
        return False


# ------------------------------------------------------------------------------------------ n-best alternatives
def nbest_alternatives(beams, flagged_spans: dict, best_words: dict, k: int = 4) -> dict:
    """beams: pyctcdecode decode_beams output (best first); flagged_spans: index -> (start_frame, end_frame) of the
    flagged words in the best beam; best_words: index -> that word.
    -> index -> up to k other words the beam search placed at that time (most likely first)."""
    out = {i: [] for i in flagged_spans}
    for b in beams[1:]:
        tf = b.text_frames if hasattr(b, "text_frames") else b[2]
        for i, (s, e) in flagged_spans.items():
            ws = [w for w, (s2, e2) in tf if (s2 + e2) / 2 >= s - 2 and (s2 + e2) / 2 <= e + 2]
            alt = " ".join(ws)
            if alt and alt != best_words[i] and alt not in out[i] and len(out[i]) < k:
                out[i].append(alt)
    return out
