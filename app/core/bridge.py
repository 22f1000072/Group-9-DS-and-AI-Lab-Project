"""Where the speech engine comes from: the project code in this repository (nothing is copied):
  * the transcription engine:  src/group9_ds_ai_lab/assistant/engine.py
  * the glossary method:       novelty/interview_glossary/{glossary.py, glossary_assistant.py}
The LM and the detector are read from the repository paths (see setup_assets.py); the acoustic model is downloaded
from Hugging Face.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "app" / "examples"
for p in (REPO / "src", REPO / "novelty" / "interview_glossary"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from group9_ds_ai_lab.assistant.engine import DETECTORS, HUB_MODEL, LMS, Assistant, load_audio  # noqa: E402,F401
from group9_ds_ai_lab.inference.decode import greedy_words  # noqa: E402,F401


def glossary_parts():
    """(glossary method v1 module, GlossaryAssistant), used by the glossary session."""
    import glossary as G
    from glossary_assistant import GlossaryAssistant
    return G, GlossaryAssistant
