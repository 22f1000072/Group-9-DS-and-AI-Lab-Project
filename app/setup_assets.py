"""Download what the app needs on first use (run once after installing the requirements):

  * the trained acoustic model from Hugging Face (kumargulshan/wav2vec2-base-ls960-noise-robust, ~380 MB)
  * the pruned 3-gram LibriSpeech language model from OpenSLR 11 (~34 MB download, ~94 MB unpacked)
The word-error detector (~1 MB) is already included.

    python setup_assets.py
"""
import gzip
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.bridge import DETECTORS, HUB_MODEL, LMS  # noqa: E402

LM_URLS = [f"https://{host}/resources/11/3-gram.pruned.1e-7.arpa.gz"  # OpenSLR and its mirrors, tried in order
           for host in ("www.openslr.org", "openslr.elda.org", "us.openslr.org", "openslr.trmal.net")]


def download(urls, dest):
    for url in urls:
        try:
            print("downloading", url)
            with urllib.request.urlopen(url, timeout=30) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            return
        except OSError as e:
            print("  failed:", e)
    raise SystemExit("Could not download the language model; download it by hand into " + str(dest.parent))


def main():
    lm = Path(LMS["3gram"])
    if lm.exists():
        print("language model: already there", lm)
    else:
        lm.parent.mkdir(parents=True, exist_ok=True)
        gz = lm.with_suffix(".arpa.gz")
        download(LM_URLS, gz)
        with gzip.open(gz, "rb") as fi, open(lm, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        gz.unlink()
        print("language model ->", lm)
    det = Path(DETECTORS["3gram"])
    print("error detector:", "ok" if det.exists() else "MISSING", det)
    from transformers import Wav2Vec2ForCTC
    Wav2Vec2ForCTC.from_pretrained(HUB_MODEL)  # downloads once into the Hugging Face cache
    print("acoustic model: ok", HUB_MODEL)


if __name__ == "__main__":
    main()
