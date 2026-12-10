# Reproducibility

This page was the reproducibility plan of Milestones 1–2. The current, tested instructions are:

* [REPRODUCIBILITY.md](../REPRODUCIBILITY.md): key results to reproduce, expected values, the fresh-copy check and the
  team member's independent verification;
* [technical_doc.md §8](technical_doc.md#8-reproducibility): the one-script pipeline (`scripts/run_pipeline.sh`),
  stage by stage, with times;
* [README quick start](../README.md#quick-start).

## Environment used for all reported results

All versions are pinned in [`requirements.txt`](../requirements.txt) (training, evaluation and the app),
[`app/requirements.txt`](../app/requirements.txt) and [`requirements-dev.txt`](../requirements-dev.txt). Main ones:

- **Python:** 3.14.4
- **PyTorch:** 2.14.1+cu130 (CUDA 13.0), 1 × NVIDIA L40S
- **transformers:** 5.23.0 (tokenizers 0.23.3, accelerate 1.16.0)
- **numpy / pandas / pyarrow:** 2.5.5 / 3.1.1 / 26.0.1
- **soundfile / librosa:** 0.14.0 / 1.0.1
- **jiwer / scikit-learn / scipy:** 4.0.0 / 1.9.1 / 1.18.1
- **pyctcdecode / kenlm:** 0.5.0 / 0.3.0
- **gradio:** 6.32.0

`pyctcdecode` declares `numpy<2` but works with numpy 2.5.5, so it is installed with `--no-deps`. `kenlm` is built
from source (C++ compiler, CMake, Boost; on Python 3.14 regenerate `python/kenlm.cpp` with Cython first).

## Fixed seeds and splits

* Training seed 42 (B960_rev_s2: 7); data order, noise and the new CTC head depend on it.
* Official speaker-disjoint LibriSpeech splits; MUSAN split 90 / 10 by file with a fixed seed.
* Validation and test noise are mixed with a fixed seed per utterance, noise type and SNR, so every model hears the
  same noisy audio.
* Bootstrap confidence intervals: 1,000 resamples, seed 0. Svarah speaker-profile split (glossary): seed 0.
