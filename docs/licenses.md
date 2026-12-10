# Licences and references

What this project uses, under which licence, and where it comes from. Nothing listed here is redistributed in the
repository except the two short example clips (LibriSpeech, CC BY 4.0) in `app/examples/`. The MIT licence covers
our code only; datasets and pretrained models keep their own licences below.

## This project

| Item | Licence |
| :---- | :---- |
| Code and documentation in this repository | **MIT** ([`LICENSE`](../LICENSE)) |
| Our trained models on Hugging Face (6 repositories, `kumargulshan/*`) | Apache 2.0 (as stated on each model page; derived from `facebook/wav2vec2-base`, Apache 2.0) |

## Datasets

| Dataset | Source | Licence | Use |
| :---- | :---- | :---- | :---- |
| LibriSpeech ASR corpus (960 h) | [openslr.org/12](https://www.openslr.org/12), via [huggingface.co/datasets/openslr/librispeech_asr](https://huggingface.co/datasets/openslr/librispeech_asr) | CC BY 4.0 | training, dev, test |
| LibriSpeech language models (pruned 3-gram, 4-gram) | [openslr.org/11](https://www.openslr.org/11) | public domain (as LibriSpeech LM resources) | beam-search decoding |
| MUSAN (noise, music) | [openslr.org/17](https://www.openslr.org/17) | CC BY 4.0 | training noise |
| Room impulse responses and noises | [openslr.org/28](https://www.openslr.org/28) | Apache 2.0 | reverberation augmentation and the real-room reverb test |
| ESC-50 | [github.com/karolpiczak/ESC-50](https://github.com/karolpiczak/ESC-50) | CC BY-NC 3.0 (non-commercial) | held-out test noise only |
| Svarah (Indian-accented English) | [huggingface.co/datasets/ai4bharat/Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) (gated: log in and accept the terms) | CC BY 4.0 | evaluation only |

Because ESC-50 is non-commercial, the noisy test conditions built with it may only be used for research and teaching.

## Pretrained model

| Model | Source | Licence |
| :---- | :---- | :---- |
| wav2vec 2.0 base (self-supervised, 960 h audio) | [huggingface.co/facebook/wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) | Apache 2.0 |
| wav2vec 2.0 base 960 h (reference model, comparison only) | [huggingface.co/facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) | Apache 2.0 |

## Main software

| Package | Licence | Role |
| :---- | :---- | :---- |
| PyTorch | BSD-3-Clause | training and inference |
| Hugging Face transformers, tokenizers, accelerate, huggingface_hub, datasets | Apache 2.0 | model code, downloads |
| pyctcdecode | Apache 2.0 | CTC beam search, hotwords |
| KenLM | LGPL 2.1 | n-gram language model queries |
| Gradio, gradio_client | Apache 2.0 | web app and its HTTP API |
| jiwer | Apache 2.0 | WER / CER |
| scikit-learn | BSD-3-Clause | word-error detector (gradient boosting) |
| NumPy, pandas, SciPy, pyarrow | BSD-3-Clause / Apache 2.0 | data handling |
| librosa (ISC), soundfile (BSD-3-Clause) | as stated | audio I/O |
| rapidfuzz | MIT | glossary spelling distances |
| requests | Apache 2.0 | optional LLM HTTP calls |

Exact versions: [`requirements.txt`](../requirements.txt), [`app/requirements.txt`](../app/requirements.txt).

## External services (optional)

| Service | Terms |
| :---- | :---- |
| OpenRouter API (free models, optional LLM step) | [openrouter.ai/terms](https://openrouter.ai/terms); free endpoints may log prompts, so the LLM step is off for confidential audio |
| Anthropic Claude API (optional, paid) | [anthropic.com/legal](https://www.anthropic.com/legal) |

## References

1. A. Baevski, H. Zhou, A. Mohamed, M. Auli. *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations.* NeurIPS 2020.
2. V. Panayotov, G. Chen, D. Povey, S. Khudanpur. *LibriSpeech: An ASR Corpus Based on Public Domain Audio Books.* ICASSP 2015.
3. A. Graves, S. Fernández, F. Gomez, J. Schmidhuber. *Connectionist Temporal Classification.* ICML 2006.
4. D. Snyder, G. Chen, D. Povey. *MUSAN: A Music, Speech, and Noise Corpus.* arXiv:1510.08484, 2015.
5. K. J. Piczak. *ESC: Dataset for Environmental Sound Classification.* ACM Multimedia 2015.
6. T. Ko, V. Peddinti, D. Povey, M. Seltzer, S. Khudanpur. *A Study on Data Augmentation of Reverberant Speech for Robust Speech Recognition.* ICASSP 2017 (OpenSLR 28).
7. K. Heafield. *KenLM: Faster and Smaller Language Model Queries.* WMT 2011.
8. J. G. Fiscus. *A Post-Processing System to Yield Reduced Word Error Rates: ROVER.* IEEE ASRU 1997.
9. T. Javed et al. *Svarah: Evaluating English ASR Systems on Indian Accents.* Interspeech 2023.
10. Kensho Technologies. *pyctcdecode* (hotword boosting in CTC beam search), github.com/kensho-technologies/pyctcdecode.

Further literature (noise robustness, confidence estimation) is in the
[Milestone 1 report](../milestones/M1_problem_literature/Milestone1_Group9_Submit.md) and the
[Milestone 5 report](../milestones/M5_evaluation/Milestone5_Group9_Evaluation_Report.md).
