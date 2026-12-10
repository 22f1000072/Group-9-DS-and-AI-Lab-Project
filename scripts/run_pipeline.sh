#!/usr/bin/env bash
# Group 9 - the whole project pipeline in the correct order, in one script.
#
#   bash scripts/run_pipeline.sh <stage> [<stage> ...]        e.g.  bash scripts/run_pipeline.sh quick
#
# Stages (each one is safe to re-run: finished work is skipped, interrupted training resumes):
#   quick      no dataset, no GPU (~5 min): model + LM download, unit tests, transcription of the example clip
#   data       download LibriSpeech 960 h, MUSAN, ESC-50, wav2vec2 checkpoints; QC, manifests, noise banks (~250 GB)
#   data_m5    460 h / 960 h manifests + room-impulse-response banks (needs OpenSLR 28 + 4-gram LM, see M4 report §6)
#   train      Model A, Model B, reference model, then B460 -> B960_rev -> B960_rev_s2 (+ their evaluations, LM, detector)
#   sweep      hyper-parameter sweep (7 runs x 8k steps, ~6 h)                           [optional]
#   evaluate   final system (ROVER) + the full Milestone 5 evaluation (tables and figures of the M5 report)
#   evaluate_hf  same evaluation, re-decoding the test grid with the PUBLISHED Hugging Face models (no training needed)
#   svarah     Indian-accent evaluation (Svarah download, inference, LM, analysis)
#   glossary   novelty: glossary v2 evaluation (dev grid -> settings -> held-out test)  (needs 'svarah' + dumped logits)
#   llm        novelty: optional LLM step evaluation (needs an OpenRouter key; about 25 free requests)
#   app        start the final app on http://127.0.0.1:7862
#
# Times: see docs/technical_doc.md §8. Run long stages inside tmux/screen.
# The virtual environment stays OUTSIDE the repository: set G9_VENV=/path/to/venv (or activate it yourself).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
stamp() { echo "[$(date '+%F %T')] $*"; }

stage_quick() {
  python app/setup_assets.py
  python -m pytest -q novelty/interview_glossary/tests novelty/interview_glossary_v2/tests tests || \
    echo "NOTE: tests/test_shapes.py data checks fail until the datasets are downloaded (stage 'data')."
  python scripts/transcribe.py app/examples/librispeech_white_noise_5dB.flac --out out_example
  echo "Compare out_example/librispeech_white_noise_5dB.txt with REPRODUCIBILITY.md (quick check)."
}
stage_data() {
  python scripts/download_data2.py --mode download-full --datasets librispeech musan esc50 --models
  python scripts/preprocess.py
}
stage_data_m5()   { python scripts/preprocess_m5.py; }
stage_train()     { bash scripts/pipeline/run_main.sh; bash scripts/pipeline/run_followup.sh; }
stage_sweep()     { bash scripts/pipeline/run_sweep.sh; }
stage_evaluate() {
  python scripts/rover.py --runs B960_rev_s2_lm4 B960_rev_lm4 B460_lm4 --set test --name rover3_final --lam 0.5
  python scripts/m5_evaluate.py --source local --out milestones/M5_evaluation
}
stage_evaluate_hf() { python scripts/m5_evaluate.py --source hf --recompute greedy --out experiments/results/m5_hf_check; }
stage_svarah()    { python scripts/svarah_evaluate.py; }
stage_glossary() {
  export PYTHONPATH="$PWD/src:$PWD/novelty/interview_glossary_v2${PYTHONPATH:+:$PYTHONPATH}"
  for d in svarah librispeech; do
    python novelty/interview_glossary_v2/eval_v2.py run --data $d --set dev
  done
  python novelty/interview_glossary_v2/eval_v2.py grid
  for d in svarah librispeech; do
    python novelty/interview_glossary_v2/eval_v2.py run --data $d --set test
  done
  python novelty/interview_glossary_v2/eval_v2.py report
  python novelty/interview_glossary_v2/eval_v2.py report --spot
}
stage_llm() {
  export PYTHONPATH="$PWD/src:$PWD/novelty/interview_glossary_v2${PYTHONPATH:+:$PYTHONPATH}"
  python novelty/interview_glossary_v2/llm_eval.py prepare
  python novelty/interview_glossary_v2/llm_eval.py dev
  python novelty/interview_glossary_v2/llm_eval.py run
  python novelty/interview_glossary_v2/llm_eval.py score
}
stage_app() { python app/app.py; }

[ $# -eq 0 ] && { sed -n 2,22p "$0"; exit 1; }
for s in "$@"; do
  declare -F "stage_$s" > /dev/null || { echo "unknown stage: $s"; exit 1; }
  stamp "stage $s: start"; "stage_$s"; stamp "stage $s: done"
done
