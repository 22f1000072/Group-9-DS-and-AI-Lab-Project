#!/usr/bin/env bash
# Issue 3: setup_env() defaults to Hugging Face offline mode; models not yet in the cache cannot be downloaded.
# Resolution for this run: allow downloads with HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 (environment only, no code change).
V=/home/user1/DSAI/verify_repro; C=$V/Group-9-DS-and-AI-Lab-Project; L=$V/report/logs
until grep -q "COMPARE exit" $L/main_steps.log 2>/dev/null; do sleep 10; done
cd $C; export G9_VENV=$V/venv G9_ENV_FILE=/nonexistent; source scripts/env.sh
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
t() { echo "[$(date +%T)] $*"; }
for m in "verify_B_noisy kumargulshan/wav2vec2-base-ls100-noise-aug" "verify_A_clean kumargulshan/wav2vec2-base-ls100-clean"; do
  set -- $m
  mv $L/04_eval_$1.log $L/failed_first_attempt/04_eval_$1_offline.log 2>/dev/null
  t "STEP eval $1 (HF_HUB_OFFLINE=0) start"; python scripts/evaluate.py --model $2 --name $1 > $L/04_eval_$1.log 2>&1; r=$?; t "STEP eval $1 exit $r"
done
python $V/report/compare.py > $L/09_compare.log 2>&1; r=$?; t "COMPARE (final) exit $r"
