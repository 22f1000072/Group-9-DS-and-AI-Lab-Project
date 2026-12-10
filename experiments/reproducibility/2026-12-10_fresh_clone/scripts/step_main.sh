#!/usr/bin/env bash
# Verification steps 2-6, run in the fresh clone with the fresh venv. Each step logs its start/end time.
V=/home/user1/DSAI/verify_repro; C=$V/Group-9-DS-and-AI-Lab-Project; L=$V/report/logs
cd $C
export G9_VENV=$V/venv G9_ENV_FILE=/nonexistent          # no LLM key: the LLM step is not part of this check
source scripts/env.sh                                     # venv, PYTHONPATH=src, HF_HOME=<clone>/data/hf_home
t() { echo "[$(date +%T)] $*"; }
rc() { local r=$?; echo $r; }

{ echo "date: $(date '+%F %T %Z')"; echo "commit: $(git rev-parse HEAD) ($(git log -1 --format=%s))"
  echo "os: $(. /etc/os-release; echo $PRETTY_NAME), kernel $(uname -r)"; echo "python: $(python --version 2>&1) ($(which python))"
  echo "cpu: $(nproc) cores, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"; echo "ram: $(free -g | awk '/Mem/{print $2}') GB"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
  echo "torch: $(python -c 'import torch;print(torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())')"
  echo "HF_HOME: $HF_HOME"; } > $L/00_environment.txt 2>&1
python -m pip freeze > $L/00_pip_freeze.txt

t "STEP quick start";      bash scripts/run_pipeline.sh quick                       > $L/02_quick.log 2>&1; r=$?; t "STEP quick exit $r"
t "STEP preprocess start"; python scripts/preprocess.py                             > $L/03_preprocess.log 2>&1; r=$?; t "STEP preprocess exit $r"
for m in "verify_B960_rev kumargulshan/wav2vec2-base-ls960-noise-robust" \
         "verify_B_noisy kumargulshan/wav2vec2-base-ls100-noise-aug" \
         "verify_A_clean kumargulshan/wav2vec2-base-ls100-clean"; do
  set -- $m
  t "STEP eval $1 start";  python scripts/evaluate.py --model $2 --name $1          > $L/04_eval_$1.log 2>&1; r=$?; t "STEP eval $1 exit $r"
done
for s in dev test; do
  t "STEP logits $s start"; python scripts/dump_logits.py --model kumargulshan/wav2vec2-base-ls960-noise-robust \
        --name verify_B960_rev --set $s --workers 24                                 > $L/05_logits_$s.log 2>&1; r=$?; t "STEP logits $s exit $r"
done
for s in dev test; do
  t "STEP lm4 $s start"; python scripts/decode_words.py --name verify_B960_rev --set $s --decoder lm --lm 4gram \
        --alpha 0.8 --beta 2.0 --workers 48                                         > $L/06_lm4_$s.log 2>&1; r=$?; t "STEP lm4 $s exit $r"
done
t "STEP detector start";   python scripts/error_detector.py --run verify_B960_rev_lm4 > $L/07_detector.log 2>&1; r=$?; t "STEP detector exit $r"
t "STEP app start"
APP_PORT=7870 python app/app.py > $L/08_app.log 2>&1 &
APP_PID=$!
for i in $(seq 1 60); do sleep 3; curl -s -o /dev/null http://127.0.0.1:7870/ && break; done
python - > $L/08_app_api.txt 2>&1 <<'EOF'
from gradio_client import Client, handle_file
c = Client("http://127.0.0.1:7870/", verbose=False)
r = c.predict(handle_file("app/examples/librispeech_white_noise_5dB.flac"), "Talmash\nLady Vavasour\nAniruddha",
              "Apply: write glossary terms into the transcript", False, False, 0.5, api_name="/upload_run")
print("FINAL:", r[2]); print("GLOSSARY:", r[5]); print("STATUS:", r[7])
print("EXPORT:", c.predict(0.5, api_name="/export"))
EOF
r=$?; t "STEP app exit $r"; kill $APP_PID; sleep 2
t "ALL STEPS DONE"
python $V/report/compare.py > $L/09_compare.log 2>&1; r=$?; t "COMPARE exit $r"
