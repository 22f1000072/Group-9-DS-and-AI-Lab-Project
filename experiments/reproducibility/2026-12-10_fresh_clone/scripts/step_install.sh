#!/usr/bin/env bash
# Verification step: new venv + install exactly as the README says (make install)
V=/home/user1/DSAI/verify_repro; C=$V/Group-9-DS-and-AI-Lab-Project
cd $C
echo "[$(date +%T)] create venv"
python3.14 -m venv $V/venv
source $V/venv/bin/activate
python -m pip install -q --upgrade pip
echo "[$(date +%T)] make install"
make install PY=python
echo "[$(date +%T)] install exit $?"
python -c "import torch, transformers, kenlm, pyctcdecode, gradio, rapidfuzz, pytest; print('imports ok', torch.__version__, transformers.__version__, gradio.__version__, torch.cuda.is_available())"
echo "[$(date +%T)] INSTALL DONE"
