#!/usr/bin/env bash
# Issue found: `make install` fails because kenlm 0.3.0's pre-generated python/kenlm.cpp does not compile on Python 3.14.
# Resolution (the note at the top of requirements.txt): regenerate kenlm.cpp with Cython, build kenlm, then install again.
V=/home/user1/DSAI/verify_repro; C=$V/Group-9-DS-and-AI-Lab-Project
source $V/venv/bin/activate
t() { echo "[$(date +%T)] $*"; }
t "kenlm: download source"; mkdir -p $V/build && cd $V/build
python -m pip download -q kenlm==0.3.0 --no-deps --no-binary kenlm -d . ; r=$?; t "download exit $r"
rm -rf kenlm-src && mkdir kenlm-src && tar xzf kenlm-0.3.0.tar.gz -C kenlm-src --strip-components=1 && cd kenlm-src
python -m pip install -q cython; t "cython $(python -c 'import Cython;print(Cython.__version__)')"
cython -3 --cplus python/kenlm.pyx -o python/kenlm.cpp; r=$?; t "cython regenerate exit $r"
python -m pip install -q . ; r=$?; t "kenlm build+install exit $r"
python -c "import kenlm; print('kenlm import ok')"
cd $C; t "make install (again)"; make install PY=python; r=$?; t "install exit $r"
python -c "import torch, transformers, kenlm, pyctcdecode, gradio, rapidfuzz, pytest; print('imports ok', torch.__version__, transformers.__version__, gradio.__version__, 'cuda', torch.cuda.is_available())"; r=$?
[ $r -eq 0 ] && t "INSTALL DONE" || t "INSTALL FAILED"
