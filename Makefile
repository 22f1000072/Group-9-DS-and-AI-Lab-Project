# Group 9 - shortcuts. Activate the virtual environment (kept outside the repository) first.
# Every target calls scripts/run_pipeline.sh or one documented command; see docs/technical_doc.md.
PY ?= python
export PYTHONPATH := $(CURDIR)/src

.PHONY: help install assets test example app quick data train evaluate evaluate_hf svarah glossary llm

help:
	@echo "make install   - install pinned packages (kenlm build, requirements.txt, pyctcdecode, app extras, pytest)"
	@echo "make quick     - assets + tests + example transcription (no dataset, no GPU, ~5 min)"
	@echo "make app       - start the final app on http://127.0.0.1:7862"
	@echo "make data | train | evaluate | evaluate_hf | svarah | glossary | llm  - full pipeline stages"

install:
	PY=$(PY) bash scripts/install_kenlm.sh      # kenlm from source (Python 3.14 needs a regenerated kenlm.cpp)
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install --no-deps pyctcdecode==0.5.0
	$(PY) -m pip install --no-deps -r app/requirements.txt
	$(PY) -m pip install --no-deps -r requirements-dev.txt

assets:
	$(PY) app/setup_assets.py

test:
	$(PY) -m pytest -q novelty/interview_glossary/tests novelty/interview_glossary_v2/tests tests

example:
	$(PY) scripts/transcribe.py app/examples/librispeech_white_noise_5dB.flac --out out_example

app:
	$(PY) app/app.py

quick data train evaluate evaluate_hf svarah glossary llm:
	bash scripts/run_pipeline.sh $@
