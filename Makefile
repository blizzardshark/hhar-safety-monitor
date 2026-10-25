PYTHON ?= .venv/bin/python

.PHONY: setup data eda features train robustness explain test all

setup:
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) scripts/download_data.py

eda:
	$(PYTHON) scripts/run_eda.py

features:
	$(PYTHON) scripts/build_features.py

train:
	$(PYTHON) scripts/train_models.py

robustness:
	$(PYTHON) scripts/evaluate_robustness.py

explain:
	$(PYTHON) scripts/explain_model.py

test:
	$(PYTHON) -m pytest

all: data eda features train robustness explain
