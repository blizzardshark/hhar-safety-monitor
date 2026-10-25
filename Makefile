PYTHON ?= .venv/bin/python

.PHONY: setup data eda features train robustness confidence explain reliability notebooks app lint test all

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

confidence:
	$(PYTHON) scripts/compute_confidence_intervals.py

explain:
	$(PYTHON) scripts/explain_model.py

reliability:
	$(PYTHON) scripts/evaluate_reliability.py

notebooks:
	$(PYTHON) scripts/make_notebooks.py

app:
	$(PYTHON) -m streamlit run app.py

lint:
	$(PYTHON) -m ruff check src scripts tests app.py

test:
	$(PYTHON) -m pytest

all: data eda features train robustness confidence explain reliability notebooks
