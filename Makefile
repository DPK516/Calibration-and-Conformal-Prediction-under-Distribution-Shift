PYTHON ?= python

.PHONY: install test smoke run analyze figures all clean

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

test:
	$(PYTHON) -m pytest -q

# Quick end-to-end run on the small configuration (writes to results_smoke/).
smoke:
	$(PYTHON) scripts/run_experiments.py --config configs/smoke.yaml --out results_smoke
	$(PYTHON) scripts/analyze_results.py --config configs/smoke.yaml --results results_smoke
	$(PYTHON) scripts/make_figures.py --config configs/smoke.yaml --results results_smoke --out figures_smoke

# Full study: experiments -> tables -> figures.
run:
	$(PYTHON) scripts/run_experiments.py

analyze:
	$(PYTHON) scripts/analyze_results.py

figures:
	$(PYTHON) scripts/make_figures.py

all: run analyze figures

clean:
	rm -rf results/raw results_smoke figures_smoke .pytest_cache
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
