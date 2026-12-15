#!/usr/bin/env bash
# Reproduce the full study: tests, experiments, tables and figures.
set -euo pipefail
cd "$(dirname "$0")"
python -m pytest -q
python scripts/run_experiments.py "$@"
python scripts/analyze_results.py
python scripts/make_figures.py
