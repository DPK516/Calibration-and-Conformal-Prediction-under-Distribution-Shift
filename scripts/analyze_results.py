#!/usr/bin/env python
"""Build summary tables and statistical tests from the merged result files."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calshift.analysis import run_analysis  # noqa: E402
from calshift.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    tables = run_analysis(Path(args.results), load_config(args.config))
    print(f"wrote {len(tables)} tables to {Path(args.results) / 'tables'}")


if __name__ == "__main__":
    main()
