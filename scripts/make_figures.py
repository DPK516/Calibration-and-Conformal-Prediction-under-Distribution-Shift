#!/usr/bin/env python
"""Render all figures from the merged result files."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calshift.config import load_config  # noqa: E402
from calshift.plots import make_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    args = ap.parse_args()
    paths = make_all(Path(args.results), Path(args.out), load_config(args.config))
    for name, p in paths.items():
        print(f"{name}: {p}")


if __name__ == "__main__":
    main()
