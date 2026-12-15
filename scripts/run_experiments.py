#!/usr/bin/env python
"""Run the experimental grid and write raw + merged result files.

Results are written per dataset to ``results/raw`` so that an interrupted run can be
resumed (finished datasets are skipped unless ``--force`` is given); the merged files
``results/metrics.csv``, ``conformal.csv``, ``reliability.csv`` and ``shift.csv`` are
rebuilt at the end.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from joblib import Parallel, delayed  # noqa: E402

from calshift.config import load_config  # noqa: E402
from calshift.experiment import merge_raw, run_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--datasets", nargs="*", help="subset of datasets to run")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="recompute finished datasets")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    raw_dir = out / "raw"
    datasets = args.datasets or cfg["datasets"]
    pending = [d for d in datasets if args.force or not (raw_dir / f"{d}__metrics.csv").exists()]
    print(f"datasets to run: {pending or 'none (all cached)'}", flush=True)

    t0 = time.time()
    if pending:
        results = Parallel(n_jobs=args.n_jobs)(
            delayed(run_dataset)(d, cfg, raw_dir) for d in pending
        )
        for name, n_seeds in results:
            print(f"  finished {name} ({n_seeds} seeds)", flush=True)
    written = merge_raw(raw_dir, out)
    print(f"merged: {[p.name for p in written.values()]}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
