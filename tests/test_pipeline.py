"""End-to-end smoke test on the small configuration."""
from pathlib import Path

import pandas as pd

from calshift.analysis import run_analysis
from calshift.config import REPO_ROOT, load_config
from calshift.experiment import merge_raw, run_dataset
from calshift.plots import make_all


def test_full_pipeline_on_smoke_config(tmp_path: Path):
    cfg = load_config(REPO_ROOT / "configs" / "smoke.yaml")
    raw, out = tmp_path / "raw", tmp_path / "results"
    for ds in cfg["datasets"]:
        run_dataset(ds, cfg, raw)
    written = merge_raw(raw, out)
    assert set(written) == {"metrics", "conformal", "reliability", "shift"}

    metrics = pd.read_csv(out / "metrics.csv")
    n_expected = len(cfg["datasets"]) * len(cfg["seeds"]) * len(cfg["models"]) * len(cfg["shifts"]) * len(cfg["calibrators"])
    assert len(metrics) == n_expected
    assert metrics["ece"].between(0, 1).all()

    conformal = pd.read_csv(out / "conformal.csv")
    iid = conformal[(conformal["shift"] == "iid") & (conformal["method"] == "lac")]
    assert 0.8 < iid["coverage"].mean() < 0.97

    tables = run_analysis(out, cfg)
    assert "friedman_calibration" in tables
    figs = make_all(out, tmp_path / "figures", cfg)
    assert all(p.exists() for p in figs.values())
