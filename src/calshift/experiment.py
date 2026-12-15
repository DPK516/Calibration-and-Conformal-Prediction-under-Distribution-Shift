"""Experiment runner: one job = one (dataset, seed) pair, all models, calibrators and shifts."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .calibration import build_calibrator
from .conformal import (
    aps_scores,
    aps_sets,
    conformal_quantile,
    evaluate_sets,
    lac_scores,
    lac_sets,
    weighted_conformal_threshold,
)
from .data import load_dataset
from .metrics import (
    accuracy,
    brier_score,
    expected_calibration_error,
    log_loss,
    reliability_bins,
)
from .models import build_model
from .shift import apply_shift, estimate_density_ratio

RAW_KINDS = ["metrics", "conformal", "reliability", "shift"]


def split_data(X: np.ndarray, y: np.ndarray, seed: int, test_size: float, cal_size: float):
    """Stratified train / calibration / test split."""
    X_trv, X_te, y_trv, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    cal_frac = cal_size / (1.0 - test_size)
    X_tr, X_cal, y_tr, y_cal = train_test_split(
        X_trv, y_trv, test_size=cal_frac, stratify=y_trv, random_state=seed
    )
    return X_tr, y_tr, X_cal, y_cal, X_te, y_te


def run_job(dataset: str, seed: int, cfg: dict) -> Dict[str, List[dict]]:
    """Run every model / calibrator / shift combination for one dataset and seed."""
    X, y = load_dataset(dataset)
    X_tr, y_tr, X_cal, y_cal, X_te, y_te = split_data(
        X, y, seed, cfg["split"]["test_size"], cfg["split"]["cal_size"]
    )
    alpha = cfg["conformal"]["alpha"]
    n_bins = cfg.get("reliability_bins", 10)
    keep_fraction = cfg.get("keep_fraction", 0.6)

    out: Dict[str, List[dict]] = {k: [] for k in RAW_KINDS}

    # Shifted test sets and density-ratio weights depend only on the data, so they are
    # shared by all models: every model faces exactly the same shifted samples.
    shifted: Dict[str, dict] = {}
    for i, (shift_name, spec) in enumerate(cfg["shifts"].items()):
        rng = np.random.default_rng(10_000 * (seed + 1) + 97 * i)
        Xs, ys = apply_shift(spec, X_tr, X_te, y_te, rng, keep_fraction)
        w_cal, w_test, auc = estimate_density_ratio(X_cal, Xs, seed=seed)
        shifted[shift_name] = {"X": Xs, "y": ys, "w_cal": w_cal, "w_test": w_test}
        out["shift"].append(
            {
                "dataset": dataset, "seed": seed, "shift": shift_name,
                "n_test": len(ys), "domain_auc": auc,
                "mean_weight": float(w_test.mean()), "max_weight": float(w_test.max()),
            }
        )

    for model_name in cfg["models"]:
        clf = build_model(model_name, seed).fit(X_tr, y_tr)
        P_cal = clf.predict_proba(X_cal)

        calibrators = {}
        for cal_name in cfg["calibrators"]:
            cal = build_calibrator(cal_name)
            cal.fit(P_cal, y_cal)
            calibrators[cal_name] = cal

        s_lac = lac_scores(P_cal, y_cal)
        aps_rng = np.random.default_rng(777 + seed)
        s_aps = aps_scores(P_cal, y_cal, aps_rng)
        q_lac = conformal_quantile(s_lac, alpha)
        q_aps = conformal_quantile(s_aps, alpha)

        for shift_name, sh in shifted.items():
            P_s = clf.predict_proba(sh["X"])
            ys = sh["y"]
            base = {"dataset": dataset, "seed": seed, "model": model_name, "shift": shift_name}

            for cal_name, cal in calibrators.items():
                Q = cal.transform(P_s)
                out["metrics"].append(
                    {
                        **base, "calibrator": cal_name,
                        "accuracy": accuracy(Q, ys),
                        "log_loss": log_loss(Q, ys),
                        "brier": brier_score(Q, ys),
                        "ece": expected_calibration_error(Q, ys, n_bins),
                    }
                )
                count, sconf, scorr = reliability_bins(Q, ys, n_bins)
                for b in range(n_bins):
                    out["reliability"].append(
                        {
                            **base, "calibrator": cal_name, "bin": b,
                            "count": count[b], "sum_conf": sconf[b], "sum_correct": scorr[b],
                        }
                    )

            q_lac_w = weighted_conformal_threshold(s_lac, sh["w_cal"], sh["w_test"], alpha)
            q_aps_w = weighted_conformal_threshold(s_aps, sh["w_cal"], sh["w_test"], alpha)
            sets = {
                "lac": lac_sets(P_s, q_lac),
                "aps": aps_sets(P_s, q_aps, aps_rng),
                "lac_w": lac_sets(P_s, q_lac_w),
                "aps_w": aps_sets(P_s, q_aps_w, aps_rng),
            }
            for method in cfg["conformal_methods"]:
                out["conformal"].append({**base, "method": method, **evaluate_sets(sets[method], ys)})
    return out


def save_raw(records: Dict[str, List[dict]], raw_dir: Path, dataset: str) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for kind, rows in records.items():
        pd.DataFrame(rows).to_csv(raw_dir / f"{dataset}__{kind}.csv", index=False)


def merge_raw(raw_dir: Path, out_dir: Path) -> Dict[str, Path]:
    """Concatenate the per-dataset raw files into ``results/<kind>.csv``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for kind in RAW_KINDS:
        files = sorted(raw_dir.glob(f"*__{kind}.csv"))
        if not files:
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        if kind == "reliability":
            # Pool seeds: per-bin sums are all that reliability diagrams need.
            keys = ["dataset", "model", "shift", "calibrator", "bin"]
            df = df.groupby(keys, as_index=False)[["count", "sum_conf", "sum_correct"]].sum()
        path = out_dir / f"{kind}.csv"
        df.to_csv(path, index=False)
        written[kind] = path
    return written


def run_dataset(dataset: str, cfg: dict, raw_dir: Path, seeds: List[int] | None = None) -> Tuple[str, int]:
    """Run all seeds for a dataset and write its raw result files."""
    seeds = list(cfg["seeds"]) if seeds is None else seeds
    merged: Dict[str, List[dict]] = {k: [] for k in RAW_KINDS}
    for seed in seeds:
        res = run_job(dataset, seed, cfg)
        for k in RAW_KINDS:
            merged[k].extend(res[k])
    save_raw(merged, raw_dir, dataset)
    return dataset, len(seeds)
