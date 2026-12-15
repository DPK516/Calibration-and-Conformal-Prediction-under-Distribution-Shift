"""Aggregate raw results into summary tables and statistical tests."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .models import MODEL_LABELS
from .stats import bootstrap_mean_ci, friedman_nemenyi

METRICS = ["accuracy", "log_loss", "brier", "ece"]


def load_results(results_dir: Path) -> Dict[str, pd.DataFrame]:
    results_dir = Path(results_dir)
    return {k: pd.read_csv(results_dir / f"{k}.csv") for k in ["metrics", "conformal", "reliability", "shift"]}


def block_table(df: pd.DataFrame, shift: str, value: str, column: str) -> pd.DataFrame:
    """Blocks (dataset x model, averaged over seeds) by treatments table for one shift."""
    sub = df[df["shift"] == shift]
    return sub.pivot_table(index=["dataset", "model"], columns=column, values=value, aggfunc="mean")


# ------------------------------------------------------------------- descriptive tables


def calibrator_summary(metrics: pd.DataFrame, shift_order) -> pd.DataFrame:
    g = metrics.groupby(["shift", "calibrator"])[METRICS].mean().reset_index()
    g["shift"] = pd.Categorical(g["shift"], categories=list(shift_order), ordered=True)
    return g.sort_values(["shift", "calibrator"]).reset_index(drop=True)


def uncalibrated_by_model(metrics: pd.DataFrame, shift_order, value: str = "ece") -> pd.DataFrame:
    sub = metrics[metrics["calibrator"] == "none"]
    t = sub.pivot_table(index="model", columns="shift", values=value, aggfunc="mean")
    t = t[[s for s in shift_order if s in t.columns]]
    t.index = [MODEL_LABELS.get(m, m) for m in t.index]
    return t


def confidence_gap(reliability: pd.DataFrame, shift_order) -> pd.DataFrame:
    """Signed gap (mean confidence minus accuracy) of the uncalibrated models.

    Positive values mean overconfidence, negative values underconfidence.
    """
    sub = reliability[reliability["calibrator"] == "none"]
    g = sub.groupby(["model", "shift"])[["count", "sum_conf", "sum_correct"]].sum()
    g["gap"] = (g["sum_conf"] - g["sum_correct"]) / g["count"]
    t = g["gap"].unstack()[[s for s in shift_order if s in g.index.get_level_values("shift")]]
    t.index = [MODEL_LABELS.get(m, m) for m in t.index]
    return t


def conformal_summary(conformal: pd.DataFrame, alpha: float, shift_order) -> pd.DataFrame:
    g = (
        conformal.groupby(["shift", "method"])
        .agg(coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
             set_size=("set_size", "mean"), empty_frac=("empty_frac", "mean"))
        .reset_index()
    )
    g["coverage_gap"] = g["coverage"] - (1.0 - alpha)
    g["shift"] = pd.Categorical(g["shift"], categories=list(shift_order), ordered=True)
    return g.sort_values(["shift", "method"]).reset_index(drop=True)


def shift_severity_table(shift: pd.DataFrame, shift_order) -> pd.DataFrame:
    g = shift.groupby("shift").agg(
        domain_auc=("domain_auc", "mean"), mean_weight=("mean_weight", "mean"),
        max_weight=("max_weight", "mean"), n_test=("n_test", "mean"),
    )
    return g.loc[[s for s in shift_order if s in g.index]].reset_index()


# ------------------------------------------------------------------ inferential tables


def calibration_friedman(metrics: pd.DataFrame, shift_order, value: str, alpha: float):
    rows, pair_rows = [], []
    for sh in shift_order:
        table = block_table(metrics, sh, value, "calibrator")
        res = friedman_nemenyi(table, alpha)
        ranks = res["avg_ranks"]
        row = {"metric": value, "shift": sh, "n_blocks": res["n_blocks"], "chi2": res["chi2"],
               "p_value": res["p_value"], "critical_difference": res["critical_difference"]}
        row.update({f"rank_{c}": ranks[c] for c in ranks.index})
        rows.append(row)
        pw = res["pairwise_p"]
        names = list(pw.index)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pair_rows.append({"metric": value, "shift": sh, "a": a, "b": b, "p_nemenyi": pw.loc[a, b]})
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


def conformal_friedman(conformal: pd.DataFrame, alpha_target: float, shift_order, alpha: float):
    """Friedman + Nemenyi on the absolute coverage gap of the conformal variants."""
    df = conformal.copy()
    rows = []
    for sh in shift_order:
        t = block_table(df, sh, "coverage", "method")
        gap = (t - (1.0 - alpha_target)).abs()
        res = friedman_nemenyi(gap, alpha)
        ranks = res["avg_ranks"]
        row = {"shift": sh, "n_blocks": res["n_blocks"], "chi2": res["chi2"],
               "p_value": res["p_value"], "critical_difference": res["critical_difference"]}
        row.update({f"rank_{c}": ranks[c] for c in ranks.index})
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_gain(metrics: pd.DataFrame, shift_order, n_resamples: int, value: str = "ece") -> pd.DataFrame:
    """Mean reduction of a loss-type metric versus the uncalibrated model, with bootstrap CI."""
    rows = []
    for sh in shift_order:
        t = block_table(metrics, sh, value, "calibrator")
        for cal in [c for c in t.columns if c != "none"]:
            gain = (t["none"] - t[cal]).to_numpy()
            mean, lo, hi = bootstrap_mean_ci(gain, n_resamples)
            rows.append({"metric": value, "shift": sh, "calibrator": cal, "mean_reduction": mean,
                         "ci_low": lo, "ci_high": hi, "frac_blocks_improved": float((gain > 0).mean())})
    return pd.DataFrame(rows)


def severity_correlation(metrics: pd.DataFrame, conformal: pd.DataFrame, shift: pd.DataFrame,
                         alpha_target: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Relate shift severity (domain-classifier AUC) to calibration/coverage degradation."""
    keys = ["dataset", "seed", "model"]
    base = metrics[metrics["calibrator"] == "none"][keys + ["shift", "ece", "log_loss"]]
    iid = base[base["shift"] == "iid"].drop(columns="shift").rename(columns={"ece": "ece_iid", "log_loss": "ll_iid"})
    d = base[base["shift"] != "iid"].merge(iid, on=keys)
    d["delta_ece"] = d["ece"] - d["ece_iid"]
    d["delta_log_loss"] = d["log_loss"] - d["ll_iid"]
    sev = shift[["dataset", "seed", "shift", "domain_auc"]]
    d = d.merge(sev, on=["dataset", "seed", "shift"])

    cov = conformal[conformal["method"].isin(["lac", "lac_w", "aps", "aps_w"])].copy()
    cov["coverage_gap"] = cov["coverage"] - (1.0 - alpha_target)
    cov = cov[cov["shift"] != "iid"].merge(sev, on=["dataset", "seed", "shift"])

    rows = []
    for name, x, y in [("delta_ece", d["domain_auc"], d["delta_ece"]),
                       ("delta_log_loss", d["domain_auc"], d["delta_log_loss"])]:
        rho, p = stats.spearmanr(x, y)
        rows.append({"quantity": name, "spearman_rho": float(rho), "p_value": float(p), "n": len(d)})
    for m, sub in cov.groupby("method"):
        rho, p = stats.spearmanr(sub["domain_auc"], sub["coverage_gap"])
        rows.append({"quantity": f"coverage_gap_{m}", "spearman_rho": float(rho), "p_value": float(p), "n": len(sub)})
    return pd.DataFrame(rows), d


# ----------------------------------------------------------------------- markdown io


def df_to_markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}", index: bool = False) -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table (no extra dependencies)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in d.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("<0.001" if (0 < abs(v) < 1e-3 and "p" in "".join(cols)) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_analysis(results_dir: Path, cfg: dict) -> Dict[str, pd.DataFrame]:
    """Compute every summary table, write CSV + markdown versions, and return them."""
    results_dir = Path(results_dir)
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    data = load_results(results_dir)
    metrics, conformal, shift = data["metrics"], data["conformal"], data["shift"]
    order = list(cfg["shifts"].keys())
    alpha_target = cfg["conformal"]["alpha"]
    sig = cfg.get("significance_level", 0.05)
    n_boot = cfg.get("bootstrap_resamples", 2000)

    t: Dict[str, pd.DataFrame] = {}
    t["shift_severity"] = shift_severity_table(shift, order)
    t["calibrator_summary"] = calibrator_summary(metrics, order)
    t["uncalibrated_ece_by_model"] = uncalibrated_by_model(metrics, order, "ece").reset_index(names="model")
    t["uncalibrated_logloss_by_model"] = uncalibrated_by_model(metrics, order, "log_loss").reset_index(names="model")
    t["confidence_gap_by_model"] = confidence_gap(data["reliability"], order).reset_index(names="model")
    t["conformal_summary"] = conformal_summary(conformal, alpha_target, order)

    fr_ece, pw_ece = calibration_friedman(metrics, order, "ece", sig)
    fr_ll, pw_ll = calibration_friedman(metrics, order, "log_loss", sig)
    t["friedman_calibration"] = pd.concat([fr_ece, fr_ll], ignore_index=True)
    t["nemenyi_pairwise_calibration"] = pd.concat([pw_ece, pw_ll], ignore_index=True)
    t["friedman_conformal_gap"] = conformal_friedman(conformal, alpha_target, order, sig)
    t["calibration_gain_ece"] = calibration_gain(metrics, order, n_boot, "ece")
    t["calibration_gain_log_loss"] = calibration_gain(metrics, order, n_boot, "log_loss")
    sev_tab, sev_detail = severity_correlation(metrics, conformal, shift, alpha_target)
    t["severity_correlation"] = sev_tab

    # Per-dataset coverage of conformal methods under the strongest shifts.
    cov_ds = (conformal[conformal["shift"].isin(order)]
              .groupby(["dataset", "shift", "method"])["coverage"].mean().reset_index())
    t["coverage_by_dataset"] = cov_ds

    for name, df in t.items():
        df.to_csv(tables_dir / f"{name}.csv", index=False)
    sev_detail.to_csv(tables_dir / "severity_detail.csv", index=False)

    with open(results_dir / "tables.md", "w", encoding="utf-8") as fh:
        fh.write("# Summary tables\n\nGenerated by `scripts/analyze_results.py`.\n")
        for name, df in t.items():
            if name == "coverage_by_dataset":
                continue
            fh.write(f"\n## {name}\n\n{df_to_markdown(df)}\n")
    return t
