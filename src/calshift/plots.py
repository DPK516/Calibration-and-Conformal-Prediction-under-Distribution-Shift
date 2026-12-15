"""Figures for the calibration / conformal study (all rendered with matplotlib's Agg backend)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from .analysis import block_table, load_results, severity_correlation  # noqa: E402
from .models import MODEL_LABELS  # noqa: E402
from .stats import cd_groups, friedman_nemenyi  # noqa: E402

PALETTE = {
    "none": "#6b7280", "platt": "#2563eb", "isotonic": "#dc2626", "temperature": "#059669",
    "lac": "#7c3aed", "lac_w": "#c026d3", "aps": "#ea580c", "aps_w": "#ca8a04",
}
CAL_LABELS = {"none": "Uncalibrated", "platt": "Platt", "isotonic": "Isotonic", "temperature": "Temperature"}
CONF_LABELS = {"lac": "LAC", "lac_w": "LAC (weighted)", "aps": "APS", "aps_w": "APS (weighted)"}
SHIFT_LABELS = {"iid": "No shift", "cov_mild": "Covariate\nmild", "cov_strong": "Covariate\nstrong",
                "noise_mild": "Noise\nmild", "noise_strong": "Noise\nstrong"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def reliability_grid(rel: pd.DataFrame, shift: str, models: Sequence[str], calibrators: Sequence[str], path: Path) -> None:
    sub = rel[rel["shift"] == shift].groupby(["model", "calibrator", "bin"], as_index=False)[
        ["count", "sum_conf", "sum_correct"]].sum()
    fig, axes = plt.subplots(len(models), len(calibrators), figsize=(2.6 * len(calibrators), 2.4 * len(models)),
                             sharex=True, sharey=True)
    for i, m in enumerate(models):
        for j, c in enumerate(calibrators):
            ax = axes[i, j]
            d = sub[(sub["model"] == m) & (sub["calibrator"] == c) & (sub["count"] >= 20)]
            ax.plot([0, 1], [0, 1], ls="--", c="k", lw=0.8)
            ax.plot(d["sum_conf"] / d["count"], d["sum_correct"] / d["count"], marker="o", ms=3.5, c=PALETTE[c])
            ax.set_xlim(0.2, 1.02)
            ax.set_ylim(0.0, 1.02)
            if i == 0:
                ax.set_title(CAL_LABELS[c], fontsize=10)
            if j == 0:
                ax.set_ylabel(MODEL_LABELS[m], fontsize=9)
    fig.supxlabel("Mean predicted confidence")
    fig.supylabel("Empirical accuracy", x=-0.01)
    fig.suptitle(f"Reliability diagrams pooled over datasets and seeds ({SHIFT_LABELS[shift].replace(chr(10), ' ')})", y=1.0)
    fig.tight_layout()
    _save(fig, path)


def ece_heatmaps(metrics: pd.DataFrame, shifts: Sequence[str], path: Path) -> None:
    fig, axes = plt.subplots(1, len(shifts), figsize=(3.1 * len(shifts), 3.6), sharey=True, squeeze=False)
    axes = axes[0]
    vmax = metrics.groupby(["model", "calibrator", "shift"])["ece"].mean().max()
    cals = ["none", "platt", "isotonic", "temperature"]
    models = [m for m in MODEL_LABELS if m in set(metrics["model"])]
    for ax, sh in zip(np.atleast_1d(axes), shifts):
        t = metrics[metrics["shift"] == sh].pivot_table(index="model", columns="calibrator", values="ece")
        t = t.loc[models, cals]
        im = ax.imshow(t.to_numpy(), cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(cals)), [CAL_LABELS[c][:5] for c in cals], rotation=45, ha="right")
        ax.set_yticks(range(len(models)), [MODEL_LABELS[m] for m in models])
        ax.set_title(SHIFT_LABELS[sh].replace("\n", " "), fontsize=10)
        ax.grid(False)
        for (r, c), v in np.ndenumerate(t.to_numpy()):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=axes, shrink=0.8, label="ECE")
    fig.suptitle("Expected calibration error by model and calibrator", y=1.02)
    _save(fig, path)


def ece_vs_shift(metrics: pd.DataFrame, shifts: Sequence[str], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    g = metrics.groupby(["calibrator", "shift"])["ece"].mean().unstack()[list(shifts)]
    for c in ["none", "platt", "isotonic", "temperature"]:
        axes[0].plot(range(len(shifts)), g.loc[c], marker="o", c=PALETTE[c], label=CAL_LABELS[c])
    axes[0].set_xticks(range(len(shifts)), [SHIFT_LABELS[s] for s in shifts])
    axes[0].set_ylabel("Mean ECE")
    axes[0].set_title("Calibrators under increasing shift")
    axes[0].legend(frameon=False)
    u = metrics[metrics["calibrator"] == "none"].groupby(["model", "shift"])["ece"].mean().unstack()[list(shifts)]
    for m in [m for m in MODEL_LABELS if m in u.index]:
        axes[1].plot(range(len(shifts)), u.loc[m], marker="o", label=MODEL_LABELS[m])
    axes[1].set_xticks(range(len(shifts)), [SHIFT_LABELS[s] for s in shifts])
    axes[1].set_title("Uncalibrated models under increasing shift")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    _save(fig, path)


def calibration_gain_plot(gain: pd.DataFrame, shifts: Sequence[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    cals = ["platt", "isotonic", "temperature"]
    w = 0.26
    for k, c in enumerate(cals):
        d = gain[gain["calibrator"] == c].set_index("shift").loc[list(shifts)]
        x = np.arange(len(shifts)) + (k - 1) * w
        ax.bar(x, d["mean_reduction"], w, color=PALETTE[c], label=CAL_LABELS[c],
               yerr=[d["mean_reduction"] - d["ci_low"], d["ci_high"] - d["mean_reduction"]], capsize=3)
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(range(len(shifts)), [SHIFT_LABELS[s] for s in shifts])
    ax.set_ylabel("ECE reduction vs. uncalibrated")
    ax.set_title("Benefit of post-hoc calibration (mean over 54 dataset-model blocks, 95% bootstrap CI)")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def conformal_lines(conformal: pd.DataFrame, alpha: float, shifts: Sequence[str], value: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m in ["lac", "lac_w", "aps", "aps_w"]:
        sub = conformal[conformal["method"] == m]
        blocks = sub.groupby(["shift", "dataset", "model"])[value].mean().reset_index()
        mean = blocks.groupby("shift")[value].mean().loc[list(shifts)]
        se = blocks.groupby("shift")[value].sem().loc[list(shifts)]
        ls = "--" if m.endswith("_w") else "-"
        ax.errorbar(range(len(shifts)), mean, yerr=1.96 * se, marker="o", capsize=3, ls=ls,
                    c=PALETTE[m], label=CONF_LABELS[m])
    if value == "coverage":
        ax.axhline(1 - alpha, c="k", ls=":", lw=1, label=f"Target {1 - alpha:.0%}")
        ax.set_ylabel("Marginal coverage")
        ax.set_title("Conformal coverage under shift (mean, 95% CI over blocks)")
    else:
        ax.set_ylabel("Average prediction-set size")
        ax.set_title("Conformal set size under shift")
    ax.set_xticks(range(len(shifts)), [SHIFT_LABELS[s] for s in shifts])
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    _save(fig, path)


def coverage_heatmaps(conformal: pd.DataFrame, shifts: Sequence[str], path: Path) -> None:
    methods = ["lac", "lac_w", "aps", "aps_w"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    for ax, m in zip(axes, methods):
        t = conformal[conformal["method"] == m].pivot_table(index="dataset", columns="shift", values="coverage")[list(shifts)]
        im = ax.imshow(t.to_numpy(), cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(shifts)), [SHIFT_LABELS[s].replace("\n", " ") for s in shifts], rotation=40, ha="right")
        ax.set_yticks(range(len(t.index)), t.index)
        ax.set_title(CONF_LABELS[m])
        ax.grid(False)
        for (r, c), v in np.ndenumerate(t.to_numpy()):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Coverage (target 0.90)")
    fig.suptitle("Conformal coverage by dataset", y=1.02)
    _save(fig, path)


def _draw_cd(ax, ranks: pd.Series, cd: float, title: str) -> None:
    """Classic critical-difference diagram: best half labelled left, worst half right."""
    sr = ranks.sort_values()
    k = len(sr)
    n_left = (k + 1) // 2
    ax.set_xlim(-1.1, k + 2.1)
    ax.set_ylim(-0.75, 2.0)
    ax.axis("off")
    ax.hlines(1.0, 1, k, color="k", lw=1)
    for r in range(1, k + 1):
        ax.vlines(r, 1.0, 1.06, color="k", lw=1)
        ax.text(r, 1.12, str(r), ha="center", fontsize=8)
    ax.hlines(1.75, 1, 1 + cd, color="k", lw=2)
    ax.text(1 + cd / 2, 1.83, f"CD = {cd:.2f}", ha="center", fontsize=8)
    for i, (name, val) in enumerate(sr.items()):
        if i < n_left:
            y = 0.62 - 0.27 * i
            ax.plot([val, val, 0.85], [1.0, y, y], c="k", lw=0.8)
            ax.text(0.8, y, f"{name} ({val:.2f})", ha="right", va="center", fontsize=8)
        else:
            j = k - 1 - i
            y = 0.62 - 0.27 * j
            ax.plot([val, val, k + 0.15], [1.0, y, y], c="k", lw=0.8)
            ax.text(k + 0.2, y, f"{name} ({val:.2f})", ha="left", va="center", fontsize=8)
        ax.plot(val, 1.0, "o", c="k", ms=3.5)
    for g, (a, b) in enumerate(cd_groups(ranks, cd)):
        ax.hlines(0.93 - 0.07 * g, sr.iloc[a] - 0.03, sr.iloc[b] + 0.03, color="#dc2626", lw=3)
    ax.set_title(title, fontsize=9.5, loc="left")


def cd_diagrams(metrics: pd.DataFrame, conformal: pd.DataFrame, alpha_target: float, sig: float, path: Path) -> None:
    panels = []
    for sh, label in [("iid", "No shift"), ("noise_strong", "Strong noise")]:
        t = block_table(metrics, sh, "ece", "calibrator")
        r = friedman_nemenyi(t, sig)
        panels.append((f"Calibrators, ECE: {label}", r["avg_ranks"].rename(CAL_LABELS), r["critical_difference"]))
    for sh, label in [("iid", "No shift"), ("noise_strong", "Strong noise")]:
        t = block_table(metrics, sh, "log_loss", "calibrator")
        r = friedman_nemenyi(t, sig)
        panels.append((f"Calibrators, log-loss: {label}", r["avg_ranks"].rename(CAL_LABELS), r["critical_difference"]))
    for sh, label in [("cov_strong", "Strong covariate shift"), ("noise_strong", "Strong noise")]:
        t = (block_table(conformal, sh, "coverage", "method") - (1 - alpha_target)).abs()
        r = friedman_nemenyi(t, sig)
        panels.append((f"Conformal |coverage gap|: {label}", r["avg_ranks"].rename(CONF_LABELS), r["critical_difference"]))
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.2))
    for ax, (title, ranks, cd) in zip(axes.ravel(), panels):
        _draw_cd(ax, ranks, cd, title)
    fig.suptitle("Critical-difference diagrams (Friedman + Nemenyi, lower rank is better; red bars join "
                 "treatments that are not significantly different)", fontsize=9.5)
    fig.tight_layout()
    _save(fig, path)


def severity_scatter(detail: pd.DataFrame, conformal: pd.DataFrame, shift: pd.DataFrame, alpha_target: float, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.scatter(detail["domain_auc"], detail["delta_ece"], s=7, alpha=0.25, c="#2563eb", edgecolors="none")
    rho, _ = stats.spearmanr(detail["domain_auc"], detail["delta_ece"])
    bins = pd.cut(detail["domain_auc"], np.linspace(0.4, 1.0, 9))
    mid = detail.groupby(bins, observed=True).agg(x=("domain_auc", "mean"), y=("delta_ece", "mean"))
    ax.plot(mid["x"], mid["y"], c="k", marker="s", ms=4, label="binned mean")
    ax.set_xlabel("Shift severity (domain-classifier AUC)")
    ax.set_ylabel("Change in ECE vs. no shift (uncalibrated)")
    ax.set_title(f"Calibration degradation vs severity (Spearman rho = {rho:.2f})")
    ax.legend(frameon=False)
    ax = axes[1]
    sev = shift[["dataset", "seed", "shift", "domain_auc"]]
    for m in ["lac", "lac_w"]:
        d = conformal[(conformal["method"] == m) & (conformal["shift"] != "iid")].merge(sev, on=["dataset", "seed", "shift"])
        d["gap"] = d["coverage"] - (1 - alpha_target)
        bins = pd.cut(d["domain_auc"], np.linspace(0.4, 1.0, 9))
        mid = d.groupby(bins, observed=True).agg(x=("domain_auc", "mean"), y=("gap", "mean"))
        rho, _ = stats.spearmanr(d["domain_auc"], d["gap"])
        ax.plot(mid["x"], mid["y"], marker="o", c=PALETTE[m], label=f"{CONF_LABELS[m]} (rho = {rho:.2f})")
    ax.axhline(0, c="k", ls=":", lw=1)
    ax.set_xlabel("Shift severity (domain-classifier AUC)")
    ax.set_ylabel("Coverage minus target")
    ax.set_title("Conformal coverage shortfall vs severity")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, path)


def make_all(results_dir: Path, figures_dir: Path, cfg: dict) -> Dict[str, Path]:
    """Render every figure used in the report and return their paths."""
    results_dir, figures_dir = Path(results_dir), Path(figures_dir)
    d = load_results(results_dir)
    metrics, conformal, rel, shift = d["metrics"], d["conformal"], d["reliability"], d["shift"]
    shifts = list(cfg["shifts"].keys())
    alpha = cfg["conformal"]["alpha"]
    sig = cfg.get("significance_level", 0.05)
    models = [m for m in MODEL_LABELS if m in set(metrics["model"])]
    cals = ["none", "platt", "isotonic", "temperature"]
    from .analysis import calibration_gain

    gain = calibration_gain(metrics, shifts, cfg.get("bootstrap_resamples", 2000), "ece")
    _, detail = severity_correlation(metrics, conformal, shift, alpha)
    out = {
        "reliability_iid": figures_dir / "fig01_reliability_no_shift.png",
        "reliability_noise": figures_dir / "fig02_reliability_strong_noise.png",
        "ece_heatmaps": figures_dir / "fig03_ece_heatmaps.png",
        "ece_vs_shift": figures_dir / "fig04_ece_vs_shift.png",
        "calibration_gain": figures_dir / "fig05_calibration_gain.png",
        "coverage": figures_dir / "fig06_conformal_coverage.png",
        "set_size": figures_dir / "fig07_conformal_set_size.png",
        "coverage_heatmaps": figures_dir / "fig08_coverage_by_dataset.png",
        "cd": figures_dir / "fig09_critical_difference.png",
        "severity": figures_dir / "fig10_shift_severity.png",
    }
    reliability_grid(rel, "iid", models, cals, out["reliability_iid"])
    reliability_grid(rel, "noise_strong", models, cals, out["reliability_noise"])
    ece_heatmaps(metrics, shifts, out["ece_heatmaps"])
    ece_vs_shift(metrics, shifts, out["ece_vs_shift"])
    calibration_gain_plot(gain, shifts, out["calibration_gain"])
    conformal_lines(conformal, alpha, shifts, "coverage", out["coverage"])
    conformal_lines(conformal, alpha, shifts, "set_size", out["set_size"])
    coverage_heatmaps(conformal, shifts, out["coverage_heatmaps"])
    cd_diagrams(metrics, conformal, alpha, sig, out["cd"])
    severity_scatter(detail, conformal, shift, alpha, out["severity"])
    return out
