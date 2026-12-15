"""Statistical comparison of treatments across blocks (Friedman + Nemenyi) and helpers."""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def average_ranks(table: pd.DataFrame, lower_is_better: bool = True) -> pd.Series:
    """Average rank of each column across rows (ties share the mean rank)."""
    ranks = table.rank(axis=1, method="average", ascending=lower_is_better)
    return ranks.mean(axis=0)


def friedman_test(table: pd.DataFrame) -> Tuple[float, float]:
    """Friedman chi-square test; rows are blocks, columns are treatments."""
    res = stats.friedmanchisquare(*[table[c].to_numpy() for c in table.columns])
    return float(res.statistic), float(res.pvalue)


def nemenyi_critical_difference(k: int, n_blocks: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference for average ranks (Demsar 2006)."""
    q_alpha = stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0)
    return float(q_alpha * np.sqrt(k * (k + 1) / (6.0 * n_blocks)))


def nemenyi_pvalues(avg_ranks: pd.Series, n_blocks: int) -> pd.DataFrame:
    """Pairwise Nemenyi p-values from average ranks."""
    k = len(avg_ranks)
    se = np.sqrt(k * (k + 1) / (12.0 * n_blocks))
    names = list(avg_ranks.index)
    out = pd.DataFrame(np.ones((k, k)), index=names, columns=names)
    for a, b in combinations(names, 2):
        q = abs(avg_ranks[a] - avg_ranks[b]) / se
        p = float(stats.studentized_range.sf(q, k, np.inf))
        out.loc[a, b] = out.loc[b, a] = p
    return out


def friedman_nemenyi(
    table: pd.DataFrame, alpha: float = 0.05, lower_is_better: bool = True
) -> Dict[str, object]:
    """Full Friedman + Nemenyi analysis of a blocks x treatments table."""
    table = table.dropna()
    n_blocks, k = table.shape
    chi2, p = friedman_test(table)
    ranks = average_ranks(table, lower_is_better)
    return {
        "n_blocks": n_blocks,
        "k": k,
        "chi2": chi2,
        "p_value": p,
        "avg_ranks": ranks,
        "critical_difference": nemenyi_critical_difference(k, n_blocks, alpha),
        "pairwise_p": nemenyi_pvalues(ranks, n_blocks),
    }


def bootstrap_mean_ci(
    values: np.ndarray, n_resamples: int = 2000, ci: float = 0.95, seed: int = 0
) -> Tuple[float, float, float]:
    """Mean with a percentile bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(values.mean()), float(lo), float(hi)


def cd_groups(avg_ranks: pd.Series, cd: float) -> List[Tuple[int, int]]:
    """Maximal runs of rank-sorted treatments whose rank spread is below ``cd``."""
    r = avg_ranks.sort_values().to_numpy()
    groups: List[Tuple[int, int]] = []
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] < cd:
            j += 1
        if j > i and not any(g[0] <= i and j <= g[1] for g in groups):
            groups.append((i, j))
    return groups
