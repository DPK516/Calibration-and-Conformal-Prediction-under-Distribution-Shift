"""Split conformal prediction for classification, with covariate-shift weighting.

Two non-conformity scores are implemented:

* **LAC** (least ambiguous classifier, Sadinle et al. 2019): ``s(x, y) = 1 - p_y(x)``.
* **APS** (adaptive prediction sets, Romano et al. 2020): cumulative probability mass
  of the labels ranked above the true label plus a uniformly random share of the true
  label's own mass (randomised APS, which gives near-exact marginal coverage). Passing
  ``rng=None`` removes the randomisation and gives the conservative deterministic form.

The weighted variants follow Tibshirani et al. (2019): the calibration quantile is
replaced by a quantile of the calibration scores re-weighted by the density ratio
between the target and the calibration distribution.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- scores


def lac_scores(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 1.0 - P[np.arange(len(y)), y]


def _ranked(P: np.ndarray):
    order = np.argsort(-P, axis=1, kind="stable")
    sorted_p = np.take_along_axis(P, order, axis=1)
    return order, sorted_p


def aps_scores(P: np.ndarray, y: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    order, sorted_p = _ranked(P)
    cum = np.cumsum(sorted_p, axis=1)
    pos = np.argmax(order == y[:, None], axis=1)
    rows = np.arange(len(y))
    p_y = sorted_p[rows, pos]
    prev = cum[rows, pos] - p_y
    u = rng.random(len(y)) if rng is not None else 1.0
    return prev + u * p_y


# ------------------------------------------------------------------------ quantiles


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected ``(1 - alpha)`` quantile of calibration scores."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return np.inf
    return float(np.sort(scores)[k - 1])


def weighted_conformal_threshold(
    scores: np.ndarray, weights: np.ndarray, test_weights: np.ndarray, alpha: float
) -> np.ndarray:
    """Per-test-point threshold from the weighted conformal quantile.

    For a test point with weight ``w_t`` the calibration scores carry mass
    ``w_i / (sum_j w_j + w_t)`` and the test point carries the remaining mass at
    ``+inf``. The threshold is the smallest score whose cumulative mass reaches
    ``1 - alpha``.
    """
    order = np.argsort(scores, kind="stable")
    s = scores[order]
    cw = np.cumsum(weights[order])
    total = cw[-1]
    target = (1.0 - alpha) * (total + np.asarray(test_weights, dtype=float))
    idx = np.searchsorted(cw, target, side="left")
    safe = np.minimum(idx, len(s) - 1)
    return np.where(idx < len(s), s[safe], np.inf)


# ------------------------------------------------------------------------------ sets


def lac_sets(P: np.ndarray, q) -> np.ndarray:
    """Boolean ``(n, K)`` membership matrix; ``q`` is a scalar or a length-n array."""
    q = np.asarray(q, dtype=float)
    if q.ndim == 0:
        q = np.full(P.shape[0], float(q))
    return (1.0 - P) <= q[:, None]


def aps_sets(P: np.ndarray, q, rng: np.random.Generator | None = None) -> np.ndarray:
    """Top-ranked labels whose (randomised) cumulative mass stays within ``q``."""
    q = np.asarray(q, dtype=float)
    if q.ndim == 0:
        q = np.full(P.shape[0], float(q))
    order, sorted_p = _ranked(P)
    prev = np.cumsum(sorted_p, axis=1) - sorted_p
    u = rng.random(P.shape[0])[:, None] if rng is not None else 1.0
    include_sorted = (prev + u * sorted_p) <= q[:, None]
    sets = np.zeros(P.shape, dtype=bool)
    np.put_along_axis(sets, order, include_sorted, axis=1)
    return sets


def evaluate_sets(sets: np.ndarray, y: np.ndarray) -> dict:
    """Marginal coverage, mean set size and fraction of empty sets."""
    n = len(y)
    return {
        "coverage": float(sets[np.arange(n), y].mean()),
        "set_size": float(sets.sum(axis=1).mean()),
        "empty_frac": float((sets.sum(axis=1) == 0).mean()),
    }
