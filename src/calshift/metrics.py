"""Scoring rules and calibration metrics."""
from __future__ import annotations

from typing import Tuple

import numpy as np

EPS = 1e-12


def accuracy(P: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(P, axis=1) == y))


def log_loss(P: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log-likelihood of the true class."""
    p = np.clip(P[np.arange(len(y)), y], EPS, 1.0)
    return float(-np.mean(np.log(p)))


def brier_score(P: np.ndarray, y: np.ndarray) -> float:
    """Multiclass Brier score: mean over samples of the squared error summed over classes."""
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def reliability_bins(
    P: np.ndarray, y: np.ndarray, n_bins: int = 10
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-label reliability statistics.

    Returns per-bin ``(count, sum_confidence, sum_correct)`` using equal-width bins
    on ``[0, 1]``; the right edge of the last bin is inclusive.
    """
    conf = P.max(axis=1)
    correct = (np.argmax(P, axis=1) == y).astype(float)
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    count = np.bincount(idx, minlength=n_bins).astype(float)
    sum_conf = np.bincount(idx, weights=conf, minlength=n_bins)
    sum_correct = np.bincount(idx, weights=correct, minlength=n_bins)
    return count, sum_conf, sum_correct


def expected_calibration_error(P: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Top-label expected calibration error with equal-width bins."""
    count, sum_conf, sum_correct = reliability_bins(P, y, n_bins)
    n = count.sum()
    nz = count > 0
    gap = np.abs(sum_correct[nz] / count[nz] - sum_conf[nz] / count[nz])
    return float(np.sum(count[nz] / n * gap))
