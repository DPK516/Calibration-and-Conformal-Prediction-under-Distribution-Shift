"""Dataset registry.

All datasets ship with scikit-learn or are generated deterministically, so the
whole study runs offline. Splits (not the data) are what vary with the seed.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_classification


def _breast_cancer() -> Tuple[np.ndarray, np.ndarray]:
    d = load_breast_cancer()
    return d.data, d.target


def _wine() -> Tuple[np.ndarray, np.ndarray]:
    d = load_wine()
    return d.data, d.target


def _digits() -> Tuple[np.ndarray, np.ndarray]:
    d = load_digits()
    return d.data, d.target


def _synthetic(**kwargs) -> Callable[[], Tuple[np.ndarray, np.ndarray]]:
    def _make() -> Tuple[np.ndarray, np.ndarray]:
        return make_classification(**kwargs)

    return _make


DATASETS: Dict[str, Callable[[], Tuple[np.ndarray, np.ndarray]]] = {
    "breast_cancer": _breast_cancer,
    "wine": _wine,
    "digits": _digits,
    "syn_linear": _synthetic(
        n_samples=2500, n_features=20, n_informative=10, n_redundant=4,
        n_classes=2, class_sep=1.0, random_state=11,
    ),
    "syn_nonlinear": _synthetic(
        n_samples=2500, n_features=15, n_informative=8, n_redundant=2,
        n_clusters_per_class=4, class_sep=0.8, flip_y=0.02, random_state=12,
    ),
    "syn_imbalanced": _synthetic(
        n_samples=3000, n_features=20, n_informative=8, n_redundant=4,
        weights=[0.88, 0.12], class_sep=0.9, random_state=13,
    ),
    "syn_highdim": _synthetic(
        n_samples=2000, n_features=60, n_informative=10, n_redundant=10,
        class_sep=0.9, random_state=14,
    ),
    "syn_multiclass": _synthetic(
        n_samples=3000, n_features=20, n_informative=10, n_redundant=4,
        n_classes=4, n_clusters_per_class=2, class_sep=0.9, random_state=15,
    ),
    "syn_noisy": _synthetic(
        n_samples=2500, n_features=20, n_informative=8, n_redundant=4,
        flip_y=0.12, class_sep=1.0, random_state=16,
    ),
}


def load_dataset(name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(X, y)`` for a registered dataset, with labels as ints ``0..K-1``."""
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(DATASETS)}")
    X, y = DATASETS[name]()
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)
