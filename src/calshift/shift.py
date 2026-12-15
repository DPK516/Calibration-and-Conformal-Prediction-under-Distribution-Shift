"""Controlled distribution shifts applied to a held-out test set, and a
classifier-based density-ratio estimator used by weighted conformal prediction."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_SHIFTS: Dict[str, dict] = {
    "iid": {"kind": "none"},
    "cov_mild": {"kind": "covariate", "gamma": 1.0},
    "cov_strong": {"kind": "covariate", "gamma": 2.0},
    "noise_mild": {"kind": "noise", "sigma": 0.5},
    "noise_strong": {"kind": "noise", "sigma": 1.0},
}


def covariate_shift_indices(
    X_train: np.ndarray,
    X_test: np.ndarray,
    gamma: float,
    rng: np.random.Generator,
    keep_fraction: float = 0.6,
) -> np.ndarray:
    """Exponentially tilt the test set along the first principal component.

    Test points are subsampled without replacement with probability proportional to
    ``exp(gamma * z)``, where ``z`` is the standardised projection onto the leading
    principal direction of the training data. ``P(y | x)`` is unchanged, so this is a
    pure covariate shift.
    """
    scaler = StandardScaler().fit(X_train)
    pca = PCA(n_components=1, svd_solver="full").fit(scaler.transform(X_train))
    z_train = pca.transform(scaler.transform(X_train))[:, 0]
    z = (pca.transform(scaler.transform(X_test))[:, 0] - z_train.mean()) / (z_train.std() + 1e-12)
    z = np.clip(z, -4.0, 4.0)
    p = np.exp(gamma * z)
    p /= p.sum()
    m = max(int(round(keep_fraction * len(X_test))), 20)
    m = min(m, len(X_test))
    return rng.choice(len(X_test), size=m, replace=False, p=p)


def noise_shift(
    X_train: np.ndarray, X_test: np.ndarray, sigma: float, rng: np.random.Generator
) -> np.ndarray:
    """Add Gaussian noise with standard deviation ``sigma`` times each feature's std."""
    scale = X_train.std(axis=0)
    return X_test + sigma * scale * rng.standard_normal(X_test.shape)


def apply_shift(
    spec: dict,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    rng: np.random.Generator,
    keep_fraction: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the shifted ``(X, y)`` test set described by ``spec``."""
    kind = spec["kind"]
    if kind == "none":
        return X_test.copy(), y_test.copy()
    if kind == "covariate":
        idx = covariate_shift_indices(X_train, X_test, spec["gamma"], rng, keep_fraction)
        return X_test[idx], y_test[idx]
    if kind == "noise":
        return noise_shift(X_train, X_test, spec["sigma"], rng), y_test.copy()
    raise ValueError(f"Unknown shift kind '{kind}'")


def estimate_density_ratio(
    X_source: np.ndarray,
    X_target: np.ndarray,
    seed: int = 0,
    clip: Tuple[float, float] = (0.02, 30.0),
    n_splits: int = 5,
    n_components: int = 10,
    C: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Estimate ``w(x) = p_target(x) / p_source(x)`` with a domain classifier.

    Features are standardised and projected on the leading principal components of the
    source sample. A strongly regularised logistic regression on the components and
    their squares (so that mean *and* variance shifts are visible) separates source from
    target samples. Cross-fitted predictions avoid overfitting to the points being
    weighted. Returns ``(w_source, w_target, auc)`` where ``auc`` (cross-fitted domain
    classifier ROC-AUC) doubles as a scalar measure of shift severity.
    """
    scaler = StandardScaler().fit(X_source)
    A, B = scaler.transform(X_source), scaler.transform(X_target)
    pca = PCA(n_components=min(n_components, A.shape[1]), svd_solver="full").fit(A)
    A, B = pca.transform(A), pca.transform(B)
    Z = np.vstack([A, B])
    Z = np.hstack([Z, Z**2])
    d = np.r_[np.zeros(len(A)), np.ones(len(B))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, Z, d, cv=cv, method="predict_proba")[:, 1]
    auc = float(roc_auc_score(d, p))
    p = np.clip(p, 1e-3, 1 - 1e-3)
    w = (len(A) / len(B)) * p / (1 - p)
    w = np.clip(w, clip[0], clip[1])
    return w[: len(A)], w[len(A):], auc
