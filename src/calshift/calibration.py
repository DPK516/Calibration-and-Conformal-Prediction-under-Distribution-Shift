"""Post-hoc probability calibrators.

Every calibrator is fitted on held-out ``(P, y)`` where ``P`` is an ``(n, K)``
matrix of predicted class probabilities, and maps new probability matrices to
calibrated ones whose rows sum to one.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

CALIBRATOR_NAMES = ["none", "platt", "isotonic", "temperature"]


def _normalize(P: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    P = np.clip(P, eps, None)
    return P / P.sum(axis=1, keepdims=True)


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class IdentityCalibrator:
    """Leaves probabilities untouched (the uncalibrated baseline)."""

    def fit(self, P: np.ndarray, y: np.ndarray) -> "IdentityCalibrator":
        return self

    def transform(self, P: np.ndarray) -> np.ndarray:
        return _normalize(P)


class PlattCalibrator:
    """One-vs-rest sigmoid (Platt) scaling on the logit of each class probability."""

    def __init__(self, C: float = 1e4) -> None:
        self.C = C
        self.models_: list = []

    def fit(self, P: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.models_ = []
        for k in range(P.shape[1]):
            yk = (y == k).astype(int)
            if yk.min() == yk.max():  # class absent (or only class) in calibration data
                self.models_.append(float(yk[0]))
                continue
            lr = LogisticRegression(C=self.C, max_iter=1000)
            lr.fit(_logit(P[:, [k]]), yk)
            self.models_.append(lr)
        return self

    def transform(self, P: np.ndarray) -> np.ndarray:
        cols = []
        for k, m in enumerate(self.models_):
            if isinstance(m, float):
                cols.append(np.full(P.shape[0], m))
            else:
                cols.append(m.predict_proba(_logit(P[:, [k]]))[:, 1])
        return _normalize(np.column_stack(cols), eps=1e-6)


class IsotonicCalibrator:
    """One-vs-rest isotonic regression on each class probability."""

    def __init__(self) -> None:
        self.models_: list = []

    def fit(self, P: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.models_ = []
        for k in range(P.shape[1]):
            yk = (y == k).astype(float)
            if yk.min() == yk.max():
                self.models_.append(float(yk[0]))
                continue
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(P[:, k], yk)
            self.models_.append(iso)
        return self

    def transform(self, P: np.ndarray) -> np.ndarray:
        cols = []
        for k, m in enumerate(self.models_):
            if isinstance(m, float):
                cols.append(np.full(P.shape[0], m))
            else:
                cols.append(m.predict(P[:, k]))
        return _normalize(np.column_stack(cols), eps=1e-4)


class TemperatureCalibrator:
    """Single-parameter temperature scaling of the log-probabilities."""

    def __init__(self, bounds: tuple = (0.05, 20.0)) -> None:
        self.bounds = bounds
        self.T_: float = 1.0

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, P: np.ndarray, y: np.ndarray) -> "TemperatureCalibrator":
        logits = np.log(np.clip(P, 1e-12, None))
        n = len(y)

        def nll(log_t: float) -> float:
            Q = self._softmax(logits / np.exp(log_t))
            return float(-np.mean(np.log(np.clip(Q[np.arange(n), y], 1e-12, None))))

        res = minimize_scalar(
            nll, bounds=(np.log(self.bounds[0]), np.log(self.bounds[1])), method="bounded"
        )
        self.T_ = float(np.exp(res.x))
        return self

    def transform(self, P: np.ndarray) -> np.ndarray:
        logits = np.log(np.clip(P, 1e-12, None))
        return _normalize(self._softmax(logits / self.T_))


def build_calibrator(name: str):
    if name == "none":
        return IdentityCalibrator()
    if name == "platt":
        return PlattCalibrator()
    if name == "isotonic":
        return IsotonicCalibrator()
    if name == "temperature":
        return TemperatureCalibrator()
    raise KeyError(f"Unknown calibrator '{name}'. Available: {CALIBRATOR_NAMES}")
