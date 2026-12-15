import numpy as np
import pytest

from calshift.calibration import CALIBRATOR_NAMES, build_calibrator
from calshift.metrics import log_loss


def _overconfident_data(n=4000, K=3, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, K)) * 1.5
    p_true = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(K, p=p) for p in p_true])
    over = logits * 3.0  # sharpen: classic overconfidence
    P = np.exp(over) / np.exp(over).sum(1, keepdims=True)
    return P, y


@pytest.mark.parametrize("name", CALIBRATOR_NAMES)
def test_outputs_are_valid_distributions(name):
    P, y = _overconfident_data(n=800)
    cal = build_calibrator(name).fit(P, y)
    Q = cal.transform(P)
    assert Q.shape == P.shape
    assert np.all(Q >= 0)
    assert np.allclose(Q.sum(axis=1), 1.0)


def test_temperature_scaling_reduces_log_loss_and_softens():
    P, y = _overconfident_data()
    cal = build_calibrator("temperature").fit(P, y)
    assert cal.T_ > 1.5  # recovers that the model was too sharp
    assert log_loss(cal.transform(P), y) < log_loss(P, y)


def test_platt_and_isotonic_do_not_hurt_log_loss_on_overconfident_data():
    P, y = _overconfident_data()
    base = log_loss(P, y)
    for name in ["platt", "isotonic"]:
        Q = build_calibrator(name).fit(P, y).transform(P)
        assert log_loss(Q, y) < base


def test_identity_returns_same_probabilities():
    P, y = _overconfident_data(n=100)
    Q = build_calibrator("none").fit(P, y).transform(P)
    assert np.allclose(Q, P, atol=1e-9)


def test_missing_class_in_calibration_data_is_handled():
    P, y = _overconfident_data(n=300, K=3)
    keep = y != 2
    for name in ["platt", "isotonic"]:
        Q = build_calibrator(name).fit(P[keep], y[keep]).transform(P)
        assert np.all(np.isfinite(Q))


def test_unknown_calibrator_raises():
    with pytest.raises(KeyError):
        build_calibrator("bogus")
