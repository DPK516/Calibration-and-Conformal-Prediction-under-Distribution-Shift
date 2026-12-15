import numpy as np

from calshift.metrics import (
    accuracy,
    brier_score,
    expected_calibration_error,
    log_loss,
    reliability_bins,
)


def test_accuracy_and_log_loss_perfect_predictions():
    P = np.array([[1.0, 0.0], [0.0, 1.0]])
    y = np.array([0, 1])
    assert accuracy(P, y) == 1.0
    assert log_loss(P, y) < 1e-9
    assert brier_score(P, y) == 0.0


def test_brier_score_uniform_binary():
    P = np.full((4, 2), 0.5)
    y = np.array([0, 1, 0, 1])
    assert np.isclose(brier_score(P, y), 0.5)


def test_ece_zero_for_calibrated_constant_confidence():
    rng = np.random.default_rng(0)
    n = 20000
    conf = 0.8
    y = (rng.random(n) < conf).astype(int)  # class 1 correct with probability 0.8
    P = np.column_stack([np.full(n, 1 - conf), np.full(n, conf)])
    assert expected_calibration_error(P, y) < 0.02


def test_ece_detects_overconfidence():
    n = 1000
    y = np.zeros(n, dtype=int)
    y[: n // 2] = 1  # 50% accuracy when always predicting class 1 with 0.95
    P = np.column_stack([np.full(n, 0.05), np.full(n, 0.95)])
    assert np.isclose(expected_calibration_error(P, y), 0.45, atol=1e-9)


def test_reliability_bins_sum_to_n():
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(3), size=500)
    y = rng.integers(0, 3, size=500)
    count, conf, correct = reliability_bins(P, y, 10)
    assert count.sum() == 500
    assert correct.sum() <= count.sum()
