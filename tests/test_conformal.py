import numpy as np

from calshift.conformal import (
    aps_scores,
    aps_sets,
    conformal_quantile,
    evaluate_sets,
    lac_scores,
    lac_sets,
    weighted_conformal_threshold,
)


def _simulate(n, K=4, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, K)) * 2
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(K, p=p) for p in P])  # model is exactly calibrated
    return P, y


def test_quantile_finite_sample_correction():
    scores = np.arange(1, 10, dtype=float)  # n = 9
    assert conformal_quantile(scores, 0.2) == 8.0  # ceil(10 * 0.8) = 8
    assert conformal_quantile(scores, 0.01) == np.inf  # k = 10 > n


def test_split_conformal_coverage_lac_and_aps():
    P_cal, y_cal = _simulate(3000, seed=1)
    P_te, y_te = _simulate(6000, seed=2)
    alpha = 0.1
    q = conformal_quantile(lac_scores(P_cal, y_cal), alpha)
    cov = evaluate_sets(lac_sets(P_te, q), y_te)["coverage"]
    assert 0.87 < cov < 0.93

    rng = np.random.default_rng(3)
    q_aps = conformal_quantile(aps_scores(P_cal, y_cal, rng), alpha)
    cov_aps = evaluate_sets(aps_sets(P_te, q_aps, rng), y_te)["coverage"]
    assert 0.87 < cov_aps < 0.93


def test_deterministic_aps_is_conservative():
    P_cal, y_cal = _simulate(2000, seed=4)
    P_te, y_te = _simulate(4000, seed=5)
    q = conformal_quantile(aps_scores(P_cal, y_cal), 0.1)
    assert evaluate_sets(aps_sets(P_te, q), y_te)["coverage"] >= 0.89


def test_weighted_threshold_with_unit_weights_matches_unweighted():
    P_cal, y_cal = _simulate(500, seed=6)
    s = lac_scores(P_cal, y_cal)
    w = np.ones(len(s))
    q_w = weighted_conformal_threshold(s, w, np.ones(10), 0.1)
    assert np.allclose(q_w, conformal_quantile(s, 0.1))


def test_weighted_threshold_grows_with_test_weight():
    scores = np.linspace(0, 1, 200)
    w = np.ones(200)
    q = weighted_conformal_threshold(scores, w, np.array([0.5, 1.0, 50.0]), 0.1)
    assert q[0] <= q[1] <= q[2]


def test_weighted_threshold_upweights_hard_region():
    scores = np.linspace(0, 1, 1000)
    heavy_tail = np.where(scores > 0.8, 5.0, 1.0)
    q_heavy = weighted_conformal_threshold(scores, heavy_tail, np.ones(1), 0.1)[0]
    q_flat = weighted_conformal_threshold(scores, np.ones(1000), np.ones(1), 0.1)[0]
    assert q_heavy > q_flat


def test_set_membership_shapes_and_monotonicity():
    P, _ = _simulate(200, seed=7)
    small, large = lac_sets(P, 0.2), lac_sets(P, 0.8)
    assert small.shape == P.shape
    assert np.all(large >= small)
    assert aps_sets(P, np.inf).all()
