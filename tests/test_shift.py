import numpy as np

from calshift.data import load_dataset
from calshift.experiment import split_data
from calshift.shift import (
    DEFAULT_SHIFTS,
    apply_shift,
    covariate_shift_indices,
    estimate_density_ratio,
    noise_shift,
)


def _split():
    X, y = load_dataset("syn_linear")
    return split_data(X, y, seed=0, test_size=0.3, cal_size=0.2)


def test_split_sizes_and_disjointness():
    X, y = load_dataset("syn_linear")
    X_tr, y_tr, X_cal, y_cal, X_te, y_te = split_data(X, y, 0, 0.3, 0.2)
    assert len(y_te) == int(round(0.3 * len(y)))
    assert abs(len(y_cal) - 0.2 * len(y)) <= 2
    assert len(y_tr) + len(y_cal) + len(y_te) == len(y)


def test_covariate_shift_keeps_labels_aligned_and_subsamples():
    X_tr, y_tr, _, _, X_te, y_te = _split()
    rng = np.random.default_rng(0)
    idx = covariate_shift_indices(X_tr, X_te, 2.0, rng, keep_fraction=0.6)
    assert len(idx) == int(round(0.6 * len(X_te)))
    assert len(np.unique(idx)) == len(idx)
    Xs, ys = apply_shift(DEFAULT_SHIFTS["cov_strong"], X_tr, X_te, y_te, np.random.default_rng(0))
    assert Xs.shape[1] == X_te.shape[1] and len(Xs) == len(ys)


def test_noise_shift_changes_features_not_labels():
    X_tr, y_tr, _, _, X_te, y_te = _split()
    Xs, ys = apply_shift(DEFAULT_SHIFTS["noise_strong"], X_tr, X_te, y_te, np.random.default_rng(0))
    assert np.array_equal(ys, y_te)
    assert not np.allclose(Xs, X_te)
    extra = (Xs - X_te).std(axis=0) / X_tr.std(axis=0)
    assert np.allclose(extra, 1.0, atol=0.15)


def test_noise_shift_zero_sigma_is_identity():
    X_tr, _, _, _, X_te, _ = _split()
    assert np.allclose(noise_shift(X_tr, X_te, 0.0, np.random.default_rng(0)), X_te)


def test_density_ratio_detects_shift():
    X_tr, y_tr, X_cal, _, X_te, y_te = _split()
    w_c, w_t, auc_iid = estimate_density_ratio(X_cal, X_te, seed=0)
    assert auc_iid < 0.6
    assert 0.7 < w_t.mean() < 1.5
    Xs, _ = apply_shift(DEFAULT_SHIFTS["noise_strong"], X_tr, X_te, y_te, np.random.default_rng(0))
    _, _, auc_shift = estimate_density_ratio(X_cal, Xs, seed=0)
    assert auc_shift > auc_iid + 0.15


def test_density_ratio_weights_are_bounded():
    X_tr, _, X_cal, _, X_te, y_te = _split()
    Xs, _ = apply_shift(DEFAULT_SHIFTS["noise_strong"], X_tr, X_te, y_te, np.random.default_rng(0))
    w_c, w_t, _ = estimate_density_ratio(X_cal, Xs, seed=0)
    assert w_c.min() >= 0.02 and w_t.max() <= 30.0
