import numpy as np
import pandas as pd

from calshift.stats import (
    average_ranks,
    bootstrap_mean_ci,
    cd_groups,
    friedman_nemenyi,
    nemenyi_critical_difference,
)


def test_critical_difference_matches_published_value():
    # Demsar (2006): q_0.05 for k = 4 is 2.569, so CD = 2.569 * sqrt(4*5 / (6N)).
    n = 14
    expected = 2.569 * np.sqrt(4 * 5 / (6 * n))
    assert np.isclose(nemenyi_critical_difference(4, n, 0.05), expected, atol=5e-3)


def test_average_ranks_with_ties():
    t = pd.DataFrame({"a": [1, 1], "b": [2, 1], "c": [3, 3]})
    r = average_ranks(t)
    assert np.isclose(r["a"], 1.25) and np.isclose(r["b"], 1.75) and np.isclose(r["c"], 3.0)
    assert np.isclose(r.sum(), 3 * (3 + 1) / 2)


def test_friedman_nemenyi_separates_clearly_different_treatments():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(40, 1))
    t = pd.DataFrame({
        "good": base[:, 0] + 0.0 + 0.05 * rng.normal(size=40),
        "mid": base[:, 0] + 1.0 + 0.05 * rng.normal(size=40),
        "bad": base[:, 0] + 2.0 + 0.05 * rng.normal(size=40),
    })
    res = friedman_nemenyi(t)
    assert res["p_value"] < 1e-6
    assert res["avg_ranks"].idxmin() == "good"
    assert res["pairwise_p"].loc["good", "bad"] < 0.01


def test_friedman_nemenyi_no_difference_gives_large_p():
    rng = np.random.default_rng(1)
    t = pd.DataFrame(rng.normal(size=(40, 4)), columns=list("abcd"))
    assert friedman_nemenyi(t)["p_value"] > 0.01


def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(0).normal(1.0, 1.0, size=200)
    mean, lo, hi = bootstrap_mean_ci(x, 500)
    assert lo < mean < hi
    assert lo < 1.0 < hi


def test_cd_groups():
    ranks = pd.Series({"a": 1.0, "b": 1.3, "c": 3.0, "d": 3.2})
    assert cd_groups(ranks, 0.5) == [(0, 1), (2, 3)]
