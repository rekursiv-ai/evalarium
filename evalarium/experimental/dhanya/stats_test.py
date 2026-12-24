from __future__ import annotations

import math

import pytest

from evalarium.experimental.dhanya.stats import (
    cluster_bootstrap_ci,
    paired_cluster_diff,
    pass_at_k,
    pass_pow_k,
)


def test_pass_at_k_and_pass_pow_k_exact_and_validation():
    assert pass_at_k(5, 0, 1) == 0.0
    assert pass_at_k(5, 5, 1) == 1.0
    assert pass_at_k(5, 3, 3) == 1.0
    assert math.isclose(pass_at_k(4, 2, 2), 5.0 / 6.0)

    assert pass_pow_k(5, 0, 1) == 0.0
    assert pass_pow_k(5, 5, 5) == 1.0
    assert math.isclose(pass_pow_k(4, 2, 1), 0.5)
    assert math.isclose(pass_pow_k(4, 2, 2), 0.25)
    assert math.isclose(pass_pow_k(4, 2, 3), 0.125)
    assert math.isclose(pass_pow_k(1, 1, 1), 1.0)

    for fn in (pass_at_k, pass_pow_k):
        with pytest.raises(ValueError, match="1 <= k <= n"):
            fn(0, 0, 1)
        with pytest.raises(ValueError, match="1 <= k <= n"):
            fn(2, 1, 0)
        with pytest.raises(ValueError, match="1 <= k <= n"):
            fn(2, 1, 3)
        with pytest.raises(ValueError, match="0 <= c <= n"):
            fn(2, -1, 1)
        with pytest.raises(ValueError, match="0 <= c <= n"):
            fn(2, 3, 1)


def test_cluster_bootstrap_ci_and_paired_diff():
    single = cluster_bootstrap_ci([("t1", 0.5), ("t1", 1.0)], resamples=50, seed=1)
    assert single.clusters == 1
    assert math.isclose(single.mean, 0.75)
    assert single.ci_low == single.ci_high == 0.75

    multi = cluster_bootstrap_ci(
        [("t1", 0.0), ("t2", 1.0), ("t3", 0.5)],
        resamples=200,
        seed=42,
    )
    assert multi.clusters == 3
    assert math.isclose(multi.mean, 0.5)
    assert multi.ci_low <= multi.mean <= multi.ci_high

    default_obs = [
        ("c1", 0.0),
        ("c2", 0.1),
        ("c3", 0.35),
        ("c4", 0.6),
        ("c5", 0.9),
        ("c6", 1.0),
    ]
    default_ci = cluster_bootstrap_ci(default_obs)
    assert default_ci.resamples == 1000
    assert default_ci == cluster_bootstrap_ci(default_obs, resamples=1000, seed=0)
    assert cluster_bootstrap_ci(
        default_obs,
        resamples=15,
        seed=0,
    ) != cluster_bootstrap_ci(default_obs, resamples=15, seed=1)

    diff = paired_cluster_diff(
        [("t1", 0.0), ("t2", 0.5), ("only_base", 1.0)],
        [("t1", 1.0), ("t2", 1.0), ("only_treat", 0.0)],
        resamples=200,
        seed=7,
    )
    assert diff.clusters == 2
    assert math.isclose(diff.mean, 0.75)
    assert diff.ci_low >= 0.5

    default_base = [(f"c{i}", 0.0) for i in range(6)]
    default_treat = [
        ("c0", 0.0),
        ("c1", 0.05),
        ("c2", 0.2),
        ("c3", 0.55),
        ("c4", 0.85),
        ("c5", 1.0),
    ]
    default_diff = paired_cluster_diff(default_base, default_treat)
    assert default_diff.resamples == 1000
    assert default_diff == paired_cluster_diff(
        default_base,
        default_treat,
        resamples=1000,
        seed=0,
    )
    assert paired_cluster_diff(
        default_base,
        default_treat,
        resamples=5,
        seed=0,
    ) != paired_cluster_diff(default_base, default_treat, resamples=5, seed=1)

    with pytest.raises(ValueError, match="Non-finite"):
        cluster_bootstrap_ci([("t1", math.nan)])
    with pytest.raises(ValueError, match="at least one cluster"):
        cluster_bootstrap_ci([])
    with pytest.raises(ValueError, match="resamples"):
        cluster_bootstrap_ci([("t1", 1.0)], resamples=0)
    with pytest.raises(ValueError, match="confidence"):
        cluster_bootstrap_ci([("t1", 1.0)], confidence=1.0)
    with pytest.raises(ValueError, match="No shared clusters"):
        paired_cluster_diff([("a", 0.0)], [("b", 1.0)])


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
