from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from evalarium.experimental.gabriel.benchmarks.core.reporting.stats import (
    ClusterSummary,
    PairedClusterDiff,
    cluster_bootstrap_ci,
    paired_cluster_diff,
)


def test_clusters_weigh_equally() -> None:
    summary = cluster_bootstrap_ci(
        "m",
        [("a", 1.0), ("a", 3.0), ("a", 5.0), ("b", 10.0)],
        resamples=200,
        seed=1,
    )

    assert (summary.metric, summary.clusters, summary.items) == ("m", 2, 4)
    assert summary.mean == pytest.approx(6.5)
    assert 3.0 <= summary.ci_low <= summary.mean <= summary.ci_high <= 10.0
    assert (summary.resamples, summary.confidence) == (200, 0.95)


def test_one_cluster_has_a_point_interval() -> None:
    assert cluster_bootstrap_ci("m", [("a", 2.0), ("a", 4.0)]) == ClusterSummary(
        metric="m",
        clusters=1,
        items=2,
        mean=3.0,
        ci_low=3.0,
        ci_high=3.0,
        resamples=1000,
        confidence=0.95,
    )


def test_the_bootstrap_is_seeded() -> None:
    observations = [(str(index), float(index % 7)) for index in range(20)]

    first = cluster_bootstrap_ci("m", observations, seed=3, resamples=50)
    again = cluster_bootstrap_ci("m", observations, seed=3, resamples=50)
    other = cluster_bootstrap_ci("m", observations, seed=4, resamples=50)

    assert first == again
    assert (first.ci_low, first.ci_high) != (other.ci_low, other.ci_high)


def test_a_wider_confidence_widens_the_interval() -> None:
    observations = [(str(index), float(index)) for index in range(30)]

    narrow = cluster_bootstrap_ci("m", observations, confidence=0.5, resamples=400)
    wide = cluster_bootstrap_ci("m", observations, confidence=0.99, resamples=400)

    assert wide.ci_low < narrow.ci_low < narrow.ci_high < wide.ci_high


def test_the_interval_indices_stay_in_range() -> None:
    summary = cluster_bootstrap_ci(
        "m",
        [("a", 0.0), ("b", 1.0)],
        confidence=0.0,
        resamples=4,
    )

    assert 0.0 <= summary.ci_low <= summary.ci_high <= 1.0


@dataclass(kw_only=True, slots=True)
class _Draws:
    """A stand-in RNG: resample ``k`` draws index ``k`` every time."""

    seeds: list[int | None] = field(default_factory=list[int | None])
    calls: int = 0

    def __call__(self, seed: int | None) -> _Draws:
        self.seeds.append(seed)
        self.calls = 0
        return self

    def randrange(self, n: int) -> int:
        index = self.calls // n
        self.calls += 1
        return index


@pytest.mark.parametrize(
    ("confidence", "interval"),
    [(0.5, (2.0, 7.0)), (1.0, (0.0, 9.0)), (-1.0, (9.0, 0.0))],
)
def test_the_interval_takes_clamped_percentiles(
    monkeypatch: pytest.MonkeyPatch,
    confidence: float,
    interval: tuple[float, float],
) -> None:
    draws = _Draws()
    monkeypatch.setattr("random.Random", draws)
    observations = [(str(index), float(index)) for index in range(10)]

    summary = cluster_bootstrap_ci(
        "m",
        observations,
        resamples=10,
        confidence=confidence,
    )

    assert (summary.ci_low, summary.ci_high) == interval
    assert draws.seeds == [0]


def test_a_paired_diff_passes_its_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    draws = _Draws()
    monkeypatch.setattr("random.Random", draws)

    paired_cluster_diff("m", {"a": 1.0, "b": 2.0}, {"a": 0.0, "b": 0.0}, resamples=2)
    paired_cluster_diff(
        "m",
        {"a": 1.0, "b": 2.0},
        {"a": 0.0, "b": 0.0},
        resamples=2,
        seed=5,
    )

    assert draws.seeds == [0, 5]


def test_no_observations_is_an_error() -> None:
    with pytest.raises(ValueError, match="no observations provided for metric 'm'"):
        cluster_bootstrap_ci("m", [])


def test_a_paired_diff_uses_shared_clusters() -> None:
    diff = paired_cluster_diff(
        "m",
        {"a": 3.0, "b": 5.0, "only_t": 100.0},
        {"a": 1.0, "b": 2.0, "only_c": -100.0},
        resamples=100,
    )

    assert (diff.metric, diff.shared_clusters) == ("m", 2)
    assert diff.mean_diff == pytest.approx(2.5)
    assert 2.0 <= diff.ci_low <= diff.ci_high <= 3.0


def test_one_shared_cluster_has_a_point_interval() -> None:
    assert paired_cluster_diff("m", {"a": 3.0}, {"a": 1.0}) == PairedClusterDiff(
        metric="m",
        shared_clusters=1,
        mean_diff=2.0,
        ci_low=2.0,
        ci_high=2.0,
        resamples=1000,
        confidence=0.95,
    )


def test_a_paired_diff_needs_shared_clusters() -> None:
    with pytest.raises(ValueError, match="no shared clusters for paired metric 'm'"):
        paired_cluster_diff("m", {"a": 1.0}, {"b": 1.0})


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
