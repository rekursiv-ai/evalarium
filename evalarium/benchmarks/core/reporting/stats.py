"""Cluster-level bootstrap and paired comparison helpers.

Respects the independent sampling unit (conversation, TaskSpec, pair_id, trace,
episode) rather than treating correlated child QA items as independent draws.
Does not produce cross-panel scalar averages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import random


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence


@dataclass(frozen=True, slots=True, kw_only=True)
class ClusterSummary:
    """Point estimate and deterministic cluster-bootstrap interval for one metric."""

    metric: str
    clusters: int
    items: int
    mean: float
    ci_low: float
    ci_high: float
    resamples: int
    confidence: float


@dataclass(frozen=True, slots=True, kw_only=True)
class PairedClusterDiff:
    """Paired treatment-minus-control difference clustered on independent units."""

    metric: str
    shared_clusters: int
    mean_diff: float
    ci_low: float
    ci_high: float
    resamples: int
    confidence: float


def cluster_bootstrap_ci(
    metric: str,
    observations: Iterable[tuple[str, float]],
    *,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> ClusterSummary:
    """Compute an equal-cluster-weight mean and its bootstrap interval.

    Args:
      metric: The metric's name.
      observations: ``(cluster_id, value)`` pairs; each cluster's values are
        averaged before the clusters are.
      resamples: Bootstrap resamples of the cluster means.
      confidence: The interval's coverage.
      seed: The resampling seed.

    Returns:
      summary: The mean of cluster means and its interval.

    Raises:
      ValueError: If there are no observations.

    """
    groups = _group_cluster_means(observations)
    if not groups:
        raise ValueError(f"no observations provided for metric {metric!r}")
    cluster_means = [mean for _, mean, _ in groups]
    ci_low, ci_high = _bootstrap_interval(
        cluster_means,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    return ClusterSummary(
        metric=metric,
        clusters=len(groups),
        items=sum(count for _, _, count in groups),
        mean=sum(cluster_means) / len(cluster_means),
        ci_low=ci_low,
        ci_high=ci_high,
        resamples=resamples,
        confidence=confidence,
    )


def paired_cluster_diff(
    metric: str,
    treatment: Mapping[str, float],
    control: Mapping[str, float],
    *,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedClusterDiff:
    """Compute the paired ``treatment - control`` mean and its bootstrap interval.

    Args:
      metric: The metric's name.
      treatment: Each cluster's treatment value.
      control: Each cluster's control value.
      resamples: Bootstrap resamples of the differences.
      confidence: The interval's coverage.
      seed: The resampling seed.

    Returns:
      diff: The mean difference over the clusters both arms share.

    Raises:
      ValueError: If the arms share no cluster.

    """
    shared = sorted(set(treatment) & set(control))
    if not shared:
        raise ValueError(f"no shared clusters for paired metric {metric!r}")
    diffs = [treatment[cid] - control[cid] for cid in shared]
    ci_low, ci_high = _bootstrap_interval(
        diffs,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    return PairedClusterDiff(
        metric=metric,
        shared_clusters=len(shared),
        mean_diff=sum(diffs) / len(diffs),
        ci_low=ci_low,
        ci_high=ci_high,
        resamples=resamples,
        confidence=confidence,
    )


def _group_cluster_means(
    items: Iterable[tuple[str, float]],
) -> list[tuple[str, float, int]]:
    """Return each cluster's id, mean value, and item count, sorted by id."""
    buckets: dict[str, list[float]] = {}
    for cluster_id, value in items:
        buckets.setdefault(cluster_id, []).append(value)
    return [
        (cid, sum(vals) / len(vals), len(vals)) for cid, vals in sorted(buckets.items())
    ]


def _bootstrap_interval(
    values: Sequence[float],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> tuple[float, float]:
    """Return the percentile bootstrap interval of the mean of ``values``."""
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)  # noqa: S311 -- Bootstrap resampling needs no cryptographic RNG.
    n = len(values)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)
    )
    alpha = (1.0 - confidence) / 2.0
    low = max(0, min(resamples - 1, int(alpha * resamples)))
    high = max(0, min(resamples - 1, int((1.0 - alpha) * resamples)))
    return means[low], means[high]


__all__ = [
    "ClusterSummary",
    "PairedClusterDiff",
    "cluster_bootstrap_ci",
    "paired_cluster_diff",
]
