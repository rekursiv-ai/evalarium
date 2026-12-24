"""Deterministic pass@k and cluster-bootstrap statistics for eval matrices."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import math
import random


if TYPE_CHECKING:
    from collections.abc import Sequence


__all__ = [
    "BootstrapInterval",
    "cluster_bootstrap_ci",
    "paired_cluster_diff",
    "pass_at_k",
    "pass_pow_k",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class BootstrapInterval:
    """Point estimate and deterministic percentile bootstrap interval."""

    mean: float
    ci_low: float
    ci_high: float
    clusters: int
    resamples: int
    confidence: float


def pass_at_k(n: int, c: int, k: int) -> float:
    """Compute the unbiased ``1 - C(n - c, k) / C(n, k)`` pass@k estimator.

    Args:
        n: Total number of attempts evaluated for the task.
        c: Number of passing attempts among ``n``.
        k: Target sample size ``1 <= k <= n``.

    Returns:
        probability: Unbiased pass@k probability in ``[0.0, 1.0]``.

    """
    if n < 1 or k < 1 or k > n:
        raise ValueError(f"Expected 1 <= k <= n, got n={n}, k={k}.")
    if c < 0 or c > n:
        raise ValueError(f"Expected 0 <= c <= n, got c={c}, n={n}.")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_pow_k(n: int, c: int, k: int) -> float:
    """Compute the ``pass^k = (c / n) ** k`` consistency estimator.

    Measures the probability that all ``k`` independent attempts succeed
    (contrasting with ``pass_at_k``, which measures at least one success).

    Args:
        n: Total number of attempts evaluated for the task.
        c: Number of passing attempts among ``n``.
        k: Target consecutive-success count ``1 <= k <= n``.

    Returns:
        probability: Estimated ``pass^k`` reliability in ``[0.0, 1.0]``.

    """
    if n < 1 or k < 1 or k > n:
        raise ValueError(f"Expected 1 <= k <= n, got n={n}, k={k}.")
    if c < 0 or c > n:
        raise ValueError(f"Expected 0 <= c <= n, got c={c}, n={n}.")
    return float((c / n) ** k)


def cluster_bootstrap_ci(
    observations: Sequence[tuple[str, float]],
    *,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapInterval:
    """Compute equal-cluster-weight mean and deterministic bootstrap CI.

    Args:
        observations: Sequence of ``(cluster_id, score)`` pairs.
        resamples: Number of bootstrap resamples.
        confidence: Confidence level strictly between ``0`` and ``1``.
        seed: Deterministic RNG seed for reproducible resampling.

    Returns:
        interval: Point mean and percentile bootstrap confidence bounds.

    """
    grouped = _group_cluster_means(observations)
    return _bootstrap_means(
        list(grouped.values()),
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )


def paired_cluster_diff(
    baseline: Sequence[tuple[str, float]],
    treatment: Sequence[tuple[str, float]],
    *,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapInterval:
    """Compute paired ``treatment - baseline`` difference across shared clusters.

    Args:
        baseline: Sequence of ``(cluster_id, score)`` pairs for the baseline arm.
        treatment: Sequence of ``(cluster_id, score)`` pairs for the candidate arm.
        resamples: Number of bootstrap resamples.
        confidence: Confidence level strictly between ``0`` and ``1``.
        seed: Deterministic RNG seed for reproducible resampling.

    Returns:
        interval: Paired mean delta and percentile bootstrap confidence bounds.

    """
    base_means = _group_cluster_means(baseline)
    treat_means = _group_cluster_means(treatment)
    shared = sorted(set(base_means) & set(treat_means))
    if not shared:
        raise ValueError(
            "No shared clusters between baseline and treatment.",  # pragma: no mutate[diagnostic-text] -- Human-readable error text.
        )
    diffs = [treat_means[cid] - base_means[cid] for cid in shared]
    return _bootstrap_means(
        diffs,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )


def _group_cluster_means(observations: Sequence[tuple[str, float]]) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for cluster_id, value in observations:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite observation for cluster {cluster_id!r}.")
        buckets[cluster_id].append(value)
    return {
        cluster_id: sum(vals) / len(vals)
        for cluster_id, vals in sorted(buckets.items())
    }


def _bootstrap_means(
    values: Sequence[float],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> BootstrapInterval:
    if not values:
        raise ValueError("Bootstrap requires at least one cluster value.")
    if resamples < 1:
        raise ValueError("resamples must be positive.")
    if math.isnan(confidence) or confidence <= 0.0 or confidence >= 1.0:
        raise ValueError("confidence must lie strictly in (0, 1).")

    n = len(values)
    point = sum(values) / n
    if n == 1:
        return BootstrapInterval(
            mean=point,
            ci_low=point,
            ci_high=point,
            clusters=1,
            resamples=resamples,
            confidence=confidence,
        )

    rng = random.Random(seed)  # noqa: S311 -- Deterministic seeded statistical bootstrap.
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)
    )
    alpha = (1.0 - confidence) / 2.0
    low_idx = min(resamples - 1, max(0, int(alpha * resamples)))
    high_idx = min(resamples - 1, max(0, int((1.0 - alpha) * resamples)))
    return BootstrapInterval(
        mean=point,
        ci_low=means[low_idx],
        ci_high=means[high_idx],
        clusters=n,
        resamples=resamples,
        confidence=confidence,
    )
