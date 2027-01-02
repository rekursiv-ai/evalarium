"""Deterministic pass@k, cluster-bootstrap statistics, and RunReceipt comparison."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import argparse
import math
import random

from treekle import PlainTree, json_loads

from evalarium.experimental.gabriel.evals.core.evidence.receipts import (
    RunReceipt,
    load_receipts,
)
from evalarium.experimental.gabriel.shared.lib.files import write_json
from evalarium.experimental.gabriel.shared.lib.records import plain_dict


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


_COMPLETE_STATUSES = frozenset({"complete", "completed"})
_FAILED_STATUSES = frozenset({"failed", "error"})
_CLUSTER_MODES = frozenset({"auto", "case", "eval", "campaign", "run"})


@dataclass(frozen=True, slots=True, kw_only=True)
class BootstrapInterval:
    """Point estimate and deterministic percentile bootstrap interval."""

    mean: float
    ci_low: float
    ci_high: float
    clusters: int
    resamples: int
    confidence: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ArmReceiptSummary:
    """Aggregated completion rates, metric interval, and pass@k for one arm."""

    name: str
    total_runs: int
    complete_runs: int
    failed_runs: int
    incomplete_runs: int
    completion_rate: float
    failure_rate: float
    metric_observations: int
    interval: BootstrapInterval | None
    pass_at_k: dict[str, float]
    pass_pow_k: dict[str, float]


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceiptStatsComparison:
    """Statistical comparison between baseline and treatment RunReceipts."""

    metric: str
    cluster_mode: str
    baseline: ArmReceiptSummary
    treatment: ArmReceiptSummary
    paired_diff: BootstrapInterval | None

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this comparison report into a Treekle-safe dictionary.

        Returns:
            payload: Tagged comparison schema and summary fields.

        """
        payload = plain_dict(self)
        return {"schema": "rekursiv.receipt_stats.v1", **payload}

    def format_text(self) -> str:
        """Render a concise human-readable comparison summary.

        Returns:
            summary: Formatted lines comparing completion, mean CI, diff, and pass@k.

        """
        lines = [
            f"Metric: {self.metric} (cluster_by={self.cluster_mode})",
            _format_arm_line(self.baseline),
            _format_arm_line(self.treatment),
        ]
        if self.paired_diff is not None:
            diff = self.paired_diff
            lines.append(
                f"Paired diff ({self.treatment.name} - {self.baseline.name}): "
                f"{diff.mean:+.4f} [{diff.ci_low:+.4f}, {diff.ci_high:+.4f}] "
                f"({int(diff.confidence * 100)}% CI, clusters={diff.clusters})",
            )
        else:
            lines.append("Paired diff: unavailable (no shared multi-cluster pairing)")
        return "\n".join(lines)


class Flags(Protocol):
    """Parsed CLI flags for receipt comparison."""

    baseline: Path
    treatment: Path
    metric: str
    baseline_name: str
    treatment_name: str
    component: str | None
    cluster_by: str
    k: list[int]
    pass_threshold: float | None
    resamples: int
    confidence: float
    seed: int
    output_json: Path | None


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


def compare_receipts(
    baseline: Iterable[RunReceipt] | Path,
    treatment: Iterable[RunReceipt] | Path,
    *,
    metric: str,
    baseline_name: str = "baseline",
    treatment_name: str = "treatment",
    component: str | None = None,
    cluster_by: str = "auto",
    k_values: Sequence[int] = (1,),
    pass_threshold: float | None = None,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> ReceiptStatsComparison:
    """Compare baseline and treatment RunReceipts with CIs and pass@k.

    Args:
        baseline: Baseline receipts or directory containing ``*.json`` receipts.
        treatment: Treatment receipts or directory containing ``*.json`` receipts.
        metric: Metric name on ``RunReceipt.metrics`` or per-case report metrics.
        baseline_name: Display label for the baseline arm.
        treatment_name: Display label for the treatment arm.
        component: Optional component name to extract via ``RunReceipt.component``.
        cluster_by: Pairing/clustering mode (``auto``, ``case``, ``eval``,
            ``campaign``, or ``run``).
        k_values: Attempt counts ``k`` reported for ``pass@k`` and ``pass^k``.
        pass_threshold: Optional minimum finite metric score required to pass.
        resamples: Number of bootstrap resamples.
        confidence: Confidence level strictly between ``0`` and ``1``.
        seed: Deterministic RNG seed for reproducible resampling.

    Returns:
        comparison: Completion rates, bootstrap CIs, paired diff, and pass@k.

    """
    if cluster_by not in _CLUSTER_MODES:
        raise ValueError(f"Unsupported cluster_by mode: {cluster_by!r}.")
    if not metric.strip():
        raise ValueError("metric must not be empty.")
    ks = tuple(dict.fromkeys(k_values))
    if not ks or any(k < 1 for k in ks):
        raise ValueError("k_values must contain positive integers.")

    base_receipts = _resolve_receipts(baseline, component=component)
    treat_receipts = _resolve_receipts(treatment, component=component)
    if not base_receipts or not treat_receipts:
        raise ValueError("Both baseline and treatment require at least one receipt.")

    base_cases = _extract_case_observations(
        base_receipts,
        metric=metric,
        pass_threshold=pass_threshold,
    )
    treat_cases = _extract_case_observations(
        treat_receipts,
        metric=metric,
        pass_threshold=pass_threshold,
    )
    use_cases = (cluster_by == "case") or (
        cluster_by == "auto" and bool(base_cases[0]) and bool(treat_cases[0])
    )

    if use_cases:
        mode = "case"
        base_obs, base_passes = base_cases
        treat_obs, treat_passes = treat_cases
    else:
        mode = (
            _infer_receipt_cluster_mode(base_receipts, treat_receipts)
            if cluster_by == "auto"
            else cluster_by
        )
        base_obs, base_passes = _extract_receipt_observations(
            base_receipts,
            metric=metric,
            cluster_mode=mode,
            pass_threshold=pass_threshold,
        )
        treat_obs, treat_passes = _extract_receipt_observations(
            treat_receipts,
            metric=metric,
            cluster_mode=mode,
            pass_threshold=pass_threshold,
        )

    base_summary = _summarize_arm(
        name=baseline_name,
        receipts=base_receipts,
        observations=base_obs,
        pass_groups=base_passes,
        k_values=ks,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )
    treat_summary = _summarize_arm(
        name=treatment_name,
        receipts=treat_receipts,
        observations=treat_obs,
        pass_groups=treat_passes,
        k_values=ks,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )

    shared = {cid for cid, _ in base_obs} & {cid for cid, _ in treat_obs}
    paired_diff = (
        paired_cluster_diff(
            base_obs,
            treat_obs,
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        )
        if mode != "run" and shared
        else None
    )
    return ReceiptStatsComparison(
        metric=metric,
        cluster_mode=mode,
        baseline=base_summary,
        treatment=treat_summary,
        paired_diff=paired_diff,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Compare two directories of RunReceipts from the command line.

    Args:
        argv: Optional CLI argument list; defaults to ``sys.argv[1:]``.

    Returns:
        status: Process exit code ``0``.

    """
    parser = argparse.ArgumentParser(
        description=(
            "Compare baseline and treatment RunReceipt directories."  # pragma: no mutate[diagnostic-text] -- CLI help text.
        ),
    )
    _add_arguments(parser)
    flags = cast("Flags", parser.parse_args(argv))

    report = compare_receipts(
        flags.baseline,
        flags.treatment,
        metric=flags.metric,
        baseline_name=flags.baseline_name,
        treatment_name=flags.treatment_name,
        component=flags.component,
        cluster_by=flags.cluster_by,
        k_values=flags.k or (1,),
        pass_threshold=flags.pass_threshold,
        resamples=flags.resamples,
        confidence=flags.confidence,
        seed=flags.seed,
    )
    if flags.output_json is not None:
        write_json(flags.output_json, report.as_dict())
    print(report.format_text())  # noqa: T201 -- CLI prints its comparison table to stdout.
    return 0


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("baseline", type=Path, help="Baseline receipt directory.")
    parser.add_argument("treatment", type=Path, help="Treatment receipt directory.")
    parser.add_argument("--metric", required=True, help="Metric name to compare.")
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--treatment-name", default="treatment")
    parser.add_argument(
        "--component",
        default=None,
        help="Optional component name on parent receipts (RunReceipt.component).",
    )
    parser.add_argument(
        "--cluster-by",
        choices=("auto", "case", "eval", "campaign", "run"),
        default="auto",
    )
    parser.add_argument(
        "--k",
        action="append",
        type=int,
        default=[],
        help="Target k for pass@k and pass^k (repeatable, default 1).",
    )
    parser.add_argument("--pass-threshold", type=float, default=None)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=None)


__all__ = [
    "ArmReceiptSummary",
    "BootstrapInterval",
    "Flags",
    "ReceiptStatsComparison",
    "cluster_bootstrap_ci",
    "compare_receipts",
    "main",
    "paired_cluster_diff",
    "pass_at_k",
    "pass_pow_k",
]


def _resolve_receipts(
    source: Iterable[RunReceipt] | Path,
    *,
    component: str | None = None,
) -> tuple[RunReceipt, ...]:
    receipts = load_receipts(source) if isinstance(source, Path) else tuple(source)
    if component is not None:
        return tuple(
            receipt.component(component)
            for receipt in receipts
            if isinstance(receipt.artifacts.get("component_receipts"), Mapping)
        )
    owned_children: set[str] = set()
    for receipt in receipts:
        components = receipt.artifacts.get("component_receipts")
        if isinstance(components, Mapping):
            for child in components.values():
                if isinstance(child, Mapping):
                    child_id = child.get("run_id")
                    if isinstance(child_id, str):
                        owned_children.add(child_id)
    return tuple(
        receipt for receipt in receipts if receipt.run_id not in owned_children
    )


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _receipt_cluster_id(receipt: RunReceipt, mode: str) -> str:
    if mode == "eval":
        return receipt.eval_id or receipt.campaign_id
    if mode == "campaign":
        return receipt.campaign_id
    return receipt.run_id


def _infer_receipt_cluster_mode(
    baseline: Sequence[RunReceipt],
    treatment: Sequence[RunReceipt],
) -> str:
    shared_evals = {
        r.eval_id for r in baseline if r.eval_id is not None and r.eval_id
    } & {r.eval_id for r in treatment if r.eval_id is not None and r.eval_id}
    if len(shared_evals) > 1:
        return "eval"
    shared_campaigns = {r.campaign_id for r in baseline} & {
        r.campaign_id for r in treatment
    }
    if len(shared_campaigns) > 1:
        return "campaign"
    return "run"


def _report_paths(receipt: RunReceipt) -> tuple[Path, ...]:
    paths: list[Path] = []
    single = receipt.artifacts.get("benchmark_report")
    if isinstance(single, str) and single:
        paths.append(Path(single))
    many = receipt.artifacts.get("benchmark_reports")
    if isinstance(many, Mapping):
        for target in many.values():
            if isinstance(target, str) and target:
                path = Path(target)
                if path not in paths:
                    paths.append(path)
    return tuple(paths)


def _extract_case_observations(
    receipts: Sequence[RunReceipt],
    *,
    metric: str,
    pass_threshold: float | None,
) -> tuple[list[tuple[str, float]], dict[str, list[bool]]]:
    observations: list[tuple[str, float]] = []
    pass_groups: dict[str, list[bool]] = defaultdict(list)
    for receipt in receipts:
        for report_path in _report_paths(receipt):
            try:
                payload = json_loads(report_path.read_bytes())
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            raw_cases = payload.get("case_results") or payload.get("cases")
            if not isinstance(raw_cases, list):
                continue
            bench_name = payload.get("benchmark")
            for entry in raw_cases:
                if not isinstance(entry, Mapping) or "case_id" not in entry:
                    continue
                panel = entry.get("panel")
                case_id = str(entry["case_id"])
                cid = (
                    f"{bench_name}:{panel}::{case_id}"
                    if (
                        isinstance(bench_name, str)
                        and bench_name
                        and isinstance(panel, str)
                        and panel
                    )
                    else case_id
                )
                status = entry.get("status", "complete")
                validity = entry.get("validity", "valid")
                metrics_map = entry.get("metrics")
                raw_score = (
                    metrics_map.get(metric)
                    if isinstance(metrics_map, Mapping)
                    else None
                )
                score = _finite_number(raw_score)
                counted = status in {"complete", "valid"} and validity == "valid"
                if counted and score is not None:
                    observations.append((cid, score))
                passed = counted and (
                    pass_threshold is None
                    or (score is not None and score >= pass_threshold)
                )
                pass_groups[cid].append(passed)
    return observations, pass_groups


def _extract_receipt_observations(
    receipts: Sequence[RunReceipt],
    *,
    metric: str,
    cluster_mode: str,
    pass_threshold: float | None,
) -> tuple[list[tuple[str, float]], dict[str, list[bool]]]:
    observations: list[tuple[str, float]] = []
    pass_groups: dict[str, list[bool]] = defaultdict(list)
    for receipt in receipts:
        cid = _receipt_cluster_id(receipt, cluster_mode)
        score = _finite_number(receipt.metrics.get(metric))
        is_complete = receipt.status in _COMPLETE_STATUSES
        if is_complete and score is not None:
            observations.append((cid, score))
        pass_group = (
            receipt.eval_id or receipt.campaign_id if cluster_mode == "run" else cid
        )
        passed = is_complete and (
            pass_threshold is None or (score is not None and score >= pass_threshold)
        )
        pass_groups[pass_group].append(passed)
    return observations, pass_groups


def _summarize_arm(
    *,
    name: str,
    receipts: Sequence[RunReceipt],
    observations: Sequence[tuple[str, float]],
    pass_groups: Mapping[str, Sequence[bool]],
    k_values: Sequence[int],
    resamples: int,
    confidence: float,
    seed: int,
) -> ArmReceiptSummary:
    total = len(receipts)
    complete = sum(1 for r in receipts if r.status in _COMPLETE_STATUSES)
    failed = sum(1 for r in receipts if r.status in _FAILED_STATUSES)
    incomplete = total - complete - failed
    interval = (
        cluster_bootstrap_ci(
            observations,
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        )
        if observations
        else None
    )
    pass_k_map: dict[str, float] = {}
    pow_k_map: dict[str, float] = {}
    for k in k_values:
        eligible = [outcomes for outcomes in pass_groups.values() if len(outcomes) >= k]
        if eligible:
            pass_k_map[str(k)] = sum(
                pass_at_k(len(items), sum(1 for ok in items if ok), k)
                for items in eligible
            ) / len(eligible)
            pow_k_map[str(k)] = sum(
                pass_pow_k(len(items), sum(1 for ok in items if ok), k)
                for items in eligible
            ) / len(eligible)
    return ArmReceiptSummary(
        name=name,
        total_runs=total,
        complete_runs=complete,
        failed_runs=failed,
        incomplete_runs=incomplete,
        completion_rate=complete / total,
        failure_rate=failed / total,
        metric_observations=len(observations),
        interval=interval,
        pass_at_k=pass_k_map,
        pass_pow_k=pow_k_map,
    )


def _format_arm_line(arm: ArmReceiptSummary) -> str:
    rate = f"complete={arm.complete_runs}/{arm.total_runs} ({arm.completion_rate:.0%}), failed={arm.failed_runs}"
    metric_part = (
        f"mean={arm.interval.mean:.4f} "
        f"[{arm.interval.ci_low:.4f}, {arm.interval.ci_high:.4f}] "
        f"({int(arm.interval.confidence * 100)}% CI, clusters={arm.interval.clusters})"
        if arm.interval is not None
        else "mean=n/a"
    )
    pass_parts = ", ".join(
        f"pass@{k}={val:.3f}/pass^{k}={arm.pass_pow_k[k]:.3f}"
        for k, val in sorted(arm.pass_at_k.items(), key=lambda item: int(item[0]))
    )
    suffix = f" | {pass_parts}" if pass_parts else ""
    return f"  {arm.name}: {rate} | {metric_part}{suffix}"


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
