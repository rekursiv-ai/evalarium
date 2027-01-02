"""Offline A/B comparison reports owned by evaluation core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import math

from evalarium.experimental.gabriel.shared.lib.files import write_json
from evalarium.experimental.gabriel.shared.lib.records import plain_dict


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from treekle import PlainTree

    from evalarium.experimental.gabriel.evals.core.evidence.receipts import RunReceipt


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationComparison:
    """Deterministic comparison of complete evaluations."""

    evaluation: str
    rows: tuple[tuple[str, float, int], ...]
    higher_is_better: bool
    complete: bool = True
    config_hashes: tuple[tuple[str, str], ...] = ()

    @property
    def winner(self) -> str | None:
        """The best evaluation by mean metric, if the comparison is complete."""
        if not self.rows or not self.complete:
            return None
        best = (max if self.higher_is_better else min)(
            self.rows,
            key=lambda row: row[1],
        )
        if sum(row[1] == best[1] for row in self.rows) != 1:
            return None
        return best[0]

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this comparison.

        Returns:
          payload: Its schema, rows as ``[evaluation, mean, count]``, winner,
            direction, completeness, and config hashes.

        """
        payload = plain_dict(self)
        return {
            # The wire schema predates eval core owning it.
            "schema": "rekursiv.eval_report.v1",
            **payload,
            "winner": self.winner,
        }


def build_comparison(
    receipts: Iterable[RunReceipt],
    *,
    metric: str,
    higher_is_better: bool,
    evaluations: Iterable[str] = (),
    require_all_evaluations: bool = False,
) -> EvaluationComparison:
    """Aggregate one scalar metric and optionally verify evaluation coverage.

    This is a convenience analysis, not part of evaluation execution. Callers
    must choose the metric and its ordering because an evaluation may expose
    multiple metrics or require a different analysis altogether.

    Args:
      receipts: Run receipts to compare. Each receipt's ``eval_id`` is the
        evaluation name.
      metric: The numeric metric to aggregate.
      higher_is_better: Whether larger values win for this analysis.
      evaluations: Evaluation names that must appear. Empty uses the names
        present on the receipts.
      require_all_evaluations: Whether to refuse an incomplete comparison.

    Returns:
      comparison: Each evaluation's mean finite selected metric over complete
        runs, and its config hash when every run agrees on one.

    Raises:
      ValueError: When requiring every evaluation, if one has no run or no
        selected metric, or runs with different config hashes.

    """
    grouped: dict[str, list[float]] = {}
    named = tuple(evaluations)
    seen: set[str] = set()
    hashes: dict[str, set[str]] = {}
    for receipt in receipts:
        if receipt.eval_id is None:
            continue
        seen.add(receipt.eval_id)
        digest = receipt.provenance.get("resolved_config_sha256")
        if isinstance(digest, str) and digest:
            hashes.setdefault(receipt.eval_id, set()).add(digest)
        value = receipt.metrics.get(metric)
        if (
            receipt.status == "complete"
            and isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            grouped.setdefault(receipt.eval_id, []).append(float(value))
    expected = set(named) if named else seen
    if not expected:
        raise ValueError("comparison requires at least one evaluation")
    complete = seen == expected if named else True
    missing_metrics = sorted(expected - set(grouped))
    if require_all_evaluations:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        if not complete:
            raise ValueError(
                "evaluation did not produce every declared evaluation: "
                + ", ".join(sorted(expected - seen)),
            )
        if missing_metrics:
            raise ValueError(
                "evaluations missing metric: " + ", ".join(missing_metrics),
            )
        inconsistent = sorted(
            name for name, values in hashes.items() if len(values) > 1
        )
        if inconsistent:
            raise ValueError(
                "evaluation has inconsistent resolved config hashes: "
                + ", ".join(inconsistent),
            )
        # pragma: no mutate end
    return EvaluationComparison(
        evaluation=" vs ".join(sorted(expected)),
        rows=tuple(
            (name, sum(values) / len(values), len(values))
            for name, values in sorted(grouped.items())
        ),
        higher_is_better=higher_is_better,
        complete=complete and not missing_metrics,
        config_hashes=tuple(
            (name, next(iter(values)))
            for name, values in sorted(hashes.items())
            if len(values) == 1
        ),
    )


def write_comparison(report: EvaluationComparison, destination: Path) -> Path:
    """Write a comparison as JSON.

    Args:
      report: The comparison.
      destination: The file to write.

    Returns:
      path: The resolved file written.

    """
    return write_json(destination, report.as_dict())


__all__ = ["EvaluationComparison", "build_comparison", "write_comparison"]
