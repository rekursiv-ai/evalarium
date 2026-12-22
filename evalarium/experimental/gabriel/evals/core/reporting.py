"""Offline A/B comparison reports owned by evaluation core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import math

from evalarium.experimental.gabriel.benchmarks.core.reporting.reports import write_json


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from treekle import PlainTree

    from evalarium.experimental.gabriel.campaigns.core.evidence.receipts import (
        RunReceipt,
    )


class _Named(Protocol):
    """Anything with a name, such as a treatment."""

    @property
    def name(self) -> str:
        """The name."""
        ...


class ComparedEvaluation(Protocol):
    """What a comparison needs to know of the evaluation it compares."""

    @property
    def name(self) -> str:
        """The evaluation."""
        ...

    @property
    def treatments(self) -> Iterable[_Named]:
        """Its declared treatments."""
        ...

    @property
    def primary_metric(self) -> str:
        """The metric compared across treatments."""
        ...

    @property
    def higher_is_better(self) -> bool:
        """Whether a larger primary metric wins."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationComparison:
    """Deterministic treatment comparison derived only from receipts."""

    evaluation: str
    rows: tuple[tuple[str, float, int], ...]
    higher_is_better: bool
    complete: bool = True
    config_hashes: tuple[tuple[str, str], ...] = ()

    @property
    def winner(self) -> str | None:
        """The best treatment by mean primary metric, if the comparison is complete."""
        if not self.rows or not self.complete:
            return None
        return (max if self.higher_is_better else min)(
            self.rows,
            key=lambda row: row[1],
        )[0]

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this comparison.

        Returns:
          payload: Its schema, rows as ``[treatment, mean, count]``, winner,
            direction, completeness, and config hashes.

        """
        return {
            # The wire schema predates eval core owning it.
            "schema": "rekursiv.eval_report.v1",
            "evaluation": self.evaluation,
            "rows": [list(row) for row in self.rows],
            "winner": self.winner,
            "higher_is_better": self.higher_is_better,
            "complete": self.complete,
            "config_hashes": [list(pair) for pair in self.config_hashes],
        }


def build_comparison(
    definition: ComparedEvaluation,
    receipts: Iterable[RunReceipt],
    *,
    require_all_treatments: bool = False,
) -> EvaluationComparison:
    """Aggregate primary metrics and verify treatment/config coverage.

    Args:
      definition: The evaluation compared.
      receipts: Its run receipts.
      require_all_treatments: Whether to refuse an incomplete comparison.

    Returns:
      comparison: Each treatment's mean finite primary metric over complete
        runs, and its config hash when every run agrees on one.

    Raises:
      ValueError: When requiring every treatment, if one has no run or no
        primary metric, or runs with different config hashes.

    """
    grouped: dict[str, list[float]] = {}
    expected = {item.name for item in definition.treatments}
    seen: set[str] = set()
    hashes: dict[str, set[str]] = {}
    for receipt in receipts:
        if receipt.treatment is None:
            continue
        seen.add(receipt.treatment)
        digest = receipt.provenance.get("resolved_config_sha256")
        if isinstance(digest, str) and digest:
            hashes.setdefault(receipt.treatment, set()).add(digest)
        value = receipt.metrics.get(definition.primary_metric)
        if (
            receipt.status == "complete"
            and isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            grouped.setdefault(receipt.treatment, []).append(float(value))
    complete = seen == expected if expected else True
    missing_metrics = sorted(expected - set(grouped))
    if require_all_treatments:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        if not complete:
            raise ValueError(
                "evaluation did not produce every declared treatment: "
                + ", ".join(sorted(expected - seen)),
            )
        if missing_metrics:
            raise ValueError(
                "evaluation treatments missing primary metric: "
                + ", ".join(missing_metrics),
            )
        inconsistent = sorted(
            name for name, values in hashes.items() if len(values) > 1
        )
        if inconsistent:
            raise ValueError(
                "treatment has inconsistent resolved config hashes: "
                + ", ".join(inconsistent),
            )
        # pragma: no mutate end
    return EvaluationComparison(
        evaluation=definition.name,
        rows=tuple(
            (name, sum(values) / len(values), len(values))
            for name, values in sorted(grouped.items())
        ),
        higher_is_better=definition.higher_is_better,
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


__all__ = [
    "ComparedEvaluation",
    "EvaluationComparison",
    "build_comparison",
    "write_comparison",
]
