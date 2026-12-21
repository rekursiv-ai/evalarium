"""Offline A/B comparison reports owned by evaluation core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import math

from treekle import to_plain

from evalarium.campaigns.core.evidence.artifacts import write_json


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from evalarium.campaigns.core.evidence.receipts import RunReceipt


@dataclass(frozen=True, slots=True)
class EvaluationComparison:
    """Deterministic treatment comparison derived only from receipts."""

    evaluation: str
    rows: tuple[tuple[str, float, int], ...]
    higher_is_better: bool
    complete: bool = True
    config_hashes: tuple[tuple[str, str], ...] = ()

    @property
    def winner(self) -> str | None:
        if not self.rows or not self.complete:
            return None
        return (max if self.higher_is_better else min)(
            self.rows,
            key=lambda row: row[1],
        )[0]

    def as_dict(self) -> dict[str, object]:
        return {
            # Preserve the established wire schema while moving ownership to
            # eval core; schema migration is a separate compatibility decision.
            "schema": "rekursiv.eval_report.v1",
            "evaluation": self.evaluation,
            "rows": to_plain(self.rows, dialect="json"),
            "winner": self.winner,
            "higher_is_better": self.higher_is_better,
            "complete": self.complete,
            "config_hashes": to_plain(self.config_hashes, dialect="json"),
        }


EvalReport = EvaluationComparison


def build_comparison(
    definition: object,
    receipts: Iterable[RunReceipt],
    *,
    require_all_treatments: bool = False,
) -> EvaluationComparison:
    """Aggregate primary metrics and verify treatment/config coverage."""
    grouped: dict[str, list[float]] = {}
    expected = {item.name for item in getattr(definition, "treatments", ())}
    seen: set[str] = set()
    hashes: dict[str, set[str]] = {}
    for receipt in receipts:
        if receipt.treatment is not None:
            seen.add(receipt.treatment)
            digest = receipt.provenance.get("resolved_config_sha256")
            if isinstance(digest, str) and digest:
                hashes.setdefault(receipt.treatment, set()).add(digest)
        if receipt.status != "complete" or receipt.treatment is None:
            continue
        value = receipt.metrics.get(definition.primary_metric)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            grouped.setdefault(receipt.treatment, []).append(float(value))
    complete = seen == expected if expected else True
    missing_metrics = sorted(expected - set(grouped))
    if require_all_treatments and expected and not complete:
        raise ValueError(
            "evaluation did not produce every declared treatment: "
            + ", ".join(sorted(expected - seen)),
        )
    if require_all_treatments and missing_metrics:
        raise ValueError(
            "evaluation treatments missing primary metric: "
            + ", ".join(missing_metrics),
        )
    if require_all_treatments:
        inconsistent = sorted(
            name for name, values in hashes.items() if len(values) > 1
        )
        if inconsistent:
            raise ValueError(
                "treatment has inconsistent resolved config hashes: "
                + ", ".join(inconsistent),
            )
    rows = tuple(
        (name, sum(values) / len(values), len(values))
        for name, values in sorted(grouped.items())
    )
    return EvaluationComparison(
        evaluation=definition.name,
        rows=rows,
        higher_is_better=definition.higher_is_better,
        complete=complete and not missing_metrics,
        config_hashes=tuple(
            (name, next(iter(values)))
            for name, values in sorted(hashes.items())
            if len(values) == 1
        ),
    )


def write_comparison(report: EvaluationComparison, destination: Path) -> None:
    write_json(destination, report.as_dict())


build_report = build_comparison
write_report = write_comparison

__all__ = [
    "EvalReport",
    "EvaluationComparison",
    "build_comparison",
    "build_report",
    "write_comparison",
    "write_report",
]
