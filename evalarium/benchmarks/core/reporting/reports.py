"""Deterministic benchmark reports from case evaluation results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from treekle import to_plain


if TYPE_CHECKING:
    from collections.abc import Iterable

    from evalarium.benchmarks.core.definitions.benchmark import BenchmarkDefinition
    from evalarium.benchmarks.core.execution.contracts import CaseEvaluationResult


from pathlib import Path

import json


def write_json(destination: str | Path, value: object) -> None:
    """Write ``value`` as formatted JSON to ``destination``."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


@dataclass(frozen=True, slots=True)
class PanelReport:
    """Deterministic aggregate for one panel."""

    panel: str
    cases: int
    valid_cases: int
    invalid_cases: int
    metrics: dict[str, dict[str, float | int]]
    provenance_refs: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """Serialize this panel report to an untagged JSON-safe dictionary."""
        payload = to_plain(self, dialect="json", target=type(self))
        assert isinstance(payload, dict)
        return payload


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Deterministic aggregate report across benchmark panels."""

    benchmark: str
    panels: tuple[PanelReport, ...]
    complete: bool
    unavailable_cases: tuple[str, ...] = ()
    expected_cases: int = 0
    observed_cases: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Serialize this benchmark report to a JSON-safe dictionary."""
        payload = to_plain(self, dialect="json", target=type(self))
        assert isinstance(payload, dict)
        return {"schema": "rekursiv.benchmark_report.v1", **payload}

    def write(self, destination: str | Path) -> None:
        """Write this report as JSON to ``destination``."""
        write_json(destination, self.as_dict())


def build_benchmark_report(
    definition: BenchmarkDefinition,
    results: Iterable[CaseEvaluationResult],
    *,
    expected_cases: Iterable[str] = (),
) -> BenchmarkReport:
    """Aggregate valid numeric metrics while preserving incomplete cases."""
    results = tuple(results)
    grouped: dict[str, list[CaseEvaluationResult]] = {}
    observed: set[str] = set()
    for result in results:
        observed.add(result.case_id)
        grouped.setdefault(result.panel, []).append(result)
    expected = tuple(sorted(set(expected_cases)))
    missing = tuple(sorted(set(expected) - observed))
    panel_reports: list[PanelReport] = []
    panel_provenance = {
        panel.identity: panel.provenance_refs for panel in definition.panels
    }
    for panel_name in sorted(grouped):
        panel_results = grouped[panel_name]
        metric_values: dict[str, list[float]] = {}
        valid_count = 0
        invalid_count = 0
        for result in panel_results:
            if result.status not in {"complete", "valid"} or result.validity != "valid":
                invalid_count += 1
                continue
            valid_count += 1
            for name, value in result.metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metric_values.setdefault(name, []).append(float(value))
        panel_reports.append(
            PanelReport(
                panel=panel_name,
                cases=len(panel_results),
                valid_cases=valid_count,
                invalid_cases=invalid_count,
                metrics={
                    name: {"mean": sum(values) / len(values), "count": len(values)}
                    for name, values in sorted(metric_values.items())
                },
                provenance_refs=panel_provenance.get(panel_name, ()),
            ),
        )
    complete = (
        not missing
        and bool(results)
        and all(
            result.status in {"complete", "valid"} and result.validity == "valid"
            for result in results
        )
    )
    return BenchmarkReport(
        definition.name,
        tuple(panel_reports),
        complete,
        missing,
        expected_cases=len(expected),
        observed_cases=len(observed),
    )


__all__ = ["BenchmarkReport", "PanelReport", "build_benchmark_report"]
