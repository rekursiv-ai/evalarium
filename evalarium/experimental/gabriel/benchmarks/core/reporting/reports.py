"""Deterministic benchmark reports from case evaluation results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import json

from treekle import PlainTree, from_plain, to_plain


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
        BenchmarkDefinition,
    )
    from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
        CaseEvaluationResult,
    )


def write_json(destination: Path, payload: PlainTree) -> Path:
    """Write ``payload`` as stable, indented JSON.

    Args:
      destination: The file to write; its parent is created.
      payload: The plain data to write.

    Returns:
      path: The resolved file written.

    """
    path = destination.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
    return path


@dataclass(frozen=True, slots=True, kw_only=True)
class PanelReport:
    """Deterministic aggregate for one panel."""

    panel: str
    cases: int
    valid_cases: int
    invalid_cases: int
    metrics: dict[str, dict[str, float | int]]
    provenance_refs: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this panel report to an untagged JSON-safe dictionary.

        Returns:
          payload: Its non-default fields by name.

        """
        return from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkReport:
    """Deterministic aggregate report across benchmark panels."""

    benchmark: str
    panels: tuple[PanelReport, ...]
    complete: bool
    unavailable_cases: tuple[str, ...] = ()
    expected_cases: int = 0
    observed_cases: int = 0

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this benchmark report to a JSON-safe dictionary.

        Returns:
          payload: Its schema, then its non-default fields by name.

        """
        payload = from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])
        return {"schema": "rekursiv.benchmark_report.v1", **payload}

    def write(self, destination: Path) -> Path:
        """Write this report as JSON.

        Args:
          destination: The file to write.

        Returns:
          path: The resolved file written.

        """
        return write_json(destination, self.as_dict())


def build_benchmark_report(
    definition: BenchmarkDefinition,
    results: Iterable[CaseEvaluationResult],
    *,
    expected_cases: Iterable[str] = (),
) -> BenchmarkReport:
    """Aggregate valid numeric metrics while preserving incomplete cases.

    Args:
      definition: The benchmark the results belong to.
      results: Every case result.
      expected_cases: The case ids the run should have produced.

    Returns:
      report: Per-panel means and counts, and whether the run is complete.

    """
    results = tuple(results)
    grouped: dict[str, list[CaseEvaluationResult]] = {}
    for result in results:
        grouped.setdefault(result.panel, []).append(result)
    observed = {result.case_id for result in results}
    expected = set(expected_cases)
    missing = tuple(sorted(expected - observed))
    panel_provenance = {
        panel.identity: panel.provenance_refs for panel in definition.panels
    }
    panel_reports: list[PanelReport] = []
    for panel_name in sorted(grouped):
        panel_results = grouped[panel_name]
        counted = [result for result in panel_results if result.counted]
        metric_values: dict[str, list[float]] = {}
        for result in counted:
            for name, value in result.metrics.items():
                if isinstance(value, int | float) and not isinstance(value, bool):
                    metric_values.setdefault(name, []).append(float(value))
        panel_reports.append(
            PanelReport(
                panel=panel_name,
                cases=len(panel_results),
                valid_cases=len(counted),
                invalid_cases=len(panel_results) - len(counted),
                metrics={
                    name: {"mean": sum(values) / len(values), "count": len(values)}
                    for name, values in sorted(metric_values.items())
                },
                provenance_refs=panel_provenance.get(panel_name, ()),
            ),
        )
    return BenchmarkReport(
        benchmark=definition.name,
        panels=tuple(panel_reports),
        complete=not missing
        and bool(results)
        and all(result.counted for result in results),
        unavailable_cases=missing,
        expected_cases=len(expected),
        observed_cases=len(observed),
    )


__all__ = ["BenchmarkReport", "PanelReport", "build_benchmark_report", "write_json"]
