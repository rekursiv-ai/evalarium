from __future__ import annotations

from typing import TYPE_CHECKING

from treekle import PlainTree, json_loads

from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkComponent,
    BenchmarkDefinition,
    PanelDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    CaseEvaluationResult,
)
from evalarium.experimental.gabriel.benchmarks.core.reporting.reports import (
    BenchmarkReport,
    PanelReport,
    build_benchmark_report,
    write_json,
)


if TYPE_CHECKING:
    from pathlib import Path


_DEFINITION = BenchmarkDefinition(
    name="bench",
    objective="o",
    components=(BenchmarkComponent(name="c", tasks=("t",)),),
    panels=(PanelDefinition(name="p", objective="o", provenance_refs=("r",)),),
)


def _result(
    case_id: str,
    *,
    panel: str = "p",
    status: str = "complete",
    metrics: dict[str, PlainTree] | None = None,
) -> CaseEvaluationResult:
    return CaseEvaluationResult(
        benchmark="bench",
        panel=panel,
        case_id=case_id,
        split="dev",
        status=status,
        metrics=metrics or {},
    )


def test_write_json_writes_sorted_indented_json(tmp_path: Path) -> None:
    path = write_json(tmp_path / "sub" / "dir" / "x.json", {"b": 1, "a": [1]})

    assert path == (tmp_path / "sub" / "dir" / "x.json").resolve()
    assert path.read_text() == '{\n  "a": [\n    1\n  ],\n  "b": 1\n}\n'


def test_counted_results_average_their_numeric_metrics() -> None:
    report = build_benchmark_report(
        _DEFINITION,
        [
            _result("a", metrics={"score": 1, "label": "x", "flag": True}),
            _result("b", metrics={"score": 2.0}),
            _result("c", status="failed", metrics={"score": 100}),
            _result("d", panel="q", metrics={"other": 4}),
        ],
        expected_cases=["a", "b", "c", "d"],
    )

    assert report.panels == (
        PanelReport(
            panel="p",
            cases=3,
            valid_cases=2,
            invalid_cases=1,
            metrics={"score": {"mean": 1.5, "count": 2}},
            provenance_refs=("r",),
        ),
        PanelReport(
            panel="q",
            cases=1,
            valid_cases=1,
            invalid_cases=0,
            metrics={"other": {"mean": 4.0, "count": 1}},
        ),
    )
    assert not report.complete
    assert report.benchmark == "bench"
    assert (report.expected_cases, report.observed_cases) == (4, 4)


def test_a_report_is_complete_only_with_every_expected_case() -> None:
    complete = build_benchmark_report(
        _DEFINITION,
        [_result("a")],
        expected_cases=["a", "a"],
    )
    missing = build_benchmark_report(
        _DEFINITION,
        [_result("a")],
        expected_cases=["b", "a"],
    )
    empty = build_benchmark_report(_DEFINITION, [])

    assert complete.complete
    assert (complete.expected_cases, complete.unavailable_cases) == (1, ())
    assert not missing.complete
    assert missing.unavailable_cases == ("b",)
    assert not empty.complete


def test_a_report_serializes_and_writes(tmp_path: Path) -> None:
    report = BenchmarkReport(
        benchmark="bench",
        panels=(
            PanelReport(
                panel="p",
                cases=1,
                valid_cases=1,
                invalid_cases=0,
                metrics={"s": {"mean": 1.0, "count": 1}},
            ),
        ),
        complete=True,
        expected_cases=1,
        observed_cases=1,
    )
    panel: dict[str, PlainTree] = {
        "panel": "p",
        "cases": 1,
        "valid_cases": 1,
        "invalid_cases": 0,
        "metrics": {"s": {"mean": 1.0, "count": 1}},
    }
    expected: dict[str, PlainTree] = {
        "schema": "rekursiv.benchmark_report.v1",
        "benchmark": "bench",
        "panels": [panel],
        "complete": True,
        "expected_cases": 1,
        "observed_cases": 1,
    }

    assert report.as_dict() == expected
    assert report.panels[0].as_dict() == panel
    path = report.write(tmp_path / "r.json")
    assert json_loads(path.read_text(), dict[str, PlainTree]) == expected


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
