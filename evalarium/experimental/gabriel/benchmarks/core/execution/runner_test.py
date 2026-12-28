from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import cast

import pytest

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.runner import (
    run_benchmark,
)
from evalarium.experimental.gabriel.benchmarks.core.manifest.facts import (
    BenchmarkCase,
    BenchmarkCategory,
    PanelDefinition,
    ResolvedBenchmark,
)


_PANEL = PanelDefinition(
    name="panel",
    category="cat",
    objective="o",
    provenance_refs=("ref",),
    cases=(
        BenchmarkCase(case_id="a", panel="cat/panel"),
        BenchmarkCase(case_id="b", panel="cat/panel"),
    ),
)
_DEFINITION = ResolvedBenchmark(
    name="bench",
    objective="o",
    categories=(BenchmarkCategory(name="cat", objective="o", panels=(_PANEL,)),),
)


def _scored(case: BenchmarkCase, *, panel: str, value: object) -> CaseEvaluationResult:
    return CaseEvaluationResult(
        benchmark="bench",
        panel=panel,
        case_id=case.case_id,
        split=case.split,
        status="complete",
        metrics={"value": str(value)},
    )


@dataclass(slots=True, kw_only=True)
class PanelExecutor:
    status: str = "complete"
    fail: bool = False
    seen: list[tuple[list[str], Mapping[str, object], Mapping[str, object]]] = field(
        default_factory=list[
            tuple[list[str], Mapping[str, object], Mapping[str, object]]
        ],
    )
    panels: list[str] = field(default_factory=list[str])

    def execute_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        candidate: Mapping[str, object],
        runtime: Mapping[str, object],
    ) -> BenchmarkExecutionResult:
        self.panels.append(panel.identity)
        if self.fail:
            raise RuntimeError("boom")
        self.seen.append(([case.case_id for case in cases], candidate, runtime))
        return BenchmarkExecutionResult(
            status=self.status,
            output=[case.case_id.upper() for case in cases],
        )


@dataclass(slots=True, kw_only=True)
class PanelEvaluator:
    panel: str = "cat/panel"
    keep: tuple[str, ...] | None = None
    repeat: bool = False
    panels: list[str] = field(default_factory=list[str])

    def evaluate_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        execution: BenchmarkExecutionResult,
    ) -> Iterable[CaseEvaluationResult]:
        self.panels.append(panel.identity)
        scored = [
            _scored(case, panel=self.panel, value=execution.output)
            for case in cases
            if self.keep is None or case.case_id in self.keep
        ]
        return scored + scored[:1] if self.repeat else scored


class WrongExecutor:
    def execute_panel(self, **_: object) -> str:
        return "not a result"


class WrongEvaluator:
    def evaluate_panel(self, **_: object) -> str:
        return "not a result"


def _reasons(results: Iterable[CaseEvaluationResult]) -> list[str | None]:
    return [result.failure_reason for result in results]


def test_panel_executor_and_evaluator_score_every_selected_case() -> None:
    executor = PanelExecutor()
    evaluator = PanelEvaluator()

    run = run_benchmark(
        _DEFINITION,
        executors={"cat/panel": executor},
        evaluators={"panel": evaluator},
        candidate={"arm": "x"},
        runtime={"mode": "test"},
    )

    assert [result.metrics for result in run.results] == [
        {"value": "['A', 'B']"},
        {"value": "['A', 'B']"},
    ]
    assert executor.seen == [(["a", "b"], {"arm": "x"}, {"mode": "test"})]
    assert executor.panels == evaluator.panels == ["cat/panel"]
    assert run.definition is _DEFINITION
    assert run.report.complete
    assert run.report.expected_cases == 2


def test_case_results_take_the_qualified_panel_identity() -> None:
    run = run_benchmark(
        _DEFINITION,
        executors={"panel": PanelExecutor()},
        evaluators={"panel": PanelEvaluator(panel="panel")},
    )

    assert [(result.panel, result.status) for result in run.results] == [
        ("cat/panel", "complete"),
    ] * 2
    assert run.results[0].metrics == {"value": "['A', 'B']"}
    assert run.results[0].provenance == {"panel_provenance_refs": ("ref",)}


def test_defaults_are_empty_mappings() -> None:
    executor = PanelExecutor()

    run_benchmark(
        _DEFINITION,
        executors={"panel": executor},
        evaluators={"panel": PanelEvaluator()},
    )

    assert executor.seen[0][1:] == ({}, {})


@pytest.mark.parametrize("missing", ["executor", "evaluator"])
def test_a_panel_needs_an_executor_and_an_evaluator(missing: str) -> None:
    run = run_benchmark(
        _DEFINITION,
        executors={} if missing == "executor" else {"panel": PanelExecutor()},
        evaluators={} if missing == "evaluator" else {"panel": PanelEvaluator()},
    )

    assert _reasons(run.results) == [f"panel {missing} not registered"] * 2
    assert {result.status for result in run.results} == {"unavailable"}
    assert {result.validity for result in run.results} == {"invalid"}
    assert all(
        result.provenance["availability"] == "unconfigured" for result in run.results
    )
    assert not run.report.complete


def test_an_executor_failure_fails_every_case() -> None:
    run = run_benchmark(
        _DEFINITION,
        executors={"panel": PanelExecutor(fail=True)},
        evaluators={"panel": PanelEvaluator()},
    )

    assert _reasons(run.results) == ["boom", "boom"]
    failed = run.results[0]
    assert (failed.status, failed.validity, failed.panel) == (
        "failed",
        "invalid",
        "cat/panel",
    )
    assert failed.provenance == {"panel_provenance_refs": ("ref",)}


def test_executor_and_evaluator_must_return_results() -> None:
    wrong_executor = run_benchmark(
        _DEFINITION,
        executors={"panel": cast("PanelExecutor", WrongExecutor())},
        evaluators={"panel": PanelEvaluator()},
    )
    wrong_evaluator = run_benchmark(
        _DEFINITION,
        executors={"panel": PanelExecutor()},
        evaluators={"panel": cast("PanelEvaluator", WrongEvaluator())},
    )

    assert _reasons(wrong_executor.results)[0] == (
        "executor must return BenchmarkExecutionResult"
    )
    assert _reasons(wrong_evaluator.results)[0] == (
        "evaluator must return CaseEvaluationResult"
    )


def test_a_case_the_evaluator_omits_fails() -> None:
    run = run_benchmark(
        _DEFINITION,
        executors={"panel": PanelExecutor()},
        evaluators={"panel": PanelEvaluator(keep=("b",))},
    )

    assert _reasons(run.results) == ["panel evaluator omitted the declared case", None]


def test_duplicate_case_ids_fail_every_case() -> None:
    run = run_benchmark(
        _DEFINITION,
        executors={"panel": PanelExecutor()},
        evaluators={"panel": PanelEvaluator(repeat=True)},
    )

    assert len(run.results) == 2
    assert all(
        "duplicate case ids" in (result.failure_reason or "") for result in run.results
    )


def test_selected_panels_and_provided_cases_are_run() -> None:
    other = replace(_PANEL, name="other", cases=())

    class Provider:
        def cases(
            self,
            *,
            panel: PanelDefinition,
            runtime: Mapping[str, object],
        ) -> Iterable[BenchmarkCase]:
            return (BenchmarkCase(case_id=str(runtime["case"]), panel=panel.identity),)

    run = run_benchmark(
        replace(
            _DEFINITION,
            categories=(
                BenchmarkCategory(name="cat", objective="o", panels=(_PANEL, other)),
            ),
        ),
        executors={"other": PanelExecutor()},
        evaluators={"cat/other": PanelEvaluator(panel="cat/other")},
        runtime={"case": "z"},
        panels=(other,),
        case_providers={"cat/other": Provider()},
    )

    assert [(result.case_id, result.status) for result in run.results] == [
        ("z", "complete"),
    ]
    assert run.report.expected_cases == 1


def test_a_provider_is_found_by_panel_name() -> None:
    class Provider:
        def cases(
            self,
            *,
            panel: PanelDefinition,
            runtime: Mapping[str, object],
        ) -> Iterable[BenchmarkCase]:
            del panel, runtime
            return ()

    run = run_benchmark(
        _DEFINITION,
        executors={"panel": PanelExecutor()},
        evaluators={"panel": PanelEvaluator()},
        case_providers={"panel": Provider()},
    )

    assert run.results == ()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
