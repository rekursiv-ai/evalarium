from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import cast

import pytest

from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkCase,
    BenchmarkComponent,
    BenchmarkDefinition,
    PanelDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.runner import (
    run_benchmark,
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
_DEFINITION = BenchmarkDefinition(
    name="bench",
    objective="o",
    components=(BenchmarkComponent(name="c", tasks=("t",)),),
    panels=(_PANEL,),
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
class CaseExecutor:
    seen: list[tuple[str, Mapping[str, object], Mapping[str, object]]] = field(
        default_factory=list[tuple[str, Mapping[str, object], Mapping[str, object]]],
    )
    fail_on: str = ""
    panels: list[str] = field(default_factory=list[str])

    def execute(
        self,
        *,
        panel: PanelDefinition,
        case: BenchmarkCase,
        candidate: Mapping[str, object],
        runtime: Mapping[str, object],
    ) -> BenchmarkExecutionResult:
        self.panels.append(panel.identity)
        if case.case_id == self.fail_on:
            raise RuntimeError("boom")
        self.seen.append((case.case_id, candidate, runtime))
        return BenchmarkExecutionResult(status="complete", output=case.case_id.upper())


@dataclass(slots=True, kw_only=True)
class CaseEvaluator:
    panel: str = "cat/panel"
    panels: list[str] = field(default_factory=list[str])

    def evaluate(
        self,
        *,
        panel: PanelDefinition,
        case: BenchmarkCase,
        execution: BenchmarkExecutionResult,
    ) -> CaseEvaluationResult:
        self.panels.append(panel.identity)
        return _scored(case, panel=self.panel, value=execution.output)


class WrongExecutor:
    def execute(self, **_: object) -> str:
        return "not a result"


class WrongEvaluator:
    def evaluate(self, **_: object) -> str:
        return "not a result"


@dataclass(slots=True, kw_only=True)
class BatchExecutor:
    status: str = "complete"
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
        self.seen.append(([case.case_id for case in cases], candidate, runtime))
        return BenchmarkExecutionResult(
            status=self.status,
            output=[case.case_id for case in cases],
        )


@dataclass(slots=True, kw_only=True)
class BatchEvaluator:
    keep: tuple[str, ...] = ("a", "b")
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
            _scored(case, panel="cat/panel", value=execution.output)
            for case in cases
            if case.case_id in self.keep
        ]
        return scored + scored[:1] if self.repeat else scored


class WrongBatchExecutor:
    def execute_panel(self, **_: object) -> str:
        return "not a result"


def _reasons(results: Iterable[CaseEvaluationResult]) -> list[str | None]:
    return [result.failure_reason for result in results]


def test_case_adapters_score_every_case() -> None:
    executor = CaseExecutor()
    evaluator = CaseEvaluator()

    run = run_benchmark(
        _DEFINITION,
        executors={"cat/panel": executor},
        evaluators={"panel": evaluator},
        candidate={"arm": "x"},
        runtime={"mode": "test"},
    )

    assert [result.metrics for result in run.results] == [
        {"value": "A"},
        {"value": "B"},
    ]
    assert executor.seen == [
        ("a", {"arm": "x"}, {"mode": "test"}),
        ("b", {"arm": "x"}, {"mode": "test"}),
    ]
    assert executor.panels == evaluator.panels == ["cat/panel", "cat/panel"]
    assert run.definition is _DEFINITION
    assert run.report.complete
    assert run.report.expected_cases == 2


def test_case_results_take_the_qualified_panel_identity() -> None:
    run = run_benchmark(
        _DEFINITION,
        executors={"panel": CaseExecutor()},
        evaluators={"panel": CaseEvaluator(panel="panel")},
    )

    assert [(result.panel, result.status) for result in run.results] == [
        ("cat/panel", "complete"),
    ] * 2
    assert run.results[0].metrics == {"value": "A"}
    assert run.results[0].provenance == {"panel_provenance_refs": ("ref",)}


def test_defaults_are_empty_mappings() -> None:
    executor = CaseExecutor()

    run_benchmark(
        _DEFINITION,
        executors={"panel": executor},
        evaluators={"panel": CaseEvaluator()},
    )

    assert executor.seen[0][1:] == ({}, {})


@pytest.mark.parametrize("missing", ["executor", "evaluator"])
def test_a_panel_needs_both_case_adapters(missing: str) -> None:
    run = run_benchmark(
        _DEFINITION,
        executors={} if missing == "executor" else {"panel": CaseExecutor()},
        evaluators={} if missing == "evaluator" else {"panel": CaseEvaluator()},
    )

    assert (
        _reasons(run.results)
        == ["panel executor and evaluator must both be registered"] * 2
    )
    assert {result.validity for result in run.results} == {"invalid"}
    assert not run.report.complete


def test_an_adapter_failure_fails_only_its_case() -> None:
    run = run_benchmark(
        _DEFINITION,
        executors={"panel": CaseExecutor(fail_on="a")},
        evaluators={"panel": CaseEvaluator()},
    )

    assert _reasons(run.results) == ["boom", None]
    failed = run.results[0]
    assert (failed.status, failed.validity, failed.panel) == (
        "failed",
        "invalid",
        "cat/panel",
    )
    assert failed.provenance == {"panel_provenance_refs": ("ref",)}


def test_adapters_must_return_results() -> None:
    wrong_executor = run_benchmark(
        _DEFINITION,
        executors={"panel": cast("CaseExecutor", WrongExecutor())},
        evaluators={"panel": CaseEvaluator()},
    )
    wrong_evaluator = run_benchmark(
        _DEFINITION,
        executors={"panel": CaseExecutor()},
        evaluators={"panel": cast("CaseEvaluator", WrongEvaluator())},
    )

    assert _reasons(wrong_executor.results)[0] == (
        "executor must return BenchmarkExecutionResult"
    )
    assert _reasons(wrong_evaluator.results)[0] == (
        "evaluator must return CaseEvaluationResult"
    )


def test_batch_adapters_score_the_panel_at_once() -> None:
    executor = BatchExecutor()
    evaluator = BatchEvaluator()

    run = run_benchmark(
        _DEFINITION,
        executors={"panel": executor},
        evaluators={"panel": evaluator},
        candidate={"arm": "b"},
        runtime={"mode": "test"},
    )

    assert [result.metrics for result in run.results] == [{"value": "['a', 'b']"}] * 2
    assert executor.seen == [(["a", "b"], {"arm": "b"}, {"mode": "test"})]
    assert executor.panels == evaluator.panels == ["cat/panel"]
    assert run.report.complete


def test_a_batch_case_the_evaluator_omits_fails() -> None:
    run = run_benchmark(
        _DEFINITION,
        executors={"panel": BatchExecutor()},
        evaluators={"panel": BatchEvaluator(keep=("b",))},
    )

    assert _reasons(run.results) == [
        "panel batch evaluator omitted the declared case",
        None,
    ]


@pytest.mark.parametrize(
    ("executor", "evaluator", "reason"),
    [
        (BatchExecutor(), BatchEvaluator(repeat=True), "duplicate case ids"),
        (
            cast("BatchExecutor", WrongBatchExecutor()),
            BatchEvaluator(),
            "panel batch executor must return BenchmarkExecutionResult",
        ),
        (BatchExecutor(), CaseEvaluator(), "must provide both execute_panel"),
        (CaseExecutor(), BatchEvaluator(), "must provide both execute_panel"),
        (None, BatchEvaluator(), "must provide both execute_panel"),
        (BatchExecutor(), None, "must provide both execute_panel"),
    ],
)
def test_a_batch_failure_fails_every_case(
    executor: BatchExecutor | CaseExecutor | None,
    evaluator: BatchEvaluator | CaseEvaluator | None,
    reason: str,
) -> None:
    run = run_benchmark(
        _DEFINITION,
        executors={} if executor is None else {"panel": executor},
        evaluators={} if evaluator is None else {"panel": evaluator},
    )

    assert len(run.results) == 2
    assert all(reason in (result.failure_reason or "") for result in run.results)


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
        replace(_DEFINITION, panels=(_PANEL, other)),
        executors={"other": CaseExecutor()},
        evaluators={"cat/other": CaseEvaluator(panel="cat/other")},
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
        executors={"panel": CaseExecutor()},
        evaluators={"panel": CaseEvaluator()},
        case_providers={"panel": Provider()},
    )

    assert run.results == ()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
