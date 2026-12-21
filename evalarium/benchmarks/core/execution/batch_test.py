from __future__ import annotations

from evalarium.benchmarks.core.definitions.benchmark import (
    BenchmarkCase,
    BenchmarkComponent,
    BenchmarkDefinition,
    PanelDefinition,
)
from evalarium.benchmarks.core.execution import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
    run_benchmark,
)


class BatchExecutor:
    def execute_panel(self, *, panel, cases, candidate, runtime):
        assert [case.case_id for case in cases] == ["a", "b"]
        assert candidate["arm"] == "b"
        assert runtime["mode"] == "test"
        return BenchmarkExecutionResult(
            status="complete",
            output={case.case_id: case.case_id.upper() for case in cases},
        )


class BatchEvaluator:
    def evaluate_panel(self, *, panel, cases, execution):
        return tuple(
            CaseEvaluationResult(
                benchmark="batch-benchmark",
                panel=panel.name,
                case_id=case.case_id,
                split=case.split,
                status="complete",
                metrics={"value": execution.output[case.case_id]},
            )
            for case in cases
        )


def _definition() -> BenchmarkDefinition:
    panel = PanelDefinition(
        name="panel",
        category="category",
        objective="batch execution",
        cases=(
            BenchmarkCase("a", "category/panel", "development"),
            BenchmarkCase("b", "category/panel", "development"),
        ),
    )
    return BenchmarkDefinition(
        name="batch-benchmark",
        objective="batch execution",
        components=(BenchmarkComponent("panel", ("a", "b")),),
        panels=(panel,),
    )


def test_runner_supports_native_panel_batches_without_case_duplication() -> None:
    run = run_benchmark(
        _definition(),
        executors={"category/panel": BatchExecutor()},
        evaluators={"category/panel": BatchEvaluator()},
        candidate={"arm": "b"},
        runtime={"mode": "test"},
    )

    assert [result.case_id for result in run.results] == ["a", "b"]
    assert all(result.status == "complete" for result in run.results)
    assert run.report.complete


def test_runner_fails_all_cases_when_only_one_batch_side_is_bound() -> None:
    run = run_benchmark(
        _definition(),
        executors={"category/panel": BatchExecutor()},
        evaluators={},
    )

    assert len(run.results) == 2
    assert all(result.validity == "invalid" for result in run.results)
    assert all(
        "both execute_panel" in (result.failure_reason or "") for result in run.results
    )
