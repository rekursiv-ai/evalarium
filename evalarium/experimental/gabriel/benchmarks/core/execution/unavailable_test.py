from __future__ import annotations

import pytest

from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkCase,
    PanelDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkExecutionResult,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.unavailable import (
    UnavailablePanelEvaluator,
    UnavailablePanelExecutor,
)


_CASES = (
    BenchmarkCase(case_id="a", panel="c/p"),
    BenchmarkCase(case_id="b", panel="c/p", split="holdout"),
)


def test_the_executor_needs_a_reason() -> None:
    config = UnavailablePanelExecutor.Config()
    config.reason = " "

    with pytest.raises(ValueError, match="reason must not be empty"):
        config.make()


def test_the_executor_reports_the_panel_unavailable() -> None:
    config = UnavailablePanelExecutor.Config()
    config.reason = "no GPU"
    panel = PanelDefinition(name="p", category="c", objective="o")

    execution = config.make().execute_panel(
        panel=panel,
        cases=_CASES,
        candidate={},
        runtime={},
    )

    assert execution == BenchmarkExecutionResult(
        status="unavailable",
        failure_reason="no GPU",
        provenance={"panel": "c/p", "availability": "deferred"},
    )


@pytest.mark.parametrize(
    ("metadata", "failure", "benchmark", "reason"),
    [
        ({"benchmark": "bench"}, "no GPU", "bench", "no GPU"),
        ({}, None, "unknown", "native panel executor is unavailable"),
    ],
)
def test_the_evaluator_reports_every_case_unavailable(
    metadata: dict[str, str],
    failure: str | None,
    benchmark: str,
    reason: str,
) -> None:
    panel = PanelDefinition(name="p", category="c", objective="o", metadata=metadata)
    execution = BenchmarkExecutionResult(status="unavailable", failure_reason=failure)

    results = (
        UnavailablePanelEvaluator.Config()
        .make()
        .evaluate_panel(panel=panel, cases=_CASES, execution=execution)
    )

    assert [(result.case_id, result.split) for result in results] == [
        ("a", "development"),
        ("b", "holdout"),
    ]
    for result in results:
        assert (result.benchmark, result.panel, result.failure_reason) == (
            benchmark,
            "c/p",
            reason,
        )
        assert (result.status, result.validity) == ("unavailable", "invalid")
        assert result.provenance == {"availability": "deferred"}


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
