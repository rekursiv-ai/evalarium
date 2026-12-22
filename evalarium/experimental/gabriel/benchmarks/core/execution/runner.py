"""Domain-neutral orchestration for executing a declared benchmark.

The runner owns lifecycle, identity, and failure normalization.  Panel adapters
own all domain-specific execution and scoring.  No synthetic executor is part
of this package; tests and benchmark packages provide real adapters or
deterministic fixture adapters at the boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkBatchEvaluator,
    BenchmarkBatchExecutor,
    BenchmarkCaseProvider,
    BenchmarkExecutionResult,
    CaseEvaluationResult,
    PanelEvaluator,
    PanelExecutor,
)
from evalarium.experimental.gabriel.benchmarks.core.reporting.reports import (
    BenchmarkReport,
    build_benchmark_report,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
        BenchmarkCase,
        PanelDefinition,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkRun:
    """Case results and aggregate report from one benchmark invocation."""

    definition: BenchmarkDefinition
    results: tuple[CaseEvaluationResult, ...]
    report: BenchmarkReport


def run_benchmark(
    definition: BenchmarkDefinition,
    *,
    executors: Mapping[str, PanelExecutor],
    evaluators: Mapping[str, PanelEvaluator],
    candidate: Mapping[str, object] | None = None,
    runtime: Mapping[str, object] | None = None,
    panels: Iterable[PanelDefinition] | None = None,
    case_providers: Mapping[str, BenchmarkCaseProvider] | None = None,
) -> BenchmarkRun:
    """Execute all selected panel cases and produce a deterministic report.

    Adapters are looked up by qualified panel identity, then by the local panel
    name, so benchmark packages can share names across categories without
    importing native systems into the core. An adapter exception becomes an
    invalid result for each affected case rather than aborting the run.

    Args:
      definition: The benchmark to run.
      executors: Each panel's executor, by identity or name.
      evaluators: Each panel's evaluator, by identity or name.
      candidate: The system under test.
      runtime: Run-wide settings.
      panels: The panels to run; all of the definition's by default.
      case_providers: Panels whose cases come from a provider, by identity or
        name; the rest run their declared cases.

    Returns:
      run: Every case result and their report.

    """
    candidate = candidate or {}
    runtime = runtime or {}
    case_providers = case_providers or dict[str, BenchmarkCaseProvider]()
    expected_cases: list[str] = []
    results: list[CaseEvaluationResult] = []
    for panel in definition.panels if panels is None else panels:
        provider = case_providers.get(panel.identity) or case_providers.get(panel.name)
        cases = (
            panel.cases
            if provider is None
            else tuple(provider.cases(panel=panel, runtime=runtime))
        )
        expected_cases.extend(case.case_id for case in cases)
        results.extend(
            _run_panel(
                definition,
                panel,
                cases,
                executor=executors.get(panel.identity) or executors.get(panel.name),
                evaluator=evaluators.get(panel.identity) or evaluators.get(panel.name),
                candidate=candidate,
                runtime=runtime,
            ),
        )
    return BenchmarkRun(
        definition=definition,
        results=tuple(results),
        report=build_benchmark_report(
            definition,
            results,
            expected_cases=expected_cases,
        ),
    )


def _run_panel(
    definition: BenchmarkDefinition,
    panel: PanelDefinition,
    cases: tuple[BenchmarkCase, ...],
    *,
    executor: PanelExecutor | None,
    evaluator: PanelEvaluator | None,
    candidate: Mapping[str, object],
    runtime: Mapping[str, object],
) -> list[CaseEvaluationResult]:
    """Run one panel's cases through its adapters, one at a time or as a batch."""
    if isinstance(executor, BenchmarkBatchExecutor) or isinstance(
        evaluator,
        BenchmarkBatchEvaluator,
    ):
        if not (
            isinstance(executor, BenchmarkBatchExecutor)
            and isinstance(evaluator, BenchmarkBatchEvaluator)
        ):
            reason = "panel batch adapters must provide both execute_panel and evaluate_panel"  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            return [_failed_result(definition, panel, case, reason) for case in cases]
        try:
            execution = executor.execute_panel(
                panel=panel,
                cases=cases,
                candidate=candidate,
                runtime=runtime,
            )
            _require(execution, BenchmarkExecutionResult, "panel batch executor")
            by_case = _by_case(
                evaluator.evaluate_panel(panel=panel, cases=cases, execution=execution),
            )
        except Exception as error:  # noqa: BLE001 -- An adapter failure fails its cases.
            return [
                _failed_result(definition, panel, case, str(error)) for case in cases
            ]
        return [
            _with_panel_identity(by_case[case.case_id], panel)
            if case.case_id in by_case
            else _failed_result(
                definition,
                panel,
                case,
                "panel batch evaluator omitted the declared case",
            )
            for case in cases
        ]
    if executor is None or evaluator is None:
        reason = "panel executor and evaluator must both be registered"
        return [_failed_result(definition, panel, case, reason) for case in cases]
    results: list[CaseEvaluationResult] = []
    for case in cases:
        try:
            execution = executor.execute(
                panel=panel,
                case=case,
                candidate=candidate,
                runtime=runtime,
            )
            _require(execution, BenchmarkExecutionResult, "executor")
            result = evaluator.evaluate(panel=panel, case=case, execution=execution)
            _require(result, CaseEvaluationResult, "evaluator")
            results.append(_with_panel_identity(result, panel))
        except Exception as error:  # noqa: BLE001 -- An adapter failure fails its case.
            results.append(_failed_result(definition, panel, case, str(error)))
    return results


def _by_case(scored: Iterable[CaseEvaluationResult]) -> dict[str, CaseEvaluationResult]:
    """Index a batch evaluator's results by case id, refusing duplicates."""
    results = tuple(scored)
    by_case = {result.case_id: result for result in results}
    if len(by_case) != len(results):
        raise ValueError(
            "panel batch evaluator returned duplicate case ids",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    return by_case


def _require(value: object, kind: type, adapter: str) -> None:
    """Reject an adapter's return value of the wrong type."""
    if not isinstance(value, kind):
        raise TypeError(f"{adapter} must return {kind.__name__}")


def _with_panel_identity(
    result: CaseEvaluationResult,
    panel: PanelDefinition,
) -> CaseEvaluationResult:
    """Apply the qualified panel identity and provenance to adapter output."""
    if result.panel == panel.identity:
        return result
    return replace(
        result,
        panel=panel.identity,
        provenance={
            **result.provenance,
            "panel_provenance_refs": panel.provenance_refs,
        },
    )


def _failed_result(
    definition: BenchmarkDefinition,
    panel: PanelDefinition,
    case: BenchmarkCase,
    reason: str,
) -> CaseEvaluationResult:
    """Return an invalid result for a case its adapters could not score."""
    return CaseEvaluationResult(
        benchmark=definition.name,
        panel=panel.identity,
        case_id=case.case_id,
        split=case.split,
        status="failed",
        validity="invalid",
        provenance={"panel_provenance_refs": panel.provenance_refs},
        failure_reason=reason
        or "adapter failure",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
    )


__all__ = ["BenchmarkRun", "run_benchmark"]
