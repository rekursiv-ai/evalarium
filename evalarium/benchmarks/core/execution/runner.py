"""Domain-neutral orchestration for executing a declared benchmark.

The runner owns lifecycle, identity, and failure normalization.  Panel adapters
own all domain-specific execution and scoring.  No synthetic executor is part
of this package; tests and benchmark packages provide real adapters or
deterministic fixture adapters at the boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from evalarium.benchmarks.core.definitions.benchmark import (
    BenchmarkCase,
    BenchmarkDefinition,
    PanelDefinition,
)
from evalarium.benchmarks.core.execution.contracts import (
    BenchmarkCaseProvider,
    BenchmarkEvaluator,
    BenchmarkExecutionResult,
    BenchmarkExecutor,
    CaseEvaluationResult,
)
from evalarium.benchmarks.core.reporting.reports import (
    BenchmarkReport,
    build_benchmark_report,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


@dataclass(frozen=True, slots=True)
class BenchmarkRun:
    """Case results and aggregate report from one benchmark invocation."""

    definition: BenchmarkDefinition
    results: tuple[CaseEvaluationResult, ...]
    report: BenchmarkReport


def run_benchmark(
    definition: BenchmarkDefinition,
    *,
    executors: Mapping[str, BenchmarkExecutor],
    evaluators: Mapping[str, BenchmarkEvaluator],
    candidate: Mapping[str, Any] | None = None,
    runtime: Mapping[str, Any] | None = None,
    panels: Iterable[PanelDefinition] | None = None,
    case_providers: Mapping[str, BenchmarkCaseProvider] | None = None,
) -> BenchmarkRun:
    """Execute all selected panel cases and produce a deterministic report.

    Executor/evaluator lookup is explicit by qualified panel identity. The
    local panel name remains a compatibility fallback for legacy definitions;
    benchmark packages can therefore share names across categories without
    importing native systems into the core.
    Adapter exceptions become invalid case results with provenance preserved in
    the result rather than aborting the whole panel suite.
    """
    selected_panels = tuple(panels if panels is not None else definition.panels)
    candidate = candidate or {}
    runtime = runtime or {}
    case_providers = case_providers or {}
    expected_cases: list[str] = []
    results: list[CaseEvaluationResult] = []

    for panel in selected_panels:
        executor = executors.get(panel.identity) or executors.get(panel.name)
        evaluator = evaluators.get(panel.identity) or evaluators.get(panel.name)
        case_provider = case_providers.get(panel.identity) or case_providers.get(
            panel.name,
        )
        cases = (
            tuple(case_provider.cases(panel=panel, runtime=runtime))
            if case_provider is not None
            else panel.cases
        )
        batch_executor = getattr(executor, "execute_panel", None)
        batch_evaluator = getattr(evaluator, "evaluate_panel", None)
        if batch_executor is not None or batch_evaluator is not None:
            if not callable(batch_executor) or not callable(batch_evaluator):
                reason = (
                    "panel batch adapters must provide both execute_panel and "
                    "evaluate_panel"
                )
                results.extend(
                    _failed_result(definition, panel, case, reason) for case in cases
                )
                expected_cases.extend(case.case_id for case in cases)
                continue
            expected_cases.extend(case.case_id for case in cases)
            try:
                execution = batch_executor(
                    panel=panel,
                    cases=cases,
                    candidate=candidate,
                    runtime=runtime,
                )
                if not isinstance(execution, BenchmarkExecutionResult):
                    raise TypeError(
                        "panel batch executor must return BenchmarkExecutionResult",
                    )
                batch_results = tuple(
                    batch_evaluator(panel=panel, cases=cases, execution=execution),
                )
                by_case = {result.case_id: result for result in batch_results}
                if len(by_case) != len(batch_results):
                    raise ValueError(
                        "panel batch evaluator returned duplicate case ids",
                    )
                for case in cases:
                    result = by_case.get(case.case_id)
                    if result is None:
                        result = _failed_result(
                            definition,
                            panel,
                            case,
                            "panel batch evaluator omitted the declared case",
                        )
                    results.append(_normalize_result(result, panel))
            except Exception as error:  # adapter failures are reportable case failures  # noqa: BLE001
                results.extend(
                    _failed_result(definition, panel, case, str(error))
                    for case in cases
                )
            continue
        for case in cases:
            expected_cases.append(case.case_id)
            if executor is None or evaluator is None:
                results.append(
                    _failed_result(
                        definition,
                        panel,
                        case,
                        "panel executor and evaluator must both be registered",
                    ),
                )
                continue
            try:
                execution = executor.execute(
                    panel=panel,
                    case=case,
                    candidate=candidate,
                    runtime=runtime,
                )
                if not isinstance(execution, BenchmarkExecutionResult):
                    raise TypeError("executor must return BenchmarkExecutionResult")  # noqa: TRY301 -- enforce protected suite guard
                result = evaluator.evaluate(panel=panel, case=case, execution=execution)
                if not isinstance(result, CaseEvaluationResult):
                    raise TypeError("evaluator must return CaseEvaluationResult")  # noqa: TRY301 -- enforce case status contract
                if result.panel != panel.identity:
                    result = replace(
                        result,
                        panel=panel.identity,
                        provenance={
                            **dict(result.provenance),
                            "panel_provenance_refs": panel.provenance_refs,
                        },
                    )
                results.append(result)
            except Exception as error:  # adapter failures are reportable case failures  # noqa: BLE001 -- record case failure in result
                results.append(_failed_result(definition, panel, case, str(error)))

    report = build_benchmark_report(definition, results, expected_cases=expected_cases)
    return BenchmarkRun(definition, tuple(results), report)


def _normalize_result(
    result: CaseEvaluationResult,
    panel: PanelDefinition,
) -> CaseEvaluationResult:
    """Apply the qualified panel identity and provenance to adapter output."""
    if result.panel != panel.identity:
        return replace(
            result,
            panel=panel.identity,
            provenance={
                **dict(result.provenance),
                "panel_provenance_refs": panel.provenance_refs,
            },
        )
    return result


def _failed_result(
    definition: BenchmarkDefinition,
    panel: PanelDefinition,
    case: BenchmarkCase,
    reason: str,
) -> CaseEvaluationResult:
    return CaseEvaluationResult(
        benchmark=definition.name,
        panel=panel.identity,
        case_id=case.case_id,
        split=case.split,
        status="failed",
        validity="invalid",
        provenance={"panel_provenance_refs": panel.provenance_refs},
        failure_reason=reason or "adapter failure",
    )


__all__ = ["BenchmarkRun", "run_benchmark"]
