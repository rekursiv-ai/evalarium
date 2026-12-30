"""Configgle-built bridge from a reusable benchmark to an evaluation run."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import field
from typing import TYPE_CHECKING

from configgle import Fig
from treekle import PlainTree

from evalarium.experimental.gabriel.benchmarks.core.execution.prepare import (
    cases_for_benchmark_run,
    panels_for_benchmark_run,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.report import (
    case_identity,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.runner import (
    BenchmarkRun,
    run_benchmark,
)
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    ExecutionResult,
)


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from evalarium.experimental.gabriel.benchmarks.core.benchmark import Benchmark
    from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
        BenchmarkCaseProvider,
        BenchmarkEvaluator,
        BenchmarkExecutor,
    )
    from evalarium.experimental.gabriel.benchmarks.core.manifest.facts import (
        BenchmarkCase,
        PanelDefinition,
        ResolvedBenchmark,
    )
    from evalarium.experimental.gabriel.evals.core.execution.contracts import (
        PreparedRun,
    )


class BenchmarkRunExecutor:
    """Execute a declared benchmark as an evaluation executor.

    The catalog recipe names a topic and panel bindings. The evaluation names
    the panels and cases this run measures. This executor translates the
    resulting benchmark report into the shared evaluation ``ExecutionResult``
    without duplicating panel execution or scoring logic.
    """

    class Config(Fig["BenchmarkRunExecutor"]):
        dry_run: bool = False
        """Build no benchmark workload when true; useful for config-only pilots."""

        runtime: MutableMapping[str, PlainTree] = field(
            default_factory=dict[str, PlainTree],
        )
        """Opaque operator/runtime context passed to benchmark panel executors."""

    launches_sagent = False

    def __init__(self, config: Config) -> None:
        self.config = config
        self.dry_run = config.dry_run
        self.runtime = dict(config.runtime)

    def execute(
        self,
        prepared_run: PreparedRun,
        *,
        run_id: str,
        candidate: Mapping[str, PlainTree] | None = None,
    ) -> ExecutionResult:
        """Run the selected benchmark panels and normalize their reports.

        Args:
          prepared_run: The prepared run; its benchmarks are executed.
          run_id: The run.
          candidate: Candidate context from a campaign stage.

        Returns:
          result: Each panel metric's mean as ``benchmark:panel.metric``,
            whether every report is complete, and the report paths; a
            ``dry_run`` result when disabled; or why it failed.

        """
        if self.dry_run:
            return ExecutionResult(
                status="dry_run",
                diagnostics={
                    "note": (
                        "benchmark execution disabled; "  # pragma: no mutate[diagnostic-text] -- Wording is for people.
                        "set executor.dry_run=false to execute panels."  # pragma: no mutate[diagnostic-text] -- Wording is for people.
                    ),
                },
                run_id=run_id,
            )
        try:
            runs = [
                self._run(benchmark, prepared_run, candidate or {})
                for benchmark in self._benchmarks(prepared_run)
            ]
        except Exception as error:  # noqa: BLE001 -- Any execution failure becomes a failed result.
            return ExecutionResult(
                status="failed",
                failure_reason=f"{type(error).__name__}: {error}",
                run_id=run_id,
            )
        complete = bool(runs) and all(run.report.complete for run, _ in runs)
        metrics: dict[str, PlainTree] = {
            f"{run.definition.name}:{panel.panel}.{name}": float(values["mean"])
            for run, _ in runs
            for panel in run.report.panels
            for name, values in panel.metrics.items()
        }
        metrics["benchmark_complete"] = float(complete)
        metrics["benchmark_count"] = float(len(runs))
        report_paths: dict[str, PlainTree] = {
            run.definition.name: str(path) for run, path in runs
        }
        artifacts: dict[str, PlainTree] = {"benchmark_reports": report_paths}
        if len(report_paths) == 1:
            artifacts["benchmark_report"] = next(iter(report_paths.values()))
        case_artifacts: dict[str, PlainTree] = {}
        for run, _ in runs:
            paths = {
                case_identity(result.panel, result.case_id): dict(result.artifacts)
                for result in run.results
                if result.artifacts
            }
            if paths:
                case_artifacts[run.definition.name] = paths
        if case_artifacts:
            artifacts["benchmark_case_artifacts"] = case_artifacts
        return ExecutionResult(
            status="complete" if complete else "incomplete",
            artifacts=artifacts,
            metrics=metrics,
            failure_reason=next(
                (
                    result.failure_reason
                    for run, _ in runs
                    for result in run.results
                    if not result.counted
                    and result.failure_reason is not None
                    and result.failure_reason
                ),
                None,
            ),
            diagnostics={
                "benchmarks": [run.definition.name for run, _ in runs],
                "expected_cases": sum(run.report.expected_cases for run, _ in runs),
                "observed_cases": sum(run.report.observed_cases for run, _ in runs),
            },
            run_id=run_id,
        )

    def _run(
        self,
        benchmark: Benchmark,
        prepared_run: PreparedRun,
        candidate: Mapping[str, PlainTree],
    ) -> tuple[BenchmarkRun, Path]:
        """Run one catalog benchmark and write its report."""
        definition, executors, evaluators, case_providers = _benchmark(benchmark)
        panels = panels_for_benchmark_run(definition, benchmark.selected_panels)
        runtime: dict[str, PlainTree] = {**prepared_run.session_env, **self.runtime}
        runtime.setdefault("output_dir", str(prepared_run.output_dir / definition.name))
        if prepared_run.sagent.model is not None:
            runtime["model"] = prepared_run.sagent.model
        if prepared_run.sagent.effort is not None:
            runtime["effort"] = prepared_run.sagent.effort
        runtime["rendered_prompt"] = prepared_run.rendered_prompt
        runtime["skills"] = prepared_run.skills
        runtime["native_repositories"] = {
            name: str(path) for name, path in prepared_run.native_repositories.items()
        }
        if benchmark.cases:
            case_providers = _selected_cases(
                panels,
                case_providers,
                benchmark.cases,
                runtime,
            )
        run = run_benchmark(
            definition,
            executors=executors,
            evaluators=evaluators,
            candidate=dict(candidate),
            runtime=runtime,
            panels=panels,
            case_providers=case_providers,
        )
        return run, run.report.write(
            prepared_run.output_dir / f"benchmark_{definition.name}.json",
        )

    def _benchmarks(self, prepared_run: PreparedRun) -> tuple[Benchmark, ...]:
        """Return the catalog benchmarks this executor should run."""
        if not prepared_run.benchmarks:
            raise ValueError(
                "BenchmarkRunExecutor requires an evaluation benchmark",  # pragma: no mutate[diagnostic-text] -- Wording is for people.
            )
        return prepared_run.benchmarks


def _benchmark(
    benchmark: Benchmark,
) -> tuple[
    ResolvedBenchmark,
    dict[str, BenchmarkExecutor],
    dict[str, BenchmarkEvaluator],
    dict[str, BenchmarkCaseProvider],
]:
    """Build the resolved benchmark and panel bindings directly from config."""
    definition = benchmark.to_resolved_benchmark()
    executors: dict[str, BenchmarkExecutor] = {}
    evaluators: dict[str, BenchmarkEvaluator] = {}
    case_providers: dict[str, BenchmarkCaseProvider] = {}
    for key, panel in benchmark.panels.items():
        name = panel.name or key.rsplit("/", 1)[-1]
        category = panel.category or (key.split("/", 1)[0] if "/" in key else "default")
        identity = f"{category}/{name}"
        if panel.executor is not None:
            executors[identity] = panel.executor
        if panel.evaluator is not None:
            evaluators[identity] = panel.evaluator
        if panel.case_provider is not None:
            case_providers[identity] = panel.case_provider
    return definition, executors, evaluators, case_providers


def _selected_cases(
    panels: tuple[PanelDefinition, ...],
    case_providers: Mapping[str, BenchmarkCaseProvider],
    selected_cases: tuple[str, ...],
    runtime: Mapping[str, object],
) -> dict[str, BenchmarkCaseProvider]:
    """Load every selected panel's cases, then keep the named case IDs."""
    loaded: dict[str, tuple[BenchmarkCase, ...]] = {}
    for panel in panels:
        provider = case_providers.get(panel.identity) or case_providers.get(panel.name)
        cases = (
            panel.cases
            if provider is None
            else tuple(provider.cases(panel=panel, runtime=runtime))
        )
        loaded[panel.identity] = cases
    cases_for_benchmark_run(
        (case for cases in loaded.values() for case in cases),
        selected_cases,
    )
    wanted = set(selected_cases)
    return {
        identity: _LoadedCases(tuple(case for case in cases if case.case_id in wanted))
        for identity, cases in loaded.items()
    }


class _LoadedCases:
    """Return cases already loaded and sliced for this evaluation."""

    def __init__(self, cases: tuple[BenchmarkCase, ...]) -> None:
        self._cases = cases

    def cases(
        self,
        *,
        panel: PanelDefinition,
        runtime: Mapping[str, object],
    ) -> Iterable[BenchmarkCase]:
        del panel, runtime
        return self._cases


__all__ = ["BenchmarkRunExecutor"]
