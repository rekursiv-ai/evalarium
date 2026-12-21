"""Configgle-built bridge from a reusable benchmark to an evaluation run."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from configgle import Fig, Makeable
from configgle.launch import resolve_config

from evalarium.benchmarks.core import (
    BenchmarkCaseProvider,
    BenchmarkDefinition,
    BenchmarkEvaluator,
    BenchmarkExecutor,
    BenchmarkRun,
    run_benchmark,
)
from evalarium.benchmarks.core.definitions import (
    load_benchmark,
    load_benchmark_from_topic,
)
from evalarium.campaigns.core.runtime.results import ExecutionResult


if TYPE_CHECKING:
    from evalarium.evals.core.config.evaluation import Evaluation, ExecutionPlan


class BenchmarkRunExecutor:
    """Execute a declared benchmark as an evaluation executor.

    The benchmark definition is factual data loaded by Treekle-backed loaders;
    panel adapters remain Configgle-injected building blocks owned by the
    benchmark package. The adapter translates the resulting benchmark report
    into the shared evaluation ``ExecutionResult`` without duplicating panel
    execution or scoring logic.
    """

    class Config(Fig["BenchmarkRunExecutor"]):
        dry_run: bool = False
        """Build no benchmark workload when true; useful for config-only pilots."""

        manifest: Path | None = None
        """Benchmark facts/manifest; defaults to the eval benchmark reference."""

        component: str | None = None
        """Named eval benchmark component; omitted for the singular benchmark."""

        suite: str | None = None
        """Optional named benchmark suite to select."""

        panels: tuple[str, ...] = ()
        """Optional qualified panel identities; empty means all panels."""

        executors: MutableMapping[str, Makeable[BenchmarkExecutor]] = field(
            default_factory=dict,
        )
        """Panel executor factories keyed by qualified or local panel identity."""

        evaluators: MutableMapping[str, Makeable[BenchmarkEvaluator]] = field(
            default_factory=dict,
        )
        """Panel evaluator factories keyed by qualified or local panel identity."""

        case_providers: MutableMapping[str, Makeable[BenchmarkCaseProvider]] = field(
            default_factory=dict,
        )
        """Lazy case providers keyed by qualified or local panel identity."""

        candidate: MutableMapping[str, Any] = field(default_factory=dict)
        """Opaque candidate context passed to benchmark panel executors."""

        runtime: MutableMapping[str, Any] = field(default_factory=dict)
        """Opaque operator/runtime context passed to benchmark panel executors."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.dry_run = config.dry_run
        self.manifest = config.manifest
        self.component = config.component
        self.suite = config.suite
        self.panels = tuple(config.panels)
        self.executors = {
            name: value.make() for name, value in config.executors.items()
        }
        self.evaluators = {
            name: value.make() for name, value in config.evaluators.items()
        }
        self.case_providers = {
            name: value.make() for name, value in config.case_providers.items()
        }
        self.candidate = dict(config.candidate)
        self.runtime = dict(config.runtime)

    def _components(self, eval_run: Evaluation):
        if self.component is not None:
            component = eval_run.benchmarks.get(self.component)
            if component is None:
                raise ValueError(
                    f"unknown eval benchmark component: {self.component!r}",
                )
            return (component,)
        if eval_run.benchmark is not None:
            return (eval_run.benchmark,)
        if eval_run.benchmarks:
            return tuple(eval_run.benchmarks.values())
        raise ValueError("BenchmarkRunExecutor requires an eval benchmark component")

    def _definition(
        self,
        eval_run: Evaluation,
        component: Any,
    ) -> tuple[BenchmarkDefinition, dict[str, Any], dict[str, Any], dict[str, Any]]:
        if component is None or component.kind != "benchmark":
            raise ValueError(
                "BenchmarkRunExecutor requires an eval benchmark component",
            )
        manifest = self.manifest or component.manifest
        if component.factory is not None:
            factory_path = component.factory.replace(":", ".", 1)
            # Configgle owns executable composition; the manifest remains the
            # factual source loaded by the benchmark loader below.
            composed = resolve_config(factory_path).make()
            if isinstance(composed, BenchmarkDefinition):
                return composed, {}, {}, {}
            if getattr(composed, "categories", ()):
                bindings = self._topic_bindings(composed)
                return (load_benchmark_from_topic(composed), *bindings)
        if manifest is None:
            raise ValueError(
                "benchmark component must declare a manifest or a topic factory",
            )
        return load_benchmark(manifest), {}, {}, {}

    @staticmethod
    def _topic_bindings(
        topic: Any,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Collect Configgle-injected panel adapters from a topic composition."""
        executors: dict[str, Any] = {}
        evaluators: dict[str, Any] = {}
        case_providers: dict[str, Any] = {}
        for category in topic.categories:
            for panel in category.panels:
                identity = f"{category.name}/{panel.name}"
                if panel.executor is not None:
                    executors[identity] = panel.executor
                if panel.evaluator is not None:
                    evaluators[identity] = panel.evaluator
                if panel.case_provider is not None:
                    case_providers[identity] = panel.case_provider
        return executors, evaluators, case_providers

    def _selected_panels(self, definition: BenchmarkDefinition):
        selected = definition.panels
        if self.suite is not None:
            suite = next(
                (item for item in definition.suites if item.name == self.suite),
                None,
            )
            if suite is None:
                raise ValueError(f"unknown benchmark suite: {self.suite!r}")
            if suite.panels:
                allowed = set(suite.panels)
                selected = tuple(
                    panel
                    for panel in selected
                    if panel.identity in allowed or panel.name in allowed
                )
        if self.panels:
            allowed = set(self.panels)
            selected = tuple(
                panel
                for panel in selected
                if panel.identity in allowed or panel.name in allowed
            )
        if not selected:
            raise ValueError("benchmark selection contains no panels")
        return selected

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
        candidate: Mapping[str, Any] | None = None,
    ) -> ExecutionResult:
        """Run selected benchmark panels and normalize the benchmark report."""
        if self.dry_run:
            return ExecutionResult(
                status="dry_run",
                diagnostics={
                    "note": "benchmark execution disabled; set executor.dry_run=false to execute panels.",
                },
                run_id=run_id,
            )
        resolved_plan = plan or eval_run.prepare_plan(run_id=run_id)
        try:
            metrics: dict[str, float] = {}
            report_paths: dict[str, str] = {}
            reports: list[BenchmarkRun] = []
            for component in self._components(eval_run):
                (
                    definition,
                    composed_executors,
                    composed_evaluators,
                    composed_case_providers,
                ) = self._definition(eval_run, component)
                executors = {**composed_executors, **self.executors}
                evaluators = {**composed_evaluators, **self.evaluators}
                case_providers = {**composed_case_providers, **self.case_providers}
                benchmark_run: BenchmarkRun = run_benchmark(
                    definition,
                    executors=executors,
                    evaluators=evaluators,
                    candidate={
                        **dict(eval_run.treatment.changes),
                        "treatment_factors": eval_run.treatment.factor_values(),
                        **self.candidate,
                        **dict(candidate or {}),
                    },
                    runtime={**dict(eval_run.runtime.values), **self.runtime},
                    panels=self._selected_panels(definition),
                    case_providers=case_providers,
                )
                report_path = (
                    resolved_plan.output_dir / f"benchmark_{definition.name}.json"
                )
                benchmark_run.report.write(report_path)
                report_paths[definition.name] = str(report_path)
                reports.append(benchmark_run)
                prefix = f"{definition.name}:"
                for panel in benchmark_run.report.panels:
                    for name, values in panel.metrics.items():
                        mean = values.get("mean")
                        if isinstance(mean, (int, float)) and not isinstance(
                            mean,
                            bool,
                        ):
                            metrics[f"{prefix}{panel.panel}.{name}"] = float(mean)
            complete = bool(reports) and all(item.report.complete for item in reports)

            metrics["benchmark_complete"] = float(complete)
            metrics["benchmark_count"] = float(len(reports))
            artifacts: dict[str, Any] = {"benchmark_reports": report_paths}
            if len(report_paths) == 1:
                artifacts["benchmark_report"] = next(iter(report_paths.values()))
            return ExecutionResult(
                status=("complete" if complete else "incomplete"),
                artifacts=artifacts,
                metrics=metrics,
                diagnostics={
                    "benchmarks": [item.definition.name for item in reports],
                    "expected_cases": sum(
                        item.report.expected_cases for item in reports
                    ),
                    "observed_cases": sum(
                        item.report.observed_cases for item in reports
                    ),
                },
                run_id=run_id,
            )
        except Exception as error:  # noqa: BLE001 -- normalize adapter failures
            return ExecutionResult(
                status="failed",
                failure_reason=f"{type(error).__name__}: {error}",
                run_id=run_id,
            )

    def execute_with_candidate(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan,
        candidate: Mapping[str, Any],
    ) -> ExecutionResult:
        """Run the benchmark with candidate context produced by a campaign."""
        return self.execute(eval_run, run_id=run_id, plan=plan, candidate=candidate)


__all__ = ["BenchmarkRunExecutor"]
