"""Configgle-built bridge from a reusable benchmark to an evaluation run."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from configgle import Fig, Makeable
from configgle.launch import resolve_config
from treekle import PlainTree

from evalarium.experimental.gabriel.benchmarks.core.config.configs import TopicSpec
from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkDefinition,
    PanelDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.definitions.loaders import (
    load_benchmark,
    load_benchmark_from_topic,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkCaseProvider,
    PanelEvaluator,
    PanelExecutor,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.runner import (
    BenchmarkRun,
    run_benchmark,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.results import (
    ExecutionResult,
)


if TYPE_CHECKING:
    from evalarium.experimental.gabriel.evals.core.config.evaluation import (
        EvalComponent,
        Evaluation,
    )
    from evalarium.experimental.gabriel.evals.core.config.plan import ExecutionPlan


@dataclass(frozen=True, slots=True, kw_only=True)
class _Composed:
    """A benchmark and the panel adapters its topic composition injects."""

    definition: BenchmarkDefinition
    executors: dict[str, PanelExecutor] = field(
        default_factory=dict[str, PanelExecutor],
    )
    evaluators: dict[str, PanelEvaluator] = field(
        default_factory=dict[str, PanelEvaluator],
    )
    case_providers: dict[str, BenchmarkCaseProvider] = field(
        default_factory=dict[str, BenchmarkCaseProvider],
    )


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

        executors: MutableMapping[str, Makeable[PanelExecutor]] = field(
            default_factory=dict[str, Makeable[PanelExecutor]],
        )
        """Panel executor factories keyed by qualified or local panel identity."""

        evaluators: MutableMapping[str, Makeable[PanelEvaluator]] = field(
            default_factory=dict[str, Makeable[PanelEvaluator]],
        )
        """Panel evaluator factories keyed by qualified or local panel identity."""

        case_providers: MutableMapping[str, Makeable[BenchmarkCaseProvider]] = field(
            default_factory=dict[str, Makeable[BenchmarkCaseProvider]],
        )
        """Lazy case providers keyed by qualified or local panel identity."""

        candidate: MutableMapping[str, PlainTree] = field(
            default_factory=dict[str, PlainTree],
        )
        """Opaque candidate context passed to benchmark panel executors."""

        runtime: MutableMapping[str, PlainTree] = field(
            default_factory=dict[str, PlainTree],
        )
        """Opaque operator/runtime context passed to benchmark panel executors."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.dry_run = config.dry_run
        self.manifest = config.manifest
        self.component = config.component
        self.suite = config.suite
        self.panels = config.panels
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

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
        candidate: Mapping[str, PlainTree] | None = None,
    ) -> ExecutionResult:
        """Run the selected benchmark panels and normalize their reports.

        Args:
          eval_run: The evaluation; its benchmark components name the benchmarks.
          run_id: The run.
          plan: The prepared plan; prepared here when not given.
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
        resolved_plan = plan or eval_run.prepare_plan(run_id=run_id)
        try:
            runs = [
                self._run(eval_run, component, resolved_plan, candidate or {})
                for component in self._components(eval_run)
            ]
        except Exception as error:  # noqa: BLE001 -- Any adapter failure becomes a failed result.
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
        return ExecutionResult(
            status="complete" if complete else "incomplete",
            artifacts=artifacts,
            metrics=metrics,
            diagnostics={
                "benchmarks": [run.definition.name for run, _ in runs],
                "expected_cases": sum(run.report.expected_cases for run, _ in runs),
                "observed_cases": sum(run.report.observed_cases for run, _ in runs),
            },
            run_id=run_id,
        )

    def execute_with_candidate(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan,
        candidate: Mapping[str, PlainTree],
    ) -> ExecutionResult:
        """Run the benchmark with candidate context produced by a campaign.

        Args:
          eval_run: The evaluation.
          run_id: The run.
          plan: The prepared plan.
          candidate: The campaign's candidate context.

        Returns:
          result: As ``execute`` returns.

        """
        return self.execute(eval_run, run_id=run_id, plan=plan, candidate=candidate)

    def _run(
        self,
        eval_run: Evaluation,
        component: EvalComponent,
        plan: ExecutionPlan,
        candidate: Mapping[str, PlainTree],
    ) -> tuple[BenchmarkRun, Path]:
        """Run one benchmark component and write its report."""
        composed = self._compose(component)
        run = run_benchmark(
            composed.definition,
            executors={**composed.executors, **self.executors},
            evaluators={**composed.evaluators, **self.evaluators},
            candidate={
                **eval_run.treatment.changes,
                "treatment_factors": eval_run.treatment.factor_values(),
                **self.candidate,
                **candidate,
            },
            runtime={**eval_run.runtime.values, **self.runtime},
            panels=self._selected_panels(composed.definition),
            case_providers={**composed.case_providers, **self.case_providers},
        )
        return run, run.report.write(
            plan.output_dir / f"benchmark_{composed.definition.name}.json",
        )

    def _components(self, eval_run: Evaluation) -> tuple[EvalComponent, ...]:
        """Return the eval's benchmark components this executor runs."""
        if self.component is not None:
            component = eval_run.benchmarks.get(self.component)
            if component is None:
                raise ValueError(
                    f"unknown eval benchmark component: {self.component!r}",
                )
            return (component,)
        if eval_run.benchmark is not None:
            return (eval_run.benchmark,)
        if not eval_run.benchmarks:
            raise ValueError(
                "BenchmarkRunExecutor requires an eval benchmark component",  # pragma: no mutate[diagnostic-text] -- Wording is for people.
            )
        return tuple(eval_run.benchmarks.values())

    def _compose(self, component: EvalComponent) -> _Composed:
        """Load a component's benchmark, from its factory or manifest."""
        if component.kind != "benchmark":
            raise ValueError(
                "BenchmarkRunExecutor requires an eval benchmark component",  # pragma: no mutate[diagnostic-text] -- Wording is for people.
            )
        if component.factory is not None:
            # Configgle owns executable composition; the manifest stays the
            # factual source the loader reads.
            composed = resolve_config(component.factory.replace(":", ".", 1)).make()
            if isinstance(composed, BenchmarkDefinition):
                return _Composed(definition=composed)
            if isinstance(composed, TopicSpec) and composed.categories:
                return _topic(composed)
        manifest = self.manifest or component.manifest
        if manifest is None:
            raise ValueError(
                "benchmark component must declare a manifest or a topic factory",  # pragma: no mutate[diagnostic-text] -- Wording is for people.
            )
        return _Composed(definition=load_benchmark(manifest))

    def _selected_panels(
        self,
        definition: BenchmarkDefinition,
    ) -> tuple[PanelDefinition, ...]:
        """Return the panels the suite and panel filters select."""
        selected = definition.panels
        if self.suite is not None:
            suite = next(
                (item for item in definition.suites if item.name == self.suite),
                None,
            )
            if suite is None:
                raise ValueError(f"unknown benchmark suite: {self.suite!r}")
            selected = _within(selected, suite.panels)
        selected = _within(selected, self.panels)
        if not selected:
            raise ValueError(
                "benchmark selection contains no panels",  # pragma: no mutate[diagnostic-text] -- Wording is for people.
            )
        return selected


def _within(
    panels: tuple[PanelDefinition, ...],
    allowed: tuple[str, ...],
) -> tuple[PanelDefinition, ...]:
    """Return the panels named by identity or name; all when none are named."""
    if not allowed:
        return panels
    return tuple(
        panel for panel in panels if panel.identity in allowed or panel.name in allowed
    )


def _topic(topic: TopicSpec) -> _Composed:
    """Load a topic's benchmark with the panel adapters it injects."""
    composed = _Composed(definition=load_benchmark_from_topic(topic))
    for category in topic.categories:
        for panel in category.panels:
            identity = f"{category.name}/{panel.name}"
            if panel.executor is not None:
                composed.executors[identity] = panel.executor
            if panel.evaluator is not None:
                composed.evaluators[identity] = panel.evaluator
            if panel.case_provider is not None:
                composed.case_providers[identity] = panel.case_provider
    return composed


__all__ = ["BenchmarkRunExecutor"]
