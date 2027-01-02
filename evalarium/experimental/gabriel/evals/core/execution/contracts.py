"""Run records and injected execution protocols named by evaluation configs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from configgle import Makeable
from treekle import PlainTree

from evalarium.experimental.gabriel.benchmarks.core.benchmark import Benchmark
from evalarium.experimental.gabriel.campaigns.core.campaign import Campaign
from evalarium.experimental.gabriel.evals.core.evidence.receipts import RunReceipt
from evalarium.experimental.gabriel.shared.lib.records import PlainRecord
from evalarium.experimental.gabriel.shared.prompts import Prompt
from evalarium.experimental.gabriel.shared.runtime import (
    EvaluationRuntime,
    ExecutionBudget,
    KnowOpSession,
    SagentModel,
    TrackinizerGraph,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedRun:
    """Prepared handoff passed from Evaluation to executors.

    Built once per run so that rendered prompt bytes, SHA-256 provenance,
    resolved target, timeout bounds, and environments never diverge between
    ``run_evaluation()`` and the executor that invokes the native CLI.
    """

    campaigns: Mapping[str, Campaign]
    run_id: str
    output_dir: Path
    rendered_prompt: str
    prompt_sources: tuple[str, ...]
    prompt_sha256: str | None
    skill_sources: tuple[str, ...]
    skill_digests: Mapping[str, str]
    launcher_env: Mapping[str, str]
    session_env: Mapping[str, str]
    timeout_seconds: float | None
    native_revisions: Mapping[str, str]
    native_repositories: Mapping[str, Path] = field(default_factory=dict[str, Path])
    selected_target: TrackinizerGraph | None
    input_digests: Mapping[str, str] = field(default_factory=dict[str, str])
    base_config_sha256: str | None = None
    resolved_config_sha256: str | None = None
    knowop: KnowOpSession = field(default_factory=lambda: KnowOpSession.Config().make())
    budget: ExecutionBudget = field(
        default_factory=lambda: ExecutionBudget.Config().make(),
    )
    sagent: SagentModel = field(default_factory=lambda: SagentModel.Config().make())
    skills: tuple[str, ...] = ()
    benchmarks: tuple[Benchmark, ...] = ()

    @property
    def primary_campaign(self) -> Campaign | None:
        """Return the first campaign for a native single-session launcher."""
        return next(iter(self.campaigns.values()), None)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionResult:
    """Native outcome before the shared pipeline adds execution provenance.

    This object has no scientific meaning. Metrics are opaque values supplied
    by the owning eval or panel evaluator.
    """

    status: str
    artifacts: PlainRecord = field(default_factory=dict[str, PlainTree])
    native_ids: Mapping[str, str] = field(default_factory=dict[str, str])
    metrics: PlainRecord = field(default_factory=dict[str, PlainTree])
    diagnostics: PlainRecord = field(default_factory=dict[str, PlainTree])
    failure_reason: str | None = None
    native_revisions: Mapping[str, str] = field(default_factory=dict[str, str])
    input_digests: Mapping[str, str] = field(default_factory=dict[str, str])
    run_id: str | None = None
    provenance: PlainRecord = field(default_factory=dict[str, PlainTree])

    @classmethod
    def from_receipt(cls, receipt: RunReceipt) -> ExecutionResult:
        """Recover the execution a receipt finalized.

        Args:
          receipt: A receipt ``to_receipt`` wrote.

        Returns:
          result: Its execution. Diagnostic dumps stay off the local receipt.

        """
        return cls(
            status=receipt.status,
            artifacts=receipt.artifacts,
            native_ids=receipt.native_ids,
            metrics=receipt.metrics,
            failure_reason=receipt.failure_reason,
            native_revisions=receipt.native_revisions,
            input_digests=receipt.input_digests,
            run_id=receipt.run_id,
            provenance=receipt.provenance,
        )

    def to_receipt(
        self,
        *,
        campaign_id: str,
        evaluation_id: str,
        run_id: str,
    ) -> RunReceipt:
        """Finalize this execution outcome into a standard receipt.

        Args:
          campaign_id: The campaign run.
          evaluation_id: The evaluation run.
          run_id: The run.

        Returns:
          receipt: The local control receipt.

        """
        return RunReceipt(
            campaign_id=campaign_id,
            run_id=run_id,
            status=self.status,
            eval_id=evaluation_id,
            native_revisions=self.native_revisions,
            input_digests=self.input_digests,
            native_ids=self.native_ids,
            artifacts=self.artifacts,
            metrics=self.metrics,
            failure_reason=self.failure_reason,
            provenance=self.provenance,
        )


class Executor(Protocol):
    """Backend that performs a prepared run."""

    launches_sagent: bool

    def execute(self, prepared_run: PreparedRun, *, run_id: str) -> ExecutionResult:
        """Run the prepared workload."""
        ...


class BenchmarkRunner(Protocol):
    """Backend that runs the panels of a prepared benchmark."""

    def execute(
        self,
        prepared_run: PreparedRun,
        *,
        run_id: str,
        candidate: Mapping[str, PlainTree] | None = None,
    ) -> ExecutionResult:
        """Measure the benchmark, optionally using its own session result."""
        ...


class Collector(Protocol):
    """Component that normalizes an execution into the evaluation receipt."""

    def collect(self, execution: ExecutionResult, *, run_id: str) -> ExecutionResult:
        """Normalize one execution into the result the receipt records."""
        ...


@dataclass(slots=True, kw_only=True)
class ComponentSettings:
    """Evaluation-owned settings for one named component."""

    runtime: EvaluationRuntime.Config = field(default_factory=EvaluationRuntime.Config)
    """Runtime settings for this component."""

    prompt: Makeable[Prompt] | None = None
    """Run prompt, appended after the catalog prompt for a campaign."""

    session_skills: tuple[str, ...] = ()
    """Native skills available during this component's run."""

    inputs: tuple[Path, ...] = ()
    """Input files recorded in the component's provenance."""

    session: Makeable[Executor] | None = None
    """Session backend. Campaigns default to KnowOp."""

    collector: Makeable[Collector] | None = None
    """Optional collector for this component's result."""

    session_paths: dict[str, str] = field(default_factory=dict[str, str])
    """Session names mapped to relative output directories."""


@dataclass(slots=True, kw_only=True)
class BenchmarkSettings(ComponentSettings):
    """Evaluation-owned settings specific to benchmark runs."""

    executor: Makeable[BenchmarkRunner] | None = None
    """Optional runner for the benchmark's panels."""


@dataclass(slots=True, kw_only=True)
class ComponentContext:
    """Execution state for one declared campaign or benchmark."""

    name: str
    campaigns: Mapping[str, Campaign]
    benchmarks: tuple[Benchmark, ...]
    runtime: EvaluationRuntime
    executor: Executor | None
    benchmark_executor: BenchmarkRunner | None
    collector: Collector | None
    prompt: Prompt | None
    inputs: tuple[Path, ...]
    skills: tuple[str, ...]
    session_paths: Mapping[str, str]
    output_dir: Path | None
    base_config_sha256: str
    resolved_config_sha256: str
    trackinizer_adapter: object | None = None

    @property
    def launches_sagent(self) -> bool:
        """Whether this component starts a Sagent session."""
        return self.executor is not None and self.executor.launches_sagent

    @property
    def target(self) -> TrackinizerGraph | None:
        """Trackinizer graph selected for this component."""
        return self.runtime.trackinizer.graph

    @property
    def budget(self) -> ExecutionBudget:
        """Execution budget for this component."""
        return self.runtime.budget

    @property
    def sagent(self) -> SagentModel:
        """Sagent settings for this component."""
        return self.runtime.sagent


__all__ = ["Collector", "ExecutionResult", "Executor", "PreparedRun"]
