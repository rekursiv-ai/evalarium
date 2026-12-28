"""Run records and injected execution protocols named by evaluation configs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from treekle import PlainTree

from evalarium.experimental.gabriel.benchmarks.core.definition.benchmark import (
    Benchmark,
)
from evalarium.experimental.gabriel.campaigns.core.definition.campaign import Campaign
from evalarium.experimental.gabriel.evals.core.evidence.receipts import RunReceipt
from evalarium.experimental.gabriel.shared.lib.records import PlainRecord
from evalarium.experimental.gabriel.shared.runtime import (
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
    """Backend that performs one resolved evaluation run."""

    launches_sagent: bool
    """Whether this executor starts a Sagent session."""

    def execute(self, prepared_run: PreparedRun, *, run_id: str) -> ExecutionResult:
        """Run one prepared evaluation and return its execution result."""
        ...


class Collector(Protocol):
    """Component that normalizes an execution into the evaluation receipt."""

    def collect(self, execution: ExecutionResult, *, run_id: str) -> ExecutionResult:
        """Normalize one execution into the result the receipt records."""
        ...


__all__ = ["Collector", "ExecutionResult", "Executor", "PreparedRun"]
