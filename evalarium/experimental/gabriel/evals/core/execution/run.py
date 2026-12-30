"""Run one made evaluation and write its local receipt."""
# pyright: reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import contextlib
import uuid

from treekle import PlainTree, from_plain

from evalarium.experimental.gabriel.evals.core.evidence.candidates import (
    CandidateManifest,
)
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    ExecutionResult,
)
from evalarium.experimental.gabriel.evals.core.execution.executors.benchmark import (
    BenchmarkRunExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.prepare import prepare_run
from evalarium.experimental.gabriel.shared.lib.native import checkout_revision


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from evalarium.experimental.gabriel.evals.core.evaluation import Evaluation
    from evalarium.experimental.gabriel.evals.core.evidence.receipts import RunReceipt
    from evalarium.experimental.gabriel.evals.core.execution.contracts import (
        PreparedRun,
    )
    from evalarium.experimental.gabriel.shared.lib.records import PlainRecord


def run_evaluation(
    evaluation: Evaluation,
    *,
    run_id: str | None = None,
    output_dir: Path | None = None,
) -> RunReceipt:
    """Execute the configured evaluation and emit a standard receipt.

    Args:
      evaluation: The made evaluation definition.
      run_id: The run; generated from the evaluation when not given.
      output_dir: Directory to write the local receipt.

    Returns:
      receipt: The run's local control record, its provenance holding
        config hashes and prompt and skill digests; also written to the
        output directory when one is set.

    """
    if evaluation.launches_sagent and evaluation.executor is None:
        raise ValueError(
            "run_evaluation() requires an executor when it starts Sagent",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    resolved_run_id = run_id or f"{evaluation.name}-{uuid.uuid4().hex[:8]}"
    native_revisions = {
        owner: revision
        for owner, repository in evaluation.runtime.repositories.items()
        if (revision := checkout_revision(repository)) is not None
    }
    effective_output_dir = output_dir or evaluation.output_dir
    prepared_run = prepare_run(
        evaluation,
        run_id=resolved_run_id,
        native_revisions=native_revisions,
        output_dir=effective_output_dir,
    )
    evidence_dir = prepared_run.output_dir / "trackinizer"
    if evaluation.trackinizer_adapter is not None:
        pre: tuple[str, ...] = ("preflight", "prepare")
        if evaluation.runtime.trackinizer.initial_export is not None:
            pre = (*pre, "restore")
        post: tuple[str, ...] = ("inspect", "collect_artifacts")
        trackinizer_evidence = _run_trackinizer_phases(
            evaluation.trackinizer_adapter,
            pre,
            evidence_dir=evidence_dir,
        )
    else:
        post = ()
        trackinizer_evidence: dict[str, PlainRecord] = {}
    try:
        execution = _execute_declared(evaluation, prepared_run)
    except BaseException:
        for phase in post:
            with contextlib.suppress(Exception):
                _run_trackinizer_phases(
                    evaluation.trackinizer_adapter,
                    (phase,),
                    evidence_dir=evidence_dir,
                )
        raise
    for phase in post:
        try:
            trackinizer_evidence.update(
                _run_trackinizer_phases(
                    evaluation.trackinizer_adapter,
                    (phase,),
                    evidence_dir=evidence_dir,
                ),
            )
        except Exception as error:  # noqa: BLE001 -- Preserve the execution result on post-phase error.
            execution = replace(
                execution,
                status="failed",
                failure_reason=execution.failure_reason
                or f"Trackinizer {phase} failed: {type(error).__name__}: {error}",
            )
    collected_artifacts = trackinizer_evidence.get("collect_artifacts")
    if collected_artifacts is not None:
        execution = replace(
            execution,
            artifacts={**execution.artifacts, **collected_artifacts},
        )
    if evaluation.collector is not None and execution.status in {
        "complete",
        "completed",
    }:
        try:
            execution = evaluation.collector.collect(execution, run_id=resolved_run_id)
        except Exception as error:  # noqa: BLE001 -- Preserve the run and its artifacts when scoring fails.
            execution = replace(
                execution,
                status="failed",
                failure_reason=f"collector failed: {type(error).__name__}: {error}",
            )
    return _finalize_receipt(
        evaluation,
        prepared_run,
        execution,
        run_id=resolved_run_id,
        output_dir=effective_output_dir,
    )


__all__ = ["run_evaluation"]


def _run_trackinizer_phases(
    adapter: object | None,
    phases: Sequence[str],
    *,
    evidence_dir: Path,
) -> dict[str, PlainRecord]:
    """Run the named Trackinizer lifecycle phases in order."""
    if adapter is None:
        raise ValueError(
            "trackinizer phases require a trackinizer adapter",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, PlainRecord] = {}
    for phase in phases:
        operation: object = getattr(adapter, phase, None)
        if not callable(operation):
            raise TypeError(
                f"trackinizer adapter does not provide required phase {phase!r}",
            )
        result: object = operation(evidence_dir=evidence_dir)
        if result is not None:
            evidence[phase] = from_plain(result, dict[str, PlainTree])
    return evidence


def _merge_results(
    campaign: ExecutionResult,
    benchmark: ExecutionResult,
    *,
    run_id: str,
) -> ExecutionResult:
    """Combine one campaign result and one benchmark result."""
    statuses = (campaign.status, benchmark.status)
    if "failed" in statuses:
        status = "failed"
    elif all(item in {"complete", "completed", "dry_run"} for item in statuses):
        status = "dry_run" if "dry_run" in statuses else "complete"
    else:
        status = "incomplete"
    failure_reason = benchmark.failure_reason or campaign.failure_reason
    return ExecutionResult(
        status=status,
        artifacts={**campaign.artifacts, **benchmark.artifacts},
        metrics={**campaign.metrics, **benchmark.metrics},
        diagnostics={
            "campaign": dict(campaign.diagnostics),
            "benchmark": dict(benchmark.diagnostics),
        },
        failure_reason=failure_reason,
        native_ids={**campaign.native_ids, **benchmark.native_ids},
        native_revisions={**campaign.native_revisions, **benchmark.native_revisions},
        input_digests={**campaign.input_digests, **benchmark.input_digests},
        run_id=run_id,
    )


def _finalize_receipt(
    evaluation: Evaluation,
    prepared_run: PreparedRun,
    execution: ExecutionResult,
    *,
    run_id: str,
    output_dir: Path | None,
) -> RunReceipt:
    """Stamp prepared-run provenance onto the collected execution and write the receipt."""
    campaign = next(iter(evaluation.campaigns.values()), None)
    receipt = execution.to_receipt(
        campaign_id=evaluation.name if campaign is None else campaign.name,
        evaluation_id=evaluation.name,
        run_id=run_id,
    )
    provenance: dict[str, PlainTree] = {
        **receipt.provenance,
        "base_config_sha256": prepared_run.base_config_sha256,
        "resolved_config_sha256": prepared_run.resolved_config_sha256,
    }
    if prepared_run.prompt_sources:
        provenance["prompt_sources"] = list(prepared_run.prompt_sources)
    if prepared_run.prompt_sha256 is not None:
        provenance["prompt_sha256"] = prepared_run.prompt_sha256
    raw_sources = execution.artifacts.get("skill_sources")
    raw_digests = execution.artifacts.get("skill_digests")
    skill_sources = (
        tuple(str(item) for item in raw_sources)
        if isinstance(raw_sources, list)
        else prepared_run.skill_sources
    )
    skill_digests = (
        dict(raw_digests)
        if isinstance(raw_digests, dict)
        else prepared_run.skill_digests
    )
    if skill_sources:
        provenance["skill_sources"] = list(skill_sources)
    if skill_digests:
        provenance["skill_digests"] = dict(skill_digests)
    if prepared_run.native_repositories:
        provenance["native_repositories"] = {
            owner: str(path) for owner, path in prepared_run.native_repositories.items()
        }
    if (
        prepared_run.sagent.model_provider is not None
        and prepared_run.sagent.model_provider != ""
        and prepared_run.sagent.model is not None
        and prepared_run.sagent.model != ""
    ):
        provenance["sagent_model"] = (
            f"{prepared_run.sagent.model_provider}/{prepared_run.sagent.model}"
        )
    final_receipt = replace(
        receipt,
        native_revisions={**prepared_run.native_revisions, **receipt.native_revisions},
        input_digests={**prepared_run.input_digests, **receipt.input_digests},
        provenance=provenance,
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        final_receipt.write(output_dir / f"{run_id}.json")
    return final_receipt


def _execute_session(
    evaluation: Evaluation,
    prepared_run: PreparedRun,
) -> ExecutionResult:
    """Run the injected Sagent backend."""
    executor = evaluation.executor
    if executor is None:
        raise ValueError(
            "evaluation that starts Sagent requires an executor",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    return executor.execute(prepared_run, run_id=prepared_run.run_id)


def _benchmark_executor(evaluation: Evaluation) -> BenchmarkRunExecutor:
    """Return the injected benchmark runner, or the default runner."""
    if isinstance(evaluation.executor, BenchmarkRunExecutor):
        return evaluation.executor
    return BenchmarkRunExecutor.Config().make()


def _execute_declared(
    evaluation: Evaluation,
    prepared_run: PreparedRun,
) -> ExecutionResult:
    """Run the Sagent session and benchmarks declared on this evaluation."""
    session_result: ExecutionResult | None = None
    if evaluation.launches_sagent:
        session_result = _execute_session(evaluation, prepared_run)
        if evaluation.benchmarks and session_result.status not in {
            "complete",
            "completed",
            "dry_run",
        }:
            return session_result
    if not evaluation.benchmarks:
        if session_result is None:
            raise ValueError("eval must compose at least one campaign or benchmark")
        return session_result
    candidate: dict[str, PlainTree] = {}
    if session_result is not None:
        campaign = next(iter(evaluation.campaigns.values()), None)
        candidate["candidate_manifest"] = CandidateManifest.from_execution(
            evaluation_id=evaluation.name,
            campaign=evaluation.name if campaign is None else campaign.name,
            run_id=session_result.run_id or prepared_run.run_id,
            execution=session_result,
        ).as_dict()
    benchmark_executor = _benchmark_executor(evaluation)
    if session_result is not None and session_result.status == "dry_run":
        benchmark_result = ExecutionResult(
            status="dry_run",
            diagnostics={"note": "benchmark execution skipped after a dry-run session"},
            run_id=prepared_run.run_id,
        )
    else:
        benchmark_result = benchmark_executor.execute(
            prepared_run,
            run_id=prepared_run.run_id,
            candidate=candidate,
        )
    if session_result is None:
        return benchmark_result
    return _merge_results(session_result, benchmark_result, run_id=prepared_run.run_id)
