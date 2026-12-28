"""Run one made evaluation and write its local receipt."""
# pyright: reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import uuid

from evalarium.experimental.gabriel.evals.core.definition.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.evidence.candidates import (
    CandidateManifest,
)
from evalarium.experimental.gabriel.evals.core.execution.benchmark import (
    BenchmarkRunExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    ExecutionResult,
)
from evalarium.experimental.gabriel.evals.core.execution.native_runtime import (
    checkout_revision,
)
from evalarium.experimental.gabriel.evals.core.execution.prepared_run import (
    prepare_run,
    render_evaluation_prompt,
)
from evalarium.experimental.gabriel.evals.core.execution.trackinizer_phases import (
    run_trackinizer_phases,
    trackinizer_lifecycle,
)


if TYPE_CHECKING:
    from pathlib import Path

    from treekle import PlainTree

    from evalarium.experimental.gabriel.evals.core.evidence.receipts import RunReceipt
    from evalarium.experimental.gabriel.evals.core.execution.contracts import (
        PreparedRun,
    )


def render_prompt(evaluation: Evaluation) -> tuple[str, tuple[str, ...], str | None]:
    """Compose the ordered prompt sources and hash them."""
    return render_evaluation_prompt(evaluation.prompt, evaluation.campaigns)


def validate_evaluation(
    config: Evaluation.Config,
    *,
    output_dir: Path | None = None,
) -> PreparedRun:
    """Validate one complete evaluation and prepare its run snapshot."""
    base = config.finalized()
    evaluation = Evaluation(base, output_dir=output_dir)
    return prepare_run(evaluation, run_id=f"validate-{evaluation.name}")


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
            "run_evaluation() requires an executor when it starts Sagent; "
            "use validate_evaluation() to inspect a configuration without "
            "executing it",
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
    pre: tuple[str, ...] = ()
    post: tuple[str, ...] = ()
    if evaluation.trackinizer_adapter is not None:
        pre, post = trackinizer_lifecycle(
            initial_export=evaluation.runtime.trackinizer.initial_export,
        )
    evidence_dir = prepared_run.output_dir / "trackinizer"
    trackinizer_evidence = run_trackinizer_phases(
        evaluation.trackinizer_adapter,
        pre,
        evidence_dir=evidence_dir,
    )
    try:
        execution = _execute_declared(evaluation, prepared_run)
    finally:
        trackinizer_evidence.update(
            run_trackinizer_phases(
                evaluation.trackinizer_adapter,
                post,
                evidence_dir=evidence_dir,
            ),
        )
    collected_artifacts = trackinizer_evidence.get("collect_artifacts")
    if collected_artifacts is not None:
        execution = replace(
            execution,
            artifacts={**execution.artifacts, **collected_artifacts},
        )
    collected = (
        execution
        if evaluation.collector is None
        else evaluation.collector.collect(execution, run_id=resolved_run_id)
    )
    return _finalize_receipt(
        evaluation,
        prepared_run,
        collected,
        run_id=resolved_run_id,
        output_dir=effective_output_dir,
    )


__all__ = ["render_prompt", "run_evaluation", "validate_evaluation"]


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
        raise ValueError("evaluation that starts Sagent requires an executor")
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
