"""Sequence complete evaluations and aggregate their independent receipts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from evalarium.experimental.gabriel.evals.core.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.evidence.runs import (
    EvaluationExecution,
    EvaluationRun,
    aggregate_status,
)
from evalarium.experimental.gabriel.evals.core.execution.local import (
    apply_local_runtime,
)
from evalarium.experimental.gabriel.evals.core.execution.run import run_evaluation
from evalarium.experimental.gabriel.shared.runtime import load_local_runtime


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class EvaluationRunner:
    """Execute complete evaluations and aggregate their independent receipts.

    A/B comparison is represented by ordinary experiment comparison: callers
    provide one complete config per evaluation. This runner only sequences
    those configs and repetitions; it does not synthesize hidden arms.
    """

    @classmethod
    def run(
        cls,
        configs: Sequence[Evaluation.Config],
        *,
        run_id_prefix: str = "evaluation",
        repetitions: int = 1,
        output_dir: Path | None = None,
        local_runtimes: Sequence[Path | None] = (),
    ) -> EvaluationRun:
        """Execute each complete config and return one aggregate result.

        Args:
          configs: Complete evaluation configs to run.
          run_id_prefix: Prefix for each child run id.
          repetitions: How many times to run each config.
          output_dir: Directory for receipts; omitted writes nothing.
          local_runtimes: One local runtime file per config. Empty skips
            machine-path overlays.

        Returns:
          result: The aggregate orchestration record.

        """
        if repetitions < 1:
            raise ValueError(
                "repetitions must be positive",  # pragma: no mutate[diagnostic-text] -- Wording is for people.
            )
        resolved = tuple(config.finalized() for config in configs)
        names = tuple(config.name for config in resolved)
        if len(set(names)) != len(names):
            raise ValueError(
                "evaluation names must be unique",  # pragma: no mutate[diagnostic-text] -- Wording is for people.
            )
        if local_runtimes and len(local_runtimes) != len(resolved):
            raise ValueError(
                "local runtimes must match evaluation configs",  # pragma: no mutate[diagnostic-text] -- Wording is for people.
            )
        executions: list[EvaluationExecution] = []
        for index, config in enumerate(resolved):
            evaluation = Evaluation(config, output_dir=output_dir)
            if local_runtimes:
                local_path = local_runtimes[index]
                if local_path is not None:
                    apply_local_runtime(evaluation, load_local_runtime(local_path))
            for repetition in range(1, repetitions + 1):
                child_run_id = f"{run_id_prefix}-{evaluation.name}-r{repetition}"
                receipt_ref = (
                    str(output_dir / f"{child_run_id}.json")
                    if output_dir is not None
                    else None
                )
                try:
                    receipt = run_evaluation(evaluation, run_id=child_run_id)
                except Exception as error:  # noqa: BLE001 -- Preserve partial batch state.
                    executions.append(
                        EvaluationExecution(
                            evaluation_run_id=run_id_prefix,
                            run_id=child_run_id,
                            evaluation=evaluation.name,
                            repetition=repetition,
                            status="failed",
                            receipt_ref=receipt_ref,
                            failure_reason=str(error),
                        ),
                    )
                else:
                    executions.append(
                        EvaluationExecution(
                            evaluation_run_id=run_id_prefix,
                            run_id=child_run_id,
                            evaluation=evaluation.name,
                            repetition=repetition,
                            status=receipt.status,
                            receipt=receipt,
                            receipt_ref=receipt_ref,
                            failure_reason=receipt.failure_reason,
                        ),
                    )
        result = EvaluationRun(
            evaluation=run_id_prefix,
            run_id=run_id_prefix,
            status=aggregate_status(executions),
            executions=tuple(executions),
        )
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            result.write(output_dir / f"{run_id_prefix}.evaluation.json")
        return result


__all__ = ["EvaluationRunner"]
