"""Explicit adapter for declared panels that are not executable yet."""

from __future__ import annotations

from typing import TYPE_CHECKING

from configgle import Fig

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
        BenchmarkCase,
        PanelDefinition,
    )


class UnavailablePanelExecutor:
    """Return an explicit unavailable status without invoking any workload."""

    class Config(Fig["UnavailablePanelExecutor"]):
        reason: str = "native panel executor is not available"
        """Why the panel cannot run; every case reports it."""

    def __init__(self, config: Config) -> None:
        if not config.reason.strip():
            raise ValueError(
                "unavailable panel reason must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.reason = config.reason

    def execute_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        candidate: Mapping[str, object],
        runtime: Mapping[str, object],
    ) -> BenchmarkExecutionResult:
        """Report the panel unavailable without running it.

        Args:
          panel: The panel that cannot run.
          cases: Its selected cases, unused.
          candidate: The system under test, unused.
          runtime: Run-wide settings, unused.

        Returns:
          execution: An ``unavailable`` result carrying the reason.

        """
        del cases, candidate, runtime
        return BenchmarkExecutionResult(
            status="unavailable",
            failure_reason=self.reason,
            provenance={"panel": panel.identity, "availability": "deferred"},
        )


class UnavailablePanelEvaluator:
    """Emit unavailable case results instead of substituting zero scores."""

    class Config(Fig["UnavailablePanelEvaluator"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def evaluate_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        execution: BenchmarkExecutionResult,
    ) -> tuple[CaseEvaluationResult, ...]:
        """Report every case unavailable, with the executor's reason.

        Args:
          panel: The panel that could not run.
          cases: Its selected cases.
          execution: The executor's result.

        Returns:
          results: One invalid ``unavailable`` result per case.

        """
        reason = execution.failure_reason or "native panel executor is unavailable"
        return tuple(
            CaseEvaluationResult(
                benchmark=str(panel.metadata.get("benchmark", "unknown")),
                panel=panel.identity,
                case_id=case.case_id,
                split=case.split,
                status="unavailable",
                validity="invalid",
                provenance={"availability": "deferred"},
                failure_reason=reason,
            )
            for case in cases
        )


__all__ = ["UnavailablePanelEvaluator", "UnavailablePanelExecutor"]
