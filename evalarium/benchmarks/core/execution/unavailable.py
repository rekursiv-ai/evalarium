"""Explicit adapter for declared panels that are not executable yet."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from configgle import Fig

from evalarium.benchmarks.core.execution.contracts import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
)


if TYPE_CHECKING:
    from collections.abc import Mapping


class UnavailablePanelExecutor:
    """Return an explicit unavailable status without invoking any workload."""

    class Config(Fig["UnavailablePanelExecutor"]):
        reason: str = "native panel executor is not available"

    def __init__(self, config: Config) -> None:
        if not config.reason.strip():
            raise ValueError("unavailable panel reason must not be empty")
        self.reason = config.reason

    def execute_panel(
        self,
        *,
        panel: Any,
        cases: tuple[Any, ...],
        candidate: Mapping[str, Any],
        runtime: Mapping[str, Any],
    ) -> BenchmarkExecutionResult:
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
        panel: Any,
        cases: tuple[Any, ...],
        execution: BenchmarkExecutionResult,
    ) -> tuple[CaseEvaluationResult, ...]:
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
