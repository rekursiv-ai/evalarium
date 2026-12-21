"""Stable boundaries between benchmark orchestration and native adapters."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from treekle import to_plain


if TYPE_CHECKING:
    from evalarium.benchmarks.core.definitions.benchmark import (
        BenchmarkCase,
        PanelDefinition,
    )


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    """Machine-readable identity of the code, inputs, and runtime used."""

    sources: Mapping[str, Any] = field(default_factory=dict)
    inputs: Mapping[str, Any] = field(default_factory=dict)
    runtime: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Serialize this record to a JSON-safe dictionary."""
        payload = to_plain(self, dialect="json", target=type(self))
        assert isinstance(payload, dict)
        return payload


@dataclass(frozen=True, slots=True)
class BenchmarkExecutionResult:
    """Native execution facts before panel-specific evaluation."""

    status: str
    output: Any = None
    artifacts: Mapping[str, Any] = field(default_factory=dict)
    trace: Mapping[str, Any] = field(default_factory=dict)
    native_ids: Mapping[str, str] = field(default_factory=dict)
    resource_usage: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.status.strip():
            raise ValueError("benchmark execution status must not be empty")


@dataclass(frozen=True, slots=True)
class CaseEvaluationResult:
    """One evaluated case, independent of the native execution shape."""

    benchmark: str
    panel: str
    case_id: str
    split: str
    status: str
    validity: str = "valid"
    metrics: Mapping[str, Any] = field(default_factory=dict)
    artifacts: Mapping[str, Any] = field(default_factory=dict)
    trace: Mapping[str, Any] = field(default_factory=dict)
    resource_usage: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("benchmark", self.benchmark),
            ("panel", self.panel),
            ("case_id", self.case_id),
            ("split", self.split),
            ("status", self.status),
            ("validity", self.validity),
        ):
            if not value.strip():
                raise ValueError(f"benchmark case {name} must not be empty")

    def as_dict(self) -> dict[str, Any]:
        """Serialize this record to a JSON-safe dictionary."""
        payload = to_plain(self, dialect="json", target=type(self))
        assert isinstance(payload, dict)
        return {"schema": "rekursiv.case_evaluation_result.v1", **payload}


class BenchmarkExecutor(Protocol):
    """Native boundary that turns one panel case into an output."""

    def execute(
        self,
        *,
        panel: PanelDefinition,
        case: BenchmarkCase,
        candidate: Mapping[str, Any],
        runtime: Mapping[str, Any],
    ) -> BenchmarkExecutionResult:
        """Execute one panel case and return raw output."""
        ...


class BenchmarkEvaluator(Protocol):
    """Panel-owned boundary that turns native output into measurements."""

    def evaluate(
        self,
        *,
        panel: PanelDefinition,
        case: BenchmarkCase,
        execution: BenchmarkExecutionResult,
    ) -> CaseEvaluationResult:
        """Score one raw panel execution result."""
        ...


class BenchmarkBatchExecutor(Protocol):
    """Native boundary for a panel-owned suite/batch runner.

    Some native benchmarks execute a complete panel in one process because the
    cases share state, a server, an index, or a native evaluator lifecycle.
    Those programs must not be forced into a fake case-at-a-time adapter.
    """

    def execute_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        candidate: Mapping[str, Any],
        runtime: Mapping[str, Any],
    ) -> BenchmarkExecutionResult:
        """Execute the selected panel cases as one native batch."""
        ...


class BenchmarkBatchEvaluator(Protocol):
    """Panel-owned scorer for the output of a suite/batch runner."""

    def evaluate_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        execution: BenchmarkExecutionResult,
    ) -> Iterable[CaseEvaluationResult]:
        """Score a native panel result into case-level measurements."""
        ...


class BenchmarkCaseProvider(Protocol):
    """Materialize executable cases from a panel's declared case sources."""

    def cases(
        self,
        *,
        panel: PanelDefinition,
        runtime: Mapping[str, Any],
    ) -> Iterable[BenchmarkCase]:
        """Return the cases available for this panel and runtime."""
        ...


__all__ = [
    "BenchmarkBatchEvaluator",
    "BenchmarkBatchExecutor",
    "BenchmarkCaseProvider",
    "BenchmarkEvaluator",
    "BenchmarkExecutionResult",
    "BenchmarkExecutor",
    "CaseEvaluationResult",
    "ProvenanceRecord",
]
