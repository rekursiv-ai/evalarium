"""Stable boundaries between benchmark orchestration and native adapters.

A panel binds either a case adapter (``execute`` and ``evaluate``, one case at
a time) or a batch adapter (``execute_panel`` and ``evaluate_panel``, the whole
panel at once). The protocols are runtime checkable, so the runner tells the two
apart by the methods an adapter has.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from treekle import PlainTree, from_plain, to_plain


if TYPE_CHECKING:
    from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
        BenchmarkCase,
        PanelDefinition,
    )


type Record = Mapping[str, PlainTree]
"""A JSON-shaped record: metrics, artifacts, traces, usage, provenance."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ProvenanceRecord:
    """Machine-readable identity of the code, inputs, and runtime used."""

    sources: Record = field(default_factory=dict[str, PlainTree])
    inputs: Record = field(default_factory=dict[str, PlainTree])
    runtime: Record = field(default_factory=dict[str, PlainTree])

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this record to a JSON-safe dictionary.

        Returns:
          payload: Its non-empty sections by name.

        """
        return from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkExecutionResult:
    """Native execution facts before panel-specific evaluation."""

    status: str
    output: object = None
    artifacts: Record = field(default_factory=dict[str, PlainTree])
    trace: Record = field(default_factory=dict[str, PlainTree])
    native_ids: Mapping[str, str] = field(default_factory=dict[str, str])
    resource_usage: Record = field(default_factory=dict[str, PlainTree])
    provenance: Record = field(default_factory=dict[str, PlainTree])
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.status.strip():
            raise ValueError(
                "benchmark execution status must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class CaseEvaluationResult:
    """One evaluated case, independent of the native execution shape."""

    benchmark: str
    panel: str
    case_id: str
    split: str
    status: str
    validity: str = "valid"
    metrics: Record = field(default_factory=dict[str, PlainTree])
    artifacts: Record = field(default_factory=dict[str, PlainTree])
    trace: Record = field(default_factory=dict[str, PlainTree])
    resource_usage: Record = field(default_factory=dict[str, PlainTree])
    provenance: Record = field(default_factory=dict[str, PlainTree])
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

    @property
    def counted(self) -> bool:
        """Whether this result is valid and complete, so its metrics count."""
        return self.status in {"complete", "valid"} and self.validity == "valid"

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this record to a JSON-safe dictionary.

        Returns:
          payload: Its schema, then its non-default fields by name.

        """
        payload = from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])
        return {"schema": "rekursiv.case_evaluation_result.v1", **payload}


@runtime_checkable
class BenchmarkExecutor(Protocol):
    """Native boundary that turns one panel case into an output."""

    def execute(
        self,
        *,
        panel: PanelDefinition,
        case: BenchmarkCase,
        candidate: Mapping[str, object],
        runtime: Mapping[str, object],
    ) -> BenchmarkExecutionResult:
        """Execute one panel case and return raw output.

        Args:
          panel: The panel the case belongs to.
          case: The case to execute.
          candidate: The system under test.
          runtime: Run-wide settings.

        Returns:
          execution: The native output, before scoring.

        """
        ...


@runtime_checkable
class BenchmarkEvaluator(Protocol):
    """Panel-owned boundary that turns native output into measurements."""

    def evaluate(
        self,
        *,
        panel: PanelDefinition,
        case: BenchmarkCase,
        execution: BenchmarkExecutionResult,
    ) -> CaseEvaluationResult:
        """Score one raw panel execution result.

        Args:
          panel: The panel the case belongs to.
          case: The executed case.
          execution: Its native output.

        Returns:
          result: The case's measurements.

        """
        ...


@runtime_checkable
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
        candidate: Mapping[str, object],
        runtime: Mapping[str, object],
    ) -> BenchmarkExecutionResult:
        """Execute the selected panel cases as one native batch.

        Args:
          panel: The panel to execute.
          cases: Its selected cases.
          candidate: The system under test.
          runtime: Run-wide settings.

        Returns:
          execution: The native output for every case, before scoring.

        """
        ...


@runtime_checkable
class BenchmarkBatchEvaluator(Protocol):
    """Panel-owned scorer for the output of a suite/batch runner."""

    def evaluate_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        execution: BenchmarkExecutionResult,
    ) -> Iterable[CaseEvaluationResult]:
        """Score a native panel result into case-level measurements.

        Args:
          panel: The executed panel.
          cases: Its selected cases.
          execution: The batch's native output.

        Returns:
          results: One result per case.

        """
        ...


class BenchmarkCaseProvider(Protocol):
    """Materialize executable cases from a panel's declared case sources."""

    def cases(
        self,
        *,
        panel: PanelDefinition,
        runtime: Mapping[str, object],
    ) -> Iterable[BenchmarkCase]:
        """Return the cases available for this panel and runtime.

        Args:
          panel: The panel whose cases to materialize.
          runtime: Run-wide settings.

        Returns:
          cases: The panel's cases, in order.

        """
        ...


type PanelExecutor = BenchmarkExecutor | BenchmarkBatchExecutor
"""What a panel binds to execute its cases."""

type PanelEvaluator = BenchmarkEvaluator | BenchmarkBatchEvaluator
"""What a panel binds to score its cases."""


__all__ = [
    "BenchmarkBatchEvaluator",
    "BenchmarkBatchExecutor",
    "BenchmarkCaseProvider",
    "BenchmarkEvaluator",
    "BenchmarkExecutionResult",
    "BenchmarkExecutor",
    "CaseEvaluationResult",
    "PanelEvaluator",
    "PanelExecutor",
    "ProvenanceRecord",
    "Record",
]
