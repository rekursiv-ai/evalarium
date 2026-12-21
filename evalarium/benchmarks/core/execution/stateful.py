"""Stateful benchmark lifecycle and evaluator-only gold separation.

Existing stateless ``BenchmarkExecutor`` / ``BenchmarkEvaluator`` protocols
remain untouched for panels like ``wesearch``.  Long-horizon memory panels use
these additive contracts so ingestion, maintenance, checkpointing, and queries
are explicit and evaluator-only gold cannot leak into treatments.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class TreatmentInput:
    """Only the fields a treatment is permitted to observe."""

    panel: str
    unit_id: str
    split: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    query_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in (
            ("panel", self.panel),
            ("unit_id", self.unit_id),
            ("split", self.split),
        ):
            if not value.strip():
                raise ValueError(f"treatment input {name} must not be empty")


@dataclass(frozen=True, slots=True)
class EvaluatorGold:
    """Evaluator-only reference state that must never enter treatment context."""

    panel: str
    unit_id: str
    query_id: str | None = None
    reference: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IsolatedCasePair:
    """Separates treatment-visible input from evaluator-only gold at construction."""

    treatment_input: TreatmentInput
    gold: EvaluatorGold

    def __post_init__(self) -> None:
        if self.treatment_input.panel != self.gold.panel:
            raise ValueError(
                "isolated case panel mismatch between treatment_input and gold",
            )
        if self.treatment_input.unit_id != self.gold.unit_id:
            raise ValueError(
                "isolated case unit_id mismatch between treatment_input and gold",
            )
        if self.treatment_input.query_id != self.gold.query_id:
            raise ValueError(
                "isolated case query_id mismatch between treatment_input and gold",
            )


@dataclass(frozen=True, slots=True)
class StatefulQueryResponse:
    """Raw output and optional evidence trace from one query against a backend."""

    output: Any
    retrieved_ids: tuple[str, ...] = ()
    trace: Mapping[str, Any] = field(default_factory=dict)
    resource_usage: Mapping[str, Any] = field(default_factory=dict)
    status: str = "complete"
    failure_reason: str | None = None


class StatefulMemoryBackend(Protocol):
    """Lifecycle contract implemented by memory treatments (not benchmark panels).

    Treatments that do not support a phase (for example, ``maintenance`` or
    ``checkpoint``) should return a no-op / ``{"supported": False}`` receipt
    rather than fabricating behavior.
    """

    query_mutates_memory: bool

    def reset(self, *, unit_id: str) -> None:
        """Execute stateful lifecycle step."""
        ...

    def ingest(self, events: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        """Execute stateful lifecycle step."""
        ...

    def maintenance(self) -> Mapping[str, Any]:
        """Execute stateful lifecycle step."""
        ...

    def checkpoint(self, *, label: str) -> Mapping[str, Any]:
        """Execute stateful lifecycle step."""
        ...

    def query(self, request: TreatmentInput) -> StatefulQueryResponse:
        """Run one treatment query without mutating evaluator-only gold."""
        ...


def assert_no_forbidden_keys(
    payload: Mapping[str, Any],
    forbidden_keys: Sequence[str],
    *,
    context: str,
) -> None:
    """Fail closed if an evaluator-only key leaks into a treatment payload."""
    forbidden = set(forbidden_keys)

    def _walk(obj: object, path: str) -> None:
        if isinstance(obj, Mapping):
            for key, value in obj.items():
                if str(key) in forbidden:
                    raise ValueError(
                        f"evaluator-only key {key!r} leaked into treatment payload "
                        f"({context} at {path}.{key})",
                    )
                _walk(value, f"{path}.{key}")
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")

    _walk(payload, "$")


__all__ = [
    "EvaluatorGold",
    "IsolatedCasePair",
    "StatefulMemoryBackend",
    "StatefulQueryResponse",
    "TreatmentInput",
    "assert_no_forbidden_keys",
]
