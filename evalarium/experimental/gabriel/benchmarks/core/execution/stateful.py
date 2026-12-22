"""Stateful benchmark lifecycle and evaluator-only gold separation.

Stateless panels use ``BenchmarkExecutor`` / ``BenchmarkEvaluator``.
Long-horizon memory panels use these contracts instead, so ingestion,
maintenance, checkpointing, and queries are explicit and evaluator-only gold
cannot leak into treatments.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from treekle import PlainTree

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import Record


@dataclass(frozen=True, slots=True, kw_only=True)
class TreatmentInput:
    """Only the fields a treatment is permitted to observe."""

    panel: str
    unit_id: str
    split: str
    payload: Record = field(default_factory=dict[str, PlainTree])
    query_id: str | None = None
    metadata: Record = field(default_factory=dict[str, PlainTree])

    def __post_init__(self) -> None:
        for name, value in (
            ("panel", self.panel),
            ("unit_id", self.unit_id),
            ("split", self.split),
        ):
            if not value.strip():
                raise ValueError(f"treatment input {name} must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluatorGold:
    """Evaluator-only reference state that must never enter treatment context."""

    panel: str
    unit_id: str
    query_id: str | None = None
    reference: Record = field(default_factory=dict[str, PlainTree])


@dataclass(frozen=True, slots=True, kw_only=True)
class IsolatedCasePair:
    """Separates treatment-visible input from evaluator-only gold at construction."""

    treatment_input: TreatmentInput
    gold: EvaluatorGold

    def __post_init__(self) -> None:
        treatment, gold = self.treatment_input, self.gold
        for name, mismatched in (
            ("panel", treatment.panel != gold.panel),
            ("unit_id", treatment.unit_id != gold.unit_id),
            ("query_id", treatment.query_id != gold.query_id),
        ):
            if mismatched:
                raise ValueError(
                    f"isolated case {name} mismatch between treatment_input and gold",
                )


@dataclass(frozen=True, slots=True, kw_only=True)
class StatefulQueryResponse:
    """Raw output and optional evidence trace from one query against a backend."""

    output: object
    retrieved_ids: tuple[str, ...] = ()
    trace: Record = field(default_factory=dict[str, PlainTree])
    resource_usage: Record = field(default_factory=dict[str, PlainTree])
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
        """Clear the memory before a unit.

        Args:
          unit_id: The unit about to run.

        """
        ...

    def ingest(self, events: Sequence[Record]) -> Record:
        """Add events to the memory.

        Args:
          events: The events, in order.

        Returns:
          receipt: What the backend did.

        """
        ...

    def maintenance(self) -> Record:
        """Run the backend's between-session upkeep.

        Returns:
          receipt: What the backend did.

        """
        ...

    def checkpoint(self, *, label: str) -> Record:
        """Save the memory's state.

        Args:
          label: The checkpoint's name.

        Returns:
          receipt: What the backend saved.

        """
        ...

    def query(self, request: TreatmentInput) -> StatefulQueryResponse:
        """Run one treatment query without mutating evaluator-only gold.

        Args:
          request: What the treatment may observe.

        Returns:
          response: The backend's answer.

        """
        ...


def assert_no_forbidden_keys(
    payload: Record,
    forbidden_keys: Sequence[str],
    *,
    context: str,
) -> None:
    """Fail closed if an evaluator-only key leaks into a treatment payload.

    Args:
      payload: The treatment payload, searched through nested mappings and lists.
      forbidden_keys: Keys only the evaluator may see.
      context: Where the payload came from, for the error.

    Raises:
      ValueError: If any mapping in the payload has a forbidden key.

    """
    leak = _forbidden_key(payload, set(forbidden_keys), "$")
    if leak is not None:
        key, path = leak
        raise ValueError(
            f"evaluator-only key {key!r} leaked into treatment payload "
            f"({context} at {path})",
        )


def _forbidden_key(
    value: PlainTree,
    forbidden: set[str],
    path: str,
) -> tuple[str, str] | None:
    """Return the first forbidden key under ``value`` and its path, if any."""
    if isinstance(value, Mapping):
        return _forbidden_mapping_key(value, forbidden, path)
    if isinstance(value, Sequence) and not isinstance(value, str):
        for index, item in enumerate(value):
            if (
                leak := _forbidden_key(item, forbidden, f"{path}[{index}]")
            ) is not None:
                return leak
    return None


def _forbidden_mapping_key(
    mapping: Mapping[str, PlainTree],
    forbidden: set[str],
    path: str,
) -> tuple[str, str] | None:
    """Return the first forbidden key in or under ``mapping`` and its path, if any."""
    for key, child in mapping.items():
        if key in forbidden:
            return key, f"{path}.{key}"
        if (leak := _forbidden_key(child, forbidden, f"{path}.{key}")) is not None:
            return leak
    return None


__all__ = [
    "EvaluatorGold",
    "IsolatedCasePair",
    "StatefulMemoryBackend",
    "StatefulQueryResponse",
    "TreatmentInput",
    "assert_no_forbidden_keys",
]
