"""Standardized resource accounting phases for benchmark execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from treekle import PlainTree, from_plain, to_plain

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import Record


RESOURCE_PHASE_NAMES: Final = ("ingest", "maintenance", "retrieve", "answer", "judge")


@dataclass(frozen=True, slots=True, kw_only=True)
class PhaseCost:
    """Measured resource consumption for a single benchmark phase."""

    tokens_in: int | None = None
    tokens_out: int | None = None
    usd: float | None = None
    wall_seconds: float | None = None
    calls: int | None = None

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this phase cost to an untagged JSON-safe dictionary.

        Returns:
          payload: Its measured fields by name; unmeasured ones are left out.

        """
        return from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])


@dataclass(frozen=True, slots=True, kw_only=True)
class ResourcePhases:
    """Structured resource breakdown, one ``PhaseCost`` per phase.

    Missing measurements stay ``None`` (never coerced to zero).
    """

    ingest: PhaseCost = field(default_factory=PhaseCost)
    maintenance: PhaseCost = field(default_factory=PhaseCost)
    retrieve: PhaseCost = field(default_factory=PhaseCost)
    answer: PhaseCost = field(default_factory=PhaseCost)
    judge: PhaseCost = field(default_factory=PhaseCost)
    storage_bytes: int | None = None
    extra: Record = field(default_factory=dict[str, PlainTree])

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this record to a JSON-safe dictionary.

        Returns:
          payload: Its schema, every phase's measured fields, then the other
            measured fields by name.

        """
        payload = from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])
        return {"schema": "rekursiv.resource_phases.v1", **payload}


__all__ = ["RESOURCE_PHASE_NAMES", "PhaseCost", "ResourcePhases"]
