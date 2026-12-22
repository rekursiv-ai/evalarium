"""Typed evidence contracts shared across evaluation stages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from treekle import PlainTree, from_plain, to_plain

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import Record


if TYPE_CHECKING:
    from evalarium.experimental.gabriel.campaigns.core.runtime.results import (
        ExecutionResult,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateManifest:
    """Immutable campaign output contract consumed by benchmark adapters."""

    evaluation_id: str
    run_id: str
    campaign: str
    status: str
    artifacts: Record = field(default_factory=dict[str, PlainTree])
    metrics: Record = field(default_factory=dict[str, PlainTree])
    native_ids: Mapping[str, str] = field(default_factory=dict[str, str])
    native_revisions: Mapping[str, str] = field(default_factory=dict[str, str])
    input_digests: Mapping[str, str] = field(default_factory=dict[str, str])
    provenance: Record = field(default_factory=dict[str, PlainTree])

    def __post_init__(self) -> None:
        for name, value in (
            ("evaluation_id", self.evaluation_id),
            ("run_id", self.run_id),
            ("campaign", self.campaign),
            ("status", self.status),
        ):
            if not value.strip():
                raise ValueError(f"candidate manifest {name} must not be empty")

    @classmethod
    def from_execution(
        cls,
        *,
        evaluation_id: str,
        campaign: str,
        run_id: str,
        execution: ExecutionResult,
    ) -> CandidateManifest:
        """Build the boundary from a normalized campaign execution result.

        Args:
          evaluation_id: The evaluation.
          campaign: The campaign that produced the candidate.
          run_id: The campaign run.
          execution: Its result.

        Returns:
          manifest: The result's status, artifacts, metrics, and identities.

        """
        return cls(
            evaluation_id=evaluation_id,
            run_id=run_id,
            campaign=campaign,
            status=execution.status,
            artifacts=execution.artifacts,
            metrics=execution.metrics,
            native_ids=execution.native_ids,
            native_revisions=execution.native_revisions,
            input_digests=execution.input_digests,
            provenance=execution.provenance,
        )

    def as_dict(self) -> dict[str, PlainTree]:
        """Return a safe, untagged representation.

        Returns:
          payload: Its schema, then its non-default fields by name.

        """
        payload = from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])
        return {"schema": "rekursiv.candidate_manifest.v1", **payload}

    @classmethod
    def from_dict(cls, data: Mapping[str, PlainTree]) -> CandidateManifest:
        """Read a manifest ``as_dict`` wrote.

        Args:
          data: The serialized manifest.

        Returns:
          manifest: The manifest.

        Raises:
          ValueError: If the schema is not the candidate manifest's.

        """
        if data.get("schema") != "rekursiv.candidate_manifest.v1":
            raise ValueError(
                "unsupported candidate manifest schema",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        return from_plain({key: data[key] for key in data if key != "schema"}, cls)


__all__ = ["CandidateManifest"]
