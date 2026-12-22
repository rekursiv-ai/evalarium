"""Stable receipts for one concrete campaign execution.

Read with ``treekle``, which never imports modules a payload names, so
inspecting a receipt never runs code from it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import warnings

from treekle import PlainTree, ReadError, from_plain, json_loads

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import Record
from evalarium.experimental.gabriel.benchmarks.core.reporting.reports import write_json


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


@dataclass(frozen=True, slots=True, kw_only=True)
class RunReceipt:
    """Execution facts, kept separate from scientific interpretation."""

    campaign_id: str
    run_id: str
    status: str
    native_revisions: Mapping[str, str] = field(default_factory=dict[str, str])
    input_digests: Mapping[str, str] = field(default_factory=dict[str, str])
    treatment: str | None = None
    native_ids: Mapping[str, str] = field(default_factory=dict[str, str])
    artifacts: Record = field(default_factory=dict[str, PlainTree])
    metrics: Record = field(default_factory=dict[str, PlainTree])
    failure_reason: str | None = None
    eval_id: str | None = None
    provenance: Record = field(default_factory=dict[str, PlainTree])

    def __post_init__(self) -> None:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        if not self.campaign_id.strip() or not self.run_id.strip():
            raise ValueError("receipt campaign_id and run_id must not be empty")
        if not self.status.strip():
            raise ValueError("receipt status must not be empty")
        # pragma: no mutate end

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this receipt to a JSON-safe dictionary.

        Returns:
          payload: Its schema, then every field by name, empty ones included.

        """
        return {
            "schema": "rekursiv.run_receipt.v1",
            "campaign_id": self.campaign_id,
            "run_id": self.run_id,
            "status": self.status,
            "native_revisions": dict(self.native_revisions),
            "input_digests": dict(self.input_digests),
            "treatment": self.treatment,
            "native_ids": dict(self.native_ids),
            "artifacts": dict(self.artifacts),
            "metrics": dict(self.metrics),
            "failure_reason": self.failure_reason,
            "eval_id": self.eval_id,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, PlainTree]) -> RunReceipt:
        """Read a receipt ``as_dict`` wrote.

        Args:
          data: The serialized receipt, with or without its schema.

        Returns:
          receipt: The receipt.

        """
        return from_plain({key: data[key] for key in data if key != "schema"}, cls)

    def write(self, destination: Path) -> Path:
        """Write this receipt as JSON.

        Args:
          destination: The file to write.

        Returns:
          path: The resolved file written.

        """
        return write_json(destination, self.as_dict())


def load_receipts(directory: Path) -> tuple[RunReceipt, ...]:
    """Load the run receipts in a staged eval output directory.

    A JSON file that is unreadable or not a receipt is skipped; a receipt that
    fails to read is skipped with a warning naming its bad fields.

    Args:
      directory: The output directory.

    Returns:
      receipts: Its receipts, ordered by file name.

    """
    receipts: list[RunReceipt] = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json_loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if (
            not isinstance(payload, dict)
            or payload.get("schema") != "rekursiv.run_receipt.v1"
        ):
            continue
        try:
            receipts.append(RunReceipt.from_dict(payload))
        except ReadError as error:
            bad = ", ".join(  # pragma: no mutate[diagnostic-text] -- Prose.
                ".".join(map(str, part))  # pragma: no mutate[diagnostic-text] -- Prose.
                or "<root>"  # pragma: no mutate[diagnostic-text] -- Prose.
                for part in error.bad
            )
            warnings.warn(f"invalid receipt {path}: {bad}", stacklevel=2)
    return tuple(receipts)


def merge_receipts(*groups: Iterable[RunReceipt]) -> tuple[RunReceipt, ...]:
    """Merge staged receipts while preserving independent repetitions.

    Args:
      *groups: Receipt groups; a later receipt replaces an earlier one with the
        same treatment and run id.

    Returns:
      receipts: One receipt per treatment and run id, in first-seen order.

    """
    merged: dict[tuple[str | None, str], RunReceipt] = {}
    for group in groups:
        for receipt in group:
            merged[(receipt.treatment, receipt.run_id)] = receipt
    return tuple(merged.values())


__all__ = ["RunReceipt", "load_receipts", "merge_receipts"]
