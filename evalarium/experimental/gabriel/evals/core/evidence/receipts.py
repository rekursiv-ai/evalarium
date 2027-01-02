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

from evalarium.experimental.gabriel.shared.lib.files import write_json
from evalarium.experimental.gabriel.shared.lib.records import PlainRecord, plain_dict


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


@dataclass(frozen=True, slots=True, kw_only=True)
class RunReceipt:
    """Local control record for one campaign or evaluation run."""

    campaign_id: str
    run_id: str
    status: str
    native_revisions: Mapping[str, str] = field(default_factory=dict[str, str])
    input_digests: Mapping[str, str] = field(default_factory=dict[str, str])
    native_ids: Mapping[str, str] = field(default_factory=dict[str, str])
    artifacts: PlainRecord = field(default_factory=dict[str, PlainTree])
    metrics: PlainRecord = field(default_factory=dict[str, PlainTree])
    failure_reason: str | None = None
    eval_id: str | None = None
    provenance: PlainRecord = field(default_factory=dict[str, PlainTree])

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
          payload: Its schema, then its non-default fields by name.

        """
        payload = plain_dict(self)
        return {"schema": "rekursiv.run_receipt.v1", **payload}

    def component(self, name: str) -> RunReceipt:
        """Read one named component's receipt from an evaluation receipt.

        Args:
          name: Component key stored on the parent receipt.

        Returns:
          receipt: The child receipt for that component.

        """
        components = self.artifacts.get("component_receipts")
        payload = components.get(name) if isinstance(components, dict) else None
        if payload is None:
            raise ValueError(f"evaluation receipt has no component {name!r}")
        if not isinstance(payload, dict):
            raise TypeError(f"invalid receipt for component {name!r}")
        return self.from_dict(payload)

    @classmethod
    def from_dict(cls, data: Mapping[str, PlainTree]) -> RunReceipt:
        """Read a receipt ``as_dict`` wrote.

        Args:
          data: The serialized receipt, with or without its schema.

        Returns:
          receipt: The receipt.

        """
        return from_plain(
            {key: data[key] for key in data if key != "schema"},
            cls,
            allow_imports=False,
        )

    def write(self, destination: Path) -> Path:
        """Write this receipt as JSON.

        Args:
          destination: The file to write.

        Returns:
          path: The resolved file written.

        """
        return write_json(destination, self.as_dict(), target=dict[str, PlainTree])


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
        same evaluation and run id.

    Returns:
      receipts: One receipt per evaluation and run id, in first-seen order.

    """
    merged: dict[tuple[str | None, str], RunReceipt] = {}
    for group in groups:
        for receipt in group:
            merged[(receipt.eval_id, receipt.run_id)] = receipt
    return tuple(merged.values())


__all__ = ["RunReceipt", "load_receipts", "merge_receipts"]
