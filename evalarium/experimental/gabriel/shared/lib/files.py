"""Deterministic file helpers local to Gabriel."""

from __future__ import annotations

from typing import TYPE_CHECKING

import hashlib

from treekle import json_dumps


if TYPE_CHECKING:
    from pathlib import Path


def sha256(path: Path) -> str:
    """Return the lowercase SHA-256 digest of one file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(destination: Path, payload: object, *, target: object = object) -> Path:
    """Write a Treekle-serializable value as stable, indented JSON.

    Args:
      destination: The JSON file to write.
      payload: The value to serialize.
      target: The Treekle target type used while dumping.

    Returns:
      path: The resolved destination that was written.

    """
    path = destination.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json_dumps(payload, target=target, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


__all__ = ["sha256", "write_json"]
