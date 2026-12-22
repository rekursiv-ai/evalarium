"""Plain factual data loaders backed by treekle."""

from __future__ import annotations

from dataclasses import field, fields
from typing import TYPE_CHECKING

from configgle import Dataclass
from treekle import from_plain, json_loads


if TYPE_CHECKING:
    from collections.abc import MutableMapping
    from pathlib import Path


class LocalRuntimeData(Dataclass):
    """Plain data loaded from a gitignored ``runtime.local.json``."""

    scratch_dir: str | None = None
    """Base directory for generated run artifacts and databases."""

    knowop_repo: str | None = None
    """Local path to KnowOp repository checkout."""

    knowop_python: str | None = None
    """Local path to KnowOp Python interpreter."""

    knowop_host: str | None = None
    """Operator-approved KnowOp host identifier."""

    sagent_repo: str | None = None
    """Local path to Sagent repository checkout."""

    priml_repo: str | None = None
    """Local path to PriML repository checkout."""

    priml_python: str | None = None
    """Local path to PriML Python interpreter."""

    trackinizer_repo: str | None = None
    """Local path to Trackinizer repository checkout."""

    values: MutableMapping[str, str] = field(default_factory=dict[str, str])
    """Additional local scalar bindings (keys preserved on load)."""


def load_local_runtime(path: Path) -> LocalRuntimeData:
    """Load a gitignored ``runtime.local.json``.

    A known key matches its field in any case; every other key keeps its case
    in ``values``. Values are read as text, and a null one is left out.

    Args:
      path: The JSON file.

    Returns:
      data: The local runtime bindings.

    Raises:
      TypeError: If the file's root is not a mapping.

    """
    resolved = path.expanduser().resolve()
    raw = json_loads(resolved.read_bytes())
    if not isinstance(raw, dict):
        raise TypeError(f"local runtime config must be a mapping: {resolved}")
    known = {item.name for item in fields(LocalRuntimeData)} - {"values"}
    bound: dict[str, str] = {}
    extra: dict[str, str] = {}
    for key, value in raw.items():
        if value is None:
            continue
        if key.lower() in known:
            bound[key.lower()] = str(value)
        else:
            extra[key] = str(value)
    return from_plain({**bound, "values": extra}, LocalRuntimeData)


__all__ = ["LocalRuntimeData", "load_local_runtime"]
