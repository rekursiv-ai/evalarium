"""Small, deterministic evidence manifests for reusable campaigns."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from evalarium.experimental.gabriel.benchmarks.core.reporting.reports import write_json
from evalarium.experimental.gabriel.campaigns.core.evidence.artifacts import describe


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from treekle import PlainTree


def write_manifest(
    destination: Path,
    *,
    campaign_id: str,
    artifacts: Mapping[str, Path],
    metadata: Mapping[str, PlainTree] | None = None,
) -> Path:
    """Write one manifest linking campaign artifacts without copying them.

    The manifest records hashes and paths. It does not duplicate large logs or
    journals, and it never serializes credential-bearing environment values.

    Args:
      destination: The manifest file; artifact paths are relative to its folder.
      campaign_id: The campaign the artifacts belong to.
      artifacts: Each artifact's path, by name.
      metadata: Extra facts to record.

    Returns:
      path: The resolved manifest written.

    """
    destination = destination.expanduser().resolve()
    return write_json(
        destination,
        {
            "schema": "rekursiv.research_campaign.evidence.v1",
            "campaign_id": campaign_id,
            "created_at": datetime.now(UTC).isoformat(),
            "metadata": dict(metadata or {}),
            "artifacts": {
                name: describe(path, root=destination.parent)
                for name, path in sorted(artifacts.items())
            },
        },
    )


__all__ = ["write_manifest"]
