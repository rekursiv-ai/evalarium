"""Verified external benchmark-cache assets.

This module deliberately does not download data. Acquisition commands belong
to the benchmark package; the core verifies the materialized asset before a
run consumes it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import hashlib
import os


if TYPE_CHECKING:
    from collections.abc import Iterable


def resolve_data_root(*parts: str) -> Path:
    """Return the operator-local cache directory under ``REKURSIV_DATA_DIR``."""
    base = os.environ.get("REKURSIV_DATA_DIR")
    root = Path(base).expanduser() if base else Path.home() / ".cache" / "rekursiv"
    return root.joinpath(*parts).resolve()


def sha256(path: Path) -> str:
    """Sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class AcquisitionSource:
    """Stable identity for material a benchmark expects to acquire."""

    owner: str
    name: str
    uri: str
    digest: str | None = None
    revision: str | None = None
    kind: str = "dataset"

    def __post_init__(self) -> None:
        if not self.owner.strip() or not self.name.strip() or not self.uri.strip():
            raise ValueError(
                "acquisition source owner, name, and uri must not be empty",
            )
        if self.digest is not None and len(self.digest) != 64:
            raise ValueError("acquisition source digest must be a SHA-256 hex digest")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("acquisition source revision must not be empty")


@dataclass(frozen=True, slots=True)
class CacheAsset:
    """One operator-local asset expected by a benchmark suite."""

    name: str
    path: Path
    digest: str | None = None
    expected_bytes: int | None = None
    required: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("cache asset name must not be empty")
        if self.digest is not None and len(self.digest) != 64:
            raise ValueError("cache asset digest must be a SHA-256 hex digest")
        if self.expected_bytes is not None and self.expected_bytes < 0:
            raise ValueError("cache asset expected_bytes must not be negative")


@dataclass(frozen=True, slots=True)
class CacheVerification:
    """Observable cache state; missing optional assets are not failures."""

    name: str
    status: Literal["available", "missing", "mismatch"]
    path: Path
    observed_digest: str | None = None
    observed_bytes: int | None = None
    reason: str | None = None


def verify_cache_asset(asset: CacheAsset) -> CacheVerification:
    """Verify cache asset."""
    path = asset.path.expanduser().resolve()
    if not path.exists():
        return CacheVerification(
            asset.name,
            "missing",
            path,
            reason="asset does not exist",
        )
    if not path.is_file():
        return CacheVerification(
            asset.name,
            "mismatch",
            path,
            reason="asset is not a file",
        )
    observed_bytes = path.stat().st_size
    observed_digest = sha256(path)
    if asset.expected_bytes is not None and observed_bytes != asset.expected_bytes:
        return CacheVerification(
            asset.name,
            "mismatch",
            path,
            observed_digest,
            observed_bytes,
            f"byte count {observed_bytes} != expected {asset.expected_bytes}",
        )
    if asset.digest is not None and observed_digest.lower() != asset.digest.lower():
        return CacheVerification(
            asset.name,
            "mismatch",
            path,
            observed_digest,
            observed_bytes,
            "SHA-256 digest does not match the declared identity",
        )
    return CacheVerification(
        asset.name,
        "available",
        path,
        observed_digest,
        observed_bytes,
    )


def summarize_verifications(results: Iterable[CacheVerification]) -> dict[str, Any]:
    """Summarize observable cache asset verifications without losing failures."""
    items = tuple(results)
    return {
        "assets": [
            {
                "name": item.name,
                "status": item.status,
                "path": str(item.path),
                "observed_digest": item.observed_digest,
                "observed_bytes": item.observed_bytes,
                "reason": item.reason,
            }
            for item in items
        ],
        "available": sum(item.status == "available" for item in items),
        "missing": sum(item.status == "missing" for item in items),
        "mismatch": sum(item.status == "mismatch" for item in items),
        "complete": bool(items) and all(item.status == "available" for item in items),
    }


__all__ = [
    "AcquisitionSource",
    "CacheAsset",
    "CacheVerification",
    "resolve_data_root",
    "sha256",
    "summarize_verifications",
    "verify_cache_asset",
]
