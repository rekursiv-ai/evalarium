"""Verified external benchmark-cache assets.

This module deliberately does not download data. Acquisition commands belong
to the benchmark package; the core verifies the materialized asset before a
run consumes it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

import hashlib
import os

from evalarium.lib.userdirs import cache_dir


if TYPE_CHECKING:
    from collections.abc import Iterable


type CacheStatus = Literal["available", "missing", "mismatch"]


def resolve_data_root(*parts: str) -> Path:
    """Return an operator-local benchmark cache directory.

    Manifests name cached assets as ``${REKURSIV_DATA_DIR}/...``, so that
    variable, when set, is the root; otherwise the per-user cache is.

    Args:
      *parts: Path segments under the root.

    Returns:
      path: The resolved directory.

    """
    base = os.environ.get("REKURSIV_DATA_DIR", "")
    root = (
        Path(base).expanduser() if base else cache_dir() / "rekursiv-ai" / "evalarium"
    )
    return root.joinpath(*parts).resolve()


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of one file.

    Args:
      path: The file to hash.

    Returns:
      digest: Its lowercase hex digest.

    """
    with path.open("rb") as handle:
        return hashlib.file_digest(
            handle,
            "sha256",  # pragma: no mutate[case-insensitive] -- Names ignore case.
        ).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class AcquisitionSource:
    """Stable identity for material a benchmark expects to acquire."""

    owner: str
    name: str
    uri: str
    digest: str | None = None
    revision: str | None = None
    kind: str = "dataset"

    def __post_init__(self) -> None:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        if not self.owner.strip() or not self.name.strip() or not self.uri.strip():
            raise ValueError(
                "acquisition source owner, name, and uri must not be empty",
            )
        if self.digest is not None and len(self.digest) != 64:
            raise ValueError("acquisition source digest must be a SHA-256 hex digest")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("acquisition source revision must not be empty")
        # pragma: no mutate end


@dataclass(frozen=True, slots=True, kw_only=True)
class CacheAsset:
    """One operator-local asset expected by a benchmark suite."""

    name: str
    path: Path
    digest: str | None = None
    expected_bytes: int | None = None
    required: bool = True

    def __post_init__(self) -> None:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        if not self.name.strip():
            raise ValueError("cache asset name must not be empty")
        if self.digest is not None and len(self.digest) != 64:
            raise ValueError("cache asset digest must be a SHA-256 hex digest")
        if self.expected_bytes is not None and self.expected_bytes < 0:
            raise ValueError("cache asset expected_bytes must not be negative")
        # pragma: no mutate end


@dataclass(frozen=True, slots=True, kw_only=True)
class CacheVerification:
    """Observable cache state; missing optional assets are not failures."""

    name: str
    status: CacheStatus
    path: Path
    observed_digest: str | None = None
    observed_bytes: int | None = None
    reason: str | None = None


class AssetSummary(TypedDict):
    """One verified asset, as ``summarize_verifications`` reports it."""

    name: str
    status: CacheStatus
    path: str
    observed_digest: str | None
    observed_bytes: int | None
    reason: str | None


class CacheSummary(TypedDict):
    """Every verified asset and the count in each status."""

    assets: list[AssetSummary]
    available: int
    missing: int
    mismatch: int
    complete: bool


def verify_cache_asset(asset: CacheAsset) -> CacheVerification:
    """Check that a cached asset exists with its declared size and digest.

    Args:
      asset: The asset to check.

    Returns:
      verification: Its status, and what was observed of a present file.

    """
    path = asset.path.expanduser().resolve()
    if not path.exists():
        return CacheVerification(
            name=asset.name,
            status="missing",
            path=path,
            reason="asset does not exist",
        )
    if not path.is_file():
        return CacheVerification(
            name=asset.name,
            status="mismatch",
            path=path,
            reason="asset is not a file",
        )
    observed_bytes = path.stat().st_size
    observed_digest = sha256(path)
    reason = None
    if asset.expected_bytes is not None and observed_bytes != asset.expected_bytes:
        reason = f"byte count {observed_bytes} != expected {asset.expected_bytes}"
    elif asset.digest is not None and observed_digest != asset.digest.lower():
        reason = "SHA-256 digest does not match the declared identity"
    return CacheVerification(
        name=asset.name,
        status="available" if reason is None else "mismatch",
        path=path,
        observed_digest=observed_digest,
        observed_bytes=observed_bytes,
        reason=reason,
    )


def summarize_verifications(results: Iterable[CacheVerification]) -> CacheSummary:
    """Summarize cache asset verifications without losing failures.

    Args:
      results: The verifications to summarize.

    Returns:
      summary: Each asset, the count per status, and whether all are available.

    """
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
    "AssetSummary",
    "CacheAsset",
    "CacheStatus",
    "CacheSummary",
    "CacheVerification",
    "resolve_data_root",
    "sha256",
    "summarize_verifications",
    "verify_cache_asset",
]
