"""Immutable input references and verification helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import hashlib
import json

from evalarium.campaigns.core.evidence.revisions import sha256


@dataclass(frozen=True, slots=True)
class InputRef:
    """A named input owned by a native source or this repository."""

    name: str
    kind: str
    source: str
    digest: str | None = None
    owner: str | None = None
    required: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.kind.strip() or not self.source.strip():
            raise ValueError("input name, kind, and source must not be empty")
        if self.digest is not None and not self.digest.strip():
            raise ValueError("input digest must not be empty when provided")


class InputResolver(Protocol):
    """Resolve an input owned by a native repository or local filesystem."""

    def resolve(self, ref: InputRef) -> str:
        """Return a stable digest or declared fingerprint for ``ref``."""
        ...


def verify_input(ref: InputRef) -> str:
    """Verify one local input and return its observed SHA-256 digest."""
    path = Path(ref.source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"input does not exist: {path}")
    observed = sha256(path)
    if ref.digest and observed != ref.digest:
        raise ValueError(
            f"input digest mismatch for {ref.name}: {observed} != {ref.digest}",
        )
    return observed


def verify_inputs(refs: tuple[InputRef, ...] | list[InputRef]) -> dict[str, str]:
    """Verify all inputs and return name-to-digest mappings."""
    return {ref.name: verify_input(ref) for ref in refs}


def resolve_input(ref: InputRef, resolver: InputResolver | None = None) -> str:
    """Resolve local inputs by hashing and native inputs through an owner."""
    if resolver is not None:
        return resolver.resolve(ref)
    if Path(ref.source).expanduser().is_file():
        return verify_input(ref)
    if ref.kind.startswith("native-") or ref.owner is not None:
        if ref.digest:
            return ref.digest
        descriptor = json.dumps(
            {
                "name": ref.name,
                "kind": ref.kind,
                "owner": ref.owner,
                "source": ref.source,
            },
            sort_keys=True,
        ).encode("utf-8")
        return "declared:" + hashlib.sha256(descriptor).hexdigest()
    return verify_input(ref)


__all__ = [
    "InputRef",
    "InputResolver",
    "resolve_input",
    "verify_input",
    "verify_inputs",
]
