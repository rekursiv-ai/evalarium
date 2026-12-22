"""Immutable input references and verification helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import hashlib
import json

from evalarium.benchmarks.core.acquisition.cache import sha256


if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(frozen=True, slots=True, kw_only=True)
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
            raise ValueError(
                "input name, kind, and source must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if self.digest is not None and not self.digest.strip():
            raise ValueError(
                "input digest must not be empty when provided",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )


class InputResolver(Protocol):
    """Resolve an input owned by a native repository or local filesystem."""

    def resolve(self, ref: InputRef) -> str:
        """Return a stable digest or declared fingerprint for ``ref``.

        Args:
          ref: The input to resolve.

        Returns:
          digest: Its digest or fingerprint.

        """
        ...


def verify_input(ref: InputRef) -> str:
    """Verify one local input against its declared digest.

    Args:
      ref: The input; its source is a file path.

    Returns:
      digest: The file's observed SHA-256 digest.

    Raises:
      FileNotFoundError: If the file does not exist.
      ValueError: If the file does not match its declared digest.

    """
    path = Path(ref.source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"input does not exist: {path}")
    observed = sha256(path)
    if ref.digest and observed != ref.digest:
        raise ValueError(
            f"input digest mismatch for {ref.name}: {observed} != {ref.digest}",
        )
    return observed


def verify_inputs(refs: Iterable[InputRef]) -> dict[str, str]:
    """Verify every local input.

    Args:
      refs: The inputs.

    Returns:
      digests: Each input's observed digest, by name.

    """
    return {ref.name: verify_input(ref) for ref in refs}


def resolve_input(ref: InputRef, resolver: InputResolver | None = None) -> str:
    """Return an input's identity: hashed if local, declared if native.

    Args:
      ref: The input.
      resolver: Resolves every input when given.

    Returns:
      digest: The resolver's answer; else a local file's digest; else a native
        input's declared digest, or a fingerprint of its declaration.

    """
    if resolver is not None:
        return resolver.resolve(ref)
    native = ref.kind.startswith("native-") or ref.owner is not None
    if Path(ref.source).expanduser().is_file() or not native:
        return verify_input(ref)
    if ref.digest:
        return ref.digest
    descriptor = json.dumps(
        {"name": ref.name, "kind": ref.kind, "owner": ref.owner, "source": ref.source},
        sort_keys=True,
    )
    return "declared:" + hashlib.sha256(descriptor.encode()).hexdigest()


__all__ = [
    "InputRef",
    "InputResolver",
    "resolve_input",
    "verify_input",
    "verify_inputs",
]
