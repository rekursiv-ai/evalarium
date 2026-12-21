"""Optional capabilities exposed by native runtime targets.

The shared runtime treats targets as opaque values. Native adapters may expose
one or more of these small protocols when an execution needs additional
identity or connectivity information. The protocols describe mechanics only;
they do not model any native repository's domain.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


LIFECYCLE_PHASES = ("preflight", "prepare", "restore", "inspect", "collect_artifacts")


class TargetIdentity(Protocol):
    """A durable identity used to distinguish matched runtime targets."""

    def identity(self) -> object:
        """Return a comparable identity key for this target."""
        ...


class TargetEndpoint(Protocol):
    """A target that exposes one endpoint relevant to placement preflight."""

    def endpoint_url(self) -> str | None:
        """Return the target endpoint URL, if any."""
        ...


class TargetExecutionContext(Protocol):
    """Native-owned values that must be shown to an agent as authoritative."""

    def execution_context(self) -> Mapping[str, str]:
        """Return authoritative target context key/value pairs."""
        ...


class TargetExecutionEnvironment(Protocol):
    """Native-owned non-secret environment required by target tools."""

    def execution_environment(self) -> Mapping[str, str]:
        """Return non-secret environment variables required by this target."""
        ...


class TargetPreflight(Protocol):
    """Optional validation before a native execution begins."""

    def preflight(self, *, evidence_dir: Path | None = None) -> Mapping[str, Any]:
        """Run pre-execution validation and return diagnostic evidence."""
        ...


class TargetPreparation(Protocol):
    """Optional preparation of a target before execution."""

    def prepare(self, *, evidence_dir: Path | None = None) -> Mapping[str, Any]:
        """Prepare target resources before execution."""
        ...


class TargetRestoration(Protocol):
    """Optional restoration of declared starting state."""

    def restore(self, *, evidence_dir: Path | None = None) -> Mapping[str, Any]:
        """Restore declared starting state before execution."""
        ...


class TargetInspection(Protocol):
    """Optional target inspection before or after native execution."""

    def inspect(self, *, evidence_dir: Path | None = None) -> Mapping[str, Any]:
        """Inspect target state and return diagnostic evidence."""
        ...


class TargetArtifactCollection(Protocol):
    """Optional collection of native artifacts after execution."""

    def collect_artifacts(
        self,
        *,
        evidence_dir: Path | None = None,
    ) -> Mapping[str, Any]:
        """Collect target artifacts after execution."""
        ...


__all__ = [
    "LIFECYCLE_PHASES",
    "TargetArtifactCollection",
    "TargetEndpoint",
    "TargetExecutionContext",
    "TargetExecutionEnvironment",
    "TargetIdentity",
    "TargetInspection",
    "TargetPreflight",
    "TargetPreparation",
    "TargetRestoration",
]
