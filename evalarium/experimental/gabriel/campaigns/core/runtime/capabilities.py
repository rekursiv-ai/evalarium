"""Optional capabilities exposed by native runtime targets.

The shared runtime treats targets as opaque values. Native adapters may expose
one or more of these small protocols when an execution needs additional
identity or connectivity information. The protocols describe mechanics only;
they do not model any native repository's domain.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Protocol


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
        Record,
    )


LIFECYCLE_PHASES: Final = (
    "preflight",
    "prepare",
    "restore",
    "inspect",
    "collect_artifacts",
)


class TargetIdentity(Protocol):
    """A durable identity used to distinguish matched runtime targets."""

    def identity(self) -> object:
        """Return a comparable identity key for this target.

        Returns:
          identity: Equal for targets that share state.

        """
        ...


class TargetEndpoint(Protocol):
    """A target that exposes one endpoint relevant to placement preflight."""

    def endpoint_url(self) -> str | None:
        """Return the target endpoint URL, if any.

        Returns:
          url: The endpoint, or ``None``.

        """
        ...


class TargetExecutionContext(Protocol):
    """Native-owned values that must be shown to an agent as authoritative."""

    def execution_context(self) -> Mapping[str, str]:
        """Return authoritative target context key/value pairs.

        Returns:
          context: Each value under a human-readable label.

        """
        ...


class TargetExecutionEnvironment(Protocol):
    """Native-owned non-secret environment required by target tools."""

    def execution_environment(self) -> Mapping[str, str]:
        """Return non-secret environment variables required by this target.

        Returns:
          environment: Each variable's value, by name.

        """
        ...


class TargetPreflight(Protocol):
    """Optional validation before a native execution begins."""

    def preflight(self, *, evidence_dir: Path | None = None) -> Record:
        """Run pre-execution validation and return diagnostic evidence.

        Args:
          evidence_dir: Where to write evidence files.

        Returns:
          evidence: What the check found.

        """
        ...


class TargetPreparation(Protocol):
    """Optional preparation of a target before execution."""

    def prepare(self, *, evidence_dir: Path | None = None) -> Record:
        """Prepare target resources before execution.

        Args:
          evidence_dir: Where to write evidence files.

        Returns:
          evidence: What was prepared.

        """
        ...


class TargetRestoration(Protocol):
    """Optional restoration of declared starting state."""

    def restore(self, *, evidence_dir: Path | None = None) -> Record:
        """Restore declared starting state before execution.

        Args:
          evidence_dir: Where to write evidence files.

        Returns:
          evidence: What was restored.

        """
        ...


class TargetInspection(Protocol):
    """Optional target inspection before or after native execution."""

    def inspect(self, *, evidence_dir: Path | None = None) -> Record:
        """Inspect target state and return diagnostic evidence.

        Args:
          evidence_dir: Where to write evidence files.

        Returns:
          evidence: What the inspection found.

        """
        ...


class TargetArtifactCollection(Protocol):
    """Optional collection of native artifacts after execution."""

    def collect_artifacts(self, *, evidence_dir: Path | None = None) -> Record:
        """Collect target artifacts after execution.

        Args:
          evidence_dir: Where to write the artifacts.

        Returns:
          evidence: What was collected.

        """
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
