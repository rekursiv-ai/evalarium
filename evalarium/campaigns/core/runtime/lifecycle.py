"""Generic optional target lifecycle orchestration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from evalarium.campaigns.core.runtime.capabilities import LIFECYCLE_PHASES


if TYPE_CHECKING:
    from pathlib import Path


def run_target_phases(
    target: object | None,
    phases: Sequence[str],
    *,
    evidence_dir: Path | None = None,
) -> dict[str, Any]:
    """Run explicitly requested target phases without knowing target semantics.

    A requested phase must be implemented by the selected target adapter. An
    unrequested phase is never inferred or called. Returned mappings are
    opaque evidence and are namespaced by phase.
    """
    unknown = [phase for phase in phases if phase not in LIFECYCLE_PHASES]
    if unknown:
        raise ValueError("unsupported target lifecycle phases: " + ", ".join(unknown))
    if not phases:
        return {}
    if target is None:
        raise ValueError("target lifecycle phases require a runtime target")
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {}
    for phase in phases:
        operation = getattr(target, phase, None)
        if not callable(operation):
            raise TypeError(
                f"runtime target does not provide required lifecycle phase {phase!r}",
            )
        result = operation(evidence_dir=evidence_dir)
        if result is None:
            continue
        if not isinstance(result, Mapping):
            raise TypeError(f"target lifecycle phase {phase!r} must return a mapping")
        evidence[phase] = dict(result)
    return evidence


__all__ = ["run_target_phases"]
