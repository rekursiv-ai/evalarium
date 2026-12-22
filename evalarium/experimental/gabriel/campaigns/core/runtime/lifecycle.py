"""Generic optional target lifecycle orchestration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from treekle import PlainTree, from_plain

from evalarium.experimental.gabriel.campaigns.core.runtime.capabilities import (
    LIFECYCLE_PHASES,
)


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
        Record,
    )


def run_target_phases(
    target: object | None,
    phases: Sequence[str],
    *,
    evidence_dir: Path | None = None,
) -> dict[str, Record]:
    """Run explicitly requested target phases without knowing target semantics.

    A requested phase must be implemented by the selected target adapter. An
    unrequested phase is never inferred or called.

    Args:
      target: The runtime target; each phase is its method of that name.
      phases: The phases to run, in order.
      evidence_dir: Where phases write evidence files; created when given.

    Returns:
      evidence: Each phase's returned evidence, by phase; a phase that returns
        ``None`` is left out.

    Raises:
      ValueError: If a phase is unknown, or phases are requested without a target.
      TypeError: If the target lacks a requested phase, or a phase returns
        something other than a plain mapping (``ReadError`` is a ``TypeError``).

    """
    unknown = [phase for phase in phases if phase not in LIFECYCLE_PHASES]
    if unknown:
        raise ValueError("unsupported target lifecycle phases: " + ", ".join(unknown))
    if not phases:
        return {}
    if target is None:
        raise ValueError(
            "target lifecycle phases require a runtime target",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Record] = {}
    for phase in phases:
        operation: object = getattr(target, phase, None)
        if not callable(operation):
            raise TypeError(
                f"runtime target does not provide required lifecycle phase {phase!r}",
            )
        result: object = operation(evidence_dir=evidence_dir)
        if result is not None:
            evidence[phase] = from_plain(result, dict[str, PlainTree])
    return evidence


__all__ = ["run_target_phases"]
