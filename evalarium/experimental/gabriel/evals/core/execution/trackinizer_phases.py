"""Run the Trackinizer lifecycle around a Sagent evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import inspect

from treekle import PlainTree, from_plain


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from evalarium.experimental.gabriel.shared.lib.records import PlainRecord


TRACKINIZER_PHASES: Final = (
    "preflight",
    "prepare",
    "restore",
    "inspect",
    "collect_artifacts",
)


def trackinizer_lifecycle(
    *,
    initial_export: Path | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the pre-session and post-session Trackinizer steps.

    Args:
      initial_export: Starting graph restored before Sagent, if one is set.

    Returns:
      steps: Pre-session steps, then post-session steps.

    """
    pre = ("preflight", "prepare")
    if initial_export is not None:
        pre = (*pre, "restore")
    return pre, ("inspect", "collect_artifacts")


def run_trackinizer_phases(  # pragma: no cover -- live campaign Trackinizer boundary.
    adapter: object | None,
    phases: Sequence[str],
    *,
    evidence_dir: Path | None = None,
) -> dict[str, PlainRecord]:
    """Run the named Trackinizer lifecycle steps.

    Args:
      adapter: The Trackinizer adapter; each step is its method of that name.
      phases: The steps to run, in order.
      evidence_dir: Where steps write evidence files; created when given.

    Returns:
      evidence: Each step's returned evidence, by step; a step that returns
        ``None`` is left out.

    Raises:
      ValueError: If a step is unknown, or steps are given without an adapter.
      TypeError: If the adapter lacks a named step, or a step returns
        something other than a plain mapping (``ReadError`` is a ``TypeError``).

    """
    unknown = [phase for phase in phases if phase not in TRACKINIZER_PHASES]
    if unknown:
        raise ValueError("unsupported trackinizer phases: " + ", ".join(unknown))
    if not phases:
        return {}
    if adapter is None:
        raise ValueError(
            "trackinizer phases require a trackinizer adapter",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, PlainRecord] = {}
    for phase in phases:
        operation: object = getattr(adapter, phase, None)
        if not callable(operation):
            raise TypeError(
                f"trackinizer adapter does not provide required phase {phase!r}",
            )
        if "evidence_dir" in inspect.signature(operation).parameters:
            result: object = operation(evidence_dir=evidence_dir)
        else:
            result = operation()
        if result is not None:
            evidence[phase] = from_plain(result, dict[str, PlainTree])
    return evidence


__all__ = ["TRACKINIZER_PHASES", "run_trackinizer_phases", "trackinizer_lifecycle"]
