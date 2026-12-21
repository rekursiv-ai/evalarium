"""Deterministic subset selection and protected-suite guards."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import hashlib


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from evalarium.benchmarks.core.definitions.benchmark import SuiteDefinition


T = TypeVar("T")

SELECTION_SCHEMA_PREFIX = "rekursiv.long_horizon_memory.v1"


def selection_key(
    panel: str,
    stratum: str,
    unit_id: str,
    *,
    prefix: str = SELECTION_SCHEMA_PREFIX,
) -> str:
    """Return the deterministic SHA-256 selection key for one independent unit.

    No runtime randomness or treatment score enters selection.
    """
    for name, value in (
        ("panel", panel),
        ("stratum", stratum),
        ("unit_id", unit_id),
        ("prefix", prefix),
    ):
        if not value.strip():
            raise ValueError(f"selection {name} must not be empty")
    payload = f"{prefix}|{panel}|{stratum}|{unit_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def sort_units_deterministically[T](
    units: Iterable[T],
    *,
    panel: str,
    stratum: str,
    unit_id_fn: Callable[[T], str],
    prefix: str = SELECTION_SCHEMA_PREFIX,
) -> list[T]:
    """Sort eligible independent units by stable selection key."""
    return sorted(
        units,
        key=lambda item: (
            selection_key(panel, stratum, str(unit_id_fn(item)), prefix=prefix),
            str(unit_id_fn(item)),
        ),
    )


def allocate_suites[T](
    ordered_units: Sequence[T],
    counts: Sequence[tuple[str, int]],
) -> dict[str, list[T]]:
    """Allocate disjoint slices from a pre-sorted list in declared suite order."""
    allocated: dict[str, list[T]] = {}
    cursor = 0
    for suite_name, count in counts:
        if count < 0:
            raise ValueError(f"suite count for {suite_name!r} must not be negative")
        if cursor + count > len(ordered_units):
            raise ValueError(
                f"insufficient units for suite {suite_name!r}: requested {count}, "
                f"available {len(ordered_units) - cursor}",
            )
        allocated[suite_name] = list(ordered_units[cursor : cursor + count])
        cursor += count
    return allocated


def ensure_suite_allowed(
    suite: SuiteDefinition,
    *,
    allow_protected: bool = False,
) -> None:
    """Block accidental execution of protected validation/holdout suites."""
    if suite.protected and not allow_protected:
        raise PermissionError(
            f"suite {suite.name!r} (tier={suite.tier}) is protected; "
            "pass allow_protected=True / --allow-protected explicitly to run it",
        )


__all__ = [
    "SELECTION_SCHEMA_PREFIX",
    "allocate_suites",
    "ensure_suite_allowed",
    "selection_key",
    "sort_units_deterministically",
]
