"""Deterministic subset selection and protected-suite guards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import hashlib


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
        SuiteDefinition,
    )


def selection_key(
    panel: str,
    stratum: str,
    unit_id: str,
    *,
    prefix: str = "rekursiv.long_horizon_memory.v1",
) -> str:
    """Return the deterministic SHA-256 selection key for one independent unit.

    No runtime randomness or treatment score enters selection.

    Args:
      panel: Panel the unit belongs to.
      stratum: Stratum within the panel.
      unit_id: The unit's stable identity.
      prefix: Selection schema the key is versioned under.

    Returns:
      key: Hex SHA-256 of the four fields joined by ``|``.

    Raises:
      ValueError: If any field is empty.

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
    prefix: str = "rekursiv.long_horizon_memory.v1",
) -> list[T]:
    """Sort eligible independent units by stable selection key.

    Args:
      units: Units to order.
      panel: Panel the units belong to.
      stratum: Stratum within the panel.
      unit_id_fn: Each unit's stable identity.
      prefix: Selection schema the keys are versioned under.

    Returns:
      ordered: Units by selection key, then by identity.

    """
    return sorted(
        units,
        key=lambda item: (
            selection_key(panel, stratum, unit_id_fn(item), prefix=prefix),
            unit_id_fn(item),
        ),
    )


def allocate_suites[T](
    ordered_units: Sequence[T],
    counts: Sequence[tuple[str, int]],
) -> dict[str, list[T]]:
    """Allocate disjoint slices from a pre-sorted list in declared suite order.

    Args:
      ordered_units: Units already in selection order.
      counts: Each suite's name and the units it takes, in allocation order.

    Returns:
      allocated: Each suite's units, consecutive and disjoint.

    Raises:
      ValueError: If a count is negative or the units run out.

    """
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
    """Block accidental execution of protected validation/holdout suites.

    Args:
      suite: Suite about to run.
      allow_protected: Whether the caller explicitly allows protected suites.

    Raises:
      PermissionError: If the suite is protected and not allowed.

    """
    if suite.protected and not allow_protected:
        raise PermissionError(
            f"suite {suite.name!r} (tier={suite.tier}) is protected; "
            "pass allow_protected=True / --allow-protected explicitly to run it",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )


__all__ = [
    "allocate_suites",
    "ensure_suite_allowed",
    "selection_key",
    "sort_units_deterministically",
]
