"""Tests for deterministic selection and protected-suite guards."""

from __future__ import annotations

import hashlib

import pytest

from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    SuiteDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.definitions.splits import (
    allocate_suites,
    ensure_suite_allowed,
    selection_key,
    sort_units_deterministically,
)


def test_selection_key_hashes_the_prefixed_fields() -> None:
    expected = hashlib.sha256(b"rekursiv.long_horizon_memory.v1|p|s|u").hexdigest()

    assert selection_key("p", "s", "u") == expected
    assert selection_key("p", "s", "u", prefix="x") == (
        hashlib.sha256(b"x|p|s|u").hexdigest()
    )


@pytest.mark.parametrize(
    ("fields", "name"),
    [
        (("", "s", "u", "x"), "panel"),
        (("p", " ", "u", "x"), "stratum"),
        (("p", "s", "", "x"), "unit_id"),
        (("p", "s", "u", " "), "prefix"),
    ],
)
def test_selection_key_rejects_an_empty_field(
    fields: tuple[str, str, str, str],
    name: str,
) -> None:
    panel, stratum, unit_id, prefix = fields

    with pytest.raises(ValueError, match=rf"^selection {name} must not be empty$"):
        _ = selection_key(panel, stratum, unit_id, prefix=prefix)


def test_sort_orders_by_selection_key_then_identity() -> None:
    units = [f"u{i}" for i in range(6)]

    ordered = sort_units_deterministically(
        reversed(units),
        panel="p",
        stratum="s",
        unit_id_fn=str.upper,
    )

    assert ordered == sorted(
        units,
        key=lambda unit: selection_key("p", "s", unit.upper()),
    )
    assert sort_units_deterministically(
        units,
        panel="p",
        stratum="s",
        unit_id_fn=str.upper,
        prefix="other",
    ) == sorted(
        units,
        key=lambda unit: selection_key("p", "s", unit.upper(), prefix="other"),
    )


def test_allocate_suites_takes_consecutive_disjoint_slices() -> None:
    assert allocate_suites("abcdef", [("smoke", 2), ("dev", 0), ("full", 3)]) == {
        "smoke": ["a", "b"],
        "dev": [],
        "full": ["c", "d", "e"],
    }
    assert allocate_suites("ab", [("all", 2)]) == {"all": ["a", "b"]}


def test_allocate_suites_rejects_a_negative_count_or_a_shortfall() -> None:
    with pytest.raises(ValueError, match=r"^suite count for 'x' must not be negative$"):
        _ = allocate_suites("ab", [("x", -1)])
    with pytest.raises(
        ValueError,
        match=r"^insufficient units for suite 'y': requested 2, available 1$",
    ):
        _ = allocate_suites("abc", [("x", 2), ("y", 2)])


def test_protected_suites_run_only_when_allowed() -> None:
    held = SuiteDefinition(name="holdout", tier="holdout", protected=True)

    ensure_suite_allowed(SuiteDefinition(name="dev"))
    ensure_suite_allowed(held, allow_protected=True)
    with pytest.raises(
        PermissionError,
        match=r"^suite 'holdout' \(tier=holdout\) is protected; pass ",
    ):
        ensure_suite_allowed(held)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
