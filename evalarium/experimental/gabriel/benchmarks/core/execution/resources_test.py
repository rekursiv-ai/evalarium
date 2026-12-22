from __future__ import annotations

from typing import TYPE_CHECKING

from evalarium.experimental.gabriel.benchmarks.core.execution.resources import (
    RESOURCE_PHASE_NAMES,
    PhaseCost,
    ResourcePhases,
)


if TYPE_CHECKING:
    from treekle import PlainTree


def _unmeasured() -> dict[str, PlainTree]:
    return {name: {} for name in RESOURCE_PHASE_NAMES}


def test_the_phases_are_the_record_fields() -> None:
    assert RESOURCE_PHASE_NAMES == (
        "ingest",
        "maintenance",
        "retrieve",
        "answer",
        "judge",
    )


def test_a_phase_cost_keeps_only_measured_fields() -> None:
    assert PhaseCost(tokens_in=3, usd=0.5).as_dict() == {"tokens_in": 3, "usd": 0.5}


def test_resource_phases_serialize_with_their_schema() -> None:
    phases = ResourcePhases(
        answer=PhaseCost(calls=2),
        storage_bytes=10,
        extra={"note": "x"},
    )

    assert phases.as_dict() == {
        "schema": "rekursiv.resource_phases.v1",
        **_unmeasured(),
        "answer": {"calls": 2},
        "storage_bytes": 10,
        "extra": {"note": "x"},
    }


def test_every_phase_is_reported_even_unmeasured() -> None:
    assert ResourcePhases().as_dict() == {
        "schema": "rekursiv.resource_phases.v1",
        **_unmeasured(),
    }


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
