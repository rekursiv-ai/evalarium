from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from evalarium.experimental.gabriel.benchmarks.core.execution.stateful import (
    EvaluatorGold,
    IsolatedCasePair,
    StatefulQueryResponse,
    TreatmentInput,
    assert_no_forbidden_keys,
)


if TYPE_CHECKING:
    from treekle import PlainTree


@pytest.mark.parametrize("field", ["panel", "unit_id", "split"])
def test_a_treatment_input_needs_its_identity(field: str) -> None:
    values = {"panel": "p", "unit_id": "u", "split": "dev", field: " "}

    with pytest.raises(ValueError, match=f"treatment input {field} must not be empty"):
        TreatmentInput(
            panel=values["panel"],
            unit_id=values["unit_id"],
            split=values["split"],
        )


@pytest.mark.parametrize(
    ("gold", "field"),
    [
        (EvaluatorGold(panel="other", unit_id="u", query_id="q"), "panel"),
        (EvaluatorGold(panel="p", unit_id="other", query_id="q"), "unit_id"),
        (EvaluatorGold(panel="p", unit_id="u"), "query_id"),
    ],
)
def test_a_pair_must_describe_one_case(gold: EvaluatorGold, field: str) -> None:
    treatment = TreatmentInput(panel="p", unit_id="u", split="dev", query_id="q")

    with pytest.raises(ValueError, match=f"isolated case {field} mismatch"):
        IsolatedCasePair(treatment_input=treatment, gold=gold)


def test_a_matching_pair_is_kept() -> None:
    treatment = TreatmentInput(panel="p", unit_id="u", split="dev")
    gold = EvaluatorGold(panel="p", unit_id="u", reference={"answer": "x"})

    pair = IsolatedCasePair(treatment_input=treatment, gold=gold)

    assert pair.gold.reference == {"answer": "x"}


def test_a_query_response_defaults_to_complete() -> None:
    response = StatefulQueryResponse(output="x")

    assert (response.status, response.retrieved_ids, response.failure_reason) == (
        "complete",
        (),
        None,
    )


@pytest.mark.parametrize(
    ("payload", "where"),
    [
        ({"answer": 1}, r"\$\.answer"),
        ({"a": {"b": [0, {"answer": 1}]}}, r"\$\.a\.b\[1\]\.answer"),
        ({"a": [[{"answer": 1}]]}, r"\$\.a\[0\]\[0\]\.answer"),
    ],
)
def test_a_forbidden_key_is_found_anywhere(
    payload: dict[str, PlainTree],
    where: str,
) -> None:
    with pytest.raises(
        ValueError,
        match=rf"evaluator-only key 'answer' leaked into treatment payload \(ctx at {where}\)",
    ):
        assert_no_forbidden_keys(payload, ("answer",), context="ctx")


def test_a_clean_payload_passes() -> None:
    assert_no_forbidden_keys(
        {"question": "q", "items": ["answer", {"hint": "h"}], "n": 1},
        ("answer",),
        context="ctx",
    )


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
