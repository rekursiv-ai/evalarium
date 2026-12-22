from __future__ import annotations

import pytest

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
    ProvenanceRecord,
)


def _result(**fields: str) -> CaseEvaluationResult:
    values = {
        "benchmark": "b",
        "panel": "p",
        "case_id": "c",
        "split": "dev",
        "status": "complete",
        **fields,
    }
    return CaseEvaluationResult(
        benchmark=values["benchmark"],
        panel=values["panel"],
        case_id=values["case_id"],
        split=values["split"],
        status=values["status"],
        validity=values.get("validity", "valid"),
    )


def test_provenance_serializes_its_sections() -> None:
    record = ProvenanceRecord(sources={"git": "abc"}, runtime={"gpu": 1})

    assert record.as_dict() == {"sources": {"git": "abc"}, "runtime": {"gpu": 1}}


def test_an_execution_needs_a_status() -> None:
    with pytest.raises(ValueError, match="execution status must not be empty"):
        BenchmarkExecutionResult(status=" ")


@pytest.mark.parametrize(
    "field",
    ["benchmark", "panel", "case_id", "split", "status", "validity"],
)
def test_a_case_result_needs_every_identity_field(field: str) -> None:
    with pytest.raises(ValueError, match=f"benchmark case {field} must not be empty"):
        _result(**{field: " "})


@pytest.mark.parametrize(
    ("status", "validity", "counted"),
    [
        ("complete", "valid", True),
        ("valid", "valid", True),
        ("failed", "valid", False),
        ("complete", "invalid", False),
    ],
)
def test_only_valid_complete_results_count(
    status: str,
    validity: str,
    counted: bool,
) -> None:
    assert _result(status=status, validity=validity).counted is counted


def test_a_case_result_serializes_with_its_schema() -> None:
    result = CaseEvaluationResult(
        benchmark="b",
        panel="p",
        case_id="c",
        split="dev",
        status="complete",
        metrics={"score": 1.0},
    )

    assert result.as_dict() == {
        "schema": "rekursiv.case_evaluation_result.v1",
        "benchmark": "b",
        "panel": "p",
        "case_id": "c",
        "split": "dev",
        "status": "complete",
        "metrics": {"score": 1.0},
    }


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
