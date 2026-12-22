from __future__ import annotations

from evalarium.campaigns.core.evidence.receipts import RunReceipt
from evalarium.campaigns.core.runtime.results import (
    ExecutionResult,
    normalize_execution_result,
)


_RESULT = ExecutionResult(
    status="complete",
    artifacts={"log": "l"},
    native_ids={"session": "s"},
    metrics={"m": 1},
    diagnostics={"returncode": 0},
    failure_reason=None,
    native_revisions={"priml": "abc"},
    input_digests={"in": "d"},
    run_id="r",
    provenance={"p": 1},
)


def test_a_result_finalizes_into_a_receipt() -> None:
    receipt = _RESULT.to_receipt(
        campaign_id="c",
        evaluation_id="e",
        treatment="t",
        run_id="r",
    )

    assert receipt == RunReceipt(
        campaign_id="c",
        run_id="r",
        status="complete",
        treatment="t",
        eval_id="e",
        native_revisions={"priml": "abc"},
        input_digests={"in": "d"},
        native_ids={"session": "s"},
        artifacts={"log": "l"},
        metrics={"m": 1},
        provenance={"p": 1, "diagnostics": {"returncode": 0}},
    )


def test_empty_diagnostics_stay_out_of_provenance() -> None:
    receipt = ExecutionResult(status="failed", failure_reason="x").to_receipt(
        campaign_id="c",
        evaluation_id="e",
        treatment="t",
        run_id="r",
    )

    assert (receipt.provenance, receipt.failure_reason) == ({}, "x")


def test_a_receipt_round_trips_to_its_result() -> None:
    receipt = _RESULT.to_receipt(
        campaign_id="c",
        evaluation_id="e",
        treatment="t",
        run_id="r",
    )

    recovered = normalize_execution_result(receipt)

    assert recovered.diagnostics == {"returncode": 0}
    assert recovered.provenance == {"p": 1, "diagnostics": {"returncode": 0}}
    assert (recovered.status, recovered.run_id, recovered.metrics) == (
        "complete",
        "r",
        {"m": 1},
    )


def test_a_receipt_without_diagnostics_recovers_none() -> None:
    receipt = RunReceipt(campaign_id="c", run_id="r", status="complete")

    assert ExecutionResult.from_receipt(receipt).diagnostics == {}


def test_a_result_is_already_normal() -> None:
    assert normalize_execution_result(_RESULT) is _RESULT


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
