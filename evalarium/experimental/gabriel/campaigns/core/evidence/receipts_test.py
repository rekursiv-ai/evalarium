from __future__ import annotations

from typing import TYPE_CHECKING

import json

import pytest

from evalarium.experimental.gabriel.campaigns.core.evidence import receipts
from evalarium.experimental.gabriel.campaigns.core.evidence.receipts import (
    RunReceipt,
    load_receipts,
    merge_receipts,
)


if TYPE_CHECKING:
    from pathlib import Path


def _receipt(run_id: str = "r1", treatment: str | None = "t") -> RunReceipt:
    return RunReceipt(
        campaign_id="c",
        run_id=run_id,
        status="complete",
        treatment=treatment,
        native_revisions={"priml": "abc"},
        metrics={"score": 1.5},
    )


@pytest.mark.parametrize(
    ("campaign_id", "run_id", "status", "message"),
    [
        (" ", "r", "s", "campaign_id and run_id"),
        ("c", " ", "s", "campaign_id and run_id"),
        ("c", "r", " ", "status must not be empty"),
    ],
)
def test_a_receipt_needs_its_identity(
    campaign_id: str,
    run_id: str,
    status: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        RunReceipt(campaign_id=campaign_id, run_id=run_id, status=status)


def test_a_receipt_serializes_every_field() -> None:
    assert _receipt().as_dict() == {
        "schema": "rekursiv.run_receipt.v1",
        "campaign_id": "c",
        "run_id": "r1",
        "status": "complete",
        "native_revisions": {"priml": "abc"},
        "input_digests": {},
        "treatment": "t",
        "native_ids": {},
        "artifacts": {},
        "metrics": {"score": 1.5},
        "failure_reason": None,
        "eval_id": None,
        "provenance": {},
    }


def test_written_receipts_load_back(tmp_path: Path) -> None:
    first, second = _receipt("r1"), _receipt("r2", treatment=None)
    first.write(tmp_path / "z.json")
    second.write(tmp_path / "y.json")
    (tmp_path / "other.json").write_text(json.dumps({"schema": "x"}))
    (tmp_path / "list.json").write_text("[]")
    (tmp_path / "broken.json").write_text("{")
    (tmp_path / "notes.txt").write_text("x")

    assert load_receipts(tmp_path) == (second, first)


def test_an_invalid_receipt_warns_with_its_bad_fields(tmp_path: Path) -> None:
    payload = {**_receipt().as_dict(), "status": 3}
    (tmp_path / "bad.json").write_text(json.dumps(payload))

    with pytest.warns(
        UserWarning,
        match=r"invalid receipt .*bad\.json: status",
    ) as caught:
        assert load_receipts(tmp_path) == ()

    assert receipts.__file__ not in {warning.filename for warning in caught}


def test_a_missing_directory_has_no_receipts(tmp_path: Path) -> None:
    assert load_receipts(tmp_path / "absent") == ()


def test_merging_keeps_the_latest_per_treatment_and_run() -> None:
    old, other, new = _receipt("r1"), _receipt("r2"), _receipt("r1")
    new_with_status = RunReceipt(
        campaign_id=new.campaign_id,
        run_id=new.run_id,
        status="failed",
        treatment=new.treatment,
    )
    untreated = _receipt("r1", treatment=None)

    merged = merge_receipts([old, other], [new_with_status, untreated])

    assert merged == (new_with_status, other, untreated)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
