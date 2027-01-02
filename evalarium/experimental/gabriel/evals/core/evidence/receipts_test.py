from __future__ import annotations

from typing import TYPE_CHECKING

import json

import pytest

from evalarium.experimental.gabriel.evals.core.evidence import receipts
from evalarium.experimental.gabriel.evals.core.evidence.receipts import (
    RunReceipt,
    load_receipts,
    merge_receipts,
)


if TYPE_CHECKING:
    from pathlib import Path


def _receipt(run_id: str = "r1", eval_id: str | None = "eval") -> RunReceipt:
    return RunReceipt(
        campaign_id="c",
        run_id=run_id,
        status="complete",
        eval_id=eval_id,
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
        "metrics": {"score": 1.5},
        "eval_id": "eval",
    }
    assert RunReceipt.from_dict(_receipt().as_dict()) == _receipt()


def test_written_receipts_load_back(tmp_path: Path) -> None:
    first, second = _receipt("r1"), _receipt("r2", eval_id=None)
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


def test_a_parent_receipt_returns_one_named_component() -> None:
    child = _receipt("child")
    parent = RunReceipt(
        campaign_id="eval",
        run_id="parent",
        status="complete",
        artifacts={"component_receipts": {"bench": child.as_dict()}},
    )

    assert parent.component("bench") == child


def test_a_parent_receipt_rejects_a_missing_or_invalid_component() -> None:
    missing = RunReceipt(campaign_id="eval", run_id="parent", status="complete")
    with pytest.raises(ValueError, match="no component"):
        missing.component("bench")

    invalid = RunReceipt(
        campaign_id="eval",
        run_id="parent",
        status="complete",
        artifacts={"component_receipts": {"bench": "bad"}},
    )
    with pytest.raises(TypeError, match="invalid receipt"):
        invalid.component("bench")


def test_merging_keeps_the_latest_per_evaluation_and_run() -> None:
    old, other, new = _receipt("r1"), _receipt("r2"), _receipt("r1")
    new_with_status = RunReceipt(
        campaign_id=new.campaign_id,
        run_id=new.run_id,
        status="failed",
        eval_id=new.eval_id,
    )
    untreated = _receipt("r1", eval_id=None)

    merged = merge_receipts([old, other], [new_with_status, untreated])

    assert merged == (new_with_status, other, untreated)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
