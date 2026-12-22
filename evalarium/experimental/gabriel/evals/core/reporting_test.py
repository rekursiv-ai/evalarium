from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import math

from treekle import PlainTree, json_loads

import pytest

from evalarium.experimental.gabriel.campaigns.core.evidence.receipts import RunReceipt
from evalarium.experimental.gabriel.evals.core.reporting import (
    EvaluationComparison,
    build_comparison,
    write_comparison,
)


if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True, kw_only=True)
class _Arm:
    name: str


@dataclass(frozen=True, slots=True, kw_only=True)
class _Evaluation:
    name: str = "eval"
    treatments: tuple[_Arm, ...] = (_Arm(name="a"), _Arm(name="b"))
    primary_metric: str = "score"
    higher_is_better: bool = True


def _receipt(
    treatment: str | None,
    score: PlainTree = 1.0,
    *,
    status: str = "complete",
    digest: str | None = None,
) -> RunReceipt:
    return RunReceipt(
        campaign_id="c",
        run_id=f"{treatment}-{score}",
        status=status,
        treatment=treatment,
        metrics={"score": score},
        provenance={} if digest is None else {"resolved_config_sha256": digest},
    )


def test_treatments_are_compared_by_mean_primary_metric() -> None:
    report = build_comparison(
        _Evaluation(),
        [
            _receipt(None, 100.0),
            _receipt("a", 1.0, digest="h"),
            _receipt("a", 3.0, digest="h"),
            _receipt("b", 5.0, digest=""),
            _receipt("b", math.inf),
            _receipt("b", True),
            _receipt("b", "x"),
            _receipt("b", 9.0, status="failed"),
        ],
    )

    assert report == EvaluationComparison(
        evaluation="eval",
        rows=(("a", 2.0, 2), ("b", 5.0, 1)),
        higher_is_better=True,
        config_hashes=(("a", "h"),),
    )
    assert report.winner == "b"


def test_a_lower_is_better_metric_picks_the_minimum() -> None:
    report = build_comparison(
        _Evaluation(higher_is_better=False),
        [_receipt("a", 1.0), _receipt("b", 2.0)],
    )

    assert report.winner == "a"


def test_an_incomplete_comparison_has_no_winner() -> None:
    report = build_comparison(_Evaluation(), [_receipt("a", 1.0)])

    assert (report.complete, report.winner) == (False, None)
    assert (
        EvaluationComparison(evaluation="e", rows=(), higher_is_better=True).winner
        is None
    )


def test_an_arm_without_a_primary_metric_leaves_it_incomplete() -> None:
    report = build_comparison(
        _Evaluation(),
        [_receipt("a"), _receipt("b", status="failed")],
    )

    assert (report.complete, report.winner) == (False, None)


def test_only_text_digests_are_config_hashes() -> None:
    receipt = RunReceipt(
        campaign_id="c",
        run_id="r",
        status="complete",
        treatment="a",
        metrics={"score": 1.0},
        provenance={"resolved_config_sha256": 7},
    )

    assert build_comparison(_Evaluation(), [receipt]).config_hashes == ()


def test_an_evaluation_without_declared_arms_is_complete() -> None:
    report = build_comparison(_Evaluation(treatments=()), [_receipt("x")])

    assert report.complete


@pytest.mark.parametrize(
    ("receipts", "message"),
    [
        ([_receipt("a")], "did not produce every declared treatment: b"),
        ([_receipt("a"), _receipt("b", status="failed")], "missing primary metric: b"),
        (
            [_receipt("a", digest="1"), _receipt("a", 2.0, digest="2"), _receipt("b")],
            "inconsistent resolved config hashes: a",
        ),
    ],
)
def test_requiring_every_treatment_refuses_gaps(
    receipts: list[RunReceipt],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        build_comparison(_Evaluation(), receipts, require_all_treatments=True)


def test_a_complete_required_comparison_passes() -> None:
    report = build_comparison(
        _Evaluation(),
        [_receipt("a", digest="1"), _receipt("b", digest="2")],
        require_all_treatments=True,
    )

    assert report.config_hashes == (("a", "1"), ("b", "2"))


def test_a_comparison_serializes_and_writes(tmp_path: Path) -> None:
    report = EvaluationComparison(
        evaluation="e",
        rows=(("a", 1.5, 2),),
        higher_is_better=True,
        config_hashes=(("a", "h"),),
    )
    expected: dict[str, PlainTree] = {
        "schema": "rekursiv.eval_report.v1",
        "evaluation": "e",
        "rows": [["a", 1.5, 2]],
        "winner": "a",
        "higher_is_better": True,
        "complete": True,
        "config_hashes": [["a", "h"]],
    }

    assert report.as_dict() == expected
    path = write_comparison(report, tmp_path / "r.json")
    assert json_loads(path.read_text(), dict[str, PlainTree]) == expected


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
