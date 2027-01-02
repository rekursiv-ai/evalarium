from __future__ import annotations

from typing import TYPE_CHECKING

import math

from treekle import PlainTree, json_loads

import pytest

from evalarium.experimental.gabriel.evals.core.evidence.comparison import (
    EvaluationComparison,
    build_comparison,
    write_comparison,
)
from evalarium.experimental.gabriel.evals.core.evidence.receipts import RunReceipt


if TYPE_CHECKING:
    from pathlib import Path


def _receipt(evaluation: str, score: float) -> RunReceipt:
    return RunReceipt(
        campaign_id="c",
        run_id=f"{evaluation}-{score}",
        status="complete",
        eval_id=evaluation,
        metrics={"score": score},
    )


def test_scalar_comparison_requires_an_explicit_metric_policy() -> None:
    report = build_comparison(
        [_receipt("a", 1.0), _receipt("a", 3.0), _receipt("b", 5.0)],
        metric="score",
        higher_is_better=True,
        evaluations=("a", "b"),
    )

    assert report.rows == (("a", 2.0, 2), ("b", 5.0, 1))
    assert report.winner == "b"


def test_scalar_comparison_can_use_lower_is_better() -> None:
    report = build_comparison(
        [_receipt("a", 1.0), _receipt("b", 2.0)],
        metric="score",
        higher_is_better=False,
        evaluations=("a", "b"),
    )

    assert report.winner == "a"


def test_equal_means_have_no_winner() -> None:
    report = build_comparison(
        [_receipt("baseline", 0.5), _receipt("systemone", 0.5)],
        metric="score",
        higher_is_better=True,
    )
    assert report.complete is True
    assert report.winner is None


def test_non_finite_values_are_not_observations() -> None:
    report = build_comparison(
        [_receipt("a", math.inf), _receipt("b", 2.0)],
        metric="score",
        higher_is_better=True,
        evaluations=("a", "b"),
    )

    assert report.rows == (("b", 2.0, 1),)
    assert report.complete is False


def test_omitted_evaluations_use_receipt_names() -> None:
    report = build_comparison(
        [_receipt("a", 1.0), _receipt("b", 2.0)],
        metric="score",
        higher_is_better=True,
    )

    assert report.evaluation == "a vs b"
    assert report.winner == "b"


def test_incomplete_or_empty_comparisons_have_no_winner() -> None:
    empty = EvaluationComparison(
        evaluation="a",
        rows=(),
        higher_is_better=True,
        complete=True,
    )
    assert empty.winner is None
    incomplete = EvaluationComparison(
        evaluation="a",
        rows=(("a", 1.0, 1),),
        higher_is_better=True,
        complete=False,
    )
    assert incomplete.winner is None
    payload = build_comparison(
        [_receipt("a", 1.0)],
        metric="score",
        higher_is_better=True,
    ).as_dict()
    assert payload["schema"] == "rekursiv.eval_report.v1"
    assert payload["winner"] == "a"


def test_receipts_without_eval_id_are_ignored() -> None:
    orphan = RunReceipt(campaign_id="c", run_id="r", status="complete")
    with pytest.raises(ValueError, match="at least one evaluation"):
        build_comparison([orphan], metric="score", higher_is_better=True)


def test_require_all_evaluations_checks_coverage_and_hashes() -> None:
    hashed = RunReceipt(
        campaign_id="c",
        run_id="a-1",
        status="complete",
        eval_id="a",
        metrics={"score": 1.0},
        provenance={"resolved_config_sha256": "aaa"},
    )
    other = RunReceipt(
        campaign_id="c",
        run_id="a-2",
        status="complete",
        eval_id="a",
        metrics={"score": 2.0},
        provenance={"resolved_config_sha256": "bbb"},
    )
    with pytest.raises(ValueError, match="every declared evaluation"):
        build_comparison(
            [hashed],
            metric="score",
            higher_is_better=True,
            evaluations=("a", "b"),
            require_all_evaluations=True,
        )
    with pytest.raises(ValueError, match="missing metric"):
        build_comparison(
            [_receipt("a", math.inf)],
            metric="score",
            higher_is_better=True,
            evaluations=("a",),
            require_all_evaluations=True,
        )
    with pytest.raises(ValueError, match="inconsistent resolved config hashes"):
        build_comparison(
            [hashed, other],
            metric="score",
            higher_is_better=True,
            evaluations=("a",),
            require_all_evaluations=True,
        )


def test_write_comparison_writes_json(tmp_path: Path) -> None:
    report = build_comparison(
        [_receipt("a", 1.0)],
        metric="score",
        higher_is_better=True,
    )
    path = write_comparison(report, tmp_path / "comparison.json")
    payload = json_loads(path.read_text(encoding="utf-8"), dict[str, PlainTree])

    assert payload == report.as_dict()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
