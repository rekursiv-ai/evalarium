from __future__ import annotations

from typing import TYPE_CHECKING

from treekle import PlainTree, json_loads

import pytest

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    CaseEvaluationResult,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.predictions import (
    RawPredictionRecord,
    load_raw_predictions,
    rescore_predictions,
    write_raw_predictions,
)


if TYPE_CHECKING:
    from pathlib import Path


def _record(case_id: str = "c") -> RawPredictionRecord:
    return RawPredictionRecord(
        panel="p",
        case_id=case_id,
        cluster_id="k",
        split="dev",
        treatment="t",
        attempt_id=f"attempt-{case_id}",
        output={"answer": [1, 2]},
        retrieved_ids=("doc",),
        recorded_at="2026-01-01T00:00:00+00:00",
    )


def _score(record: RawPredictionRecord) -> CaseEvaluationResult:
    return CaseEvaluationResult(
        benchmark="b",
        panel=record.panel,
        case_id=record.case_id,
        split=record.split,
        status="complete",
        metrics={"ok": 1},
        provenance={"scorer_note": "n"},
    )


def test_a_record_defaults_its_time_to_now() -> None:
    record = RawPredictionRecord(
        panel="p",
        case_id="c",
        cluster_id="k",
        split="dev",
        treatment="t",
        attempt_id="a",
        output=None,
    )

    assert record.recorded_at.endswith("+00:00")


def test_a_record_round_trips_through_its_dict() -> None:
    record = _record()

    payload = record.as_dict()

    assert payload == {
        "schema": "rekursiv.raw_prediction.v1",
        "panel": "p",
        "case_id": "c",
        "cluster_id": "k",
        "split": "dev",
        "treatment": "t",
        "attempt_id": "attempt-c",
        "output": {"answer": [1, 2]},
        "retrieved_ids": ["doc"],
        "recorded_at": "2026-01-01T00:00:00+00:00",
    }
    assert RawPredictionRecord.from_dict(payload) == record


def test_predictions_round_trip_through_a_file(tmp_path: Path) -> None:
    path = tmp_path / "run" / "sub" / "p.jsonl"
    records = (_record("a"), _record("b"))

    assert write_raw_predictions(path, records) == path
    lines = path.read_text().splitlines()
    assert lines[0].startswith('{"attempt_id":"attempt-a","case_id":"a",')
    assert json_loads(lines[0], dict[str, PlainTree])["case_id"] == "a"
    assert load_raw_predictions(path) == records
    beside = write_raw_predictions(path.with_name("q.jsonl"), records[:1])
    assert load_raw_predictions(beside) == records[:1]


def test_a_prediction_line_must_be_an_object(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text("[1]\n")

    with pytest.raises(TypeError):
        load_raw_predictions(path)


def test_an_empty_prediction_file_is_empty(tmp_path: Path) -> None:
    path = write_raw_predictions(tmp_path / "p.jsonl", ())

    assert path.read_text() == ""
    assert load_raw_predictions(path) == ()


def test_predictions_are_written_once(tmp_path: Path) -> None:
    path = write_raw_predictions(tmp_path / "p.jsonl", ())

    with pytest.raises(FileExistsError, match="write-once"):
        write_raw_predictions(path, ())


def test_rescoring_stamps_the_scorer_on_each_result(tmp_path: Path) -> None:
    source = write_raw_predictions(tmp_path / "p.jsonl", (_record("a"),))
    output = tmp_path / "out" / "scored.json"

    (result,) = rescore_predictions(
        source,
        scorer_id="s",
        scorer_version="2",
        score_fn=_score,
        output_path=output,
    )

    assert result.metrics == {"ok": 1}
    assert result.provenance == {
        "scorer_note": "n",
        "scorer_id": "s",
        "scorer_version": "2",
        "prediction_attempt_id": "attempt-a",
        "predictions_source": str(source),
    }
    written = json_loads(output.read_text(), dict[str, PlainTree])
    assert written["schema"] == "rekursiv.rescored_results.v1"
    assert (written["scorer_id"], written["scorer_version"]) == ("s", "2")
    assert written["predictions_source"] == str(source)
    assert written["results"] == [result.as_dict()]


def test_rescoring_without_output_writes_nothing(tmp_path: Path) -> None:
    source = write_raw_predictions(tmp_path / "p.jsonl", (_record(),))

    results = rescore_predictions(
        source,
        scorer_id="s",
        scorer_version="1",
        score_fn=_score,
    )

    assert len(results) == 1
    assert sorted(path.name for path in tmp_path.iterdir()) == ["p.jsonl"]


@pytest.mark.parametrize(("scorer_id", "version"), [(" ", "1"), ("s", " ")])
def test_rescoring_needs_a_scorer_identity(
    tmp_path: Path,
    scorer_id: str,
    version: str,
) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        rescore_predictions(
            tmp_path / "p.jsonl",
            scorer_id=scorer_id,
            scorer_version=version,
            score_fn=_score,
        )


def test_rescoring_never_overwrites(tmp_path: Path) -> None:
    source = write_raw_predictions(tmp_path / "p.jsonl", ())
    output = tmp_path / "scored.json"
    output.write_text("{}")

    with pytest.raises(FileExistsError, match="write-once"):
        rescore_predictions(
            source,
            scorer_id="s",
            scorer_version="1",
            score_fn=_score,
            output_path=output,
        )
    assert output.read_text() == "{}"


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
