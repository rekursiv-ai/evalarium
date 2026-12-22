"""Immutable raw prediction persistence and versioned re-scoring."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import json

from treekle import PlainTree, from_plain, json_loads, to_plain

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    CaseEvaluationResult,
    Record,
)
from evalarium.experimental.gabriel.benchmarks.core.reporting.reports import write_json


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path


def _now() -> str:
    """Return the current UTC time in ISO 8601."""
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True, kw_only=True)
class RawPredictionRecord:
    """Write-once record of a treatment's raw output prior to scoring."""

    panel: str
    case_id: str
    cluster_id: str
    split: str
    treatment: str
    attempt_id: str
    output: PlainTree
    retrieved_ids: tuple[str, ...] = ()
    status: str = "complete"
    failure_reason: str | None = None
    resource_usage: Record = field(default_factory=dict[str, PlainTree])
    provenance: Record = field(default_factory=dict[str, PlainTree])
    recorded_at: str = field(default_factory=_now)

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this record to a JSON-safe dictionary.

        Returns:
          payload: Its schema, then its non-default fields by name.

        """
        payload = from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])
        return {"schema": "rekursiv.raw_prediction.v1", **payload}

    @classmethod
    def from_dict(cls, data: Mapping[str, PlainTree]) -> RawPredictionRecord:
        """Read a record ``as_dict`` wrote.

        Args:
          data: The serialized record, with or without its schema.

        Returns:
          record: The record.

        """
        fields = {key: value for key, value in data.items() if key != "schema"}
        return from_plain(fields, cls)


def write_raw_predictions(
    destination: Path,
    records: Iterable[RawPredictionRecord],
) -> Path:
    """Write predictions as JSON lines, refusing to overwrite.

    Args:
      destination: The file to write; its parent is created.
      records: The predictions, in order.

    Returns:
      path: The file written.

    Raises:
      FileExistsError: If the file already exists.

    """
    if destination.exists():
        raise FileExistsError(
            f"raw predictions file already exists (immutable write-once): {destination}",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(record.as_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        for record in records
    ]
    destination.write_bytes("".join(lines).encode())
    return destination


def load_raw_predictions(source: Path) -> tuple[RawPredictionRecord, ...]:
    """Load the predictions ``write_raw_predictions`` wrote.

    Args:
      source: The JSON lines file.

    Returns:
      records: The predictions, in order.

    """
    return tuple(
        RawPredictionRecord.from_dict(json_loads(line, dict[str, PlainTree]))
        for line in source.read_bytes().splitlines()
        if line.strip()
    )


def rescore_predictions(
    predictions_path: Path,
    *,
    scorer_id: str,
    scorer_version: str,
    score_fn: Callable[[RawPredictionRecord], CaseEvaluationResult],
    output_path: Path | None = None,
) -> tuple[CaseEvaluationResult, ...]:
    """Re-score saved raw predictions under a versioned scorer.

    Ingestion does not rerun; each result's provenance names the scorer and the
    prediction it scored.

    Args:
      predictions_path: The JSON lines file of predictions.
      scorer_id: The scorer's name.
      scorer_version: The scorer's version.
      score_fn: Scores one prediction.
      output_path: Where to write the results; written once, never overwritten.

    Returns:
      results: One result per prediction, in order.

    Raises:
      ValueError: If the scorer id or version is empty.
      FileExistsError: If ``output_path`` already exists.

    """
    if not scorer_id.strip() or not scorer_version.strip():
        raise ValueError(
            "scorer_id and scorer_version must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    results: list[CaseEvaluationResult] = []
    for prediction in load_raw_predictions(predictions_path):
        result = score_fn(prediction)
        provenance: dict[str, PlainTree] = {
            **result.provenance,
            "scorer_id": scorer_id,
            "scorer_version": scorer_version,
            "prediction_attempt_id": prediction.attempt_id,
            "predictions_source": str(predictions_path),
        }
        results.append(replace(result, provenance=provenance))
    if output_path is not None:
        if output_path.exists():
            raise FileExistsError(
                f"scored output already exists (versioned write-once): {output_path}",
            )
        write_json(
            output_path,
            {
                "schema": "rekursiv.rescored_results.v1",
                "scorer_id": scorer_id,
                "scorer_version": scorer_version,
                "predictions_source": str(predictions_path),
                "results": [item.as_dict() for item in results],
            },
        )
    return tuple(results)


__all__ = [
    "RawPredictionRecord",
    "load_raw_predictions",
    "rescore_predictions",
    "write_raw_predictions",
]
