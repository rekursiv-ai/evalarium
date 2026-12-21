"""Immutable raw prediction persistence and versioned re-scoring."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import json

from treekle import from_plain, to_plain

from evalarium.benchmarks.core.execution.contracts import CaseEvaluationResult


@dataclass(frozen=True, slots=True)
class RawPredictionRecord:
    """Write-once record of a treatment's raw output prior to scoring."""

    panel: str
    case_id: str
    cluster_id: str
    split: str
    treatment: str
    attempt_id: str
    output: Any
    retrieved_ids: tuple[str, ...] = ()
    status: str = "complete"
    failure_reason: str | None = None
    resource_usage: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    recorded_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def as_dict(self) -> dict[str, Any]:
        """Serialize this record to a JSON-safe dictionary."""
        payload = to_plain(self, dialect="json", target=type(self))
        assert isinstance(payload, dict)
        return {"schema": "rekursiv.raw_prediction.v1", **payload}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RawPredictionRecord:
        """Deserialize via treekle with ``allow_imports=False``."""
        cleaned = {key: value for key, value in data.items() if key != "schema"}
        return from_plain(cleaned, cls, allow_imports=False)


def write_raw_predictions(
    destination: Path | str,
    records: Iterable[RawPredictionRecord],
) -> Path:
    """Write predictions immutably; refuse to overwrite an existing file."""
    path = Path(destination)
    if path.exists():
        raise FileExistsError(
            f"raw predictions file already exists (immutable write-once): {path}",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(record.as_dict(), sort_keys=True, separators=(",", ":"))
        for record in records
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def load_raw_predictions(source: Path | str) -> tuple[RawPredictionRecord, ...]:
    """Load immutable raw prediction records from JSONL."""
    path = Path(source)
    records: list[RawPredictionRecord] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            records.append(RawPredictionRecord.from_dict(json.loads(line)))
    return tuple(records)


def rescore_predictions(
    predictions_path: Path | str,
    *,
    scorer_id: str,
    scorer_version: str,
    score_fn: Callable[[RawPredictionRecord], CaseEvaluationResult],
    output_path: Path | str | None = None,
) -> tuple[CaseEvaluationResult, ...]:
    """Re-score saved raw predictions under a versioned scorer without rerunning ingestion.

    When ``output_path`` is provided, writes immutably (refuses to overwrite an
    earlier scoring version).
    """
    if not scorer_id.strip() or not scorer_version.strip():
        raise ValueError("scorer_id and scorer_version must not be empty")
    predictions = load_raw_predictions(predictions_path)
    results: list[CaseEvaluationResult] = []
    for pred in predictions:
        result = score_fn(pred)
        if not isinstance(result, CaseEvaluationResult):
            raise TypeError("score_fn must return CaseEvaluationResult")
        merged_provenance = {
            **dict(result.provenance),
            "scorer_id": scorer_id,
            "scorer_version": scorer_version,
            "prediction_attempt_id": pred.attempt_id,
            "predictions_source": str(predictions_path),
        }
        results.append(
            CaseEvaluationResult(
                benchmark=result.benchmark,
                panel=result.panel,
                case_id=result.case_id,
                split=result.split,
                status=result.status,
                validity=result.validity,
                metrics=result.metrics,
                artifacts=result.artifacts,
                trace=result.trace,
                resource_usage=result.resource_usage,
                provenance=merged_provenance,
                failure_reason=result.failure_reason,
            ),
        )
    if output_path is not None:
        dest = Path(output_path)
        if dest.exists():
            raise FileExistsError(
                f"scored output already exists (versioned write-once): {dest}",
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "rekursiv.rescored_results.v1",
            "scorer_id": scorer_id,
            "scorer_version": scorer_version,
            "predictions_source": str(predictions_path),
            "results": [item.as_dict() for item in results],
        }
        dest.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return tuple(results)


__all__ = [
    "RawPredictionRecord",
    "load_raw_predictions",
    "rescore_predictions",
    "write_raw_predictions",
]
