from __future__ import annotations

import pytest

from evalarium.experimental.gabriel.campaigns.core.runtime.results import (
    ExecutionResult,
)
from evalarium.experimental.gabriel.evals.core.evidence import CandidateManifest


def _manifest(**fields: str) -> CandidateManifest:
    values = {
        "evaluation_id": "e",
        "run_id": "r",
        "campaign": "c",
        "status": "complete",
        **fields,
    }
    return CandidateManifest(
        evaluation_id=values["evaluation_id"],
        run_id=values["run_id"],
        campaign=values["campaign"],
        status=values["status"],
        artifacts={"candidate": "candidate.json"},
        metrics={"score": 0.8},
    )


@pytest.mark.parametrize("field", ["evaluation_id", "run_id", "campaign", "status"])
def test_a_manifest_needs_its_identity(field: str) -> None:
    with pytest.raises(ValueError, match=f"candidate manifest {field} must not"):
        _manifest(**{field: " "})


def test_a_manifest_round_trips() -> None:
    manifest = _manifest()

    payload = manifest.as_dict()

    assert payload == {
        "schema": "rekursiv.candidate_manifest.v1",
        "evaluation_id": "e",
        "run_id": "r",
        "campaign": "c",
        "status": "complete",
        "artifacts": {"candidate": "candidate.json"},
        "metrics": {"score": 0.8},
    }
    assert CandidateManifest.from_dict(payload) == manifest


def test_another_schema_is_refused() -> None:
    with pytest.raises(ValueError, match="unsupported candidate manifest schema"):
        CandidateManifest.from_dict({"schema": "x"})


def test_a_manifest_carries_an_execution() -> None:
    execution = ExecutionResult(
        status="complete",
        artifacts={"a": 1},
        metrics={"m": 2},
        native_ids={"n": "i"},
        native_revisions={"priml": "abc"},
        input_digests={"in": "d"},
        provenance={"p": 3},
    )

    manifest = CandidateManifest.from_execution(
        evaluation_id="e",
        campaign="c",
        run_id="r",
        execution=execution,
    )

    assert manifest == CandidateManifest(
        evaluation_id="e",
        run_id="r",
        campaign="c",
        status="complete",
        artifacts={"a": 1},
        metrics={"m": 2},
        native_ids={"n": "i"},
        native_revisions={"priml": "abc"},
        input_digests={"in": "d"},
        provenance={"p": 3},
    )


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
