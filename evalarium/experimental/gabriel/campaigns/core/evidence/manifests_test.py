from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from treekle import PlainTree, json_loads

from evalarium.experimental.gabriel.campaigns.core.evidence.artifacts import describe
from evalarium.experimental.gabriel.campaigns.core.evidence.manifests import (
    write_manifest,
)


if TYPE_CHECKING:
    from pathlib import Path


def test_a_manifest_describes_its_artifacts(tmp_path: Path) -> None:
    (tmp_path / "evidence").mkdir()
    artifact = tmp_path / "evidence" / "result.json"
    artifact.write_text('{"score": 1}\n', encoding="utf-8")

    path = write_manifest(
        tmp_path / "evidence" / "manifest.json",
        campaign_id="smoke",
        artifacts={"result": artifact, "absent": tmp_path / "none"},
        metadata={"kind": "test"},
    )

    payload = json_loads(path.read_text(encoding="utf-8"), dict[str, PlainTree])
    assert path == (tmp_path / "evidence" / "manifest.json").resolve()
    assert payload["schema"] == "rekursiv.research_campaign.evidence.v1"
    assert payload["campaign_id"] == "smoke"
    assert payload["metadata"] == {"kind": "test"}
    created_at = payload["created_at"]
    assert isinstance(created_at, str)
    assert datetime.fromisoformat(created_at).utcoffset() == timedelta(0)
    assert payload["artifacts"] == {
        "absent": describe(tmp_path / "none", root=tmp_path / "evidence"),
        "result": describe(artifact, root=tmp_path / "evidence"),
    }


def test_a_manifest_without_metadata_records_none(tmp_path: Path) -> None:
    path = write_manifest(tmp_path / "m.json", campaign_id="c", artifacts={})

    payload = json_loads(path.read_text(encoding="utf-8"), dict[str, PlainTree])
    assert (payload["metadata"], payload["artifacts"]) == ({}, {})


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
