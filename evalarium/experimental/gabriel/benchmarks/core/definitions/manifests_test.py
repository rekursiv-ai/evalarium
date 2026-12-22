from __future__ import annotations

from typing import TYPE_CHECKING

import json

import pytest

from evalarium.experimental.gabriel.benchmarks.core.definitions import manifests
from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkComponent,
    BenchmarkDefinition,
    CaseManifest,
    PanelDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.definitions.loaders import (
    load_case_manifest,
)
from evalarium.experimental.gabriel.benchmarks.core.definitions.manifests import (
    validate_case_lineage,
)


if TYPE_CHECKING:
    from pathlib import Path

    from treekle import PlainTree


def _write(path: Path, data: PlainTree) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _cases(path: Path, *, refs: list[str], source_refs: list[str]) -> None:
    _write(
        path,
        {
            "schema": "rekursiv.case_manifest.v1",
            "name": "n",
            "benchmark": "b",
            "revision": "r",
            "provenance_refs": refs,
            "sources": [
                {
                    "path": "p",
                    "id_field": "id",
                    "split": "dev",
                    "expected_count": 1,
                    "provenance_refs": source_refs,
                },
            ],
        },
    )


def _provenance(root: Path, *ids: str) -> None:
    _write(
        root / "facts.json",
        {
            "provenance": {
                "schema": "rekursiv.provenance.v1",
                "entries": {entry: {"kind": "k", "name": "n"} for entry in ids},
            },
        },
    )


def _benchmark(*panels: PanelDefinition) -> BenchmarkDefinition:
    return BenchmarkDefinition(
        name="b",
        objective="o",
        components=(BenchmarkComponent(name="c", tasks=("t",)),),
        panels=panels,
    )


def test_case_references_resolve_against_known_provenance(tmp_path: Path) -> None:
    _cases(tmp_path / "data" / "cases.json", refs=["a"], source_refs=["b"])
    _provenance(tmp_path, "a", "b")
    panel = PanelDefinition(
        name="p",
        objective="o",
        case_manifests=("data/cases.json",),
    )

    validate_case_lineage(tmp_path / "benchmark.json", _benchmark(panel))


def test_unknown_case_provenance_is_named(tmp_path: Path) -> None:
    _cases(tmp_path / "panel" / "cases.json", refs=["a"], source_refs=["c", "b"])
    _cases(tmp_path / "panel" / "clean" / "cases.json", refs=[], source_refs=[])
    _provenance(tmp_path, "a")
    panel = PanelDefinition(
        name="p",
        objective="o",
        case_manifests=("other.jsonl", "clean/cases.json", "cases.json"),
        manifest_path=tmp_path / "panel" / "panel.json",
    )

    with pytest.raises(ValueError, match="references unknown provenance: b, c"):
        validate_case_lineage(tmp_path / "elsewhere" / "b.json", _benchmark(panel))


def test_case_provenance_needs_a_registry(tmp_path: Path) -> None:
    _cases(tmp_path / "cases.json", refs=["a"], source_refs=[])
    panel = PanelDefinition(name="p", objective="o", case_manifests=("cases.json",))

    with pytest.raises(ValueError, match=r"no provenance\.yaml is available"):
        validate_case_lineage(tmp_path / "b.json", _benchmark(panel))


def test_cases_without_provenance_need_no_registry(tmp_path: Path) -> None:
    _cases(tmp_path / "cases.json", refs=[], source_refs=[])
    panel = PanelDefinition(
        name="p",
        objective="o",
        case_manifests=("cases.json", "other.jsonl"),
    )

    validate_case_lineage(tmp_path / "b.json", _benchmark(panel))


def test_a_shared_case_manifest_is_checked_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cases(tmp_path / "cases.json", refs=[], source_refs=[])
    loaded: list[Path] = []

    def record(path: Path) -> CaseManifest:
        loaded.append(path)
        return load_case_manifest(path)

    monkeypatch.setattr(manifests, "load_case_manifest", record)
    panels = (
        PanelDefinition(name="p", objective="o", case_manifests=("cases.json",)),
        PanelDefinition(name="q", objective="o", case_manifests=("./cases.json",)),
    )

    validate_case_lineage(tmp_path / "b.json", _benchmark(*panels))

    assert loaded == [(tmp_path / "cases.json").resolve()]


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
