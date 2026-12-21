"""Tests for reusable manifest-backed case materialization."""

from pathlib import Path

from evalarium.benchmarks.core.definitions.benchmark import PanelDefinition
from evalarium.benchmarks.core.execution.providers import ManifestCaseProvider


def test_manifest_case_provider_reads_jsonl_without_loading_payloads(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "cases.json"
    manifest.write_text(
        '{"schema":"rekursiv.case_manifest.v1","name":"cases",'
        '"benchmark":"example","revision":"v1","sources":['
        '{"path":"records.jsonl","id_field":"case_id","split":"development",'
        '"expected_count":2,"selector":"split=development"}]}',
    )
    (tmp_path / "records.jsonl").write_text(
        '{"case_id":"dev-1","split":"development","gold":"hidden"}\n'
        '{"case_id":"holdout-1","split":"holdout","gold":"hidden"}\n'
        '{"case_id":"dev-2","split":"development","gold":"hidden"}\n',
    )
    panel = PanelDefinition(
        name="panel",
        objective="Measure panel",
        category="category",
        case_manifests=("cases.json",),
        manifest_path=tmp_path / "panel.yaml",
    )

    cases = tuple(ManifestCaseProvider.Config().make().cases(panel=panel, runtime={}))

    assert [case.case_id for case in cases] == ["dev-1", "dev-2"]
    assert cases[0].input_ref == "records.jsonl#dev-1"
    assert "gold" not in cases[0].metadata


def test_manifest_case_provider_uses_declared_unit_ids() -> None:
    from evalarium.benchmarks.core.definitions.benchmark import CaseSource

    source = CaseSource(
        path="external/panel.yaml",
        id_field="unit_id",
        split="smoke",
        expected_count=2,
        metadata={"unit_ids": ["unit-1", "unit-2"]},
    )
    # The provider's public contract is exercised through a real manifest in
    # the first test; this assertion documents the source fact shape used by
    # external benchmark packages.
    assert ManifestCaseProvider._declared_ids(source.metadata) == ("unit-1", "unit-2")
