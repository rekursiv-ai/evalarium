from __future__ import annotations

from typing import TYPE_CHECKING

import json

import pytest

from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkCase,
    PanelDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.providers import (
    ManifestCaseProvider,
)


if TYPE_CHECKING:
    from pathlib import Path

    from treekle import PlainTree


def _provider(
    *,
    source_root: Path | None = None,
    split: str | None = None,
    max_cases: int | None = None,
) -> ManifestCaseProvider:
    config = ManifestCaseProvider.Config()
    config.source_root = source_root
    config.split = split
    config.max_cases = max_cases
    return config.make()


def _source(path: str, count: int, **fields: PlainTree) -> dict[str, PlainTree]:
    return {
        "path": path,
        "id_field": "id",
        "split": "dev",
        "expected_count": count,
        **fields,
    }


def _panel(
    root: Path,
    *sources: dict[str, PlainTree],
    selection: dict[str, PlainTree] | None = None,
) -> PanelDefinition:
    (root / "cases.json").write_text(
        json.dumps(
            {
                "schema": "rekursiv.case_manifest.v1",
                "name": "n",
                "benchmark": "b",
                "revision": "r",
                "sources": list(sources),
            },
        ),
        encoding="utf-8",
    )
    return PanelDefinition(
        name="p",
        category="c",
        objective="o",
        case_manifests=("cases.json",),
        manifest_path=root / "panel.json",
        selection=selection or {},
    )


def _ids(provider: ManifestCaseProvider, panel: PanelDefinition) -> list[str]:
    return [case.case_id for case in provider.cases(panel=panel, runtime={})]


def _jsonl(path: Path, *records: PlainTree) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records) + "\n")


def test_max_cases_must_not_be_negative() -> None:
    with pytest.raises(ValueError, match="must be non-negative"):
        _provider(max_cases=-1)


def test_a_panel_without_case_manifests_keeps_its_cases() -> None:
    case = BenchmarkCase(case_id="a", panel="p")
    panel = PanelDefinition(name="p", objective="o", cases=(case,))

    assert tuple(_provider().cases(panel=panel, runtime={})) == (case,)


def test_case_manifests_need_a_manifest_path() -> None:
    panel = PanelDefinition(name="p", objective="o", case_manifests=("c.json",))

    with pytest.raises(ValueError, match="without a manifest path"):
        _provider().cases(panel=panel, runtime={})


def test_records_become_cases_with_their_source_identity(tmp_path: Path) -> None:
    _jsonl(
        tmp_path / "records.jsonl",
        {"id": "a", "split": "dev", "gold": "hidden"},
        {"id": "x", "split": "test"},
        {"id": 7, "split": "dev"},
        [1],
    )
    panel = _panel(
        tmp_path,
        _source("records.jsonl", 2, selector="split=dev", provenance_refs=["r"]),
    )

    first, second = _provider().cases(panel=panel, runtime={})

    assert first == BenchmarkCase(
        case_id="a",
        panel="c/p",
        split="dev",
        input_ref="records.jsonl#a",
        metadata={
            "case_manifest": str(tmp_path / "cases.json"),
            "source": "records.jsonl",
            "selector": "split=dev",
            "source_metadata": {},
        },
        provenance_refs=("r",),
    )
    assert second.case_id == "7"


@pytest.mark.parametrize(
    "payload",
    [[{"id": "a"}, {"id": "b"}], {"cases": [{"id": "a"}, {"id": "b"}]}],
)
def test_json_sources_hold_a_record_list(tmp_path: Path, payload: PlainTree) -> None:
    (tmp_path / "s.json").write_text(json.dumps(payload))

    assert _ids(_provider(), _panel(tmp_path, _source("s.json", 2))) == ["a", "b"]


def test_a_json_mapping_is_one_record(tmp_path: Path) -> None:
    (tmp_path / "s.json").write_text(json.dumps({"id": "a", "cases": "x"}))

    assert _ids(_provider(), _panel(tmp_path, _source("s.json", 1))) == ["a"]


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("s.json", "3", "must contain mappings"),
        ("s.csv", "id\na\n", "unsupported case source format"),
        ("s.jsonl", '{"other": 1}\n', "no usable 'id'"),
        ("s.jsonl", '{"id": " "}\n', "no usable 'id'"),
        ("s.jsonl", '{"id": null}\n', "no usable 'id'"),
    ],
)
def test_unreadable_sources_are_refused(
    tmp_path: Path,
    name: str,
    text: str,
    message: str,
) -> None:
    (tmp_path / name).write_text(text)

    with pytest.raises(ValueError, match=message):
        _ids(_provider(), _panel(tmp_path, _source(name, 1)))


def test_a_source_must_yield_its_declared_count(tmp_path: Path) -> None:
    _jsonl(tmp_path / "s.jsonl", {"id": "a"})

    with pytest.raises(ValueError, match="declares 2 cases but materialized 1"):
        _ids(_provider(), _panel(tmp_path, _source("s.jsonl", 2)))


def test_declared_unit_ids_skip_reading_the_source(tmp_path: Path) -> None:
    panel = _panel(
        tmp_path,
        _source("absent.jsonl", 2, metadata={"unit_ids": ["u1", "u2"]}),
        _source("absent.jsonl", 0, metadata={"unit_ids": []}),
    )

    assert _ids(_provider(), panel) == ["u1", "u2"]


def test_declared_unit_ids_must_not_be_empty(tmp_path: Path) -> None:
    panel = _panel(tmp_path, _source("x", 1, metadata={"unit_ids": [" "]}))

    with pytest.raises(ValueError, match="unit_ids must be non-empty strings"):
        _ids(_provider(), panel)


def test_the_split_filter_skips_other_sources(tmp_path: Path) -> None:
    panel = _panel(
        tmp_path,
        _source("x", 1, metadata={"unit_ids": ["a"]}),
        _source("x", 1, split="test", metadata={"unit_ids": ["b"]}),
    )

    assert _ids(_provider(split="test"), panel) == ["b"]


@pytest.mark.parametrize(("cap", "expected"), [(0, []), (1, ["a"]), (3, ["a", "b"])])
def test_max_cases_caps_the_cases(
    tmp_path: Path,
    cap: int,
    expected: list[str],
) -> None:
    panel = _panel(
        tmp_path,
        _source("x", 1, metadata={"unit_ids": ["a"]}),
        _source("x", 1, metadata={"unit_ids": ["b"]}),
    )

    assert _ids(_provider(max_cases=cap), panel) == expected


def test_selector_and_selection_prefixes_both_filter(tmp_path: Path) -> None:
    _jsonl(
        tmp_path / "s.jsonl",
        {
            "id": "keep",
            "task": "math-1",
            "lang": "en-us",
            "rule": "x=1",
            "split": "dev",
        },
        {"id": "a", "task": "math-2", "lang": "fr", "rule": "x=1", "split": "dev"},
        {"id": "b", "task": "code-1", "lang": "en-gb", "rule": "x=1", "split": "dev"},
        {"id": "c", "task": "math-3", "lang": "en", "rule": "x=1", "split": "devx"},
        {"id": "d", "task": "math-4", "lang": "en", "rule": "x", "split": "dev"},
    )
    panel = _panel(
        tmp_path,
        _source("s.jsonl", 1, selector=";task_prefix=math;;rule=x=1;split=dev"),
        selection={"lang_prefix": "en", "other": "ignored"},
    )

    assert _ids(_provider(), panel) == ["keep"]


@pytest.mark.parametrize("prefix", ["N", "X"])
def test_a_record_without_the_field_matches_no_prefix(
    tmp_path: Path,
    prefix: str,
) -> None:
    _jsonl(tmp_path / "s.jsonl", {"id": "a"}, {"id": "b", "task": f"{prefix}1"})
    panel = _panel(tmp_path, _source("s.jsonl", 1, selector=f"task_prefix={prefix}"))

    assert _ids(_provider(), panel) == ["b"]


@pytest.mark.parametrize(
    ("selector", "message"),
    [("split", "must use key=value"), ("split= ", "contains an empty term")],
)
def test_a_malformed_selector_is_refused(
    tmp_path: Path,
    selector: str,
    message: str,
) -> None:
    _jsonl(tmp_path / "s.jsonl", {"id": "a"})

    with pytest.raises(ValueError, match=message):
        _ids(_provider(), _panel(tmp_path, _source("s.jsonl", 1, selector=selector)))


def test_sources_resolve_under_the_runtime_root_first(tmp_path: Path) -> None:
    runtime_root, configured_root, panel_root = (
        tmp_path / "runtime",
        tmp_path / "configured",
        tmp_path / "panel",
    )
    for root, case_id in ((runtime_root, "r"), (configured_root, "c")):
        root.mkdir()
        _jsonl(root / "s.jsonl", {"id": case_id})
    panel_root.mkdir()
    panel = _panel(panel_root, _source("s.jsonl", 1))
    provider = _provider(source_root=configured_root)

    from_runtime = provider.cases(
        panel=panel,
        runtime={"benchmark_data_root": str(runtime_root)},
    )

    assert [case.case_id for case in from_runtime] == ["r"]
    assert _ids(provider, panel) == ["c"]


def test_sources_resolve_above_the_manifest(tmp_path: Path) -> None:
    _jsonl(tmp_path / "s.jsonl", {"id": "up"})
    (tmp_path / "deep").mkdir()
    panel = _panel(tmp_path / "deep", _source("s.jsonl", 1))

    assert _ids(_provider(), panel) == ["up"]


def test_an_absolute_source_is_used_as_is(tmp_path: Path) -> None:
    _jsonl(tmp_path / "s.jsonl", {"id": "abs"})
    (tmp_path / "p").mkdir()
    panel = _panel(tmp_path / "p", _source(str(tmp_path / "s.jsonl"), 1))

    assert _ids(_provider(), panel) == ["abs"]


def test_a_missing_source_is_not_acquired(tmp_path: Path) -> None:
    panel = _panel(tmp_path, _source("absent.jsonl", 1))

    with pytest.raises(FileNotFoundError, match="implicit acquisition is disabled"):
        _ids(_provider(), panel)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
