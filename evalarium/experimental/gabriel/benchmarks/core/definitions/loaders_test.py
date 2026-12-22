from __future__ import annotations

from typing import TYPE_CHECKING

import json

from treekle import ReadError

import pytest

from evalarium.experimental.gabriel.benchmarks.core.config.configs import (
    CategorySpec,
    PanelSpec,
    SuiteSpec,
    TopicSpec,
)
from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkCase,
    BenchmarkComponent,
    BenchmarkSplit,
    CaseSource,
    MetricDefinition,
    PanelRecipe,
    ProvenanceEntry,
    SubstrateReference,
    SuiteDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.definitions.loaders import (
    load_benchmark,
    load_benchmark_from_topic,
    load_case_manifest,
    load_category_manifest,
    load_panel_manifest,
    load_panel_recipe,
    load_provenance_manifest,
    load_split_manifest,
    manifest_exists,
    read_manifest,
)


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from treekle import PlainTree


_BENCHMARK = "rekursiv.benchmark.v1"
_PANEL = "rekursiv.benchmark_panel.v1"
_CATEGORY = "rekursiv.benchmark_category.v1"
_PROVENANCE = "rekursiv.provenance.v1"


def _write(path: Path, data: PlainTree) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _panel(name: str = "p") -> dict[str, PlainTree]:
    return {"schema": _PANEL, "name": name, "objective": f"{name} objective"}


def test_read_manifest_reads_a_json_file(tmp_path: Path) -> None:
    path = _write(tmp_path / "m.json", {"benchmark": {"a": 1}})

    assert read_manifest(tmp_path / "." / "m.json") == (path, {"benchmark": {"a": 1}})
    assert manifest_exists(path)


def test_read_manifest_unwraps_the_benchmark_section_of_facts(tmp_path: Path) -> None:
    _write(tmp_path / "facts.json", {"benchmark": {"name": "b"}})

    assert read_manifest(tmp_path / "facts.json")[1] == {"name": "b"}


def test_read_manifest_keeps_facts_without_a_benchmark_mapping(tmp_path: Path) -> None:
    _write(tmp_path / "facts.json", {"benchmark": "b"})

    assert read_manifest(tmp_path / "facts.json")[1] == {"benchmark": "b"}


def test_read_manifest_rejects_a_non_mapping_root(tmp_path: Path) -> None:
    path = _write(tmp_path / "m.json", [1])

    with pytest.raises(TypeError, match="root must be a mapping"):
        read_manifest(path)


def test_read_manifest_rejects_a_non_json_file(tmp_path: Path) -> None:
    path = tmp_path / "m.yaml"
    path.write_text("a: 1", encoding="utf-8")

    with pytest.raises(ValueError, match="non-JSON"):
        read_manifest(path)


def test_a_missing_manifest_is_not_found(tmp_path: Path) -> None:
    path = tmp_path / "absent" / "m.yaml"

    assert not manifest_exists(path)
    with pytest.raises(FileNotFoundError) as raised:
        read_manifest(path)
    assert raised.value.args == (path.resolve(),)


def test_a_facts_file_must_be_a_mapping(tmp_path: Path) -> None:
    _write(tmp_path / "facts.json", [1])

    with pytest.raises(ReadError):
        manifest_exists(tmp_path / "m.yaml")


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        ("benchmark.yaml", {"name": "bench"}),
        ("acquisition.json", {"cache": "root"}),
        ("provenance.yaml", {"schema": "root"}),
        ("c/category.yaml", {"name": "by-parent"}),
        ("c/p/panel.yaml", {"name": "by-path"}),
        ("x/panel.yaml", {"name": "panel-by-parent"}),
        ("a/acquisition.yaml", {"name": "acquisition-by-parent"}),
        ("v/provenance.yaml", {"name": "provenance-by-parent"}),
        ("extra.yaml", {"name": "file"}),
    ],
)
def test_virtual_manifests_read_from_the_nearest_facts(
    tmp_path: Path,
    relative: str,
    expected: dict[str, PlainTree],
) -> None:
    _write(
        tmp_path / "facts.json",
        {
            "benchmark": {"name": "bench"},
            "acquisitions": {
                "_root": {"cache": "root"},
                "a": {"name": "acquisition-by-parent"},
            },
            "provenance": {
                "_root": {"schema": "root"},
                "v": {"name": "provenance-by-parent"},
            },
            "categories": {"c": {"name": "by-parent"}},
            "panels": {
                "c/p/panel.yaml": {"name": "by-path"},
                "x": {"name": "panel-by-parent"},
                "bad.yaml": "text",
            },
            "files": {"extra.yaml": {"name": "file"}},
            "other": {"other.yaml": {"name": "ignored"}},
        },
    )

    assert manifest_exists(tmp_path / relative)
    assert read_manifest(tmp_path / relative)[1] == expected


@pytest.mark.parametrize("relative", ["other.yaml", "bad.yaml", "c/p/other.yaml"])
def test_unlisted_virtual_manifests_are_missing(tmp_path: Path, relative: str) -> None:
    _write(
        tmp_path / "facts.json",
        {
            "panels": {"bad.yaml": "text"},
            "other": {"other.yaml": {"name": "ignored"}},
            "files": "text",
        },
    )

    assert not manifest_exists(tmp_path / relative)


def test_the_acquisition_section_wins_over_the_acquisitions_root(
    tmp_path: Path,
) -> None:
    _write(
        tmp_path / "facts.json",
        {"acquisition": {"cache": "own"}, "acquisitions": {"_root": {"cache": "root"}}},
    )

    assert read_manifest(tmp_path / "acquisition.json")[1] == {"cache": "own"}


def test_an_acquisition_without_a_root_falls_back_to_files(tmp_path: Path) -> None:
    _write(
        tmp_path / "facts.json",
        {
            "acquisitions": {"other": {"cache": "x"}},
            "files": {"acquisition.json": {"cache": "file"}},
        },
    )

    assert read_manifest(tmp_path / "acquisition.json")[1] == {"cache": "file"}


def test_a_provenance_section_without_a_root_is_the_manifest(tmp_path: Path) -> None:
    _write(tmp_path / "facts.json", {"provenance": {"schema": _PROVENANCE}})

    assert read_manifest(tmp_path / "provenance.yaml")[1] == {"schema": _PROVENANCE}


def test_the_nearest_facts_file_decides(tmp_path: Path) -> None:
    _write(tmp_path / "facts.json", {"files": {"sub/x.yaml": {"name": "far"}}})
    _write(tmp_path / "sub" / "facts.json", {"files": {}})

    assert not manifest_exists(tmp_path / "sub" / "x.yaml")


def test_a_minimal_benchmark_has_one_component_per_objective(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "b.json",
        {"schema": _BENCHMARK, "name": "b", "objective": "o"},
    )

    benchmark = load_benchmark(path)

    assert benchmark.components == (BenchmarkComponent(name="b", tasks=("o",)),)
    assert benchmark.metadata == {}
    assert benchmark.panels == ()
    assert benchmark.provenance == ()
    assert benchmark.aggregation == "mean"


def test_load_benchmark_rejects_another_schema(tmp_path: Path) -> None:
    path = _write(tmp_path / "b.json", {"schema": "x", "name": "b", "objective": "o"})

    with pytest.raises(ValueError, match="unsupported benchmark schema 'x'"):
        load_benchmark(path)


def test_load_benchmark_reads_every_declared_field(tmp_path: Path) -> None:
    _write(
        tmp_path / "recipe.json",
        {"schema": "rekursiv.panel_recipe.v1", "name": "r"},
    )
    _write(
        tmp_path / "prov.json",
        {"schema": _PROVENANCE, "entries": {"src": {"kind": "k", "name": "n"}}},
    )
    _write(tmp_path / "ref" / "panel.json", _panel("referenced"))
    path = _write(
        tmp_path / "b.json",
        {
            "schema": _BENCHMARK,
            "name": "b",
            "objective": "o",
            "repo": "repo",
            "topic": "topic",
            "version": "1",
            "status": "ready",
            "runner": "run",
            "acquisition": "acq",
            "aggregation": "sum",
            "source_locks": {"a": "b"},
            "components": [{"name": "c", "tasks": ["t"]}],
            "scorer": {"owner": "o"},
            "source_lock": "lock",
            "source_manifest": "sm",
            "source_manifests": ["sm"],
            "provenance_manifest": "prov.json",
            "generated_output": "out",
            "smoke": {"n": 1},
            "suites": [
                {"name": "s", "tier": "smoke", "panels": ["p"], "protected": True},
            ],
            "panels": [
                {"manifest": "ref/panel.json"},
                {
                    "name": "p",
                    "objective": "po",
                    "category": "cat",
                    "substrate": {"owner": "o", "name": "s"},
                    "cases": [
                        "plain",
                        {"id": "by-id", "input": "in", "provenance_refs": ["src"]},
                        {
                            "case_id": "full",
                            "input_ref": "ref",
                            "split": "holdout",
                            "metadata": {"m": 1},
                            "substrate_refs": ["src"],
                        },
                    ],
                    "case_manifests": ["cases.json"],
                    "executor": "exe",
                    "evaluator": "eva",
                    "acquisition": "pacq",
                    "provenance_refs": ["src"],
                    "metrics": ["m", {"name": "n", "direction": "lower_is_better"}],
                    "suites": {"fast": ["plain"], "hold": {"tier": "holdout"}},
                    "recipe": "recipe.json",
                    "resource_limits": {"cpu": 1},
                    "metadata": {"k": "v"},
                    "selection": {"s": 1},
                },
            ],
        },
    )

    benchmark = load_benchmark(path)

    assert benchmark.components == (BenchmarkComponent(name="c", tasks=("t",)),)
    assert (benchmark.repo, benchmark.topic) == ("repo", "topic")
    assert (benchmark.version, benchmark.status, benchmark.runner) == (
        "1",
        "ready",
        "run",
    )
    assert (benchmark.acquisition, benchmark.aggregation) == ("acq", "sum")
    assert benchmark.source_locks == {"a": "b"}
    assert benchmark.metadata == {
        "source_lock": "lock",
        "source_manifest": "sm",
        "source_manifests": ["sm"],
        "provenance_manifest": "prov.json",
        "generated_output": "out",
        "smoke": {"n": 1},
    }
    assert benchmark.suites == (
        SuiteDefinition(name="s", tier="smoke", panels=("p",), protected=True),
    )
    assert benchmark.provenance == (ProvenanceEntry(id="src", kind="k", name="n"),)
    referenced, inline = benchmark.panels
    assert referenced.name == "referenced"
    assert referenced.manifest_path == (tmp_path / "ref" / "panel.json").resolve()
    assert inline.manifest_path == path
    assert inline.category == "cat"
    assert inline.substrate == SubstrateReference(owner="o", name="s")
    assert inline.substrates == (SubstrateReference(owner="o", name="s"),)
    assert inline.cases == (
        BenchmarkCase(case_id="plain", panel="p"),
        BenchmarkCase(
            case_id="by-id",
            panel="p",
            input_ref="in",
            provenance_refs=("src",),
        ),
        BenchmarkCase(
            case_id="full",
            panel="p",
            input_ref="ref",
            split="holdout",
            metadata={"m": 1},
            substrate_refs=("src",),
        ),
    )
    assert inline.case_manifests == ("cases.json",)
    assert (inline.executor, inline.evaluator, inline.acquisition) == (
        "exe",
        "eva",
        "pacq",
    )
    assert inline.provenance_refs == ("src",)
    assert inline.metrics == (
        MetricDefinition(name="m"),
        MetricDefinition(name="n", direction="lower_is_better"),
    )
    assert inline.suites == (
        SuiteDefinition(name="fast", cases=("plain",)),
        SuiteDefinition(name="hold", tier="holdout"),
    )
    assert inline.recipe == PanelRecipe(name="r")
    assert inline.resource_limits == {"cpu": 1}
    assert inline.metadata == {"k": "v"}
    assert inline.selection == {"s": 1}


def test_inline_panels_keep_explicit_substrates_and_recipe(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "b.json",
        {
            "schema": _BENCHMARK,
            "name": "b",
            "objective": "o",
            "panels": [
                {
                    "name": "p",
                    "objective": "po",
                    "substrate": {"owner": "o", "name": "a"},
                    "substrates": [{"owner": "o", "name": "b"}],
                    "recipe": {"name": "inline"},
                },
            ],
        },
    )

    (panel,) = load_benchmark(path).panels

    assert panel.substrates == (SubstrateReference(owner="o", name="b"),)
    assert panel.recipe == PanelRecipe(name="inline")


def test_benchmark_panels_come_from_its_categories(tmp_path: Path) -> None:
    _write(
        tmp_path / "cat" / "category.json",
        {
            "schema": _CATEGORY,
            "name": "referenced",
            "objective": "ro",
            "panels": ["panel.json"],
        },
    )
    _write(tmp_path / "cat" / "panel.json", _panel("a"))
    _write(tmp_path / "cat" / "own.json", {**_panel("r"), "category": "own"})
    path = _write(
        tmp_path / "b.json",
        {
            "schema": _BENCHMARK,
            "name": "b",
            "objective": "o",
            "categories": [
                {"manifest": "cat/category.json"},
                {
                    "name": "inline",
                    "objective": "io",
                    "panels": [
                        {"name": "b", "objective": "bo"},
                        {"manifest": "cat/own.json"},
                    ],
                    "provenance_refs": ["r"],
                    "metadata": {"k": 1},
                },
            ],
        },
    )

    benchmark = load_benchmark(path)

    referenced, inline = benchmark.categories
    assert [panel.identity for panel in referenced.panels] == ["referenced/a"]
    assert (inline.provenance_refs, inline.metadata) == (("r",), {"k": 1})
    assert inline.panels[0].manifest_path == path
    assert [panel.identity for panel in benchmark.panels] == [
        "referenced/a",
        "inline/b",
        "inline/r",
    ]


@pytest.mark.parametrize(
    ("section", "kind"),
    [("panels", "panel"), ("categories", "category")],
)
def test_a_missing_referenced_manifest_is_not_found(
    tmp_path: Path,
    section: str,
    kind: str,
) -> None:
    path = _write(
        tmp_path / "b.json",
        {
            "schema": _BENCHMARK,
            "name": "b",
            "objective": "o",
            section: [{"manifest": "absent.json"}],
        },
    )

    with pytest.raises(FileNotFoundError, match=f"benchmark {kind} manifest"):
        load_benchmark(path)


def test_a_case_without_an_id_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "b.json",
        {
            "schema": _BENCHMARK,
            "name": "b",
            "objective": "o",
            "panels": [{"name": "p", "objective": "po", "cases": [{"id": " "}]}],
        },
    )

    with pytest.raises(ValueError, match="non-empty case_id") as raised:
        load_benchmark(path)
    assert str(path) in str(raised.value)


def test_load_panel_manifest_files_the_panel_under_a_category(tmp_path: Path) -> None:
    path = _write(tmp_path / "panel.json", {**_panel(), "category": "own"})

    assert load_panel_manifest(path).category == "own"
    assert load_panel_manifest(path, category="given").category == "given"


def test_load_panel_manifest_rejects_another_schema(tmp_path: Path) -> None:
    path = _write(tmp_path / "panel.json", {**_panel(), "schema": "x"})

    with pytest.raises(ValueError, match="unsupported panel schema 'x'"):
        load_panel_manifest(path)


def test_load_category_manifest_records_its_provenance_manifest(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "category.json",
        {
            "schema": _CATEGORY,
            "name": "c",
            "objective": "co",
            "provenance_refs": ["r"],
            "provenance_manifest": "prov.json",
            "metadata": {"k": 1},
        },
    )

    category = load_category_manifest(path)

    assert category.provenance_refs == ("r",)
    assert category.metadata == {"k": 1, "provenance_manifest": "prov.json"}


def test_load_category_manifest_needs_its_panels(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "category.json",
        {"schema": _CATEGORY, "name": "c", "objective": "co", "panels": ["x.json"]},
    )

    with pytest.raises(FileNotFoundError, match="category panel manifest"):
        load_category_manifest(path)


def test_load_provenance_manifest_reads_an_entry_list(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "prov.json",
        {"schema": _PROVENANCE, "entries": [{"id": "a", "kind": "k", "name": "n"}]},
    )

    assert load_provenance_manifest(path) == (
        ProvenanceEntry(id="a", kind="k", name="n"),
    )


def test_load_panel_recipe_reads_its_fields(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "recipe.json",
        {
            "schema": "rekursiv.panel_recipe.v1",
            "name": "r",
            "inputs": ["i"],
            "steps": ["s"],
            "output": "o",
        },
    )

    assert load_panel_recipe(path) == PanelRecipe(
        name="r",
        inputs=("i",),
        steps=("s",),
        output="o",
    )


def test_load_split_manifest_names_each_split_by_its_key(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "splits.json",
        {
            "schema": "rekursiv.benchmark_splits.v1",
            "splits": {"dev": {"target": 3}, "test": {"protected": True}},
        },
    )

    assert load_split_manifest(path) == (
        BenchmarkSplit(name="dev", target=3),
        BenchmarkSplit(name="test", protected=True),
    )


def test_load_case_manifest_reads_its_sources(tmp_path: Path) -> None:
    source = {"path": "p", "id_field": "id", "split": "dev", "expected_count": 2}
    path = _write(
        tmp_path / "cases.json",
        {
            "schema": "rekursiv.case_manifest.v1",
            "name": "n",
            "benchmark": "b",
            "revision": "r",
            "sources": [source],
            "granularity": "row",
            "provenance_refs": ["x"],
        },
    )

    manifest = load_case_manifest(path)

    assert manifest.sources == (
        CaseSource(path="p", id_field="id", split="dev", expected_count=2),
    )
    assert (manifest.granularity, manifest.provenance_refs) == ("row", ("x",))


@pytest.mark.parametrize(
    ("loader", "data"),
    [
        (load_provenance_manifest, {}),
        (load_panel_recipe, {"name": "n"}),
        (load_category_manifest, {"name": "n", "objective": "o"}),
        (load_split_manifest, {}),
        (load_case_manifest, {"name": "n", "benchmark": "b", "revision": "r"}),
    ],
)
def test_loaders_reject_another_schema(
    tmp_path: Path,
    loader: Callable[[Path], object],
    data: dict[str, PlainTree],
) -> None:
    path = _write(tmp_path / "m.json", {**data, "schema": "x"})

    with pytest.raises(ValueError, match="schema 'x'"):
        loader(path)


def _topic(tmp_path: Path) -> TopicSpec.Config:
    _write(
        tmp_path / "category.json",
        {
            "schema": _CATEGORY,
            "name": "c",
            "objective": "co",
            "provenance_refs": ["a"],
            "metadata": {"k": 1},
        },
    )
    _write(tmp_path / "panel.json", _panel())
    _write(tmp_path / "other.json", _panel("q"))
    panel = PanelSpec.Config()
    panel.name = "p"
    panel.objective = "po"
    panel.manifest = tmp_path / "panel.json"
    disabled = PanelSpec.Config()
    disabled.name = "q"
    disabled.objective = "qo"
    disabled.manifest = tmp_path / "other.json"
    disabled.enabled = False
    category = CategorySpec.Config()
    category.name = "c"
    category.objective = "co"
    category.manifest = tmp_path / "category.json"
    category.panels.extend([panel, disabled])
    topic = TopicSpec.Config()
    topic.name = "t"
    topic.repo = "r"
    topic.objective = "to"
    topic.categories.append(category)
    return topic


def test_load_benchmark_from_topic_composes_enabled_panels(tmp_path: Path) -> None:
    config = _topic(tmp_path)
    _write(
        tmp_path / "prov.json",
        {"schema": _PROVENANCE, "entries": {"a": {"kind": "k", "name": "n"}}},
    )
    config.provenance_manifest = tmp_path / "prov.json"
    config.acquisition = tmp_path / "acq.json"
    suite = SuiteSpec.Config()
    suite.name = "s"
    suite.tier = "smoke"
    suite.panels = ("c/p",)
    suite.protected = True
    config.suites.append(suite)

    benchmark = load_benchmark_from_topic(config.make())

    assert (benchmark.name, benchmark.repo, benchmark.topic) == ("t", "r", "t")
    assert (benchmark.objective, benchmark.version, benchmark.status) == (
        "to",
        "0.1",
        "experimental",
    )
    assert benchmark.acquisition == str(tmp_path / "acq.json")
    assert [panel.identity for panel in benchmark.panels] == ["c/p"]
    assert benchmark.components == (
        BenchmarkComponent(name="c/p", tasks=("p objective",)),
    )
    (category,) = benchmark.categories
    assert (category.name, category.objective, category.provenance_refs) == (
        "c",
        "co",
        ("a",),
    )
    assert category.metadata == {"k": 1}
    assert category.panels == benchmark.panels
    assert benchmark.suites == (
        SuiteDefinition(name="s", tier="smoke", panels=("c/p",), protected=True),
    )
    assert benchmark.provenance == (ProvenanceEntry(id="a", kind="k", name="n"),)


def test_a_topic_without_provenance_or_acquisition(tmp_path: Path) -> None:
    benchmark = load_benchmark_from_topic(_topic(tmp_path).make())

    assert (benchmark.acquisition, benchmark.provenance) == (None, ())


def test_a_topic_needs_categories(tmp_path: Path) -> None:
    config = _topic(tmp_path)
    config.categories.clear()

    with pytest.raises(ValueError, match="declares no categories"):
        load_benchmark_from_topic(config.make())


def test_a_topic_category_must_declare_its_manifest(tmp_path: Path) -> None:
    config = _topic(tmp_path)
    category = config.categories[0]
    assert isinstance(category, CategorySpec.Config)
    category.manifest = None

    with pytest.raises(ValueError, match="category 'c' must declare a factual"):
        load_benchmark_from_topic(config.make())


def test_a_topic_category_must_match_its_manifest(tmp_path: Path) -> None:
    config = _topic(tmp_path)
    category = config.categories[0]
    assert isinstance(category, CategorySpec.Config)
    category.name = "x"

    with pytest.raises(ValueError, match="configured category 'x' does not match"):
        load_benchmark_from_topic(config.make())


def test_a_topic_category_must_enable_a_panel(tmp_path: Path) -> None:
    config = _topic(tmp_path)
    category = config.categories[0]
    assert isinstance(category, CategorySpec.Config)
    category.panels.pop(0)

    with pytest.raises(ValueError, match="selects no panels"):
        load_benchmark_from_topic(config.make())


def test_a_topic_panel_must_declare_its_manifest(tmp_path: Path) -> None:
    config = _topic(tmp_path)
    category = config.categories[0]
    assert isinstance(category, CategorySpec.Config)
    panel = category.panels[0]
    assert isinstance(panel, PanelSpec.Config)
    panel.manifest = None

    with pytest.raises(ValueError, match="panel c/p must declare a factual manifest"):
        load_benchmark_from_topic(config.make())


def test_a_topic_panel_must_match_its_manifest(tmp_path: Path) -> None:
    config = _topic(tmp_path)
    category = config.categories[0]
    assert isinstance(category, CategorySpec.Config)
    panel = category.panels[0]
    assert isinstance(panel, PanelSpec.Config)
    panel.manifest = tmp_path / "other.json"

    with pytest.raises(ValueError, match="configured panel 'p' does not match"):
        load_benchmark_from_topic(config.make())


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
