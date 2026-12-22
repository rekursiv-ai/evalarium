"""Tests for the declarative benchmark records and their validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkCase,
    BenchmarkCategory,
    BenchmarkComponent,
    BenchmarkDefinition,
    BenchmarkSplit,
    CaseManifest,
    CaseSource,
    MetricDefinition,
    PanelDefinition,
    PanelRecipe,
    ProvenanceEntry,
    ScorerReference,
    SubstrateReference,
    SuiteDefinition,
)


if TYPE_CHECKING:
    from collections.abc import Callable


_C = BenchmarkComponent(name="c", tasks=("t",))
_SOURCE = CaseSource(path="x.jsonl", id_field="id", split="dev", expected_count=2)


def _entry(entry_id: str, *, parents: tuple[str, ...] = ()) -> ProvenanceEntry:
    return ProvenanceEntry(id=entry_id, kind="dataset", name=entry_id, parents=parents)


_INVALID: list[tuple[Callable[[], object], str]] = [
    (lambda: BenchmarkComponent(name=" ", tasks=("t",)), "require a name and tasks"),
    (lambda: BenchmarkComponent(name="c", tasks=()), "require a name and tasks"),
    (lambda: BenchmarkComponent(name="c", tasks=(" ",)), "task references must not"),
    (lambda: SubstrateReference(owner="o", name=" "), "owner, name, and kind"),
    (lambda: SubstrateReference(owner=" ", name="n"), "owner, name, and kind"),
    (
        lambda: SubstrateReference(owner="o", name="n", kind=" "),
        "owner, name, and kind",
    ),
    (
        lambda: SubstrateReference(owner="o", name="n", revision=" "),
        "revision must not",
    ),
    (
        lambda: SubstrateReference(owner="o", name="n", provenance_refs=(" ",)),
        "substrate provenance references",
    ),
    (lambda: ProvenanceEntry(id=" ", kind="k", name="n"), "id, kind, and name"),
    (lambda: ProvenanceEntry(id="i", kind=" ", name="n"), "id, kind, and name"),
    (lambda: ProvenanceEntry(id="i", kind="k", name=" "), "id, kind, and name"),
    (lambda: ProvenanceEntry(id="i", kind="k", name="n", uri=" "), "uri must not"),
    (
        lambda: ProvenanceEntry(id="i", kind="k", name="n", revision=" "),
        "provenance revision must not",
    ),
    (
        lambda: ProvenanceEntry(id="i", kind="k", name="n", digest="a" * 63),
        "SHA-256 hex digest",
    ),
    (
        lambda: ProvenanceEntry(id="i", kind="k", name="n", parents=(" ",)),
        "parent references",
    ),
    (
        lambda: ProvenanceEntry(id="i", kind="k", name="n", generator=" "),
        "generator must not",
    ),
    (
        lambda: ProvenanceEntry(id="i", kind="k", name="n", transformation=" "),
        "transformation must not",
    ),
    (lambda: ProvenanceEntry(id="i", kind="k", name="n", status=" "), "status must"),
    (lambda: PanelRecipe(name=" "), "recipe name must not"),
    (lambda: PanelRecipe(name="r", inputs=(" ",)), "recipe references"),
    (lambda: PanelRecipe(name="r", steps=(" ",)), "recipe references"),
    (lambda: PanelRecipe(name="r", output=" "), "recipe output must not"),
    (lambda: BenchmarkCategory(name=" ", objective="o"), "name and objective"),
    (lambda: BenchmarkCategory(name="c", objective=" "), "name and objective"),
    (
        lambda: BenchmarkCategory(
            name="c",
            objective="o",
            panels=(
                PanelDefinition(name="p", objective="o"),
                PanelDefinition(name="p", objective="o"),
            ),
        ),
        "category panel names must be unique",
    ),
    (
        lambda: BenchmarkCategory(name="c", objective="o", provenance_refs=(" ",)),
        "category provenance references",
    ),
    (lambda: MetricDefinition(name=" "), "metric name must not"),
    (lambda: MetricDefinition(name="m", direction="up"), "higher_is_better, "),
    (lambda: BenchmarkCase(case_id=" ", panel="p"), "id, panel, and split"),
    (lambda: BenchmarkCase(case_id="c", panel=" "), "id, panel, and split"),
    (lambda: BenchmarkCase(case_id="c", panel="p", split=" "), "id, panel, and split"),
    (
        lambda: BenchmarkCase(case_id="c", panel="p", substrate_refs=(" ",)),
        "case source references",
    ),
    (
        lambda: BenchmarkCase(case_id="c", panel="p", provenance_refs=(" ",)),
        "case source references",
    ),
    (
        lambda: CaseSource(path=" ", id_field="i", split="s", expected_count=0),
        "path, id_field, and split",
    ),
    (
        lambda: CaseSource(path="p", id_field=" ", split="s", expected_count=0),
        "path, id_field, and split",
    ),
    (
        lambda: CaseSource(path="p", id_field="i", split=" ", expected_count=0),
        "path, id_field, and split",
    ),
    (
        lambda: CaseSource(path="p", id_field="i", split="s", expected_count=-1),
        "expected_count must not be negative",
    ),
    (
        lambda: CaseSource(
            path="p",
            id_field="i",
            split="s",
            expected_count=0,
            provenance_refs=(" ",),
        ),
        "case source provenance references",
    ),
    (
        lambda: CaseSource(
            path="p",
            id_field="i",
            split="s",
            expected_count=0,
            selector=" ",
        ),
        "selector must not",
    ),
    (
        lambda: CaseManifest(name=" ", benchmark="b", revision="r", sources=(_SOURCE,)),
        "identity and revision",
    ),
    (
        lambda: CaseManifest(name="n", benchmark=" ", revision="r", sources=(_SOURCE,)),
        "identity and revision",
    ),
    (
        lambda: CaseManifest(name="n", benchmark="b", revision=" ", sources=(_SOURCE,)),
        "identity and revision",
    ),
    (
        lambda: CaseManifest(name="n", benchmark="b", revision="r", sources=()),
        "at least one source",
    ),
    (
        lambda: CaseManifest(
            name="n",
            benchmark="b",
            revision="r",
            sources=(_SOURCE,),
            granularity=" ",
        ),
        "granularity must not",
    ),
    (
        lambda: CaseManifest(
            name="n",
            benchmark="b",
            revision="r",
            sources=(_SOURCE,),
            provenance_refs=(" ",),
        ),
        "case manifest provenance references",
    ),
    (lambda: SuiteDefinition(name=" "), "suite name must not"),
    (
        lambda: SuiteDefinition(name="s", tier="weekly"),
        "unsupported benchmark suite tier",
    ),
    (lambda: SuiteDefinition(name="s", panels=(" ",)), "suite references"),
    (lambda: SuiteDefinition(name="s", cases=(" ",)), "suite references"),
    (lambda: BenchmarkSplit(name=" "), "split name and status"),
    (lambda: BenchmarkSplit(name="s", status=" "), "split name and status"),
    (lambda: BenchmarkSplit(name="s", target=-1), "target must not be negative"),
    (lambda: PanelDefinition(name=" ", objective="o"), "panel name and objective"),
    (lambda: PanelDefinition(name="p", objective=" "), "panel name and objective"),
    (
        lambda: PanelDefinition(
            name="p",
            objective="o",
            cases=(
                BenchmarkCase(case_id="c", panel="p"),
                BenchmarkCase(case_id="c", panel="p"),
            ),
        ),
        "case ids must be unique",
    ),
    (
        lambda: PanelDefinition(name="p", objective="o", case_manifests=(" ",)),
        "case manifest references",
    ),
    (
        lambda: PanelDefinition(name="p", objective="o", acquisition=" "),
        "acquisition reference must not",
    ),
    (
        lambda: PanelDefinition(
            name="p",
            objective="o",
            metrics=(MetricDefinition(name="m"), MetricDefinition(name="m")),
        ),
        "metric names must be unique",
    ),
    (
        lambda: PanelDefinition(
            name="p",
            objective="o",
            suites=(SuiteDefinition(name="s"), SuiteDefinition(name="s")),
        ),
        "panel suite names must be unique",
    ),
    (
        lambda: PanelDefinition(
            name="p",
            objective="o",
            substrates=(
                SubstrateReference(owner="o", name="n"),
                SubstrateReference(owner="o", name="n", kind="data"),
            ),
        ),
        "substrate references must be unique",
    ),
    (
        lambda: PanelDefinition(name="p", objective="o", provenance_refs=(" ",)),
        "panel provenance references",
    ),
    (
        lambda: PanelDefinition(name="p", objective="o", category=" "),
        "category must not",
    ),
    (
        lambda: PanelDefinition(name="p", objective="o", selection={" ": 1}),
        "selection keys must not",
    ),
    (
        lambda: BenchmarkDefinition(name=" ", objective="o", components=(_C,)),
        "benchmark name and objective",
    ),
    (
        lambda: BenchmarkDefinition(name="b", objective=" ", components=(_C,)),
        "benchmark name and objective",
    ),
    (
        lambda: BenchmarkDefinition(
            name="b",
            objective="o",
            components=(_C,),
            repo="r",
        ),
        "declared together",
    ),
    (
        lambda: BenchmarkDefinition(
            name="b",
            objective="o",
            components=(_C,),
            repo=" ",
            topic="t",
        ),
        "repo and topic must not be empty",
    ),
    (
        lambda: BenchmarkDefinition(
            name="b",
            objective="o",
            components=(_C,),
            repo="r",
            topic=" ",
        ),
        "repo and topic must not be empty",
    ),
    (
        lambda: BenchmarkDefinition(
            name="b",
            objective="o",
            components=(_C,),
            schema="v2",
        ),
        "unsupported benchmark schema: v2",
    ),
    (
        lambda: BenchmarkDefinition(name="b", objective="o", components=()),
        "at least one component",
    ),
    (
        lambda: BenchmarkDefinition(name="b", objective="o", components=(_C, _C)),
        "component names must be unique",
    ),
    (
        lambda: BenchmarkDefinition(
            name="b",
            objective="o",
            components=(_C,),
            aggregation=" ",
        ),
        "aggregation must not",
    ),
    (
        lambda: BenchmarkDefinition(
            name="b",
            objective="o",
            components=(_C,),
            panels=(
                PanelDefinition(name="p", objective="o"),
                PanelDefinition(name="p", objective="o"),
            ),
        ),
        "benchmark panel names must be unique",
    ),
    (
        lambda: BenchmarkDefinition(
            name="b",
            objective="o",
            components=(_C,),
            suites=(SuiteDefinition(name="s"), SuiteDefinition(name="s")),
        ),
        "benchmark suite names must be unique",
    ),
    (
        lambda: BenchmarkDefinition(
            name="b",
            objective="o",
            components=(_C,),
            categories=(
                BenchmarkCategory(name="c", objective="o"),
                BenchmarkCategory(name="c", objective="o"),
            ),
        ),
        "category names must be unique",
    ),
    (
        lambda: BenchmarkDefinition(
            name="b",
            objective="o",
            components=(_C,),
            provenance=(_entry("x"), _entry("x")),
        ),
        "provenance ids must be unique",
    ),
    (lambda: ScorerReference(owner=" ", name="n"), "owner and name"),
    (lambda: ScorerReference(owner="o", name=" "), "owner and name"),
    (lambda: ScorerReference(owner="o", name="n", revision=" "), "revision must not"),
]


@pytest.mark.parametrize(("build", "message"), _INVALID)
def test_each_record_rejects_its_invalid_fields(
    build: Callable[[], object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = build()


def _citing(panel: PanelDefinition, *, category_refs: tuple[str, ...] = ()) -> None:
    _ = BenchmarkDefinition(
        name="b",
        objective="o",
        components=(_C,),
        panels=(panel,),
        categories=(
            BenchmarkCategory(name="c", objective="o", provenance_refs=category_refs),
        ),
        provenance=(_entry("known"), _entry("child", parents=("gone",))),
    )


@pytest.mark.parametrize(
    "panel",
    [
        PanelDefinition(name="p", objective="o", provenance_refs=("x",)),
        PanelDefinition(
            name="p",
            objective="o",
            substrates=(
                SubstrateReference(owner="o", name="n", provenance_refs=("x",)),
            ),
        ),
        PanelDefinition(
            name="p",
            objective="o",
            cases=(BenchmarkCase(case_id="c", panel="p", substrate_refs=("x",)),),
        ),
        PanelDefinition(
            name="p",
            objective="o",
            cases=(BenchmarkCase(case_id="c", panel="p", provenance_refs=("x",)),),
        ),
        PanelDefinition(
            name="p",
            objective="o",
            recipe=PanelRecipe(name="r", inputs=("x",)),
        ),
    ],
    ids=["panel", "substrate", "case-substrate", "case", "recipe"],
)
def test_benchmark_reports_every_unknown_provenance_reference(
    panel: PanelDefinition,
) -> None:
    with pytest.raises(
        ValueError,
        match=r"^benchmark references unknown provenance entries: gone, x, y$",
    ):
        _citing(panel, category_refs=("y",))


def test_a_benchmark_whose_references_all_resolve_builds() -> None:
    panel = PanelDefinition(
        name="p",
        objective="o",
        category="c",
        provenance_refs=("known",),
        recipe=PanelRecipe(name="r", inputs=("known",)),
    )
    benchmark = BenchmarkDefinition(
        name="b",
        objective="o",
        components=(_C,),
        repo="r",
        topic="t",
        panels=(panel, PanelDefinition(name="q", objective="o")),
        provenance=(_entry("known"), _entry("child", parents=("known",))),
    )

    assert [p.identity for p in benchmark.panels] == ["c/p", "q"]
    assert BenchmarkDefinition(name="b", objective="o", components=(_C,)).repo is None


def test_case_manifest_counts_expected_cases_by_split() -> None:
    manifest = CaseManifest(
        name="n",
        benchmark="b",
        revision="r",
        sources=(
            _SOURCE,
            CaseSource(path="y", id_field="id", split="test", expected_count=5),
        ),
    )

    assert (manifest.expected_count(), manifest.expected_count("test")) == (7, 5)


def test_split_serializes_its_fields_by_name() -> None:
    split = BenchmarkSplit(name="dev", source="s", target=3)

    assert split.as_dict() == {"name": "dev", "source": "s", "target": 3}


def test_valid_records_keep_their_optional_fields() -> None:
    entry = ProvenanceEntry(
        id="i",
        kind="k",
        name="n",
        uri="u",
        revision="r",
        digest="a" * 64,
        generator="g",
        transformation="t",
    )
    substrate = SubstrateReference(owner="o", name="n", revision="r")
    metric = MetricDefinition(name="m", direction="neutral")

    assert (entry.digest, substrate.revision, metric.direction) == (
        "a" * 64,
        "r",
        "neutral",
    )
    assert PanelRecipe(name="r", output="out").output == "out"
    assert ScorerReference(owner="o", name="n", revision="r").revision == "r"
    assert BenchmarkSplit(name="dev", target=0).target == 0


@pytest.mark.parametrize(
    "tier",
    ["smoke", "fast", "development", "validation", "holdout"],
)
def test_every_suite_tier_is_accepted(tier: str) -> None:
    assert SuiteDefinition(name="s", tier=tier).tier == tier


@pytest.mark.parametrize(
    "direction",
    ["higher_is_better", "lower_is_better", "neutral"],
)
def test_every_metric_direction_is_accepted(direction: str) -> None:
    assert MetricDefinition(name="m", direction=direction).direction == direction


def test_a_digest_may_use_either_hex_case() -> None:
    digest = "A" * 32 + "f" * 32

    assert ProvenanceEntry(id="i", kind="k", name="n", digest=digest).digest == digest


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
