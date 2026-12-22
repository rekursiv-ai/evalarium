"""Declarative benchmark definitions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import re

from treekle import PlainTree, from_plain, to_plain


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkComponent:
    """One fixed panel or protocol inside a possibly holistic benchmark."""

    name: str
    tasks: tuple[str, ...]
    scorer: ScorerReference | None = None

    def __post_init__(
        self,
    ) -> (
        None
    ):  # pragma: no mutate[diagnostic-text] block -- Error wording is for people.
        if not self.name.strip() or not self.tasks:
            raise ValueError("benchmark components require a name and tasks")
        if any(not task.strip() for task in self.tasks):
            raise ValueError("benchmark task references must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class SubstrateReference:
    """Identity of the domain or executable environment measured by a panel."""

    owner: str
    name: str
    revision: str | None = None
    kind: str = "environment"
    provenance_refs: tuple[str, ...] = ()

    def __post_init__(
        self,
    ) -> (
        None
    ):  # pragma: no mutate[diagnostic-text] block -- Error wording is for people.
        if not self.owner.strip() or not self.name.strip() or not self.kind.strip():
            raise ValueError("substrate owner, name, and kind must not be empty")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("substrate revision must not be empty")
        if any(not value.strip() for value in self.provenance_refs):
            raise ValueError("substrate provenance references must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class ProvenanceEntry:
    """Canonical lineage record for benchmark source and generated material.

    This is definition-time provenance. Runtime receipts use the separate
    ``benchmarking.ProvenanceRecord`` type and may contain observed values.
    """

    id: str
    kind: str
    name: str
    uri: str | None = None
    revision: str | None = None
    license: str | None = None
    digest: str | None = None
    parents: tuple[str, ...] = ()
    generator: str | None = None
    transformation: str | None = None
    status: str = "declared"
    metadata: Mapping[str, PlainTree] = field(default_factory=dict[str, PlainTree])

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.kind.strip() or not self.name.strip():
            raise ValueError(
                "provenance id, kind, and name must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if self.uri is not None and not self.uri.strip():
            raise ValueError(
                "provenance uri must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if self.revision is not None and not self.revision.strip():
            raise ValueError(
                "provenance revision must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if self.digest is not None and not re.fullmatch(
            r"[0-9a-fA-F]{64}",
            self.digest,
        ):
            raise ValueError(
                "provenance digest must be a SHA-256 hex digest",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if any(not value.strip() for value in self.parents):
            raise ValueError(
                "provenance parent references must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if self.generator is not None and not self.generator.strip():
            raise ValueError(
                "provenance generator must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if self.transformation is not None and not self.transformation.strip():
            raise ValueError(
                "provenance transformation must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if not self.status.strip():
            raise ValueError(
                "provenance status must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class PanelRecipe:
    """Declarative materialization recipe for a panel's source layers."""

    name: str
    inputs: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    output: str | None = None

    def __post_init__(
        self,
    ) -> (
        None
    ):  # pragma: no mutate[diagnostic-text] block -- Error wording is for people.
        if not self.name.strip():
            raise ValueError("panel recipe name must not be empty")
        if any(not value.strip() for value in (*self.inputs, *self.steps)):
            raise ValueError("panel recipe references must not be empty")
        if self.output is not None and not self.output.strip():
            raise ValueError("panel recipe output must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkCategory:
    """A capability-owned grouping of source-backed benchmark panels."""

    name: str
    objective: str
    panels: tuple[PanelDefinition, ...] = ()
    provenance_refs: tuple[str, ...] = ()
    metadata: Mapping[str, PlainTree] = field(default_factory=dict[str, PlainTree])

    def __post_init__(
        self,
    ) -> (
        None
    ):  # pragma: no mutate[diagnostic-text] block -- Error wording is for people.
        if not self.name.strip() or not self.objective.strip():
            raise ValueError("benchmark category name and objective must not be empty")
        names = [panel.name for panel in self.panels]
        if len(names) != len(set(names)):
            raise ValueError("benchmark category panel names must be unique")
        if any(not value.strip() for value in self.provenance_refs):
            raise ValueError(
                "benchmark category provenance references must not be empty",
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class MetricDefinition:
    """One metric declared by a panel or benchmark."""

    name: str
    direction: str = "higher_is_better"
    required: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError(
                "benchmark metric name must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if self.direction not in {"higher_is_better", "lower_is_better", "neutral"}:
            raise ValueError(
                "benchmark metric direction must be higher_is_better, "  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                "lower_is_better, or neutral",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkCase:
    """Stable case identity; payloads remain owned by the panel adapter."""

    case_id: str
    panel: str
    split: str = "development"
    input_ref: str | None = None
    metadata: Mapping[str, PlainTree] = field(default_factory=dict[str, PlainTree])
    substrate_refs: tuple[str, ...] = ()
    provenance_refs: tuple[str, ...] = ()

    def __post_init__(
        self,
    ) -> (
        None
    ):  # pragma: no mutate[diagnostic-text] block -- Error wording is for people.
        if not self.case_id.strip() or not self.panel.strip() or not self.split.strip():
            raise ValueError("benchmark case id, panel, and split must not be empty")
        if any(
            not value.strip() for value in (*self.substrate_refs, *self.provenance_refs)
        ):
            raise ValueError("benchmark case source references must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class CaseSource:
    """One stable source of case identities and its declared denominator."""

    path: str
    id_field: str
    split: str
    expected_count: int
    protected: bool = False
    provenance_refs: tuple[str, ...] = ()
    selector: str | None = None
    metadata: Mapping[str, PlainTree] = field(default_factory=dict[str, PlainTree])

    def __post_init__(
        self,
    ) -> (
        None
    ):  # pragma: no mutate[diagnostic-text] block -- Error wording is for people.
        if not self.path.strip() or not self.id_field.strip() or not self.split.strip():
            raise ValueError("case source path, id_field, and split must not be empty")
        if self.expected_count < 0:
            raise ValueError("case source expected_count must not be negative")
        if any(not value.strip() for value in self.provenance_refs):
            raise ValueError("case source provenance references must not be empty")
        if self.selector is not None and not self.selector.strip():
            raise ValueError("case source selector must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class CaseManifest:
    """Versioned, domain-neutral declaration of case sources and denominators."""

    name: str
    benchmark: str
    revision: str
    sources: tuple[CaseSource, ...]
    granularity: str = "case"
    provenance_refs: tuple[str, ...] = ()

    def __post_init__(
        self,
    ) -> (
        None
    ):  # pragma: no mutate[diagnostic-text] block -- Error wording is for people.
        if (
            not self.name.strip()
            or not self.benchmark.strip()
            or not self.revision.strip()
        ):
            raise ValueError("case manifest identity and revision must not be empty")
        if not self.sources:
            raise ValueError("case manifest requires at least one source")
        if not self.granularity.strip():
            raise ValueError("case manifest granularity must not be empty")
        if any(not value.strip() for value in self.provenance_refs):
            raise ValueError("case manifest provenance references must not be empty")

    def expected_count(self, split: str | None = None) -> int:
        """Return total expected cases, optionally filtered to one split."""
        return sum(
            source.expected_count
            for source in self.sources
            if split is None or source.split == split
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class SuiteDefinition:
    """A named tier selecting panels and cases without changing their meaning."""

    name: str
    tier: str | None = None
    panels: tuple[str, ...] = ()
    cases: tuple[str, ...] = ()
    protected: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError(
                "benchmark suite name must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if self.tier is not None and self.tier not in {
            "smoke",
            "fast",
            "development",
            "validation",
            "holdout",
        }:
            raise ValueError(
                "unsupported benchmark suite tier",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if any(not value.strip() for value in (*self.panels, *self.cases)):
            raise ValueError(
                "benchmark suite references must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkSplit:
    """One named data split and its protection/materialization state."""

    name: str
    status: str = "ready"
    source: str | None = None
    suite: str | None = None
    protected: bool = False
    target: int | None = None

    def __post_init__(
        self,
    ) -> (
        None
    ):  # pragma: no mutate[diagnostic-text] block -- Error wording is for people.
        if not self.name.strip() or not self.status.strip():
            raise ValueError("benchmark split name and status must not be empty")
        if self.target is not None and self.target < 0:
            raise ValueError("benchmark split target must not be negative")

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this record to a JSON-safe dictionary.

        Returns:
          payload: The split's fields by name.

        """
        return from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])


@dataclass(frozen=True, slots=True, kw_only=True)
class PanelDefinition:
    """A reusable measurement surface over one research substrate."""

    name: str
    objective: str
    substrate: SubstrateReference | None = None
    cases: tuple[BenchmarkCase, ...] = ()
    case_manifests: tuple[str, ...] = ()
    executor: str | None = None
    evaluator: str | None = None
    acquisition: str | None = None
    metrics: tuple[MetricDefinition, ...] = ()
    suites: tuple[SuiteDefinition, ...] = ()
    resource_limits: Mapping[str, PlainTree] = field(
        default_factory=dict[str, PlainTree],
    )
    metadata: Mapping[str, PlainTree] = field(default_factory=dict[str, PlainTree])
    substrates: tuple[SubstrateReference, ...] = ()
    recipe: PanelRecipe | None = None
    provenance_refs: tuple[str, ...] = ()
    category: str | None = None
    selection: Mapping[str, PlainTree] = field(default_factory=dict[str, PlainTree])
    manifest_path: Path | None = field(default=None, compare=False, repr=False)

    def __post_init__(
        self,
    ) -> (
        None
    ):  # pragma: no mutate[diagnostic-text] block -- Error wording is for people.
        if not self.name.strip() or not self.objective.strip():
            raise ValueError("benchmark panel name and objective must not be empty")
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("benchmark panel case ids must be unique")
        if any(not manifest.strip() for manifest in self.case_manifests):
            raise ValueError(
                "benchmark panel case manifest references must not be empty",
            )
        if self.acquisition is not None and not self.acquisition.strip():
            raise ValueError("benchmark panel acquisition reference must not be empty")
        metric_names = [metric.name for metric in self.metrics]
        if len(metric_names) != len(set(metric_names)):
            raise ValueError("benchmark panel metric names must be unique")
        suite_names = [suite.name for suite in self.suites]
        if len(suite_names) != len(set(suite_names)):
            raise ValueError("benchmark panel suite names must be unique")
        substrate_names = [(item.owner, item.name) for item in self.substrates]
        if len(substrate_names) != len(set(substrate_names)):
            raise ValueError("benchmark panel substrate references must be unique")
        if any(not value.strip() for value in self.provenance_refs):
            raise ValueError("benchmark panel provenance references must not be empty")
        if self.category is not None and not self.category.strip():
            raise ValueError("benchmark panel category must not be empty")
        if any(not key.strip() for key in self.selection):
            raise ValueError("benchmark panel selection keys must not be empty")

    @property
    def identity(self) -> str:
        """Return the qualified identity used when categories share panel names."""
        return f"{self.category}/{self.name}" if self.category else self.name


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkDefinition:
    """A reusable fixed measurement suite, including holistic suites."""

    name: str
    objective: str
    components: tuple[BenchmarkComponent, ...]
    # These identify the Rekursiv system and holistic measurement program that
    # own this definition.  They are optional only while old prototypes are
    # being migrated; new canonical manifests should provide both.
    repo: str | None = None
    topic: str | None = None
    scorer: ScorerReference | None = None
    aggregation: str = "mean"
    source_locks: Mapping[str, str] = field(default_factory=dict[str, str])
    schema: str = "rekursiv.benchmark.v1"
    version: str | None = None
    status: str | None = None
    runner: str | None = None
    acquisition: str | None = None
    metadata: Mapping[str, PlainTree] = field(default_factory=dict[str, PlainTree])
    panels: tuple[PanelDefinition, ...] = ()
    suites: tuple[SuiteDefinition, ...] = ()
    categories: tuple[BenchmarkCategory, ...] = ()
    provenance: tuple[ProvenanceEntry, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.objective.strip():
            raise ValueError(
                "benchmark name and objective must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if (self.repo is None) != (self.topic is None):
            raise ValueError(
                "benchmark repo and topic must be declared together",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if (
            self.repo is not None
            and self.topic is not None
            and (not self.repo.strip() or not self.topic.strip())
        ):
            raise ValueError(
                "benchmark repo and topic must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if self.schema != "rekursiv.benchmark.v1":
            raise ValueError(f"unsupported benchmark schema: {self.schema}")
        if not self.components:
            raise ValueError(
                "benchmark requires at least one component",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        names = [component.name for component in self.components]
        if len(names) != len(set(names)):
            raise ValueError(
                "benchmark component names must be unique",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if not self.aggregation.strip():
            raise ValueError(
                "benchmark aggregation must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        panel_names = [panel.identity for panel in self.panels]
        if len(panel_names) != len(set(panel_names)):
            raise ValueError(
                "benchmark panel names must be unique",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        suite_names = [suite.name for suite in self.suites]
        if len(suite_names) != len(set(suite_names)):
            raise ValueError(
                "benchmark suite names must be unique",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        category_names = [category.name for category in self.categories]
        if len(category_names) != len(set(category_names)):
            raise ValueError(
                "benchmark category names must be unique",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        provenance_ids = [entry.id for entry in self.provenance]
        if len(provenance_ids) != len(set(provenance_ids)):
            raise ValueError(
                "benchmark provenance ids must be unique",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if self.provenance:
            known_provenance = set(provenance_ids)
            missing_refs = sorted(
                {
                    ref
                    for category in self.categories
                    for ref in category.provenance_refs
                    if ref not in known_provenance
                }
                | {
                    ref
                    for panel in self.panels
                    for ref in panel.provenance_refs
                    if ref not in known_provenance
                }
                | {
                    ref
                    for panel in self.panels
                    for substrate in panel.substrates
                    for ref in substrate.provenance_refs
                    if ref not in known_provenance
                }
                | {
                    ref
                    for panel in self.panels
                    for case in panel.cases
                    for ref in (*case.substrate_refs, *case.provenance_refs)
                    if ref not in known_provenance
                }
                | {
                    ref
                    for panel in self.panels
                    if panel.recipe is not None
                    for ref in panel.recipe.inputs
                    if ref not in known_provenance
                }
                | {
                    parent
                    for entry in self.provenance
                    for parent in entry.parents
                    if parent not in known_provenance
                },
            )
            if missing_refs:
                raise ValueError(
                    "benchmark references unknown provenance entries: "
                    + ", ".join(missing_refs),
                )


@dataclass(frozen=True, slots=True, kw_only=True)
class ScorerReference:
    """A named scorer owned by a benchmark or native repository."""

    owner: str
    name: str
    revision: str | None = None

    def __post_init__(
        self,
    ) -> (
        None
    ):  # pragma: no mutate[diagnostic-text] block -- Error wording is for people.
        if not self.owner.strip() or not self.name.strip():
            raise ValueError("scorer reference owner and name must not be empty")
        if self.revision is not None and not self.revision.strip():
            raise ValueError("scorer reference revision must not be empty")


__all__ = [
    "BenchmarkCase",
    "BenchmarkCategory",
    "BenchmarkComponent",
    "BenchmarkDefinition",
    "BenchmarkSplit",
    "CaseManifest",
    "CaseSource",
    "MetricDefinition",
    "PanelDefinition",
    "PanelRecipe",
    "ProvenanceEntry",
    "ScorerReference",
    "SubstrateReference",
    "SuiteDefinition",
]
