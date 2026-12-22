"""Load declarative benchmark, category, panel, case, and provenance manifests.

Each manifest shape is a private ``_*Spec`` dataclass read with treekle's
``from_plain``: an unknown key or a wrongly typed value raises ``ReadError`` (a
``ValueError``) naming its location, so no loader narrows by hand.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from treekle import ABSENT, Absent, MutablePlainTree, PlainTree, from_plain, json_loads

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
    SubstrateReference,
    SuiteDefinition,
)


if TYPE_CHECKING:
    from evalarium.experimental.gabriel.benchmarks.core.config.configs import (
        PanelSpec,
        TopicSpec,
    )


type Manifest = Mapping[str, PlainTree]
"""A manifest's root mapping, as JSON text or a ``facts.json`` section holds it."""


@dataclass(frozen=True, slots=True, kw_only=True)
class _ComponentSpec:
    name: str
    tasks: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class _CaseSpec:
    case_id: str | None = None
    id: str | None = None
    split: str = "development"
    input: str | None = None
    input_ref: str | None = None
    metadata: dict[str, PlainTree] = field(default_factory=dict[str, PlainTree])
    substrate_refs: tuple[str, ...] = ()
    provenance_refs: tuple[str, ...] = ()


def manifest_exists(path: Path) -> bool:
    """Return whether a manifest exists directly or in a consolidated facts file.

    Args:
      path: Manifest path, real or virtual (a ``facts.json`` section).

    Returns:
      exists: Whether ``read_manifest`` can read it.

    """
    return path.is_file() or _lookup_in_facts(path) is not None


def read_manifest(path: Path) -> tuple[Path, Manifest]:
    """Read a JSON manifest or a virtual manifest stored in ``facts.json``.

    Args:
      path: Manifest path, real or virtual.

    Returns:
      resolved: The resolved path.
      manifest: The manifest's root mapping.

    Raises:
      FileNotFoundError: If neither a file nor a ``facts.json`` section holds it.
      TypeError: If the manifest root is not a mapping.
      ValueError: If a real file is not JSON.

    """
    path = path.expanduser().resolve()
    if path.is_file():
        if path.suffix.lower() != ".json":
            raise ValueError(f"unsupported non-JSON manifest (PyYAML removed): {path}")
        value = json_loads(path.read_bytes())
        if isinstance(value, dict) and path.name == "facts.json":
            benchmark = value.get("benchmark")
            if isinstance(benchmark, dict):
                value = benchmark
    else:
        found = _lookup_in_facts(path)
        if found is None:
            raise FileNotFoundError(path)
        value = found
    if not isinstance(value, dict):
        raise TypeError(f"manifest root must be a mapping: {path}")
    return path, value


def load_benchmark(path: Path) -> BenchmarkDefinition:
    """Load a ``rekursiv.benchmark.v1`` manifest.

    Args:
      path: Benchmark manifest path.

    Returns:
      benchmark: The benchmark, its panels inline or from category manifests.

    Raises:
      ValueError: If the schema is not ``rekursiv.benchmark.v1``.

    """
    path, data = read_manifest(path)
    spec = from_plain(data, _BenchmarkSpec)
    if spec.schema != "rekursiv.benchmark.v1":
        raise ValueError(f"unsupported benchmark schema {spec.schema!r}: {path}")
    components = tuple(
        BenchmarkComponent(name=item.name, tasks=item.tasks) for item in spec.components
    ) or (BenchmarkComponent(name=spec.name, tasks=(spec.objective,)),)
    inline_panels = tuple(_panel_from_data(item, path) for item in spec.panels)
    categories = tuple(_category_from_data(item, path) for item in spec.categories)
    declared: dict[str, PlainTree | Absent] = {
        "source_lock": spec.source_lock,
        "source_manifest": spec.source_manifest,
        "source_manifests": spec.source_manifests,
        "provenance_manifest": spec.provenance_manifest,
        "generated_output": spec.generated_output,
        "smoke": spec.smoke,
    }
    metadata = {
        key: value for key, value in declared.items() if not isinstance(value, Absent)
    }
    provenance = (
        load_provenance_manifest(
            (path.parent / str(spec.provenance_manifest)).resolve(),
        )
        if spec.provenance_manifest
        else ()
    )
    return BenchmarkDefinition(
        name=spec.name,
        objective=spec.objective,
        components=components,
        repo=spec.repo,
        topic=spec.topic,
        aggregation=spec.aggregation,
        source_locks=spec.source_locks,
        version=spec.version,
        status=spec.status,
        runner=spec.runner,
        acquisition=spec.acquisition,
        metadata=metadata,
        panels=inline_panels
        or tuple(panel for category in categories for panel in category.panels),
        suites=_suites_from_data(spec.suites),
        categories=categories,
        provenance=provenance,
    )


def load_benchmark_from_topic(topic: TopicSpec) -> BenchmarkDefinition:
    """Materialize a Configgle topic composition from factual manifests.

    Configgle owns which categories and panels participate in a topic. The
    panel, category, and provenance facts remain treekle-loaded data, and every
    benchmark family composes and validates through this one adapter.

    Args:
      topic: The Configgle topic to materialize.

    Returns:
      benchmark: The composed benchmark.

    Raises:
      ValueError: If the topic, a category, or a panel is incomplete, or a
        configured name disagrees with its factual manifest. ``TopicSpec``
        already rejects an empty name or repo.

    """
    if not topic.categories:
        raise ValueError(f"benchmark topic {topic.name!r} declares no categories")
    categories: list[BenchmarkCategory] = []
    panels: list[PanelDefinition] = []
    for category in topic.categories:
        if category.manifest is None:
            raise ValueError(
                f"benchmark category {category.name!r} must declare a factual manifest",
            )
        factual_category = load_category_manifest(Path(category.manifest))
        if factual_category.name != category.name:
            raise ValueError(
                f"configured category {category.name!r} does not match factual "
                f"category {factual_category.name!r}",
            )
        selected = [
            _topic_panel(panel, category=category.name)
            for panel in category.panels
            if panel.enabled
        ]
        if not selected:
            raise ValueError(f"benchmark category {category.name!r} selects no panels")
        categories.append(
            BenchmarkCategory(
                name=category.name,
                objective=category.objective,
                panels=tuple(selected),
                provenance_refs=factual_category.provenance_refs,
                metadata=factual_category.metadata,
            ),
        )
        panels.extend(selected)
    provenance = (
        load_provenance_manifest(Path(topic.provenance_manifest))
        if topic.provenance_manifest is not None
        else ()
    )
    return BenchmarkDefinition(
        name=topic.name,
        objective=topic.objective,
        components=tuple(
            BenchmarkComponent(name=panel.identity, tasks=(panel.objective,))
            for panel in panels
        ),
        repo=topic.repo,
        topic=topic.name,
        version=topic.version,
        status=topic.status,
        acquisition=None if topic.acquisition is None else str(topic.acquisition),
        panels=tuple(panels),
        suites=tuple(
            SuiteDefinition(
                name=suite.name,
                tier=suite.tier,
                panels=suite.panels,
                protected=suite.protected,
            )
            for suite in topic.suites
        ),
        categories=tuple(categories),
        provenance=provenance,
    )


def load_provenance_manifest(path: Path) -> tuple[ProvenanceEntry, ...]:
    """Load a ``rekursiv.provenance.v1`` manifest.

    Args:
      path: Provenance manifest path.

    Returns:
      entries: Its entries; a mapping keys each entry by its ``id``.

    Raises:
      ValueError: If the schema is not ``rekursiv.provenance.v1``.

    """
    path, data = read_manifest(path)
    spec = from_plain(data, _ProvenanceSpec)
    if spec.schema != "rekursiv.provenance.v1":
        raise ValueError(f"unsupported provenance schema {spec.schema!r}: {path}")
    raw = (
        tuple({**value, "id": entry_id} for entry_id, value in spec.entries.items())
        if isinstance(spec.entries, dict)
        else spec.entries
    )
    return tuple(from_plain(value, ProvenanceEntry) for value in raw)


def load_panel_recipe(path: Path) -> PanelRecipe:
    """Load a ``rekursiv.panel_recipe.v1`` manifest.

    Args:
      path: Recipe manifest path.

    Returns:
      recipe: The panel's materialization recipe.

    Raises:
      ValueError: If the schema is not ``rekursiv.panel_recipe.v1``.

    """
    path, data = read_manifest(path)
    spec = from_plain(data, _RecipeSpec)
    if spec.schema != "rekursiv.panel_recipe.v1":
        raise ValueError(f"unsupported panel recipe schema {spec.schema!r}: {path}")
    return PanelRecipe(
        name=spec.name,
        inputs=spec.inputs,
        steps=spec.steps,
        output=spec.output,
    )


def load_panel_manifest(path: Path, *, category: str | None = None) -> PanelDefinition:
    """Load a ``rekursiv.benchmark_panel.v1`` manifest.

    Args:
      path: Panel manifest path.
      category: Category to file the panel under; the manifest's own otherwise.

    Returns:
      panel: The panel, remembering the manifest it came from.

    Raises:
      ValueError: If the schema is not ``rekursiv.benchmark_panel.v1``.

    """
    path, data = read_manifest(path)
    schema = data.get("schema")
    if schema != "rekursiv.benchmark_panel.v1":
        raise ValueError(f"unsupported panel schema {schema!r}: {path}")
    return _panel_from_data(data, path, category=category)


def load_category_manifest(path: Path) -> BenchmarkCategory:
    """Load a ``rekursiv.benchmark_category.v1`` manifest.

    Args:
      path: Category manifest path.

    Returns:
      category: The category with its panel manifests loaded.

    Raises:
      ValueError: If the schema is not ``rekursiv.benchmark_category.v1``.
      FileNotFoundError: If a listed panel manifest does not exist.

    """
    path, data = read_manifest(path)
    spec = from_plain(data, _CategoryManifestSpec)
    if spec.schema != "rekursiv.benchmark_category.v1":
        raise ValueError(f"unsupported category schema {spec.schema!r}: {path}")
    panels: list[PanelDefinition] = []
    for reference in spec.panels:
        panel_path = (path.parent / reference).resolve()
        if not manifest_exists(panel_path):
            raise FileNotFoundError(
                f"category panel manifest does not exist: {reference}",
            )
        panels.append(load_panel_manifest(panel_path, category=spec.name))
    metadata = dict(spec.metadata)
    if spec.provenance_manifest:
        metadata["provenance_manifest"] = spec.provenance_manifest
    return BenchmarkCategory(
        name=spec.name,
        objective=spec.objective,
        panels=tuple(panels),
        provenance_refs=spec.provenance_refs,
        metadata=metadata,
    )


def load_split_manifest(path: Path) -> tuple[BenchmarkSplit, ...]:
    """Load a ``rekursiv.benchmark_splits.v1`` manifest.

    Args:
      path: Split manifest path.

    Returns:
      splits: One split per entry, named by its key.

    Raises:
      ValueError: If the schema is not ``rekursiv.benchmark_splits.v1``.

    """
    path, data = read_manifest(path)
    spec = from_plain(data, _SplitsSpec)
    if spec.schema != "rekursiv.benchmark_splits.v1":
        raise ValueError(f"unsupported benchmark split schema {spec.schema!r}: {path}")
    return tuple(
        from_plain({**value, "name": name}, BenchmarkSplit)
        for name, value in spec.splits.items()
    )


def load_case_manifest(path: Path) -> CaseManifest:
    """Load a ``rekursiv.case_manifest.v1`` manifest.

    Args:
      path: Case manifest path.

    Returns:
      manifest: The case sources and their declared denominators.

    Raises:
      ValueError: If the schema is not ``rekursiv.case_manifest.v1``.

    """
    path, data = read_manifest(path)
    spec = from_plain(data, _CaseManifestSpec)
    if spec.schema != "rekursiv.case_manifest.v1":
        raise ValueError(f"unsupported case manifest schema {spec.schema!r}: {path}")
    return CaseManifest(
        name=spec.name,
        benchmark=spec.benchmark,
        revision=spec.revision,
        sources=spec.sources,
        granularity=spec.granularity,
        provenance_refs=spec.provenance_refs,
    )


def _topic_panel(panel: PanelSpec, *, category: str) -> PanelDefinition:
    if panel.manifest is None:
        raise ValueError(
            f"benchmark panel {category}/{panel.name} must declare a factual manifest",
        )
    factual = load_panel_manifest(Path(panel.manifest), category=category)
    if factual.name != panel.name:
        raise ValueError(
            f"configured panel {panel.name!r} does not match factual "
            f"panel {factual.name!r}",
        )
    return factual


def _panel_from_data(
    value: Manifest,
    path: Path,
    *,
    category: str | None = None,
) -> PanelDefinition:
    if "manifest" in value:
        reference = from_plain(value, _ReferenceSpec)
        manifest = (path.parent / reference.manifest).resolve()
        if not manifest_exists(manifest):
            raise FileNotFoundError(
                f"benchmark panel manifest does not exist: {manifest}",
            )
        return load_panel_manifest(manifest, category=category)
    spec = from_plain(value, _PanelSpec)
    substrates = spec.substrates or (
        () if spec.substrate is None else (spec.substrate,)
    )
    recipe = (
        load_panel_recipe((path.parent / spec.recipe).resolve())
        if isinstance(spec.recipe, str)
        else spec.recipe
    )
    return PanelDefinition(
        name=spec.name,
        objective=spec.objective,
        substrate=spec.substrate,
        cases=tuple(_case_from_spec(item, spec.name, path) for item in spec.cases),
        case_manifests=spec.case_manifests,
        executor=spec.executor,
        evaluator=spec.evaluator,
        acquisition=spec.acquisition,
        metrics=tuple(
            MetricDefinition(name=item) if isinstance(item, str) else item
            for item in spec.metrics
        ),
        suites=_suites_from_data(spec.suites),
        resource_limits=spec.resource_limits,
        metadata=spec.metadata,
        substrates=substrates,
        recipe=recipe,
        provenance_refs=spec.provenance_refs,
        category=category if category is not None else spec.category,
        selection=spec.selection,
        manifest_path=path,
    )


def _category_from_data(value: Manifest, path: Path) -> BenchmarkCategory:
    if "manifest" in value:
        reference = from_plain(value, _ReferenceSpec)
        manifest = (path.parent / reference.manifest).resolve()
        if not manifest_exists(manifest):
            raise FileNotFoundError(
                f"benchmark category manifest does not exist: {manifest}",
            )
        return load_category_manifest(manifest)
    spec = from_plain(value, _CategorySpec)
    return BenchmarkCategory(
        name=spec.name,
        objective=spec.objective,
        panels=tuple(
            _panel_from_data(item, path, category=spec.name) for item in spec.panels
        ),
        provenance_refs=spec.provenance_refs,
        metadata=spec.metadata,
    )


def _case_from_spec(value: str | _CaseSpec, panel: str, path: Path) -> BenchmarkCase:
    if isinstance(value, str):
        return BenchmarkCase(case_id=value, panel=panel)
    case_id = value.case_id if value.case_id is not None else value.id
    if case_id is None or not case_id.strip():
        raise ValueError(f"benchmark case requires a non-empty case_id: {path}")
    return BenchmarkCase(
        case_id=case_id,
        panel=panel,
        split=value.split,
        input_ref=value.input_ref if value.input_ref is not None else value.input,
        metadata=value.metadata,
        substrate_refs=value.substrate_refs,
        provenance_refs=value.provenance_refs,
    )


# A suite list holds full entries. A mapping keys each by name, and its value is
# either the entry's other fields or, as shorthand, its case list.
def _suites_from_data(
    value: Mapping[str, PlainTree] | tuple[Mapping[str, PlainTree], ...],
) -> tuple[SuiteDefinition, ...]:
    """Return the suites a benchmark or panel manifest declares."""
    entries = (
        tuple(
            {**item, "name": name}
            if isinstance(item, dict)
            else {"name": name, "cases": item}
            for name, item in value.items()
        )
        if isinstance(value, Mapping)
        else value
    )
    return tuple(
        SuiteDefinition(
            name=spec.name,
            tier=spec.tier,
            panels=spec.panels,
            cases=spec.cases,
            protected=spec.protected,
        )
        for spec in (from_plain(entry, _SuiteSpec) for entry in entries)
    )


def _lookup_in_facts(path: Path) -> Manifest | None:
    """Resolve a consolidated manifest path from the nearest ``facts.json``."""
    for parent in (path.parent, *path.parents):
        facts_path = parent / "facts.json"
        if not facts_path.is_file():
            continue
        facts = json_loads(facts_path.read_bytes(), dict[str, MutablePlainTree])
        return _facts_section(
            facts,
            relative=path.relative_to(parent).as_posix(),
            path=path,
        )
    return None


def _facts_section(
    facts: Mapping[str, MutablePlainTree],
    *,
    relative: str,
    path: Path,
) -> Manifest | None:
    """Return the ``facts.json`` entry a virtual manifest path names, if any."""
    sections = {
        name: value
        for name, value in facts.items()
        if isinstance(value, dict)
        and name
        in {
            "benchmark",
            "acquisition",
            "provenance",
            "categories",
            "panels",
            "acquisitions",
            "files",
        }
    }
    if relative == "benchmark.yaml" and "benchmark" in sections:
        return sections["benchmark"]
    if relative == "acquisition.json":
        root = sections.get("acquisition") or _entry(
            sections.get("acquisitions"),
            "_root",
        )
        if root is not None:
            return root
    if relative == "provenance.yaml" and "provenance" in sections:
        provenance = sections["provenance"]
        return _entry(provenance, "_root") or provenance
    expected = {
        "category.yaml": "categories",
        "panel.yaml": "panels",
        "acquisition.yaml": "acquisitions",
        "provenance.yaml": "provenance",
    }.get(path.name)
    for section in ("categories", "panels", "acquisitions", "provenance", "files"):
        mapping = sections.get(section)
        found = _entry(mapping, relative)
        if found is None and section == expected:
            found = _entry(mapping, path.parent.name)
        if found is not None:
            return found
    return None


def _entry(mapping: Mapping[str, MutablePlainTree] | None, key: str) -> Manifest | None:
    value = None if mapping is None else mapping.get(key)
    return value if isinstance(value, dict) else None


__all__ = [
    "Manifest",
    "load_benchmark",
    "load_benchmark_from_topic",
    "load_case_manifest",
    "load_category_manifest",
    "load_panel_manifest",
    "load_panel_recipe",
    "load_provenance_manifest",
    "load_split_manifest",
    "manifest_exists",
    "read_manifest",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class _BenchmarkSpec:
    schema: str
    name: str
    objective: str
    repo: str | None = None
    topic: str | None = None
    version: str | None = None
    status: str | None = None
    runner: str | None = None
    acquisition: str | None = None
    source_locks: dict[str, str] = field(default_factory=dict[str, str])
    components: tuple[_ComponentSpec, ...] = ()
    panels: tuple[dict[str, PlainTree], ...] = ()
    categories: tuple[dict[str, PlainTree], ...] = ()
    suites: dict[str, PlainTree] | tuple[dict[str, PlainTree], ...] = ()
    scorer: dict[str, PlainTree] | None = None
    aggregation: str = "mean"
    # Kept verbatim in ``metadata`` when present; absent ones are left out.
    source_lock: PlainTree | Absent = ABSENT
    source_manifest: PlainTree | Absent = ABSENT
    source_manifests: PlainTree | Absent = ABSENT
    provenance_manifest: str | Absent = ABSENT
    generated_output: PlainTree | Absent = ABSENT
    smoke: PlainTree | Absent = ABSENT


@dataclass(frozen=True, slots=True, kw_only=True)
class _ReferenceSpec:
    """A ``{"manifest": path}`` entry pointing at another manifest file."""

    manifest: str


@dataclass(frozen=True, slots=True, kw_only=True)
class _PanelSpec:
    name: str
    objective: str
    schema: str | None = None
    category: str = ""
    substrate: SubstrateReference | None = None
    substrates: tuple[SubstrateReference, ...] = ()
    cases: tuple[str | _CaseSpec, ...] = ()
    case_manifests: tuple[str, ...] = ()
    executor: str | None = None
    evaluator: str | None = None
    acquisition: str | None = None
    recipe: str | PanelRecipe | None = None
    provenance_refs: tuple[str, ...] = ()
    metrics: tuple[str | MetricDefinition, ...] = ()
    suites: dict[str, PlainTree] | tuple[dict[str, PlainTree], ...] = ()
    resource_limits: dict[str, PlainTree] = field(default_factory=dict[str, PlainTree])
    metadata: dict[str, PlainTree] = field(default_factory=dict[str, PlainTree])
    selection: dict[str, PlainTree] = field(default_factory=dict[str, PlainTree])


@dataclass(frozen=True, slots=True, kw_only=True)
class _CategorySpec:
    name: str
    objective: str
    panels: tuple[dict[str, PlainTree], ...] = ()
    provenance_refs: tuple[str, ...] = ()
    metadata: dict[str, PlainTree] = field(default_factory=dict[str, PlainTree])


@dataclass(frozen=True, slots=True, kw_only=True)
class _CategoryManifestSpec:
    schema: str
    name: str
    objective: str
    panels: tuple[str, ...] = ()
    provenance_refs: tuple[str, ...] = ()
    provenance_manifest: str = ""
    metadata: dict[str, PlainTree] = field(default_factory=dict[str, PlainTree])


@dataclass(frozen=True, slots=True, kw_only=True)
class _SuiteSpec:
    name: str
    tier: str | None = None
    panels: tuple[str, ...] = ()
    cases: tuple[str, ...] = ()
    protected: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class _ProvenanceSpec:
    schema: str
    entries: tuple[dict[str, PlainTree], ...] | dict[str, dict[str, PlainTree]] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class _RecipeSpec:
    schema: str
    name: str
    inputs: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    output: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class _SplitsSpec:
    schema: str
    splits: dict[str, dict[str, PlainTree]] = field(
        default_factory=dict[str, dict[str, PlainTree]],
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _CaseManifestSpec:
    schema: str
    name: str
    benchmark: str
    revision: str
    sources: tuple[CaseSource, ...] = ()
    granularity: str = "case"
    provenance_refs: tuple[str, ...] = ()
