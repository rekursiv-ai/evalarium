"""Load declarative benchmark, category, panel, case, and provenance manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json

from treekle import from_plain

from evalarium.benchmarks.core.definitions.benchmark import (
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


def _lookup_in_facts(path: Path) -> dict[str, Any] | None:
    """Resolve a consolidated manifest path from an ancestor ``facts.json``."""
    for parent in (path.parent, *path.parents):
        facts_path = parent / "facts.json"
        if not facts_path.is_file():
            continue
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
        if not isinstance(facts, dict):
            continue
        rel = path.relative_to(parent).as_posix()
        if rel in {"benchmark.yaml", "facts.json"} and isinstance(
            facts.get("benchmark"),
            dict,
        ):
            return facts["benchmark"]
        if rel == "acquisition.json":
            acq = facts.get("acquisition") or facts.get("acquisitions", {}).get("_root")
            if isinstance(acq, dict):
                return acq
        if rel == "provenance.yaml":
            prov = facts.get("provenance")
            if isinstance(prov, dict):
                return (
                    prov.get("_root") if isinstance(prov.get("_root"), dict) else prov
                )
        expected_section = {
            "category.yaml": "categories",
            "panel.yaml": "panels",
            "acquisition.yaml": "acquisitions",
            "provenance.yaml": "provenance",
        }.get(path.name)
        for section in ("categories", "panels", "acquisitions", "provenance", "files"):
            mapping = facts.get(section)
            if not isinstance(mapping, dict):
                continue
            if rel in mapping and isinstance(mapping[rel], dict):
                return mapping[rel]
            if (
                section == expected_section
                and path.parent.name in mapping
                and isinstance(mapping[path.parent.name], dict)
            ):
                return mapping[path.parent.name]
        break
    return None


def _manifest_exists(path: Path) -> bool:
    return path.is_file() or _lookup_in_facts(path) is not None


def manifest_exists(path: Path) -> bool:
    """Return whether a manifest exists directly or in a consolidated facts file."""
    return _manifest_exists(path)


def _read(path: Path) -> tuple[Path, dict[str, Any]]:
    path = path.expanduser().resolve()
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8")) or {}
        if (
            isinstance(value, dict)
            and path.name == "facts.json"
            and isinstance(value.get("benchmark"), dict)
        ):
            value = value["benchmark"]
    elif path.is_file():
        raise ValueError(f"unsupported non-JSON manifest (PyYAML removed): {path}")
    else:
        found = _lookup_in_facts(path)
        if found is None:
            raise FileNotFoundError(path)
        value = found
    if not isinstance(value, dict):
        raise TypeError(f"manifest root must be a mapping: {path}")
    return path, value


def read_manifest(path: Path) -> tuple[Path, dict[str, Any]]:
    """Read a JSON manifest or a virtual manifest stored in ``facts.json``."""
    return _read(path)


def _reject_unknown(
    data: dict[str, Any],
    allowed: set[str],
    kind: str,
    path: Path,
) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unknown {kind} fields in {path}: {', '.join(unknown)}")


def load_benchmark(path: Path) -> BenchmarkDefinition:
    """Load benchmark."""
    path, data = _read(path)
    _reject_unknown(
        data,
        {
            "schema",
            "name",
            "repo",
            "topic",
            "version",
            "status",
            "objective",
            "runner",
            "acquisition",
            "source_lock",
            "source_locks",
            "source_manifest",
            "source_manifests",
            "generated_output",
            "smoke",
            "components",
            "panels",
            "suites",
            "categories",
            "provenance_manifest",
            "scorer",
            "aggregation",
        },
        "benchmark",
        path,
    )
    if data.get("schema") != "rekursiv.benchmark.v1":
        raise ValueError(f"unsupported benchmark schema {data.get('schema')!r}: {path}")
    components = tuple(
        BenchmarkComponent(
            name=str(item["name"]),
            tasks=tuple(str(task) for task in item.get("tasks", [])),
        )
        for item in data.get("components", [])
    )
    if not components:
        components = (
            BenchmarkComponent(
                name=str(data["name"]),
                tasks=(str(data.get("objective", data["name"])),),
            ),
        )
    legacy_panels = tuple(
        _panel_from_data(item, path) for item in data.get("panels", [])
    )
    categories = tuple(
        _category_from_data(item, path) for item in data.get("categories", [])
    )
    source_locks = data.get("source_locks", {})
    if not isinstance(source_locks, dict):
        raise ValueError(f"benchmark source_locks must be a mapping: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    metadata = {
        key: data[key]
        for key in (
            "source_lock",
            "source_manifest",
            "source_manifests",
            "provenance_manifest",
            "generated_output",
            "smoke",
        )
        if key in data
    }
    provenance_ref = data.get("provenance_manifest")
    provenance = (
        load_provenance_manifest((path.parent / str(provenance_ref)).resolve())
        if provenance_ref
        else ()
    )
    return BenchmarkDefinition(
        name=str(data["name"]),
        objective=str(data["objective"]),
        components=components,
        repo=data.get("repo"),
        topic=data.get("topic"),
        aggregation=str(data.get("aggregation", "mean")),
        source_locks=source_locks,
        schema=str(data["schema"]),
        version=data.get("version"),
        status=data.get("status"),
        runner=data.get("runner"),
        acquisition=data.get("acquisition"),
        metadata=metadata,
        panels=legacy_panels
        or tuple(panel for category in categories for panel in category.panels),
        suites=_suites_from_data(data.get("suites", {}), path),
        categories=categories,
        provenance=provenance,
    )


def load_benchmark_from_topic(topic: Any) -> BenchmarkDefinition:
    """Materialize a Configgle topic composition from factual manifests.

    Configgle owns which categories and panels participate in a topic. The
    panel/category/provenance facts remain Treekle-loaded data. This adapter is
    generic: benchmark families provide Configgle topic objects, while core
    performs the same composition and validation for every family.
    """
    if not getattr(topic, "name", "").strip() or not getattr(topic, "repo", "").strip():
        raise ValueError("benchmark topic must declare name and repo")
    raw_categories = tuple(getattr(topic, "categories", ()))
    if not raw_categories:
        raise ValueError(f"benchmark topic {topic.name!r} declares no categories")

    categories: list[BenchmarkCategory] = []
    panels: list[PanelDefinition] = []
    for category in raw_categories:
        category_manifest = getattr(category, "manifest", None)
        if category_manifest is None:
            raise ValueError(
                f"benchmark category {category.name!r} must declare a factual manifest",
            )
        factual_category = load_category_manifest(Path(category_manifest))
        if factual_category.name != category.name:
            raise ValueError(
                f"configured category {category.name!r} does not match factual "
                f"category {factual_category.name!r}",
            )
        configured_panels = tuple(getattr(category, "panels", ()))
        selected: list[PanelDefinition] = []
        for panel in configured_panels:
            if not getattr(panel, "enabled", True):
                continue
            panel_manifest = getattr(panel, "manifest", None)
            if panel_manifest is None:
                raise ValueError(
                    f"benchmark panel {category.name}/{panel.name!s} must declare "
                    "a factual manifest",
                )
            factual_panel = load_panel_manifest(
                Path(panel_manifest),
                category=category.name,
            )
            if factual_panel.name != panel.name:
                raise ValueError(
                    f"configured panel {panel.name!r} does not match factual "
                    f"panel {factual_panel.name!r}",
                )
            selected.append(factual_panel)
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

    provenance_manifest = getattr(topic, "provenance_manifest", None)
    provenance = (
        load_provenance_manifest(Path(provenance_manifest))
        if provenance_manifest is not None
        else ()
    )
    components = tuple(
        BenchmarkComponent(name=panel.identity, tasks=(panel.objective,))
        for panel in panels
    )
    suites = tuple(
        SuiteDefinition(
            name=suite.name,
            tier=suite.tier,
            panels=suite.panels,
            protected=suite.protected,
        )
        for suite in getattr(topic, "suites", ())
    )
    acquisition = getattr(topic, "acquisition", None)
    return BenchmarkDefinition(
        name=topic.name,
        objective=topic.objective,
        components=components,
        repo=topic.repo,
        topic=topic.name,
        version=getattr(topic, "version", None),
        status=getattr(topic, "status", None),
        acquisition=str(acquisition) if acquisition is not None else None,
        panels=tuple(panels),
        suites=suites,
        categories=tuple(categories),
        provenance=provenance,
    )


def load_provenance_manifest(path: Path) -> tuple[ProvenanceEntry, ...]:
    """Load provenance manifest."""
    path, data = _read(path)
    if data.get("schema") != "rekursiv.provenance.v1":
        raise ValueError(
            f"unsupported provenance schema {data.get('schema')!r}: {path}",
        )
    raw = data.get("entries", [])
    if isinstance(raw, dict):
        raw = [dict(value, id=entry_id) for entry_id, value in raw.items()]
    if not isinstance(raw, list):
        raise ValueError(f"provenance entries must be a list or mapping: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    entries = []
    for value in raw:
        if not isinstance(value, dict):
            raise ValueError(f"provenance entries must be mappings: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
        _reject_unknown(
            value,
            {
                "id",
                "kind",
                "name",
                "uri",
                "revision",
                "license",
                "digest",
                "parents",
                "generator",
                "transformation",
                "status",
                "metadata",
            },
            "provenance entry",
            path,
        )
        parents, metadata = value.get("parents", []), value.get("metadata", {})
        if not isinstance(parents, list) or not isinstance(metadata, dict):
            raise ValueError(  # noqa: TRY004 -- existing manifest ValueError contract
                f"provenance parents must be a list and metadata a mapping: {path}",
            )
        entry = from_plain(value, ProvenanceEntry, allow_imports=False)
        entry.__post_init__()
        entries.append(entry)
    return tuple(entries)


def load_panel_recipe(path: Path) -> PanelRecipe:
    """Load panel recipe."""
    path, data = _read(path)
    if data.get("schema") != "rekursiv.panel_recipe.v1":
        raise ValueError(
            f"unsupported panel recipe schema {data.get('schema')!r}: {path}",
        )
    _reject_unknown(
        data,
        {"schema", "name", "inputs", "steps", "output"},
        "panel recipe",
        path,
    )
    inputs, steps = data.get("inputs", []), data.get("steps", [])
    if not isinstance(inputs, list) or not isinstance(steps, list):
        raise ValueError(f"panel recipe inputs and steps must be lists: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    return from_plain(
        {key: value for key, value in data.items() if key != "schema"},
        PanelRecipe,
        allow_imports=False,
    )


def load_panel_manifest(path: Path, *, category: str | None = None) -> PanelDefinition:
    """Load panel manifest."""
    path, data = _read(path)
    if data.get("schema") != "rekursiv.benchmark_panel.v1":
        raise ValueError(f"unsupported panel schema {data.get('schema')!r}: {path}")
    return _panel_from_data(
        data,
        path,
        category=category or data.get("category"),
        manifest_path=path,
    )


def load_category_manifest(path: Path) -> BenchmarkCategory:
    """Load category manifest."""
    path, data = _read(path)
    if data.get("schema") != "rekursiv.benchmark_category.v1":
        raise ValueError(f"unsupported category schema {data.get('schema')!r}: {path}")
    _reject_unknown(
        data,
        {
            "schema",
            "name",
            "objective",
            "panels",
            "provenance_refs",
            "provenance_manifest",
            "metadata",
        },
        "benchmark category",
        path,
    )
    raw_panels = data.get("panels", [])
    if not isinstance(raw_panels, list):
        raise ValueError(f"category panels must be a list: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    panels = []
    for item in raw_panels:
        panel_path = (
            (path.parent / str(item)).resolve() if isinstance(item, str) else None
        )
        if panel_path is None or not _manifest_exists(panel_path):
            raise FileNotFoundError(f"category panel manifest does not exist: {item}")
        panels.append(load_panel_manifest(panel_path, category=str(data["name"])))
    refs, metadata = data.get("provenance_refs", []), data.get("metadata", {})
    if not isinstance(refs, list) or not isinstance(metadata, dict):
        raise ValueError(  # noqa: TRY004 -- existing manifest ValueError contract
            f"category provenance_refs must be a list and metadata a mapping: {path}",
        )
    if data.get("provenance_manifest"):
        metadata = {**metadata, "provenance_manifest": str(data["provenance_manifest"])}
    return BenchmarkCategory(
        name=str(data["name"]),
        objective=str(data["objective"]),
        panels=tuple(panels),
        provenance_refs=tuple(map(str, refs)),
        metadata=metadata,
    )


def load_split_manifest(path: Path) -> tuple[BenchmarkSplit, ...]:
    """Load split manifest."""
    path, data = _read(path)
    if data.get("schema") != "rekursiv.benchmark_splits.v1":
        raise ValueError(
            f"unsupported benchmark split schema {data.get('schema')!r}: {path}",
        )
    raw = data.get("splits", {})
    if not isinstance(raw, dict):
        raise ValueError(f"benchmark split manifest splits must be a mapping: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    result = []
    for name, value in raw.items():
        if not isinstance(value, dict):
            raise ValueError(f"benchmark split entries must be mappings: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
        result.append(
            from_plain({"name": name, **value}, BenchmarkSplit, allow_imports=False),
        )
    return tuple(result)


def load_case_manifest(path: Path) -> CaseManifest:
    """Load case manifest."""
    path, data = _read(path)
    if data.get("schema") != "rekursiv.case_manifest.v1":
        raise ValueError(
            f"unsupported case manifest schema {data.get('schema')!r}: {path}",
        )
    raw = data.get("sources", [])
    if not isinstance(raw, list):
        raise ValueError(f"case manifest sources must be a list: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    sources = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"case manifest source entries must be mappings: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
        refs = item.get("provenance_refs", [])
        if not isinstance(refs, list):
            raise ValueError(f"case source provenance_refs must be a list: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
        sources.append(from_plain(item, CaseSource, allow_imports=False))
    refs = data.get("provenance_refs", [])
    if not isinstance(refs, list):
        raise ValueError(f"case manifest provenance_refs must be a list: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    cleaned = {key: value for key, value in data.items() if key != "schema"}
    cleaned["sources"] = sources
    return from_plain(cleaned, CaseManifest, allow_imports=False)


def _panel_from_data(
    value: object,
    path: Path,
    *,
    category: str | None = None,
    manifest_path: Path | None = None,
) -> PanelDefinition:
    if not isinstance(value, dict):
        raise ValueError(f"benchmark panels must be mappings: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    if "manifest" in value:
        manifest = (path.parent / str(value["manifest"])).resolve()
        if not _manifest_exists(manifest):
            raise FileNotFoundError(
                f"benchmark panel manifest does not exist: {manifest}",
            )
        return load_panel_manifest(manifest, category=category)
    _reject_unknown(
        value,
        {
            "schema",
            "category",
            "name",
            "objective",
            "substrate",
            "cases",
            "case_manifests",
            "executor",
            "evaluator",
            "acquisition",
            "substrates",
            "recipe",
            "provenance_refs",
            "metrics",
            "suites",
            "resource_limits",
            "metadata",
            "selection",
        },
        "benchmark panel",
        path,
    )
    substrate = (
        _substrate_from_data(value["substrate"], path)
        if value.get("substrate") is not None
        else None
    )
    raw_substrates = value.get("substrates", [])
    if not isinstance(raw_substrates, list):
        raise ValueError(f"benchmark panel substrates must be a list: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    substrates = tuple(_substrate_from_data(item, path) for item in raw_substrates)
    if substrate is not None and not substrates:
        substrates = (substrate,)
    raw_cases, raw_metrics = value.get("cases", []), value.get("metrics", [])
    if not isinstance(raw_cases, list) or not isinstance(raw_metrics, list):
        raise ValueError(f"benchmark panel cases and metrics must be lists: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    raw_manifests = value.get("case_manifests", [])
    if not isinstance(raw_manifests, list) or any(
        not isinstance(item, str) or not item.strip() for item in raw_manifests
    ):
        raise ValueError(
            f"benchmark panel case_manifests must be a list of non-empty paths: {path}",
        )
    recipe_value = value.get("recipe")
    if isinstance(recipe_value, str):
        recipe = load_panel_recipe((path.parent / recipe_value).resolve())
    elif isinstance(recipe_value, dict):
        recipe = PanelRecipe(
            name=str(recipe_value["name"]),
            inputs=tuple(map(str, recipe_value.get("inputs", []))),
            steps=tuple(map(str, recipe_value.get("steps", []))),
            output=recipe_value.get("output"),
        )
    elif recipe_value is None:
        recipe = None
    else:
        raise ValueError(f"benchmark panel recipe must be a path or mapping: {path}")
    refs, selection = value.get("provenance_refs", []), value.get("selection", {})
    if not isinstance(refs, list) or not isinstance(selection, dict):
        raise ValueError(  # noqa: TRY004 -- existing manifest ValueError contract
            f"benchmark panel provenance_refs must be a list and selection a mapping: {path}",
        )
    resolved_category = category
    if resolved_category is None and value.get("category") is not None:
        resolved_category = str(value["category"])
    return PanelDefinition(
        name=str(value["name"]),
        objective=str(value["objective"]),
        substrate=substrate,
        cases=tuple(
            _case_from_data(item, str(value.get("name", "")), path)
            for item in raw_cases
        ),
        case_manifests=tuple(raw_manifests),
        executor=value.get("executor"),
        evaluator=value.get("evaluator"),
        acquisition=value.get("acquisition"),
        metrics=tuple(_metric_from_data(item, path) for item in raw_metrics),
        suites=_suites_from_data(value.get("suites", {}), path),
        resource_limits=dict(value.get("resource_limits", {})),
        metadata=dict(value.get("metadata", {})),
        substrates=substrates,
        recipe=recipe,
        provenance_refs=tuple(map(str, refs)),
        category=resolved_category,
        selection=dict(selection),
        manifest_path=manifest_path or path,
    )


def _substrate_from_data(value: object, path: Path) -> SubstrateReference:
    if not isinstance(value, dict):
        raise ValueError(f"benchmark panel substrates must contain mappings: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    _reject_unknown(
        value,
        {"owner", "name", "revision", "kind", "provenance_refs"},
        "panel substrate",
        path,
    )
    return from_plain(value, SubstrateReference, allow_imports=False)


def _category_from_data(value: object, path: Path) -> BenchmarkCategory:
    if not isinstance(value, dict):
        raise ValueError(f"benchmark categories must be mappings: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    if "manifest" in value:
        manifest = (path.parent / str(value["manifest"])).resolve()
        if not _manifest_exists(manifest):
            raise FileNotFoundError(
                f"benchmark category manifest does not exist: {manifest}",
            )
        return load_category_manifest(manifest)
    _reject_unknown(
        value,
        {"name", "objective", "panels", "provenance_refs", "metadata", "manifest"},
        "benchmark category",
        path,
    )
    raw, refs, metadata = (
        value.get("panels", []),
        value.get("provenance_refs", []),
        value.get("metadata", {}),
    )
    if (
        not isinstance(raw, list)
        or not isinstance(refs, list)
        or not isinstance(metadata, dict)
    ):
        raise ValueError(  # noqa: TRY004 -- existing manifest ValueError contract
            f"benchmark category panels, provenance_refs, and metadata have invalid types: {path}",
        )
    return BenchmarkCategory(
        name=str(value["name"]),
        objective=str(value["objective"]),
        panels=tuple(
            _panel_from_data(item, path, category=str(value["name"])) for item in raw
        ),
        provenance_refs=tuple(map(str, refs)),
        metadata=metadata,
    )


def _case_from_data(value: object, panel: str, path: Path) -> BenchmarkCase:
    if isinstance(value, str):
        return BenchmarkCase(case_id=value, panel=panel)
    if not isinstance(value, dict):
        raise ValueError(  # noqa: TRY004 -- existing manifest ValueError contract
            f"benchmark panel cases must contain strings or mappings: {path}",
        )
    _reject_unknown(
        value,
        {
            "case_id",
            "id",
            "split",
            "input",
            "input_ref",
            "metadata",
            "substrate_refs",
            "provenance_refs",
        },
        "benchmark case",
        path,
    )
    case_id = value.get("case_id", value.get("id"))
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError(f"benchmark case requires a non-empty case_id: {path}")
    return BenchmarkCase(
        case_id=case_id,
        panel=panel,
        split=str(value.get("split", "development")),
        input_ref=value.get("input_ref", value.get("input")),
        metadata=dict(value.get("metadata", {})),
        substrate_refs=tuple(map(str, value.get("substrate_refs", []))),
        provenance_refs=tuple(map(str, value.get("provenance_refs", []))),
    )


def _metric_from_data(value: object, path: Path) -> MetricDefinition:
    if isinstance(value, str):
        return MetricDefinition(name=value)
    if not isinstance(value, dict):
        raise ValueError(  # noqa: TRY004 -- existing manifest ValueError contract
            f"benchmark panel metrics must contain strings or mappings: {path}",
        )
    _reject_unknown(value, {"name", "direction", "required"}, "benchmark metric", path)
    return from_plain(value, MetricDefinition, allow_imports=False)


def _suites_from_data(value: object, path: Path) -> tuple[SuiteDefinition, ...]:
    if value in (None, {}):
        return ()
    if isinstance(value, list):
        raw = value
    elif isinstance(value, dict):
        raw = [
            dict(item, name=name)
            if isinstance(item, dict)
            else {"name": name, "cases": item}
            for name, item in value.items()
        ]
    else:
        raise ValueError(f"benchmark suites must be a mapping or list: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
    result = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"benchmark suite entries must be mappings: {path}")  # noqa: TRY004 -- existing manifest ValueError contract
        _reject_unknown(
            item,
            {"name", "tier", "panels", "cases", "protected"},
            "benchmark suite",
            path,
        )
        result.append(from_plain(item, SuiteDefinition, allow_imports=False))
    return tuple(result)


__all__ = [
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
