"""Load factual benchmark manifests into the resolved fact types."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from treekle import PlainTree, from_plain, json_loads

from evalarium.experimental.gabriel.benchmarks.core.manifest.facts import (
    CaseManifest,
    PanelDefinition,
    ProvenanceEntry,
    ResolvedBenchmark,
)


if TYPE_CHECKING:
    from pathlib import Path


type Manifest = Mapping[str, PlainTree]
"""A JSON manifest root."""


def load_benchmark(path: Path) -> ResolvedBenchmark:
    """Load a factual benchmark from ``topic.json``.

    Args:
      path: Benchmark topic path.

    Returns:
      benchmark: The resolved topic, with panels owned by its categories.

    """
    path = path.expanduser().resolve()
    payload = _prepare_benchmark(_read_mapping(path), path)
    benchmark = from_plain(payload, ResolvedBenchmark)
    _validate_benchmark(benchmark)
    return benchmark


def load_case_manifest(path: Path) -> CaseManifest:
    """Load a case manifest.

    Args:
      path: Case manifest path.

    Returns:
      manifest: The case sources and their declared denominators.

    """
    manifest = from_plain(_without_schema(_read_mapping(path)), CaseManifest)
    for source in manifest.sources:
        source.__post_init__()
    manifest.__post_init__()
    return manifest


def load_provenance_manifest(path: Path) -> tuple[ProvenanceEntry, ...]:
    """Load provenance entries from a facts file or a provenance list.

    Args:
      path: ``topic.json`` or a JSON provenance document.

    Returns:
      entries: The declared provenance records.

    """
    data = _without_schema(_read_mapping(path))
    raw = data.get("provenance", data.get("entries", ()))
    entries = from_plain(raw, tuple[ProvenanceEntry, ...])
    for entry in entries:
        entry.__post_init__()
    return entries


def _read_mapping(path: Path) -> dict[str, PlainTree]:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() != ".json":
        raise ValueError(f"unsupported non-JSON manifest: {path}")
    value = json_loads(path.read_bytes())
    if not isinstance(value, dict):
        raise TypeError(f"manifest root must be a mapping: {path}")
    return from_plain(value, dict[str, PlainTree])


def _prepare_benchmark(data: Manifest, path: Path) -> dict[str, PlainTree]:
    payload = _without_schema(data)
    if "panels" in payload:
        raise ValueError(
            "benchmark panels must be declared under categories",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    payload["categories"] = [
        _prepare_category(item, path)
        for item in _mapping_list(payload.get("categories", ()))
    ]
    return payload


def _prepare_category(value: PlainTree, path: Path) -> dict[str, PlainTree]:
    if not isinstance(value, dict):
        raise TypeError("benchmark category must be a mapping")
    category = _without_schema(value)
    name = category.get("name", "")
    category["panels"] = [
        _prepare_panel(item, str(name), path)
        for item in _mapping_list(category.get("panels", ()))
    ]
    return category


def _prepare_panel(value: PlainTree, category: str, path: Path) -> dict[str, PlainTree]:
    if not isinstance(value, dict):
        raise TypeError("benchmark panel must be a mapping")
    panel = _without_schema(value)
    category_value = panel.get("category")
    if category and (category_value is None or category_value == ""):
        panel["category"] = category
    panel_name = str(panel.get("name", ""))
    panel["cases"] = [
        _prepare_case(item, panel_name) for item in _case_list(panel.get("cases", ()))
    ]
    panel["manifest_path"] = str(path)
    return panel


def _prepare_case(value: PlainTree, panel: str) -> dict[str, PlainTree]:
    if isinstance(value, str):
        return {"case_id": value, "panel": panel}
    if not isinstance(value, dict):
        raise TypeError("benchmark case must be a mapping or a case id")
    case = _without_schema(value)
    panel_value = case.get("panel")
    if panel_value is None or panel_value == "":
        case["panel"] = panel
    return case


def _validate_benchmark(benchmark: ResolvedBenchmark) -> None:
    for entry in benchmark.provenance:
        entry.__post_init__()
    for category in benchmark.categories:
        for panel in category.panels:
            _validate_panel(panel)
        category.__post_init__()
    for suite in benchmark.suites:
        suite.__post_init__()
    if benchmark.scorer is not None:
        benchmark.scorer.__post_init__()
    benchmark.__post_init__()


def _validate_panel(panel: PanelDefinition) -> None:
    for substrate in panel.substrates:
        substrate.__post_init__()
    for case in panel.cases:
        case.__post_init__()
    if panel.recipe is not None:
        panel.recipe.__post_init__()
    panel.__post_init__()


def _without_schema(data: Manifest) -> dict[str, PlainTree]:
    return {key: value for key, value in data.items() if key != "schema"}


def _mapping_list(value: PlainTree) -> tuple[dict[str, PlainTree], ...]:
    if value in ((), [], None):
        return ()
    sequence: list[PlainTree] = []
    match value:
        case list() | tuple():
            sequence.extend(value)
        case _:
            raise TypeError("manifest list fields must be lists")
    items: list[dict[str, PlainTree]] = []
    for item in sequence:
        if not isinstance(item, dict):
            raise TypeError("manifest list entries must be mappings")
        items.append(item)
    return tuple(items)


def _case_list(value: PlainTree) -> tuple[PlainTree, ...]:
    if value in ((), [], None):
        return ()
    cases: list[PlainTree] = []
    match value:
        case list() | tuple():
            cases.extend(value)
        case _:
            raise TypeError("panel cases must be a list")
    return tuple(cases)


__all__ = [
    "Manifest",
    "load_benchmark",
    "load_case_manifest",
    "load_provenance_manifest",
]
