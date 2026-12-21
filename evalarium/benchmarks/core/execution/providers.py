"""Reusable case providers for factual benchmark manifests."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import json

from configgle import Fig
from treekle import from_plain

from evalarium.benchmarks.core.definitions import load_case_manifest
from evalarium.benchmarks.core.definitions.benchmark import (
    BenchmarkCase,
    PanelDefinition,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


class ManifestCaseProvider:
    """Materialize stable case identities from a panel's Treekle manifest.

    The provider deliberately returns identity and provenance metadata only.
    Native panel adapters remain responsible for loading treatment inputs and
    evaluator-only gold data. This keeps large or sensitive payloads out of the
    shared benchmark definition and prevents the provider from becoming a
    domain-specific runner.
    """

    class Config(Fig["ManifestCaseProvider"]):
        source_root: Path | None = None
        """Optional external root used to resolve source paths."""

        split: str | None = None
        """Optional split filter; None materializes every declared split."""

        max_cases: int | None = None
        """Optional deterministic cap applied after source ordering."""

    def __init__(self, config: Config) -> None:
        if config.max_cases is not None and config.max_cases < 0:
            raise ValueError("manifest case provider max_cases must be non-negative")
        self.source_root = config.source_root
        self.split = config.split
        self.max_cases = config.max_cases

    def cases(
        self,
        *,
        panel: PanelDefinition,
        runtime: Mapping[str, Any],
    ) -> Iterable[BenchmarkCase]:
        """Yield cases in manifest/source order without loading payloads."""
        if not panel.case_manifests:
            return panel.cases
        if panel.manifest_path is None:
            raise ValueError(
                f"panel {panel.identity} declares case manifests without a manifest path",
            )

        result: list[BenchmarkCase] = []
        for reference in panel.case_manifests:
            manifest_path = (panel.manifest_path.parent / reference).resolve()
            case_manifest = load_case_manifest(manifest_path)
            for source in case_manifest.sources:
                if self.split is not None and source.split != self.split:
                    continue
                ids = self._declared_ids(source.metadata)
                if ids is None:
                    source_path = self._resolve_source(
                        source.path,
                        manifest_path=manifest_path,
                        runtime=runtime,
                    )
                    ids = self._read_ids(
                        source_path,
                        source.id_field,
                        source.selector,
                        panel.selection,
                    )
                if len(ids) != source.expected_count:
                    raise ValueError(
                        f"case source {source.path} for {panel.identity} declares "
                        f"{source.expected_count} cases but materialized {len(ids)}",
                    )
                for case_id in ids:
                    result.append(
                        BenchmarkCase(
                            case_id=case_id,
                            panel=panel.identity,
                            split=source.split,
                            input_ref=f"{source.path}#{case_id}",
                            metadata={
                                "case_manifest": str(manifest_path),
                                "source": source.path,
                                "selector": source.selector,
                                "source_metadata": dict(source.metadata),
                            },
                            provenance_refs=tuple(source.provenance_refs),
                        ),
                    )
                    if self.max_cases is not None and len(result) >= self.max_cases:
                        return tuple(result)
        return tuple(result)

    @staticmethod
    def _declared_ids(metadata: Mapping[str, Any]) -> tuple[str, ...] | None:
        raw = metadata.get("unit_ids")
        if raw is None:
            return None
        if not isinstance(raw, (list, tuple)) or any(
            not isinstance(value, str) or not value.strip() for value in raw
        ):
            raise ValueError("case source metadata.unit_ids must be non-empty strings")
        return tuple(raw)

    def _resolve_source(
        self,
        source: str,
        *,
        manifest_path: Path,
        runtime: Mapping[str, Any],
    ) -> Path:
        source_path = Path(source).expanduser()
        if source_path.is_absolute():
            return source_path
        roots: list[Path] = []
        configured_root = runtime.get("benchmark_data_root", self.source_root)
        if configured_root is not None:
            roots.append(Path(configured_root).expanduser())
        roots.append(manifest_path.parent)
        roots.extend(manifest_path.parents)
        seen: set[Path] = set()
        candidates = []
        for root in roots:
            candidate = (root / source_path).resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            candidates.append(candidate)
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"case source {source!r} for {manifest_path} not found; "
            "implicit acquisition is disabled",
        )

    @staticmethod
    def _read_ids(
        path: Path,
        id_field: str,
        selector: str | None,
        selection: Mapping[str, Any] | None = None,
    ) -> tuple[str, ...]:
        if path.suffix.lower() == ".jsonl":
            records = [
                ManifestCaseProvider._plain_record(json.loads(line))
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        elif path.suffix.lower() == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            value = ManifestCaseProvider._plain_record(value)
            if isinstance(value, list):
                records = [ManifestCaseProvider._plain_record(item) for item in value]
            elif isinstance(value, dict) and isinstance(value.get("cases"), list):
                records = [
                    ManifestCaseProvider._plain_record(item) for item in value["cases"]
                ]
            elif isinstance(value, dict):
                records = [value]
            else:
                raise ValueError(f"case source must contain mappings: {path}")
        else:
            raise ValueError(f"unsupported case source format: {path}")

        filters = _parse_selector(selector)
        selection = selection or {}
        prefix_filters = {
            key.removesuffix("_prefix"): str(value)
            for key, value in selection.items()
            if key.endswith("_prefix")
        }
        ids: list[str] = []
        for record in records:
            if (
                not isinstance(record, dict)
                or not _matches(record, filters)
                or not _matches_prefixes(record, prefix_filters)
            ):
                continue
            value = record.get(id_field)
            if not isinstance(value, (str, int)) or not str(value).strip():
                raise ValueError(f"case source {path} has no usable {id_field!r}")
            ids.append(str(value))
        return tuple(ids)

    @staticmethod
    def _plain_record(value: Any) -> Any:
        return from_plain(
            value,
            dict if isinstance(value, dict) else list,
            allow_imports=False,
        )


def _parse_selector(selector: str | None) -> dict[str, str]:
    if not selector:
        return {}
    filters: dict[str, str] = {}
    for item in selector.split(";"):
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"case selector must use key=value terms: {selector!r}")
        key, value = item.split("=", 1)
        if not key.strip() or not value.strip():
            raise ValueError(f"case selector contains an empty term: {selector!r}")
        filters[key.strip()] = value.strip()
    return filters


def _matches(record: Mapping[str, Any], filters: Mapping[str, str]) -> bool:
    return all(
        str(record.get(key.removesuffix("_prefix"), "")).startswith(value)
        if key.endswith("_prefix")
        else str(record.get(key)) == value
        for key, value in filters.items()
    )


def _matches_prefixes(record: Mapping[str, Any], filters: Mapping[str, str]) -> bool:
    return all(
        str(record.get(key, "")).startswith(value) for key, value in filters.items()
    )


__all__ = ["ManifestCaseProvider"]
