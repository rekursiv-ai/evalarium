"""Reusable case providers for factual benchmark manifests."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from configgle import Fig
from treekle import MutablePlainTree, PlainTree, from_plain, json_loads

from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkCase,
    PanelDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.definitions.loaders import (
    load_case_manifest,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


class ManifestCaseProvider:
    """Materialize stable case identities from a panel's case manifests.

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
            raise ValueError(
                "manifest case provider max_cases must be non-negative",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.source_root = config.source_root
        self.split = config.split
        self.max_cases = config.max_cases

    def cases(
        self,
        *,
        panel: PanelDefinition,
        runtime: Mapping[str, object],
    ) -> Iterable[BenchmarkCase]:
        """Return cases in manifest and source order without loading payloads.

        Args:
          panel: The panel whose case manifests to read.
          runtime: Run-wide settings; a ``benchmark_data_root`` overrides the
            configured source root.

        Returns:
          cases: Up to ``max_cases`` cases; the panel's own when it declares no
            case manifests.

        Raises:
          ValueError: If the panel has case manifests but no manifest path, or a
            source yields a different count than it declares.

        """
        if not panel.case_manifests:
            return panel.cases
        if panel.manifest_path is None:
            raise ValueError(
                f"panel {panel.identity} declares case manifests without a manifest path",
            )
        if self.max_cases == 0:
            return ()
        result: list[BenchmarkCase] = []
        for reference in panel.case_manifests:
            manifest_path = (panel.manifest_path.parent / reference).resolve()
            for source in load_case_manifest(manifest_path).sources:
                if self.split is not None and source.split != self.split:
                    continue
                ids = _declared_ids(source.metadata)
                if ids is None:
                    ids = self._read_ids(
                        self._resolve_source(
                            source.path,
                            manifest_path=manifest_path,
                            runtime=runtime,
                        ),
                        id_field=source.id_field,
                        selector=source.selector,
                        selection=panel.selection,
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
                            provenance_refs=source.provenance_refs,
                        ),
                    )
                    if len(result) == self.max_cases:
                        return tuple(result)
        return tuple(result)

    def _resolve_source(
        self,
        source: str,
        *,
        manifest_path: Path,
        runtime: Mapping[str, object],
    ) -> Path:
        """Find a case source: absolute, under the data root, or above the manifest."""
        source_path = Path(source).expanduser()
        if source_path.is_absolute():
            return source_path
        configured = runtime.get("benchmark_data_root", self.source_root)
        roots = [
            *(
                [Path(configured).expanduser()]
                if isinstance(configured, str | Path)
                else []
            ),
            manifest_path.parent,
            *manifest_path.parents,
        ]
        for root in roots:
            candidate = (root / source_path).resolve()
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"case source {source!r} for {manifest_path} not found; "
            "implicit acquisition is disabled",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )

    @classmethod
    def _read_ids(
        cls,
        path: Path,
        *,
        id_field: str,
        selector: str | None,
        selection: Mapping[str, PlainTree],
    ) -> tuple[str, ...]:
        """Return the ids of the source records the selector and selection keep."""
        filters = _parse_selector(selector)
        prefixes = {
            key: str(value)
            for key, value in selection.items()
            if key.endswith("_prefix")
        }
        ids: list[str] = []
        for record in _records(path):
            if not (
                isinstance(record, dict)
                and _matches(record, filters)
                and _matches(record, prefixes)
            ):
                continue
            value = record.get(id_field)
            if not isinstance(value, str | int) or not str(value).strip():
                raise ValueError(f"case source {path} has no usable {id_field!r}")
            ids.append(str(value))
        return tuple(ids)


def _declared_ids(metadata: Mapping[str, PlainTree]) -> tuple[str, ...] | None:
    """Return the ``unit_ids`` a case source lists in its metadata, if any."""
    ids = from_plain(metadata.get("unit_ids"), tuple[str, ...], default=None)
    if ids is not None and any(not value.strip() for value in ids):
        raise ValueError(
            "case source metadata.unit_ids must be non-empty strings",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    return ids


def _records(path: Path) -> list[MutablePlainTree]:
    """Read a JSON lines file, or a JSON list, ``cases`` list, or single record."""
    data = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return [json_loads(line) for line in data.splitlines() if line.strip()]
    if suffix != ".json":
        raise ValueError(f"unsupported case source format: {path}")
    value = json_loads(data)
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        cases = value.get("cases")
        return cases if isinstance(cases, list) else [value]
    raise ValueError(f"case source must contain mappings: {path}")


def _parse_selector(selector: str | None) -> dict[str, str]:
    """Parse ``key=value;key=value`` filters; a ``_prefix`` key matches a prefix."""
    filters: dict[str, str] = {}
    for item in (selector or "").split(";"):
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"case selector must use key=value terms: {selector!r}")
        key, value = item.split("=", 1)
        if not key.strip() or not value.strip():
            raise ValueError(f"case selector contains an empty term: {selector!r}")
        filters[key.strip()] = value.strip()
    return filters


def _matches(
    record: Mapping[str, MutablePlainTree],
    filters: Mapping[str, str],
) -> bool:
    """Return whether a record satisfies every filter."""
    return all(
        str(record.get(key.removesuffix("_prefix"), "")).startswith(value)
        if key.endswith("_prefix")
        else str(record.get(key)) == value
        for key, value in filters.items()
    )


__all__ = ["ManifestCaseProvider"]
