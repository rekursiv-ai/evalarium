"""Read-only benchmark summary and operator-guide tables.

Generates factual markdown (or JSON) summaries directly from a benchmark's
``benchmark.yaml``, ``provenance.yaml``, ``case_manifests``, and optional
operator-local cache under ``REKURSIV_DATA_DIR``. It never downloads data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import argparse
import json

from treekle import to_plain

from evalarium.benchmarks.core.acquisition import resolve_data_root
from evalarium.benchmarks.core.definitions import (
    load_benchmark,
    load_case_manifest,
    read_manifest,
)


def _human_bytes(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "not cached"
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def _dir_size_bytes(path: Path) -> int | None:
    if not path.is_dir():
        return None
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            try:
                total += child.stat().st_size
            except OSError:
                continue
    return total


def _cache_parts_from_acquisition(benchmark_yaml: Path) -> tuple[str, ...]:
    """Extract relative cache path segments from ``acquisition.yaml`` / ``facts.json``."""
    acq_path = benchmark_yaml.parent / "acquisition.json"
    try:
        _, data = read_manifest(acq_path)
    except (FileNotFoundError, OSError, ValueError):
        return ()
    raw_cache = str(data.get("cache", "")).strip()
    prefix = "${REKURSIV_DATA_DIR}/"
    if raw_cache.startswith(prefix):
        rel = raw_cache[len(prefix) :].strip("/")
        return tuple(part for part in rel.split("/") if part)
    return ()


@dataclass(frozen=True, slots=True)
class PanelSummary:
    """Summary row for one benchmark panel."""

    identity: str
    category: str
    status: str
    phase: str
    cost_tier: str
    independent_unit: str
    suite_counts: dict[str, int] = field(default_factory=dict)
    source_dir: str | None = None
    cached_bytes: int | None = None
    native_scorer: str | None = None


@dataclass(frozen=True, slots=True)
class SourceSummary:
    """Summary row for one benchmark provenance source."""

    source_id: str
    kind: str
    name: str
    status: str
    revision: str | None = None
    code_license: str | None = None
    data_license: str | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    """Read-only summary across a benchmark and its panels."""

    name: str
    version: str
    status: str
    objective: str
    cache_root: str
    suites: tuple[dict[str, Any], ...]
    categories: tuple[dict[str, Any], ...]
    panels: tuple[PanelSummary, ...]
    sources: tuple[SourceSummary, ...]

    def as_dict(self) -> dict[str, Any]:
        """Serialize this summary to a JSON-safe dictionary."""
        payload = to_plain(self, dialect="json", target=type(self))
        assert isinstance(payload, dict)
        # Preserve external schema key ``id`` (renamed from ``source_id``).
        for source in payload.get("sources", ()):
            if isinstance(source, dict) and "source_id" in source:
                source["id"] = source.pop("source_id")
        return {"schema": "rekursiv.benchmark_summary.v1", **payload}

    def to_markdown(self) -> str:
        """Render this summary as a compact markdown report."""
        lines: list[str] = [
            f"## Benchmark Summary: `{self.name}` (v{self.version}, `{self.status}`)",
            "",
            self.objective.strip(),
            "",
            f"- **External cache root:** `{self.cache_root}`",
            f"- **Categories:** {len(self.categories)} | **Panels:** {len(self.panels)}",
            "",
        ]

        suite_names = [s["name"] for s in self.suites]
        header = ["Panel", "Status", "Unit", "Cost", *suite_names, "Cached"]
        sep = ["---"] * len(header)
        lines.extend(
            [
                "### Panels, Suites & Local Cache",
                "",
                "| " + " | ".join(header) + " |",
                "| " + " | ".join(sep) + " |",
            ],
        )
        totals = dict.fromkeys(suite_names, 0)
        total_cached = 0
        for panel in self.panels:
            row_counts = []
            for s in suite_names:
                c = panel.suite_counts.get(s, 0)
                totals[s] += c
                row_counts.append(str(c) if c else "—")
            if panel.cached_bytes is not None:
                total_cached += panel.cached_bytes
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{panel.identity}`",
                        f"`{panel.status}`",
                        f"`{panel.independent_unit}`",
                        panel.cost_tier,
                        *row_counts,
                        _human_bytes(panel.cached_bytes),
                    ],
                )
                + " |",
            )
        lines.append(
            "| "
            + " | ".join(
                [
                    "**Total**",
                    "",
                    "",
                    "",
                    *(f"**{totals[s]}**" for s in suite_names),
                    f"**{_human_bytes(total_cached)}**",
                ],
            )
            + " |",
        )
        lines.append("")

        if self.sources:
            lines.extend(
                [
                    "### Pinned Sources & Licenses",
                    "",
                    "| Source ID | Status | Revision | Code license | Data license |",
                    "|---|---|---|---|---|",
                ],
            )
            for s in self.sources:
                rev = f"`{s.revision[:12]}`" if s.revision else "—"
                lines.append(
                    f"| `{s.source_id}` | `{s.status}` | {rev} | "
                    f"{s.code_license or '—'} | {s.data_license or '—'} |",
                )
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"


def summarize_benchmark(
    benchmark_yaml: str | Path,
    *,
    cache_root: Path | None = None,
) -> BenchmarkSummary:
    """Build a read-only ``BenchmarkSummary`` without downloading anything."""
    yaml_path = Path(benchmark_yaml).resolve()
    package_root = yaml_path.parent
    definition = load_benchmark(yaml_path)

    if cache_root is None:
        parts = _cache_parts_from_acquisition(yaml_path)
        cache_root = (
            resolve_data_root(*parts) if parts else resolve_data_root(definition.name)
        )

    suites = tuple(
        {"name": s.name, "tier": s.tier, "protected": s.protected}
        for s in definition.suites
    )
    categories = tuple(
        {"name": c.name, "objective": c.objective} for c in definition.categories
    )

    panels: list[PanelSummary] = []
    for panel in definition.panels:
        counts: dict[str, int] = {}
        for rel_manifest in panel.case_manifests:
            manifest_path = package_root / rel_manifest
            if not manifest_path.is_file():
                continue
            case_manifest = load_case_manifest(manifest_path)
            for src in case_manifest.sources:
                if src.split:
                    counts[src.split] = counts.get(src.split, 0) + int(
                        src.expected_count or 0,
                    )
        source_dir = str(panel.selection.get("source_dir", "")) or None
        cached_bytes = _dir_size_bytes(cache_root / source_dir) if source_dir else None
        panels.append(
            PanelSummary(
                identity=panel.identity,
                category=panel.category or "",
                status=str(panel.metadata.get("status", "active")),
                phase=str(panel.metadata.get("phase", "")),
                cost_tier=str(panel.metadata.get("cost_tier", "—")),
                independent_unit=str(panel.selection.get("independent_unit", "—")),
                suite_counts=counts,
                source_dir=source_dir,
                cached_bytes=cached_bytes,
                native_scorer=panel.metadata.get("native_scorer"),
            ),
        )

    sources: list[SourceSummary] = []
    _, raw_bench = read_manifest(yaml_path)
    prov_rel = raw_bench.get("provenance_manifest")
    if prov_rel:
        prov_path = package_root / str(prov_rel)
        try:
            _, prov_data = read_manifest(prov_path)
        except (FileNotFoundError, OSError, ValueError):
            prov_data = {}
        if prov_data:
            for entry in prov_data.get("entries", ()):
                kind = str(entry.get("kind", ""))
                if kind == "category_definition":
                    continue
                meta = dict(entry.get("metadata") or {})
                sources.append(
                    SourceSummary(
                        source_id=str(entry.get("id", "")),
                        kind=kind,
                        name=str(entry.get("name", "")),
                        status=str(entry.get("status", "")),
                        revision=entry.get("revision"),
                        code_license=meta.get("code_license"),
                        data_license=meta.get("data_license"),
                    ),
                )

    return BenchmarkSummary(
        name=definition.name,
        version=definition.version,
        status=definition.status,
        objective=definition.objective,
        cache_root=str(cache_root),
        suites=suites,
        categories=categories,
        panels=tuple(panels),
        sources=tuple(sources),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark_yaml", help="Path to benchmark.yaml")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of markdown.",
    )
    args = parser.parse_args(argv)

    summary = summarize_benchmark(args.benchmark_yaml)
    if args.json:
        print(json.dumps(summary.as_dict(), indent=2))  # noqa: T201 -- CLI stdout
    else:
        print(summary.to_markdown(), end="")  # noqa: T201 -- CLI stdout
    return 0


__all__ = ["BenchmarkSummary", "PanelSummary", "SourceSummary", "summarize_benchmark"]

if __name__ == "__main__":
    raise SystemExit(main())
