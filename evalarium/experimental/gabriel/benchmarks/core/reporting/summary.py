"""Read-only benchmark summary and operator-guide tables.

Generates factual markdown (or JSON) summaries directly from a benchmark's
manifest, its provenance and case manifests, and the optional operator-local
cache under ``REKURSIV_DATA_DIR``. It never downloads data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, cast

import argparse
import json

from treekle import PlainTree, from_plain, to_plain

from evalarium.experimental.gabriel.benchmarks.core.acquisition.cache import (
    resolve_data_root,
)
from evalarium.experimental.gabriel.benchmarks.core.definitions.loaders import (
    load_benchmark,
    load_case_manifest,
    manifest_exists,
    read_manifest,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class PanelSummary:
    """Summary row for one benchmark panel."""

    identity: str
    category: str
    status: str
    phase: str
    cost_tier: str
    independent_unit: str
    suite_counts: dict[str, int] = field(default_factory=dict[str, int])
    source_dir: str | None = None
    cached_bytes: int | None = None
    native_scorer: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SourceSummary:
    """Summary row for one benchmark provenance source."""

    id: str
    kind: str
    name: str
    status: str
    revision: str = ""
    code_license: str | None = None
    data_license: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchmarkSummary:
    """Read-only summary across a benchmark and its panels."""

    name: str
    version: str | None
    status: str | None
    objective: str
    cache_root: str
    suites: tuple[dict[str, PlainTree], ...]
    categories: tuple[dict[str, PlainTree], ...]
    panels: tuple[PanelSummary, ...]
    sources: tuple[SourceSummary, ...]

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this summary to a JSON-safe dictionary.

        Returns:
          payload: Its schema, then its non-default fields by name.

        """
        payload = from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])
        return {"schema": "rekursiv.benchmark_summary.v1", **payload}

    def to_markdown(self) -> str:
        """Render this summary as a compact markdown report.

        Returns:
          markdown: A panel table with suite case counts and cache sizes, then
            a table of pinned sources.

        """
        suite_names = [str(suite["name"]) for suite in self.suites]
        header = ["Panel", "Status", "Unit", "Cost", *suite_names, "Cached"]
        lines = [
            f"## Benchmark Summary: `{self.name}` (v{self.version}, `{self.status}`)",
            "",
            self.objective.strip(),
            "",
            f"- **External cache root:** `{self.cache_root}`",
            f"- **Categories:** {len(self.categories)} | **Panels:** {len(self.panels)}",
            "",
            "### Panels, Suites & Local Cache",
            "",
            _row(header),
            _row(["---"] * len(header)),
        ]
        for panel in self.panels:
            counts = [panel.suite_counts.get(name, 0) for name in suite_names]
            lines.append(
                _row(
                    [
                        f"`{panel.identity}`",
                        f"`{panel.status}`",
                        f"`{panel.independent_unit}`",
                        panel.cost_tier,
                        *(str(count) if count else "--" for count in counts),
                        _human_bytes(panel.cached_bytes),
                    ],
                ),
            )
        total_cached = sum(panel.cached_bytes or 0 for panel in self.panels)
        totals = [
            sum(panel.suite_counts.get(name, 0) for panel in self.panels)
            for name in suite_names
        ]
        lines.extend(
            [
                _row(
                    [
                        "**Total**",
                        "",
                        "",
                        "",
                        *(f"**{total}**" for total in totals),
                        f"**{_human_bytes(total_cached)}**",
                    ],
                ),
                "",
            ],
        )
        if self.sources:
            lines.extend(
                [
                    "### Pinned Sources & Licenses",
                    "",
                    "| Source ID | Status | Revision | Code license | Data license |",
                    "|---|---|---|---|---|",
                ],
            )
            lines.extend(
                f"| `{source.id}` | `{source.status}` | "
                f"{f'`{source.revision[:12]}`' if source.revision else '--'} | "
                f"{source.code_license or '--'} | {source.data_license or '--'} |"
                for source in self.sources
            )
        return "\n".join(lines).rstrip() + "\n"


def summarize_benchmark(
    benchmark_manifest: Path,
    *,
    cache_root: Path | None = None,
) -> BenchmarkSummary:
    """Summarize a benchmark without downloading anything.

    Args:
      benchmark_manifest: The benchmark manifest.
      cache_root: Where its cached sources live; by default the cache its
        ``acquisition.json`` names, else one named after the benchmark.

    Returns:
      summary: Its suites, categories, panels with case counts and cache
        sizes, and provenance sources.

    """
    path = benchmark_manifest.resolve()
    definition = load_benchmark(path)
    if cache_root is None:
        cache_root = resolve_data_root(
            *(_cache_parts_from_acquisition(path) or (definition.name,)),
        )
    panels: list[PanelSummary] = []
    for panel in definition.panels:
        counts: dict[str, int] = {}
        base = (panel.manifest_path or path).parent
        for reference in panel.case_manifests:
            manifest_path = (base / reference).resolve()
            if not manifest_exists(manifest_path):
                continue
            for source in load_case_manifest(manifest_path).sources:
                counts[source.split] = (
                    counts.get(source.split, 0) + source.expected_count
                )
        source_dir = str(panel.selection.get("source_dir", "")) or None
        native_scorer = panel.metadata.get("native_scorer")
        panels.append(
            PanelSummary(
                identity=panel.identity,
                category=panel.category,
                status=str(panel.metadata.get("status", "active")),
                phase=str(panel.metadata.get("phase", "")),
                cost_tier=str(panel.metadata.get("cost_tier", "--")),
                independent_unit=str(panel.selection.get("independent_unit", "--")),
                suite_counts=counts,
                source_dir=source_dir,
                cached_bytes=None
                if source_dir is None
                else _dir_size_bytes(cache_root / source_dir),
                native_scorer=native_scorer if isinstance(native_scorer, str) else None,
            ),
        )
    return BenchmarkSummary(
        name=definition.name,
        version=definition.version,
        status=definition.status,
        objective=definition.objective,
        cache_root=str(cache_root),
        suites=tuple(
            {"name": suite.name, "tier": suite.tier, "protected": suite.protected}
            for suite in definition.suites
        ),
        categories=tuple(
            {"name": category.name, "objective": category.objective}
            for category in definition.categories
        ),
        panels=tuple(panels),
        sources=tuple(
            SourceSummary(
                id=entry.id,
                kind=entry.kind,
                name=entry.name,
                status=entry.status,
                revision=entry.revision,
                code_license=_text(entry.metadata.get("code_license")),
                data_license=_text(entry.metadata.get("data_license")),
            )
            for entry in definition.provenance
            if entry.kind != "category_definition"
        ),
    )


def main(argv: list[str] | None = None) -> int:
    """Print a benchmark's summary as markdown or JSON.

    Args:
      argv: Command-line arguments; the process's by default.

    Returns:
      status: The process exit code.

    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip())
    _add_arguments(parser)
    flags = cast("Flags", parser.parse_args(argv))
    summary = summarize_benchmark(flags.benchmark_manifest)
    text = (
        json.dumps(summary.as_dict(), indent=2) + "\n"
        if flags.json
        else summary.to_markdown()
    )
    print(text, end="")  # noqa: T201 -- The CLI writes its report to stdout.
    return 0


class Flags(Protocol):
    """Parsed command-line flags."""

    benchmark_manifest: Path
    json: bool


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "benchmark_manifest",
        type=Path,
        help="Path to the benchmark manifest.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of markdown.",
    )


def _row(cells: list[str]) -> str:
    """Return one markdown table row."""
    return "| " + " | ".join(cells) + " |"


def _human_bytes(num_bytes: int | None) -> str:
    """Return a byte count in the largest unit under 1024, or ``not cached``."""
    if num_bytes is None:
        return "not cached"
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"


def _text(value: PlainTree | None) -> str | None:
    """Return a metadata value that is text, else ``None``."""
    return value if isinstance(value, str) else None


def _dir_size_bytes(path: Path) -> int | None:
    """Return the total size of the files under a directory, if it exists."""
    if not path.is_dir():
        return None
    return sum(child.stat().st_size for child in path.rglob("*") if child.is_file())


def _cache_parts_from_acquisition(benchmark_manifest: Path) -> tuple[str, ...]:
    """Return the cache path segments the sibling ``acquisition.json`` names."""
    try:
        _, data = read_manifest(benchmark_manifest.parent / "acquisition.json")
    except (OSError, ValueError):
        return ()
    cache = str(data.get("cache", "")).strip()
    prefix = "${REKURSIV_DATA_DIR}/"
    if not cache.startswith(prefix):
        return ()
    return tuple(part for part in cache.removeprefix(prefix).split("/") if part)


__all__ = ["BenchmarkSummary", "PanelSummary", "SourceSummary", "summarize_benchmark"]
