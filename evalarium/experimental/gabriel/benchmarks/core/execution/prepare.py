"""Prepare a made catalog benchmark for a run.

The catalog recipe names a topic file and panel bindings. An evaluation may
then name the panels and cases this run measures. ``run_benchmark()`` executes
that slice.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from evalarium.experimental.gabriel.benchmarks.core.manifest.loaders import (
    load_benchmark,
)


if TYPE_CHECKING:
    from collections.abc import Iterable

    from evalarium.experimental.gabriel.benchmarks.core.definition.benchmark import (
        Benchmark,
    )
    from evalarium.experimental.gabriel.benchmarks.core.manifest.facts import (
        BenchmarkCase,
        PanelDefinition,
        ResolvedBenchmark,
    )


def load_benchmark_from_config(benchmark: Benchmark) -> ResolvedBenchmark:
    """Load the topic file named by a catalog benchmark.

    Args:
      benchmark: The catalog benchmark to materialize.

    Returns:
      loaded: The topic named by the recipe.

    Raises:
      ValueError: If the recipe declares no topic file, or a panel binding names
        a panel the topic does not declare.

    """
    if benchmark.topic is None:
        raise ValueError("benchmark must declare a topic file")
    if not benchmark.panel_bindings:
        raise ValueError(
            "benchmark requires at least one panel binding",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    definition = load_benchmark(Path(benchmark.topic))
    known = {panel.identity for panel in definition.panels} | {
        panel.name for panel in definition.panels
    }
    unknown = sorted(name for name in benchmark.panel_bindings if name not in known)
    if unknown:
        raise ValueError("benchmark binds unknown panels: " + ", ".join(unknown))
    return definition


def panels_for_benchmark_run(
    definition: ResolvedBenchmark,
    panels: tuple[str, ...] = (),
) -> tuple[PanelDefinition, ...]:
    """Return the panels this evaluation measures.

    Args:
      definition: The loaded topic.
      panels: Panel identities to measure. Empty means every panel.

    Returns:
      selected: The named panels, in topic order.

    Raises:
      ValueError: If a named panel is missing, or the selection is empty.

    """
    selected = filter_panels_by_name(definition.panels, panels)
    unknown = sorted(
        set(panels)
        - {panel.identity for panel in selected}
        - {panel.name for panel in selected},
    )
    if unknown:
        raise ValueError("unknown benchmark panels: " + ", ".join(unknown))
    if not selected:
        raise ValueError(
            "benchmark selection contains no panels",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    return selected


def cases_for_benchmark_run(
    cases: Iterable[BenchmarkCase],
    selected_cases: tuple[str, ...],
) -> tuple[BenchmarkCase, ...]:
    """Return the cases this evaluation measures.

    Args:
      cases: Cases loaded for the selected panels.
      selected_cases: Case IDs to measure. Empty means every loaded case.

    Returns:
      selected: The named cases, in load order.

    Raises:
      ValueError: If a named case is missing from the loaded cases.

    """
    loaded = tuple(cases)
    if not selected_cases:
        return loaded
    known = {case.case_id for case in loaded}
    unknown = sorted(set(selected_cases) - known)
    if unknown:
        raise ValueError("unknown benchmark cases: " + ", ".join(unknown))
    wanted = set(selected_cases)
    return tuple(case for case in loaded if case.case_id in wanted)


def filter_panels_by_name(
    panels: tuple[PanelDefinition, ...],
    names: tuple[str, ...],
) -> tuple[PanelDefinition, ...]:
    """Return the panels named by identity or name; all when none are named."""
    if not names:
        return panels
    return tuple(
        panel for panel in panels if panel.identity in names or panel.name in names
    )


__all__ = [
    "cases_for_benchmark_run",
    "filter_panels_by_name",
    "load_benchmark_from_config",
    "panels_for_benchmark_run",
]
