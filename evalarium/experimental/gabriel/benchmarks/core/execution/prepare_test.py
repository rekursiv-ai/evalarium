from __future__ import annotations

from typing import cast

import pytest

from evalarium.experimental.gabriel.benchmarks.core.benchmark import Benchmark, Panel
from evalarium.experimental.gabriel.benchmarks.core.execution.prepare import (
    cases_for_benchmark_run,
    panels_for_benchmark_run,
)
from evalarium.experimental.gabriel.benchmarks.core.manifest.facts import (
    BenchmarkCase,
    ResolvedBenchmark,
)


def _definition() -> ResolvedBenchmark:
    config = Benchmark.Config()
    config.name = "t"
    config.repo = "r"
    p = Panel.Config()
    p.name = "p"
    p.category = "c"
    q = Panel.Config()
    q.name = "q"
    q.category = "c"
    config.panels["c/p"] = p
    config.panels["c/q"] = q
    return config.make().to_resolved_benchmark()


def test_panels_for_benchmark_run_defaults_to_every_panel() -> None:
    definition = _definition()

    assert [panel.identity for panel in panels_for_benchmark_run(definition)] == [
        "c/p",
        "c/q",
    ]


def test_panels_for_benchmark_run_keeps_the_named_panels() -> None:
    definition = _definition()

    assert [
        panel.identity for panel in panels_for_benchmark_run(definition, ("c/p",))
    ] == ["c/p"]


def test_an_empty_panel_selection_is_refused() -> None:
    class _EmptyTopic:
        panels: tuple[()] = ()

    with pytest.raises(ValueError, match="contains no panels"):
        panels_for_benchmark_run(cast(ResolvedBenchmark, _EmptyTopic()))


def test_cases_for_benchmark_run_defaults_to_every_case() -> None:
    cases = (
        BenchmarkCase(case_id="a", panel="c/p"),
        BenchmarkCase(case_id="b", panel="c/p"),
    )

    assert cases_for_benchmark_run(cases, ()) == cases


def test_an_unknown_panel_is_refused() -> None:
    definition = _definition()

    with pytest.raises(ValueError, match="unknown benchmark panels: missing"):
        panels_for_benchmark_run(definition, ("missing",))


def test_cases_for_benchmark_run_keeps_the_named_cases() -> None:
    cases = (
        BenchmarkCase(case_id="a", panel="c/p"),
        BenchmarkCase(case_id="b", panel="c/p"),
    )

    assert [case.case_id for case in cases_for_benchmark_run(cases, ("b",))] == ["b"]


def test_an_unknown_case_is_refused() -> None:
    cases = (BenchmarkCase(case_id="a", panel="c/p"),)

    with pytest.raises(ValueError, match="unknown benchmark cases: missing"):
        cases_for_benchmark_run(cases, ("missing",))


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
