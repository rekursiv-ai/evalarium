from __future__ import annotations

from pathlib import Path

import pytest

from evalarium.experimental.gabriel.benchmarks.core.benchmark import Benchmark, Panel
from evalarium.experimental.gabriel.benchmarks.core.execution.providers import (
    ManifestCaseProvider,
)


def test_panel_constructs_injected_case_provider() -> None:
    config = Panel.Config()
    config.case_provider = ManifestCaseProvider.Config()

    panel = config.make()

    assert isinstance(panel.case_provider, ManifestCaseProvider)
    assert panel.executor is None
    assert panel.evaluator is None


def test_benchmark_constructs_panels() -> None:
    panel = Panel.Config()
    panel.name = "p"
    panel.category = "c"
    panel.objective = "obj"
    panel.cases = ("case-1",)
    panel.case_manifests = (Path("cases.json"),)
    panel.selection["k"] = "v"
    panel.metadata["m"] = 1
    panel.case_provider = ManifestCaseProvider.Config()
    config = Benchmark.Config()
    config.name = "b"
    config.objective = "bench-obj"
    config.repo = "r"
    config.version = "1.0"
    config.panels["c/p"] = panel

    benchmark = config.make()

    assert (benchmark.name, benchmark.repo) == ("b", "r")
    assert list(benchmark.panels) == ["c/p"]
    assert isinstance(benchmark.panels["c/p"].case_provider, ManifestCaseProvider)
    resolved = benchmark.to_resolved_benchmark()
    assert (
        resolved.name,
        resolved.objective,
        resolved.repo,
        resolved.topic,
        resolved.version,
    ) == ("b", "bench-obj", "r", "b", "1.0")
    assert [item.identity for item in resolved.panels] == ["c/p"]
    resolved_panel = resolved.panels[0]
    assert (resolved_panel.name, resolved_panel.category, resolved_panel.objective) == (
        "p",
        "c",
        "obj",
    )
    assert [(c.case_id, c.panel) for c in resolved_panel.cases] == [("case-1", "p")]
    assert resolved_panel.case_manifests == ("cases.json",)
    assert resolved_panel.selection == {"k": "v"}
    assert resolved_panel.metadata == {"m": 1}
    assert benchmark.selected_panels == ()
    assert benchmark.cases == ()


def test_to_resolved_benchmark_defaults_category_and_panel_name_from_key() -> None:
    config = Benchmark.Config()
    config.name = "b"
    config.panels["plain"] = Panel.Config()
    config.panels["cat/sub/name"] = Panel.Config()

    resolved = config.make().to_resolved_benchmark()

    assert [(p.category, p.name, p.objective) for p in resolved.panels] == [
        ("default", "plain", "plain"),
        ("cat", "name", "name"),
    ]
    assert (resolved.objective, resolved.repo) == ("b", "b")


def test_benchmark_keeps_the_evaluation_panel_and_case_slice() -> None:
    config = Benchmark.Config()
    config.name = "b"
    config.selected_panels = ("c/p",)
    config.cases = ("a",)

    benchmark = config.make()

    assert benchmark.selected_panels == ("c/p",)
    assert benchmark.cases == ("a",)


def test_benchmark_panel_names_must_not_be_empty() -> None:
    config = Benchmark.Config()
    config.panels[" "] = Panel.Config()

    with pytest.raises(ValueError, match="panel names must not be empty"):
        config.make()


def test_to_resolved_benchmark_requires_name_and_panels() -> None:
    with pytest.raises(ValueError, match="benchmark name must not be empty"):
        Benchmark.Config().make().to_resolved_benchmark()
    config = Benchmark.Config()
    config.name = "b"
    with pytest.raises(ValueError, match="requires at least one panel"):
        config.make().to_resolved_benchmark()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
