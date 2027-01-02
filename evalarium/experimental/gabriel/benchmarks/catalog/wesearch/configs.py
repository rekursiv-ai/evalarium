"""Configgle definitions for the live WeSearch benchmark topics."""

# house-ignore[returns-section] -- Config constructors expose declarative benchmark objects whose fields document their output.

from __future__ import annotations

from pathlib import Path
from typing import Final

from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.categories.fetch.panels.wcxb.native import (
    WcxbEvaluator,
    WcxbExecutor,
)
from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native import (
    WebMainBenchEvaluator,
    WebMainBenchExecutor,
)
from evalarium.experimental.gabriel.benchmarks.core.benchmark import Benchmark, Panel
from evalarium.experimental.gabriel.benchmarks.core.execution import (
    ManifestCaseProvider,
)


_CWD: Final[Path] = Path(__file__).resolve().parent


def web_knowledge_access() -> Benchmark.Config:
    """Measure WeSearch HTML extraction on WebMainBench."""
    panel = Panel.Config()
    panel.name = "webmainbench"
    panel.category = "retrieval"
    panel.case_manifests = (
        _CWD
        / "web_knowledge_access"
        / "categories"
        / "retrieval"
        / "panels"
        / "webmainbench"
        / "cases.json",
    )
    panel.selection["dataset"] = "webmainbench"
    panel.selection["independent_unit"] = "dataset_case"
    panel.selection["split"] = "development"
    panel.metadata["benchmark"] = "wesearch-web-knowledge-access"
    panel.case_provider = ManifestCaseProvider.Config()
    panel.executor = WebMainBenchExecutor.Config()
    panel.evaluator = WebMainBenchEvaluator.Config()

    config = Benchmark.Config()
    config.name = "web_knowledge_access"
    config.repo = "wesearch"
    config.version = "0.1"
    config.panels["retrieval/webmainbench"] = panel
    return config


def agentic_research() -> Benchmark.Config:
    """Score Sagent WCXB page reports from a session report."""
    panel = Panel.Config()
    panel.name = "wcxb"
    panel.category = "fetch"
    panel.case_manifests = (
        _CWD
        / "agentic_research"
        / "categories"
        / "fetch"
        / "panels"
        / "wcxb"
        / "cases.json",
    )
    panel.selection["independent_unit"] = "page"
    panel.selection["split"] = "development"
    panel.metadata["benchmark"] = "wesearch-agentic-research"
    panel.case_provider = ManifestCaseProvider.Config()
    panel.executor = WcxbExecutor.Config()
    panel.evaluator = WcxbEvaluator.Config()

    config = Benchmark.Config()
    config.name = "agentic_research"
    config.repo = "wesearch"
    config.version = "0.4"
    config.panels["fetch/wcxb"] = panel
    return config


__all__ = ["agentic_research", "web_knowledge_access"]
