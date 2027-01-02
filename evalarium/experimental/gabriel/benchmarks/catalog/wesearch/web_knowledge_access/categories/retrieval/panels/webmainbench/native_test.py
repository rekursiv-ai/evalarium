"""Sidecar tests for the WebMainBench library executor and evaluator."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import json
import sys

import pytest

from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native import (
    WebMainBenchEvaluator,
    WebMainBenchExecutor,
    _extract_cases,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkExecutionResult,
)
from evalarium.experimental.gabriel.benchmarks.core.manifest.facts import (
    BenchmarkCase,
    PanelDefinition,
)


if TYPE_CHECKING:
    from pathlib import Path


def test_executor_reports_unavailable_when_panel_has_no_cases() -> None:
    panel = PanelDefinition(name="webmainbench", objective="extract page text")
    result = WebMainBenchExecutor(WebMainBenchExecutor.Config()).execute_panel(
        panel=panel,
        cases=(),
        candidate={},
        runtime={},
    )
    assert result.status == "unavailable"
    assert result.failure_reason == "panel declares no runnable cases"


def test_executor_reports_unavailable_when_local_assets_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_asset(*_relative: str) -> None:
        del _relative

    def skip_download(component: str) -> None:
        del component

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.ensure_component_assets",
        skip_download,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.find_asset",
        missing_asset,
    )
    panel = PanelDefinition(name="webmainbench", objective="extract page text")
    case = BenchmarkCase(case_id="page-1", panel="webmainbench")
    result = WebMainBenchExecutor(WebMainBenchExecutor.Config()).execute_panel(
        panel=panel,
        cases=(case,),
        candidate={},
        runtime={},
    )
    assert result.status == "unavailable"
    assert (
        result.failure_reason == "local WebMainBench inputs or gold are not available"
    )


def test_executor_reports_unavailable_when_download_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_download(component: str) -> None:
        del component
        raise OSError("offline")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.ensure_component_assets",
        fail_download,
    )
    panel = PanelDefinition(name="webmainbench", objective="extract page text")
    case = BenchmarkCase(case_id="page-1", panel="webmainbench")
    result = WebMainBenchExecutor(WebMainBenchExecutor.Config()).execute_panel(
        panel=panel,
        cases=(case,),
        candidate={},
        runtime={},
    )
    assert result.status == "unavailable"
    assert result.failure_reason == "WebMainBench assets are not available: offline"


def test_evaluator_scores_declared_extraction_row() -> None:
    panel = PanelDefinition(name="webmainbench", objective="extract page text")
    case = BenchmarkCase(case_id="page-1", panel="webmainbench")
    execution = BenchmarkExecutionResult(
        status="complete",
        output={
            "cases": [
                {
                    "case_id": "page-1",
                    "metrics": {"token_f1": 0.8, "char_similarity": 0.7},
                },
            ],
        },
    )
    results = WebMainBenchEvaluator(WebMainBenchEvaluator.Config()).evaluate_panel(
        panel=panel,
        cases=(case,),
        execution=execution,
    )
    assert results[0].validity == "valid"
    assert results[0].metrics["token_f1"] == 0.8
    assert results[0].metrics["char_similarity"] == 0.7


def test_evaluator_marks_omitted_case_unavailable() -> None:
    panel = PanelDefinition(name="webmainbench", objective="extract page text")
    case = BenchmarkCase(case_id="page-1", panel="webmainbench")
    execution = BenchmarkExecutionResult(
        status="unavailable",
        failure_reason="local WebMainBench inputs or gold are not available",
        output={"cases": []},
    )
    results = WebMainBenchEvaluator(WebMainBenchEvaluator.Config()).evaluate_panel(
        panel=panel,
        cases=(case,),
        execution=execution,
    )
    assert results[0].status == "unavailable"
    assert results[0].validity == "invalid"
    assert results[0].failure_reason == (
        "local WebMainBench inputs or gold are not available"
    )


def _skip_download(component: str) -> None:
    del component


def _skip_memory(**_kwargs: object) -> None:
    del _kwargs


def _install_wesearch(root: Path) -> Path:
    package = root / "wesearch" / "fetch"
    package.mkdir(parents=True)
    (root / "wesearch" / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "html_to_text.py").write_text(
        "def html_to_text(html, url='', extractor='html2text'):\n"
        "    return html.replace('<p>', '').replace('</p>', '')\n",
        encoding="utf-8",
    )
    return root


def test_executor_extracts_declared_cases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    inputs = tmp_path / "inputs.jsonl"
    gold = tmp_path / "dev_val_gt.jsonl"
    inputs.write_text(
        json.dumps({"track_id": "skip", "clean_html": "<p>Skip</p>"})
        + "\n"
        + json.dumps(
            {
                "track_id": "page-1",
                "clean_html": "<p>Hello</p>",
                "url": "https://example.test/1",
            },
        )
        + "\n",
        encoding="utf-8",
    )
    gold.write_text(
        json.dumps({"track_id": "page-1", "groundtruth_content": "Hello"}) + "\n",
        encoding="utf-8",
    )
    checkout = _install_wesearch(tmp_path / "wesearch-src")
    previous_path = list(sys.path)
    previous = {
        name: module
        for name, module in sys.modules.items()
        if name == "wesearch" or name.startswith("wesearch.")
    }
    for name in list(previous):
        del sys.modules[name]

    def find_slice(*relative: str) -> Path:
        return inputs if relative[-1] == "inputs.jsonl" else gold

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.ensure_component_assets",
        _skip_download,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.find_asset",
        find_slice,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.require_memory_headroom",
        _skip_memory,
    )
    panel = PanelDefinition(name="webmainbench", objective="extract page text")
    case = BenchmarkCase(case_id="page-1", panel="webmainbench")
    try:
        result = WebMainBenchExecutor(WebMainBenchExecutor.Config()).execute_panel(
            panel=panel,
            cases=(case,),
            candidate={},
            runtime={"WESEARCH_REPO": str(checkout)},
        )
    finally:
        sys.path[:] = previous_path
        for name in [
            module
            for module in sys.modules
            if module == "wesearch" or module.startswith("wesearch.")
        ]:
            del sys.modules[name]
        sys.modules.update(previous)
    assert result.status == "complete"
    output = result.output
    assert isinstance(output, dict)
    rows = cast(object, output["cases"])
    assert isinstance(rows, list)
    first = cast(object, rows[0])
    assert isinstance(first, dict)
    assert first["case_id"] == "page-1"


def test_executor_reports_unavailable_without_wesearch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    asset = tmp_path / "inputs.jsonl"
    asset.write_text("{}\n", encoding="utf-8")

    def find_asset(*_relative: str) -> Path:
        del _relative
        return asset

    def missing_wesearch(repository: object = None) -> None:
        del repository

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.ensure_component_assets",
        _skip_download,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.find_asset",
        find_asset,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.ensure_wesearch_on_path",
        missing_wesearch,
    )
    panel = PanelDefinition(name="webmainbench", objective="extract page text")
    case = BenchmarkCase(case_id="page-1", panel="webmainbench")
    result = WebMainBenchExecutor(WebMainBenchExecutor.Config()).execute_panel(
        panel=panel,
        cases=(case,),
        candidate={},
        runtime={},
    )
    assert result.failure_reason == "local WeSearch library is not available"


def test_executor_reports_import_and_memory_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    asset = tmp_path / "inputs.jsonl"
    asset.write_text("{}\n", encoding="utf-8")

    def find_asset(*_relative: str) -> Path:
        del _relative
        return asset

    def present_wesearch(repository: object = None) -> Path:
        del repository
        return tmp_path

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.ensure_component_assets",
        _skip_download,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.find_asset",
        find_asset,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.ensure_wesearch_on_path",
        present_wesearch,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native.require_memory_headroom",
        _skip_memory,
    )
    panel = PanelDefinition(name="webmainbench", objective="extract page text")
    case = BenchmarkCase(case_id="page-1", panel="webmainbench")

    def fail_import(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        raise ImportError("missing html_to_text")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native._extract_cases",
        fail_import,
    )
    imported = WebMainBenchExecutor(WebMainBenchExecutor.Config()).execute_panel(
        panel=panel,
        cases=(case,),
        candidate={},
        runtime={},
    )
    assert (
        imported.failure_reason
        == "WeSearch library import failed: missing html_to_text"
    )

    def fail_memory(*_args: object, **_kwargs: object) -> list[dict[str, object]]:
        raise MemoryError("low memory")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.web_knowledge_access.categories.retrieval.panels.webmainbench.native._extract_cases",
        fail_memory,
    )
    memory = WebMainBenchExecutor(WebMainBenchExecutor.Config()).execute_panel(
        panel=panel,
        cases=(case,),
        candidate={},
        runtime={},
    )
    assert memory.failure_reason == "low memory"


def test_extract_cases_rejects_an_unknown_extractor(tmp_path: Path) -> None:
    checkout = _install_wesearch(tmp_path / "wesearch-src")
    inputs = tmp_path / "inputs.jsonl"
    gold = tmp_path / "gold.jsonl"
    inputs.write_text(
        json.dumps({"track_id": "page-1", "clean_html": "<p>Hello</p>"}) + "\n",
        encoding="utf-8",
    )
    gold.write_text("{}\n", encoding="utf-8")
    previous_path = list(sys.path)
    previous = {
        name: module
        for name, module in sys.modules.items()
        if name == "wesearch" or name.startswith("wesearch.")
    }
    for name in list(previous):
        del sys.modules[name]
    sys.path.insert(0, str(checkout))
    try:
        with pytest.raises(ValueError, match="unsupported extractor"):
            _extract_cases(
                inputs,
                gold,
                (BenchmarkCase(case_id="page-1", panel="webmainbench"),),
                extractor="unknown",
            )
    finally:
        sys.path[:] = previous_path
        for name in [
            module
            for module in sys.modules
            if module == "wesearch" or module.startswith("wesearch.")
        ]:
            del sys.modules[name]
        sys.modules.update(previous)


def test_evaluator_accepts_tuple_extraction_rows() -> None:
    panel = PanelDefinition(name="webmainbench", objective="extract page text")
    case = BenchmarkCase(case_id="page-1", panel="webmainbench")
    results = WebMainBenchEvaluator(WebMainBenchEvaluator.Config()).evaluate_panel(
        panel=panel,
        cases=(case,),
        execution=BenchmarkExecutionResult(
            status="complete",
            output={
                "cases": (
                    {
                        "case_id": "page-1",
                        "metrics": {"token_f1": 0.8, "char_similarity": 0.7},
                    },
                ),
            },
        ),
    )
    assert results[0].validity == "valid"
    assert results[0].metrics["token_f1"] == 0.8


def test_evaluator_ignores_non_mapping_output() -> None:
    panel = PanelDefinition(name="webmainbench", objective="extract page text")
    case = BenchmarkCase(case_id="page-1", panel="webmainbench")
    results = WebMainBenchEvaluator(WebMainBenchEvaluator.Config()).evaluate_panel(
        panel=panel,
        cases=(case,),
        execution=BenchmarkExecutionResult(status="complete", output="nope"),
    )
    assert results[0].status == "unavailable"
    other = WebMainBenchEvaluator(WebMainBenchEvaluator.Config()).evaluate_panel(
        panel=panel,
        cases=(case,),
        execution=BenchmarkExecutionResult(status="complete", output={"cases": "nope"}),
    )
    assert other[0].status == "unavailable"


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
