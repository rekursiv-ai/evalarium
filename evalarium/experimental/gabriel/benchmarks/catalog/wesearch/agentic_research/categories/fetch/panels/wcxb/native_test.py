"""Sidecar tests for loading per-case WCXB page reports."""

from pathlib import Path
from typing import cast

import json

import pytest

from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.categories.fetch.panels.wcxb.native import (
    WcxbEvaluator,
    WcxbExecutor,
    _episodes,
    _gold_page,
    _page_reports,
    _report_complete,
    _score_cases,
    _session_report,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkExecutionResult,
)
from evalarium.experimental.gabriel.benchmarks.core.manifest.facts import (
    BenchmarkCase,
    PanelDefinition,
)


def test_page_reports_keep_malformed_case_files(tmp_path: Path) -> None:
    pages = tmp_path / "wcxb-pages"
    pages.mkdir()
    (pages / "0537.json").write_text(
        '{"case_id": "0537", "main_content": "about "desktop" use"}',
        encoding="utf-8",
    )
    loaded = _page_reports(pages)
    raw_output = cast(object, loaded["0537"]["raw_output"])
    assert isinstance(raw_output, str)
    assert raw_output[:18] == '{"case_id": "0537"'


def test_page_reports_load_one_file_per_case(tmp_path: Path) -> None:
    pages = tmp_path / "wcxb-pages"
    pages.mkdir()
    (pages / "2869.json").write_text(
        '{"case_id": "2869", "status": "answered", "main_content": "Git text"}',
        encoding="utf-8",
    )
    loaded = _page_reports(pages)
    assert loaded["2869"]["main_content"] == "Git text"


def test_page_reports_prefer_plain_text_content(tmp_path: Path) -> None:
    pages = tmp_path / "wcxb-pages"
    pages.mkdir()
    (pages / "0537.txt").write_text('home "bookkeeping" (gnucash)', encoding="utf-8")
    (pages / "0537.json").write_text(
        '{"case_id": "0537", "status": "answered", "title": "FreeBSD"}',
        encoding="utf-8",
    )
    loaded = _page_reports(pages)
    assert loaded["0537"]["main_content"] == 'home "bookkeeping" (gnucash)'
    assert loaded["0537"]["title"] == "FreeBSD"


def test_page_reports_keep_text_when_metadata_is_missing(tmp_path: Path) -> None:
    pages = tmp_path / "wcxb-pages"
    pages.mkdir()
    (pages / "0537.txt").write_text('home "bookkeeping"', encoding="utf-8")
    loaded = _page_reports(pages)
    assert loaded["0537"]["main_content"] == 'home "bookkeeping"'
    assert "title" not in loaded["0537"]
    assert "status" not in loaded["0537"]


def test_evaluator_rejects_missing_metadata() -> None:
    panel = PanelDefinition(name="wcxb", objective="extract page text")
    case = BenchmarkCase(case_id="0537", panel="wcxb")
    execution = BenchmarkExecutionResult(
        status="incomplete",
        output={
            "cases": [
                {"case_id": "0537", "primary_score": 0.9, "missing_metadata": True},
            ],
        },
    )
    results = WcxbEvaluator(WcxbEvaluator.Config()).evaluate_panel(
        panel=panel,
        cases=(case,),
        execution=execution,
    )
    assert results[0].validity == "invalid"
    assert results[0].failure_reason == "WCXB metadata file is missing"


def test_report_complete_accepts_valid_case_files() -> None:
    case = BenchmarkCase(case_id="0537", panel="wcxb")
    episodes = {
        "0537": {
            "case_id": "0537",
            "status": "answered",
            "title": "FreeBSD",
            "main_content": "forum text",
        },
    }
    scored = [{"case_id": "0537", "primary_score": 0.9}]
    assert _report_complete((case,), episodes, scored)


def test_session_report_prefers_per_case_files(tmp_path: Path) -> None:
    result = tmp_path / "campaign-result.json"
    result.write_text(
        '{"status": "complete", "episodes": [{"case_id": "2869", "path": "x"}]}',
        encoding="utf-8",
    )
    pages = tmp_path / "wcxb-pages"
    pages.mkdir()
    (pages / "2869.json").write_text(
        '{"case_id": "2869", "status": "answered", "main_content": "Git text"}',
        encoding="utf-8",
    )
    report = _session_report(
        {"candidate_manifest": {"artifacts": {"campaign_result": str(result)}}},
        {},
    )
    assert report is not None
    assert _episode_content(report) == "Git text"


def test_executor_reports_unavailable_without_a_session_report() -> None:
    panel = PanelDefinition(name="wcxb", objective="extract page text")
    case = BenchmarkCase(case_id="0537", panel="wcxb")
    result = WcxbExecutor(WcxbExecutor.Config()).execute_panel(
        panel=panel,
        cases=(case,),
        candidate={},
        runtime={},
    )
    assert result.status == "unavailable"


def test_session_report_reads_native_report_paths_and_page_files(
    tmp_path: Path,
) -> None:
    reports = {"episodes": [{"case_id": "0537", "main_content": "forum"}]}
    assert _session_report({"native_report_paths": reports}, {}) == reports
    result = tmp_path / "campaign-result.json"
    result.write_text('{"status": "complete"}', encoding="utf-8")
    pages = tmp_path / "wcxb-pages"
    pages.mkdir()
    (pages / "0537.txt").write_text("forum text", encoding="utf-8")
    (pages / "bad.json").write_text("[1]", encoding="utf-8")
    report = _session_report(
        {"candidate_manifest": {"artifacts": {"native_report_paths": str(result)}}},
        {},
    )
    assert report is not None
    assert _episode_content(report) == "forum text"
    mapped = {"0537": {"case_id": "0537", "main_content": "mapped"}}
    assert (
        _session_report(
            {"candidate_manifest": {"artifacts": {"native_report_paths": mapped}}},
            {},
        )
        == mapped
    )
    assert _episodes({"status": "complete"}) == {}
    assert _session_report({"candidate_manifest": {"artifacts": {}}}, {}) is None
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    missing = empty_dir / "missing.json"
    assert (
        _session_report(
            {"candidate_manifest": {"artifacts": {"campaign_result": str(missing)}}},
            {},
        )
        is None
    )
    bare = empty_dir / "campaign-result.json"
    bare.write_text("[]", encoding="utf-8")
    assert (
        _session_report(
            {"candidate_manifest": {"artifacts": {"campaign_result": str(bare)}}},
            {},
        )
        is None
    )


def test_executor_scores_gold_pages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    gold_root = tmp_path / "wcxb"
    gold = gold_root / "dev" / "ground-truth"
    gold.mkdir(parents=True)
    (gold / "0537.json").write_text(
        json.dumps(
            {"ground_truth": {"title": "FreeBSD", "main_content": "forum text"}},
        ),
        encoding="utf-8",
    )

    def skip_download(component: str) -> None:
        del component

    def gold_asset(*_relative: str) -> Path:
        del _relative
        return gold_root

    def skip_memory(**_kwargs: object) -> None:
        del _kwargs

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.categories.fetch.panels.wcxb.native.ensure_component_assets",
        skip_download,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.categories.fetch.panels.wcxb.native.find_asset",
        gold_asset,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.categories.fetch.panels.wcxb.native.require_memory_headroom",
        skip_memory,
    )
    panel = PanelDefinition(name="wcxb", objective="extract page text")
    case = BenchmarkCase(case_id="0537", panel="wcxb")
    result = WcxbExecutor(WcxbExecutor.Config()).execute_panel(
        panel=panel,
        cases=(case,),
        candidate={
            "native_report_paths": {
                "cases": {
                    "0537": {
                        "status": "answered",
                        "title": "FreeBSD",
                        "main_content": "forum text",
                    },
                },
            },
        },
        runtime={},
    )
    assert result.status == "complete"
    scored = _score_cases(
        (case,),
        {"0537": {"malformed_output": True, "status": "answered", "title": "FreeBSD"}},
    )
    assert scored[0]["case_id"] == "0537"
    skipped = _score_cases(
        (case, BenchmarkCase(case_id="9999", panel="wcxb")),
        {
            "0537": {
                "status": "answered",
                "title": "FreeBSD",
                "main_content": "forum text",
            },
        },
    )
    assert [row["case_id"] for row in skipped] == ["0537"]
    assert _gold_page(gold_root, "missing") is None
    (gold / "bad.json").write_text("{}", encoding="utf-8")
    assert _gold_page(gold_root, "bad") is None


def test_score_cases_requires_local_gold(monkeypatch: pytest.MonkeyPatch) -> None:
    def skip_download(component: str) -> None:
        del component

    def missing_asset(*relative: str) -> None:
        del relative

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.categories.fetch.panels.wcxb.native.ensure_component_assets",
        skip_download,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.categories.fetch.panels.wcxb.native.find_asset",
        missing_asset,
    )
    case = BenchmarkCase(case_id="0537", panel="wcxb")
    with pytest.raises(FileNotFoundError, match="local WCXB gold"):
        _score_cases((case,), {"0537": {"main_content": "forum text"}})


def test_executor_reports_unavailable_when_gold_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(component: str) -> None:
        del component
        raise OSError("offline")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.categories.fetch.panels.wcxb.native.ensure_component_assets",
        fail,
    )
    panel = PanelDefinition(name="wcxb", objective="extract page text")
    case = BenchmarkCase(case_id="0537", panel="wcxb")
    result = WcxbExecutor(WcxbExecutor.Config()).execute_panel(
        panel=panel,
        cases=(case,),
        candidate={"native_report_paths": {"episodes": [{"case_id": "0537"}]}},
        runtime={},
    )
    assert result.status == "unavailable"


def test_evaluator_accepts_tuple_rows_and_ignores_other_case_shapes() -> None:
    panel = PanelDefinition(name="wcxb", objective="extract page text")
    case = BenchmarkCase(case_id="0537", panel="wcxb")
    tuple_results = WcxbEvaluator(WcxbEvaluator.Config()).evaluate_panel(
        panel=panel,
        cases=(case,),
        execution=BenchmarkExecutionResult(
            status="complete",
            output={
                "cases": ({"case_id": "0537", "primary_score": 0.9, "token_f1": 0.9},),
            },
        ),
    )
    assert tuple_results[0].validity == "valid"
    other_results = WcxbEvaluator(WcxbEvaluator.Config()).evaluate_panel(
        panel=panel,
        cases=(case,),
        execution=BenchmarkExecutionResult(status="complete", output={"cases": "nope"}),
    )
    assert other_results[0].status == "unavailable"


def test_evaluator_marks_placeholder_malformed_and_omitted_rows() -> None:
    panel = PanelDefinition(name="wcxb", objective="extract page text")
    cases = (
        BenchmarkCase(case_id="a", panel="wcxb"),
        BenchmarkCase(case_id="b", panel="wcxb"),
        BenchmarkCase(case_id="c", panel="wcxb"),
        BenchmarkCase(case_id="d", panel="wcxb"),
    )
    execution = BenchmarkExecutionResult(
        status="incomplete",
        output={
            "cases": [
                {"case_id": "a", "primary_score": 0.1, "placeholder": True},
                {"case_id": "b", "primary_score": 0.1, "malformed_output": True},
                {"query_id": "c", "primary_score": 1.0, "token_f1": 1},
            ],
        },
    )
    results = WcxbEvaluator(WcxbEvaluator.Config()).evaluate_panel(
        panel=panel,
        cases=cases,
        execution=execution,
    )
    assert results[0].failure_reason == (
        "WCXB report used a placeholder instead of page text"
    )
    assert results[1].failure_reason == "WCXB metadata file is not valid JSON"
    assert results[2].validity == "valid"
    assert results[3].status == "unavailable"


def test_report_complete_rejects_incomplete_episodes() -> None:
    case = BenchmarkCase(case_id="0537", panel="wcxb")
    assert not _report_complete((case,), {}, [])
    assert not _report_complete(
        (case,),
        {"0537": {"malformed_output": True, "status": "answered", "title": "t"}},
        [{"case_id": "0537"}],
    )
    assert not _report_complete(
        (case,),
        {"0537": {"status": "answered", "title": "t", "main_content": ""}},
        [{"case_id": "0537"}],
    )
    assert not _report_complete(
        (case,),
        {"0537": {"main_content": "text"}},
        [{"case_id": "0537"}],
    )
    assert _page_reports(Path("/missing-wcxb-pages")) == {}


def _episode_content(report: object) -> object:
    assert isinstance(report, dict)
    episodes = cast(object, report["episodes"])
    assert isinstance(episodes, list)
    first = cast(object, episodes[0])
    assert isinstance(first, dict)
    return cast(object, first["main_content"])


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
