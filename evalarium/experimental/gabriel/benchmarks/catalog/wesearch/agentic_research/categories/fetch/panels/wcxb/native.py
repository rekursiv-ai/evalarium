"""Score Sagent WCXB page reports.

The evaluation launches Sagent through KnowOp. This executor and evaluator
only load the resulting report and score it against evaluator-only gold.
"""
# pyright: reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import json

from configgle import Fig
from treekle import json_loads

from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.agentic_research.scorers import (
    score_page,
)
from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.data import (
    find_asset,
    require_memory_headroom,
)
from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download import (
    AssetDownloadError,
    ensure_component_assets,
)
from evalarium.experimental.gabriel.benchmarks.core.execution import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
)


if TYPE_CHECKING:
    from evalarium.experimental.gabriel.benchmarks.core.manifest.facts import (
        BenchmarkCase,
        PanelDefinition,
    )


class WcxbExecutor:
    """Load a Sagent-produced WCXB report for one panel."""

    class Config(Fig["WcxbExecutor"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def execute_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        candidate: Mapping[str, Any],
        runtime: Mapping[str, Any],
    ) -> BenchmarkExecutionResult:
        """Load the native WCXB report for this panel.

        Args:
          panel: The panel to execute.
          cases: Its selected cases.
          candidate: The system under test.
          runtime: Run-wide settings.

        Returns:
          execution: The native output, before scoring.

        """
        report = _session_report(candidate, runtime)
        if report is None:
            return BenchmarkExecutionResult(
                status="unavailable",
                failure_reason="no Sagent WCXB report supplied",
                provenance={"panel": panel.identity},
            )
        episodes = _episodes(report)
        try:
            scored = _score_cases(cases, episodes)
        except FileNotFoundError as error:
            return BenchmarkExecutionResult(
                status="unavailable",
                failure_reason=str(error),
                provenance={"panel": panel.identity},
            )
        complete = _report_complete(cases, episodes, scored)
        return BenchmarkExecutionResult(
            status="complete" if complete else "incomplete",
            output={"cases": scored, "panel": panel.name},
            provenance={"panel": panel.identity, "native_runner": "sagent-report"},
            failure_reason=None if complete else "WCXB report is incomplete",
        )


class WcxbEvaluator:
    """Translate scored WCXB rows into benchmark results."""

    class Config(Fig["WcxbEvaluator"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def evaluate_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        execution: BenchmarkExecutionResult,
    ) -> tuple[CaseEvaluationResult, ...]:
        """Translate native page metrics into case results.

        Args:
          panel: The executed panel.
          cases: Its selected cases.
          execution: The panel's native output.

        Returns:
          results: One result per case.

        """
        report = execution.output if isinstance(execution.output, Mapping) else {}
        rows_value = report.get("cases", ())
        if isinstance(rows_value, list):
            rows: list[object] | tuple[object, ...] = cast(list[object], rows_value)
        elif isinstance(rows_value, tuple):
            rows = cast(tuple[object, ...], rows_value)
        else:
            rows = ()
        by_id = {
            str(row.get("case_id") or row.get("query_id")): row
            for row in rows
            if isinstance(row, Mapping)
        }
        benchmark = str(panel.metadata.get("benchmark", "wesearch-agentic-research"))
        results: list[CaseEvaluationResult] = []
        for case in cases:
            row = by_id.get(case.case_id)
            if row is None:
                results.append(
                    CaseEvaluationResult(
                        benchmark=benchmark,
                        panel=panel.identity,
                        case_id=case.case_id,
                        split=case.split,
                        status="unavailable",
                        validity="invalid",
                        failure_reason=execution.failure_reason
                        or "WCXB report omitted declared case",
                        provenance=dict(execution.provenance),
                    ),
                )
                continue
            metrics = {
                key: float(value)
                for key, value in row.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            placeholder = bool(row.get("placeholder"))
            malformed = bool(row.get("malformed_output"))
            missing_metadata = bool(row.get("missing_metadata"))
            valid = (
                row.get("primary_score") is not None
                and not placeholder
                and not malformed
                and not missing_metadata
            )
            failure_reason = None
            if placeholder:
                failure_reason = "WCXB report used a placeholder instead of page text"
            elif malformed:
                failure_reason = "WCXB metadata file is not valid JSON"
            elif missing_metadata:
                failure_reason = "WCXB metadata file is missing"
            results.append(
                CaseEvaluationResult(
                    benchmark=benchmark,
                    panel=panel.identity,
                    case_id=case.case_id,
                    split=case.split,
                    status="complete" if valid else "invalid",
                    validity="valid" if valid else "invalid",
                    metrics=metrics,
                    failure_reason=failure_reason,
                    provenance=dict(execution.provenance),
                ),
            )
        return tuple(results)


def _session_report(
    candidate: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    reports = candidate.get("native_report_paths", runtime.get("native_report_paths"))
    if isinstance(reports, Mapping):
        return reports
    manifest = candidate.get("candidate_manifest")
    artifacts = manifest.get("artifacts") if isinstance(manifest, Mapping) else None
    session_result = None
    if isinstance(artifacts, Mapping):
        session_result = artifacts.get("campaign_result")
        if artifacts.get("native_report_paths"):
            reports = artifacts["native_report_paths"]
            if isinstance(reports, Mapping):
                return reports
            session_result = reports
    if not session_result:
        return None
    path = Path(str(session_result)).expanduser()
    pages = _page_reports(path.parent / "wcxb-pages")
    payload: dict[str, Any] = {}
    if path.is_file():
        loaded = json_loads(path.read_bytes())
        if isinstance(loaded, dict):
            payload = loaded
    if pages:
        return {**payload, "episodes": list(pages.values())}
    if not path.is_file():
        return None
    return payload or None


def _episodes(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = report.get("episodes")
    if isinstance(rows, list):
        return {
            str(row.get("case_id") or row.get("query_id") or row.get("task_id")): row
            for row in rows
            if isinstance(row, Mapping)
            and (row.get("case_id") or row.get("query_id") or row.get("task_id"))
        }
    cases = report.get("cases")
    if isinstance(cases, Mapping):
        return {
            str(task_id): row
            for task_id, row in cases.items()
            if isinstance(row, Mapping)
        }
    return {}


def _score_cases(
    cases: tuple[BenchmarkCase, ...],
    episodes: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    try:
        ensure_component_assets("agentic_research")
    except (AssetDownloadError, OSError, ValueError, MemoryError) as error:
        raise FileNotFoundError(f"WCXB gold is not available: {error}") from error
    gold_root = find_asset("agentic_research", "artifacts", "wcxb")
    if gold_root is None:
        raise FileNotFoundError("local WCXB gold is not available")
    require_memory_headroom()
    scored: list[dict[str, Any]] = []
    for case in cases:
        episode = episodes.get(case.case_id)
        gold = _gold_page(gold_root, case.case_id)
        if gold is None or episode is None:
            continue
        raw_output = episode.get("raw_output")
        if episode.get("malformed_output") and not isinstance(raw_output, str):
            raw_output = ""
        if not isinstance(raw_output, str):
            raw_output = json.dumps(
                {
                    "status": episode.get("status"),
                    "title": episode.get("title"),
                    "main_content": episode.get("main_content"),
                },
            )
        metrics = score_page(
            gold_title=gold["title"],
            gold_content=gold["main_content"],
            raw_output=raw_output,
        )
        scored.append(
            {
                **metrics,
                "case_id": case.case_id,
                "missing_metadata": "status" not in episode and "title" not in episode,
            },
        )
    return scored


def _page_reports(directory: Path) -> dict[str, dict[str, Any]]:
    if not directory.is_dir():
        return {}
    pages: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.glob("*.txt")):
        pages[path.stem] = {
            "case_id": path.stem,
            "main_content": path.read_text(encoding="utf-8"),
        }
    for path in sorted(directory.glob("*.json")):
        raw_text = path.read_text(encoding="utf-8")
        case_id = path.stem
        try:
            payload = json_loads(raw_text)
        except json.JSONDecodeError:
            current = dict(pages.get(case_id) or {})
            current["case_id"] = case_id
            current["raw_output"] = raw_text
            current["malformed_output"] = True
            pages[case_id] = current
            continue
        if not isinstance(payload, Mapping):
            continue
        case_id = str(payload.get("case_id") or path.stem)
        current = dict(pages.get(case_id) or {})
        current.update(dict(payload))
        current["case_id"] = case_id
        text_path = directory / f"{case_id}.txt"
        if text_path.is_file():
            current["main_content"] = text_path.read_text(encoding="utf-8")
        pages[case_id] = current
    return pages


def _report_complete(
    cases: tuple[BenchmarkCase, ...],
    episodes: Mapping[str, Mapping[str, Any]],
    scored: list[dict[str, Any]],
) -> bool:
    scored_ids = {str(row.get("case_id")) for row in scored}
    for case in cases:
        episode = episodes.get(case.case_id)
        if episode is None or case.case_id not in scored_ids:
            return False
        if episode.get("malformed_output") or episode.get("raw_output"):
            return False
        status = str(episode.get("status") or "").lower()
        content = str(episode.get("main_content") or "").strip()
        if status != "abstained" and not content:
            return False
        if "status" not in episode and "title" not in episode:
            return False
    return not any(
        bool(row.get("placeholder")) or bool(row.get("malformed_output"))
        for row in scored
    )


def _gold_page(gold_root: Path, case_id: str) -> dict[str, str] | None:
    path = gold_root / "dev" / "ground-truth" / f"{case_id}.json"
    if not path.is_file():
        return None
    payload = json_loads(path.read_bytes())
    truth = payload.get("ground_truth") if isinstance(payload, dict) else None
    if not isinstance(truth, dict):
        return None
    return {
        "title": str(truth.get("title") or ""),
        "main_content": str(truth.get("main_content") or ""),
    }


__all__ = ["WcxbEvaluator", "WcxbExecutor"]
