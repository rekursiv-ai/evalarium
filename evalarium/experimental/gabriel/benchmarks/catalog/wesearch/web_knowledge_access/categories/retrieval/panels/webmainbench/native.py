"""Native WeSearch library executor and evaluator for WebMainBench extraction.

The executor calls current ``wesearch.fetch.html_to_text.html_to_text``.
It does not launch Sagent or KnowOp.
"""
# pyright: reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportMissingImports=false

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import importlib

from configgle import Fig

from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.data import (
    ensure_wesearch_on_path,
    find_asset,
    iter_jsonl,
    require_memory_headroom,
)
from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download import (
    AssetDownloadError,
    ensure_component_assets,
)
from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.scorers import (
    normalized_char_similarity,
    token_f1,
)
from evalarium.experimental.gabriel.benchmarks.core.execution import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
)


if TYPE_CHECKING:
    from pathlib import Path

    from evalarium.experimental.gabriel.benchmarks.core.manifest.facts import (
        BenchmarkCase,
        PanelDefinition,
    )


class WebMainBenchExecutor:
    """Extract WebMainBench pages with the local WeSearch library."""

    class Config(Fig["WebMainBenchExecutor"]):
        extractor: str = "html2text"
        """Native WeSearch extractor passed to ``html_to_text``."""

    def __init__(self, config: Config) -> None:
        self.extractor = config.extractor

    def execute_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        candidate: Mapping[str, Any],
        runtime: Mapping[str, Any],
    ) -> BenchmarkExecutionResult:
        """Run declared WebMainBench cases against the local WeSearch library.

        Args:
          panel: The panel to execute.
          cases: Its selected cases.
          candidate: The system under test.
          runtime: Run-wide settings.

        Returns:
          execution: The native output, before scoring.

        """
        del candidate
        if not cases:
            return BenchmarkExecutionResult(
                status="unavailable",
                failure_reason="panel declares no runnable cases",
                provenance={"panel": panel.identity},
            )
        try:
            ensure_component_assets("web_knowledge_access")
        except (AssetDownloadError, OSError, ValueError, MemoryError) as error:
            return BenchmarkExecutionResult(
                status="unavailable",
                failure_reason=f"WebMainBench assets are not available: {error}",
                provenance={"panel": panel.identity},
            )
        inputs = find_asset(
            "web_knowledge_access",
            "artifacts",
            "webmainbench",
            "inputs.jsonl",
        )
        gold = find_asset(
            "web_knowledge_access",
            "artifacts",
            "webmainbench",
            "dev_val_gt.jsonl",
        )
        if inputs is None or gold is None:
            return BenchmarkExecutionResult(
                status="unavailable",
                failure_reason="local WebMainBench inputs or gold are not available",
                provenance={"panel": panel.identity},
            )
        wesearch_repo = runtime.get("WESEARCH_REPO")
        if (
            ensure_wesearch_on_path(
                wesearch_repo if isinstance(wesearch_repo, str) else None,
            )
            is None
        ):
            return BenchmarkExecutionResult(
                status="unavailable",
                failure_reason="local WeSearch library is not available",
                provenance={"panel": panel.identity},
            )
        try:
            require_memory_headroom(
                needed_bytes=min(inputs.stat().st_size, 64 * 1024 * 1024),
            )
            rows = _extract_cases(inputs, gold, cases, extractor=self.extractor)
        except ImportError as error:
            return BenchmarkExecutionResult(
                status="unavailable",
                failure_reason=f"WeSearch library import failed: {error}",
                provenance={"panel": panel.identity},
            )
        except MemoryError as error:
            return BenchmarkExecutionResult(
                status="unavailable",
                failure_reason=str(error),
                provenance={"panel": panel.identity},
            )
        return BenchmarkExecutionResult(
            status="complete",
            output={"cases": rows, "panel": panel.name},
            provenance={
                "native_runner": "wesearch-library",
                "native_panel": panel.identity,
                "extractor": self.extractor,
                "inputs": str(inputs),
            },
        )


class WebMainBenchEvaluator:
    """Translate native extraction rows into benchmark results."""

    class Config(Fig["WebMainBenchEvaluator"]):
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
        """Score native extraction rows without inventing aggregate metrics.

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
            str(row.get("case_id")): row
            for row in rows
            if isinstance(row, Mapping) and row.get("case_id") is not None
        }
        benchmark = str(
            panel.metadata.get("benchmark", "wesearch-web-knowledge-access"),
        )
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
                        or "native extraction report omitted declared case",
                        provenance=dict(execution.provenance),
                    ),
                )
                continue
            raw_metrics = row.get("metrics")
            metric_items = (
                raw_metrics.items() if isinstance(raw_metrics, Mapping) else ()
            )
            metrics = {
                str(key): float(value)
                for key, value in metric_items
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            results.append(
                CaseEvaluationResult(
                    benchmark=benchmark,
                    panel=panel.identity,
                    case_id=case.case_id,
                    split=case.split,
                    status="complete",
                    validity="valid",
                    metrics=metrics,
                    provenance=dict(execution.provenance),
                ),
            )
        return tuple(results)


def _extract_cases(
    inputs_path: Path,
    gold_path: Path,
    cases: tuple[BenchmarkCase, ...],
    *,
    extractor: str,
) -> list[dict[str, Any]]:
    html_to_text = importlib.import_module("wesearch.fetch.html_to_text").html_to_text

    wanted = {case.case_id for case in cases}
    gold = {
        str(row["track_id"]): str(row.get("groundtruth_content") or "")
        for row in iter_jsonl(gold_path)
        if str(row.get("track_id")) in wanted
    }
    rows: list[dict[str, Any]] = []
    for row in iter_jsonl(inputs_path):
        case_id = str(row.get("track_id") or "")
        if case_id not in wanted:
            continue
        html = str(row.get("clean_html") or "")
        match extractor:
            case "html2text" | "trafilatura" | "raw" | "markdownify":
                selected = extractor
            case _:
                raise ValueError(f"unsupported extractor: {extractor}")
        predicted = html_to_text(
            html,
            url=str(row.get("url") or ""),
            extractor=selected,
        )
        reference = gold.get(case_id, "")
        rows.append(
            {
                "case_id": case_id,
                "metrics": {
                    "token_f1": token_f1(predicted, reference),
                    "char_similarity": normalized_char_similarity(predicted, reference),
                },
            },
        )
        if len(rows) == len(wanted):
            break
    return rows


__all__ = ["WebMainBenchEvaluator", "WebMainBenchExecutor"]
