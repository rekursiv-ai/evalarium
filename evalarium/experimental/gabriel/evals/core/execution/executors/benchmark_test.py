"""Tests for executing named benchmark definitions inside an evaluation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import json

from configgle import Fig

import pytest

from evalarium.experimental.gabriel.benchmarks.core.benchmark import Benchmark, Panel
from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
)
from evalarium.experimental.gabriel.benchmarks.core.manifest.facts import (
    BenchmarkCase,
    PanelDefinition,
)
from evalarium.experimental.gabriel.evals.core.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    BenchmarkSettings,
    ComponentContext,
)
from evalarium.experimental.gabriel.evals.core.execution.executors.benchmark import (
    BenchmarkRunExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.prepare import prepare_run
from evalarium.experimental.gabriel.shared.runtime import SagentModel


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from treekle import PlainTree


class FakePanelExecutor:
    """Return the candidate and runtime so the handoff is observable."""

    class Config(Fig["FakePanelExecutor"]):
        fail: bool = False
        """Raise during panel execution when true."""

    def __init__(self, config: Config) -> None:
        self.fail = config.fail

    def execute_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        candidate: Mapping[str, object],
        runtime: Mapping[str, object],
    ) -> BenchmarkExecutionResult:
        del panel, cases
        if self.fail or candidate.get("fail"):
            raise RuntimeError("panel failed")
        return BenchmarkExecutionResult(
            status="complete",
            output={**candidate, **runtime},
        )


class FakePanelEvaluator:
    """Give each case a fixed score and expose candidate fields as metrics."""

    class Config(Fig["FakePanelEvaluator"]):
        fail_case: str = ""
        """Mark this case uncounted with a failure reason when set."""

        counted_warning: str = ""
        """Attach a failure reason to counted cases to verify it is ignored."""

    def __init__(self, config: Config) -> None:
        self.fail_case = config.fail_case
        self.counted_warning = config.counted_warning

    def evaluate_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        execution: BenchmarkExecutionResult,
    ) -> tuple[CaseEvaluationResult, ...]:
        output = execution.output
        present: set[str] = set()
        if isinstance(output, dict):
            present = {str(key) for key in cast(dict[object, object], output)}
        return tuple(
            CaseEvaluationResult(
                benchmark="example",
                panel=panel.identity,
                case_id=case.case_id,
                split=case.split,
                status="failed" if case.case_id == self.fail_case else "complete",
                failure_reason=(
                    "case exploded"
                    if case.case_id == self.fail_case
                    else self.counted_warning or None
                ),
                artifacts={"report": f"{case.case_id}.json"}
                if case.case_id == "provided"
                else {},
                metrics={
                    "score": 0.75,
                    **{
                        f"saw_{key}": 1.0
                        for key in ("candidate_manifest", "extra", "knob", "mode")
                        if key in present
                    },
                },
            )
            for case in cases
        )


class FakeCaseProvider:
    """Materialize one case without inventing another benchmark definition."""

    class Config(Fig["FakeCaseProvider"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def cases(
        self,
        *,
        panel: PanelDefinition,
        runtime: Mapping[str, object],
    ) -> Iterable[BenchmarkCase]:
        del runtime
        return (BenchmarkCase(case_id="provided", panel=panel.identity),)


def _write(path: Path, data: PlainTree) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _topic(tmp_path: Path, name: str = "example") -> Benchmark.Config:
    """Create a real Configgle topic backed by a factual benchmark manifest."""
    _write(
        tmp_path / f"{name}-benchmark.json",
        {
            "name": name,
            "objective": "measure",
            "repo": "test",
            "topic": name,
            "categories": [
                {
                    "name": name,
                    "objective": "measure",
                    "panels": [
                        {
                            "name": "panel",
                            "objective": "measure",
                            "cases": [{"case_id": f"{name}-1"}],
                        },
                        {
                            "name": "other",
                            "objective": "measure",
                            "cases": [{"case_id": f"{name}-2"}],
                        },
                    ],
                },
            ],
        },
    )

    panel = Panel.Config()
    panel.executor = FakePanelExecutor.Config()
    panel.evaluator = FakePanelEvaluator.Config()
    panel.case_provider = FakeCaseProvider.Config()
    other = Panel.Config()
    other.cases = (f"{name}-2",)
    other.executor = FakePanelExecutor.Config()
    other.evaluator = FakePanelEvaluator.Config()

    topic = Benchmark.Config()
    topic.name = name
    topic.repo = "test"
    topic.panels[f"{name}/panel"] = panel
    topic.panels[f"{name}/other"] = other
    return topic


def _executor(**fields: object) -> BenchmarkRunExecutor.Config:
    config = BenchmarkRunExecutor.Config()
    for name, value in fields.items():
        setattr(config, name, value)
    return config


def _evaluation(
    tmp_path: Path,
    executor: BenchmarkRunExecutor.Config,
    *,
    benchmark: Benchmark.Config | None = None,
    benchmarks: tuple[Benchmark.Config, ...] = (),
) -> ComponentContext:
    config = Evaluation.Config()
    config.name = "bench-eval"
    attached = list(benchmarks)
    if benchmark is not None:
        attached.append(benchmark)
    config.benchmarks = {item.name: item for item in attached}
    config.benchmark_settings = {
        name: BenchmarkSettings(executor=executor) for name in config.benchmarks
    }
    executor.runtime.setdefault("mode", "test")
    evaluation = Evaluation(config, output_dir=tmp_path / "runs")
    context = next(iter(evaluation.component_contexts.values()))
    return replace(context, benchmarks=tuple(evaluation.benchmarks.values()))


def _executes(run: ComponentContext) -> BenchmarkRunExecutor:
    assert isinstance(run.benchmark_executor, BenchmarkRunExecutor)
    return run.benchmark_executor


def test_a_named_benchmark_runs_its_panels(tmp_path: Path) -> None:
    run = _evaluation(
        tmp_path,
        _executor(runtime={"knob": 2}),
        benchmark=_topic(tmp_path),
    )

    result = _executes(run).execute(
        prepare_run(run, run_id="r1"),
        run_id="r1",
        candidate={"extra": 1},
    )

    assert (result.status, result.run_id) == ("complete", "r1")
    assert result.metrics["example:example/panel.score"] == 0.75
    assert result.metrics["benchmark_complete"] == 1.0
    assert result.metrics["benchmark_count"] == 1.0
    report = Path(str(result.artifacts["benchmark_report"]))
    assert report.is_file()
    assert result.artifacts["benchmark_reports"] == {"example": str(report)}
    assert result.diagnostics == {
        "benchmarks": ["example"],
        "expected_cases": 2,
        "observed_cases": 2,
    }
    for key in ("extra", "knob", "mode"):
        assert result.metrics[f"example:example/panel.saw_{key}"] == 1.0


def test_candidate_context_reaches_panels(tmp_path: Path) -> None:
    run = _evaluation(tmp_path, _executor(), benchmark=_topic(tmp_path))
    prepared_run = prepare_run(run, run_id="planned")

    result = _executes(run).execute(
        prepared_run,
        run_id="r1",
        candidate={"candidate_manifest": {}},
    )

    assert result.status == "complete"
    assert result.metrics["example:example/panel.saw_candidate_manifest"] == 1.0


def test_all_named_benchmarks_run(tmp_path: Path) -> None:
    run = _evaluation(
        tmp_path,
        _executor(),
        benchmarks=tuple(_topic(tmp_path, name) for name in ("first", "second")),
    )

    result = _executes(run).execute(prepare_run(run, run_id="r1"), run_id="r1")

    assert result.status == "complete"
    reports = result.artifacts["benchmark_reports"]
    assert isinstance(reports, dict)
    assert set(reports) == {"first", "second"}
    assert "benchmark_report" not in result.artifacts


def test_one_named_benchmark_can_be_selected(tmp_path: Path) -> None:
    run = _evaluation(tmp_path, _executor(), benchmarks=(_topic(tmp_path, "second"),))

    result = _executes(run).execute(prepare_run(run, run_id="r1"), run_id="r1")

    assert result.diagnostics["benchmarks"] == ["second"]


def test_selected_panels_are_executed(tmp_path: Path) -> None:
    topic = _topic(tmp_path)
    topic.selected_panels = ("other",)
    run = _evaluation(tmp_path, _executor(), benchmark=topic)

    result = _executes(run).execute(prepare_run(run, run_id="r1"), run_id="r1")

    assert result.status == "complete"
    assert [
        key.removeprefix("example:").removesuffix(".score")
        for key in result.metrics
        if key.endswith(".score")
    ] == ["example/other"]


def test_empty_benchmark_definition_fails_the_run(tmp_path: Path) -> None:
    run = _evaluation(tmp_path, _executor(), benchmark=Benchmark.Config())

    result = _executes(run).execute(prepare_run(run, run_id="r1"), run_id="r1")

    assert result.status == "failed"
    assert "benchmark name must not be empty" in (result.failure_reason or "")


def test_selected_cases_are_executed(tmp_path: Path) -> None:
    topic = _topic(tmp_path)
    topic.cases = ("provided",)
    run = _evaluation(tmp_path, _executor(), benchmark=topic)

    result = _executes(run).execute(prepare_run(run, run_id="r1"), run_id="r1")

    assert result.status == "complete"
    assert result.diagnostics["expected_cases"] == 1


def test_an_unknown_case_fails_the_run(tmp_path: Path) -> None:
    topic = _topic(tmp_path)
    topic.cases = ("missing",)
    run = _evaluation(tmp_path, _executor(), benchmark=topic)

    result = _executes(run).execute(prepare_run(run, run_id="r1"), run_id="r1")

    assert result.status == "failed"
    assert "unknown benchmark cases: missing" in (result.failure_reason or "")


def test_an_evaluation_without_benchmarks_fails_the_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one campaign or benchmark"):
        _evaluation(tmp_path, _executor())


def test_dry_run_skips_panel_execution(tmp_path: Path) -> None:
    run = _evaluation(tmp_path, _executor(dry_run=True), benchmark=_topic(tmp_path))

    result = _executes(run).execute(prepare_run(run, run_id="r1"), run_id="r1")

    assert result.status == "dry_run"
    assert result.run_id == "r1"
    assert isinstance(result.diagnostics, dict)
    assert "note" in result.diagnostics


def test_execute_forwards_case_artifacts_and_sagent_settings(tmp_path: Path) -> None:
    topic = _topic(tmp_path)
    topic.cases = ("provided",)
    run = _evaluation(tmp_path, _executor(), benchmark=topic)
    prepared = prepare_run(run, run_id="r1")
    sagent_cfg = SagentModel.Config()
    sagent_cfg.model = "m1"
    sagent_cfg.effort = "high"
    prepared = replace(prepared, sagent=sagent_cfg.make())

    result = _executes(run).execute(prepared, run_id="r1")

    assert result.status == "complete"
    assert result.run_id == "r1"
    assert result.artifacts["benchmark_case_artifacts"] == {
        "example": {"example/panel::provided": {"report": "provided.json"}},
    }


def test_incomplete_panel_reports_incomplete_and_first_uncounted_reason(
    tmp_path: Path,
) -> None:
    topic = _topic(tmp_path)
    first = FakePanelEvaluator.Config()
    first.counted_warning = "ignored warning"
    second = FakePanelEvaluator.Config()
    second.fail_case = "example-2"
    panel_item = topic.panels["example/panel"]
    other_item = topic.panels["example/other"]
    assert isinstance(panel_item, Panel.Config)
    assert isinstance(other_item, Panel.Config)
    panel_item.evaluator = first
    other_item.evaluator = second
    run = _evaluation(tmp_path, _executor(), benchmark=topic)

    result = _executes(run).execute(prepare_run(run, run_id="r1"), run_id="r1")

    assert result.status == "incomplete"
    assert result.failure_reason == "case exploded"


def test_execute_requires_prepared_benchmarks(tmp_path: Path) -> None:
    run = _evaluation(tmp_path, _executor(), benchmark=_topic(tmp_path))
    prepared = prepare_run(run, run_id="r1")
    empty = replace(prepared, benchmarks=())

    result = _executes(run).execute(empty, run_id="r1")
    assert result.status == "failed"
    assert result.run_id == "r1"
    assert result.failure_reason is not None
    assert result.failure_reason.startswith("ValueError: ")
    assert "requires an evaluation benchmark" in result.failure_reason


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
