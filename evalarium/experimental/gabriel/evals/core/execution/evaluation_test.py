from __future__ import annotations

from typing import TYPE_CHECKING

import json

from configgle import Fig

import pytest

from evalarium.experimental.gabriel.benchmarks.core.definition.benchmark import (
    Benchmark,
    Panel,
)
from evalarium.experimental.gabriel.campaigns.core.definition.campaign import Campaign
from evalarium.experimental.gabriel.campaigns.core.execution.adapters.trackinizer.environment import (
    TrackinizerAdapter,
)
from evalarium.experimental.gabriel.evals.core.definition.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.benchmark import (
    BenchmarkRunExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.benchmark_test import (
    FakeCaseProvider,
    FakePanelEvaluator,
    FakePanelExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    ExecutionResult,
)
from evalarium.experimental.gabriel.evals.core.execution.evaluation import (
    _execute_session,
    render_prompt,
    run_evaluation,
    validate_evaluation,
)
from evalarium.experimental.gabriel.evals.core.execution.prepared_run import (
    bind_trackinizer_adapter,
    prepare_run,
)
from evalarium.experimental.gabriel.evals.core.execution.runner import EvaluationRunner
from evalarium.experimental.gabriel.shared.lib.files import sha256
from evalarium.experimental.gabriel.shared.prompts import Prompt
from evalarium.experimental.gabriel.shared.runtime import (
    EvaluationRuntime,
    Trackinizer,
    TrackinizerGraph,
)


if TYPE_CHECKING:
    from pathlib import Path

    from evalarium.experimental.gabriel.evals.core.execution.contracts import (
        PreparedRun,
    )


class NoOpExecutor:
    """Test executor that returns a configured result without native work."""

    class Config(Fig["NoOpExecutor"]):
        status: str = "complete"
        """Status written to the emitted ExecutionResult."""

        note: str = "No native work submitted."
        """Diagnostic message recorded on the result."""

    launches_sagent = True

    def __init__(self, config: Config) -> None:
        self.status = config.status
        self.note = config.note

    def execute(self, prepared_run: PreparedRun, *, run_id: str) -> ExecutionResult:
        """Return a configured result without invoking native tools."""
        return ExecutionResult(
            status=self.status,
            diagnostics={"note": self.note, "evaluation": prepared_run.run_id},
            run_id=run_id,
        )


def _config(name: str) -> Evaluation.Config:
    config = Evaluation.Config()
    config.name = name
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    config.executor = NoOpExecutor.Config()
    return config


def test_one_complete_evaluation_runs() -> None:
    evaluation = Evaluation(_config("one"))
    assert prepare_run(evaluation, run_id="check").run_id == "check"
    receipt = run_evaluation(evaluation, run_id="run")
    assert receipt.eval_id == "one"
    assert receipt.status == "complete"


def test_runner_executes_independent_evaluations() -> None:
    result = EvaluationRunner.run(
        (_config("baseline"), _config("candidate")),
        run_id_prefix="comparison",
    )
    assert [item.evaluation for item in result.executions] == ["baseline", "candidate"]
    assert result.status == "complete"


def test_runner_rejects_duplicate_evaluation_names() -> None:
    with pytest.raises(ValueError, match="names must be unique"):
        EvaluationRunner.run((_config("same"), _config("same")))


def test_runner_repetitions_are_explicit() -> None:
    result = EvaluationRunner.run((_config("one"),), repetitions=2)
    assert [item.repetition for item in result.executions] == [1, 2]


def test_runner_rejects_non_positive_repetitions() -> None:
    with pytest.raises(ValueError, match="positive"):
        EvaluationRunner.run((_config("one"),), repetitions=0)


def test_runner_applies_one_local_runtime_per_evaluation(tmp_path: Path) -> None:
    local = tmp_path / "candidate.local.json"
    priml = tmp_path / "priml-candidate"
    local.write_text(
        json.dumps({"priml": {"repository": str(priml)}}),
        encoding="utf-8",
    )

    result = EvaluationRunner.run((_config("candidate"),), local_runtimes=(local,))

    receipt = result.executions[0].receipt
    assert receipt is not None
    repositories = receipt.provenance["native_repositories"]
    assert isinstance(repositories, dict)
    assert repositories["priml"] == str(priml.resolve())


def test_runner_rejects_mismatched_local_runtimes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="local runtimes must match"):
        EvaluationRunner.run(
            (_config("one"),),
            local_runtimes=(tmp_path / "a.json", tmp_path / "b.json"),
        )


def test_runner_default_prefix_and_output_write_receipts(tmp_path: Path) -> None:
    output_dir = tmp_path / "nested" / "receipts"
    result = EvaluationRunner.run((_config("one"),), output_dir=output_dir)
    execution = result.executions[0]
    child_receipt = output_dir / "evaluation-one-r1.json"
    aggregate = output_dir / "evaluation.evaluation.json"

    assert result.evaluation == "evaluation"
    assert result.run_id == "evaluation"
    assert execution.evaluation_run_id == "evaluation"
    assert execution.run_id == "evaluation-one-r1"
    assert execution.evaluation == "one"
    assert execution.repetition == 1
    assert execution.status == "complete"
    assert execution.receipt is not None
    assert execution.receipt.run_id == "evaluation-one-r1"
    assert execution.receipt_ref == str(child_receipt)
    assert child_receipt.is_file()
    assert aggregate.is_file()

    EvaluationRunner.run((_config("one"),), output_dir=output_dir)
    assert aggregate.is_file()


class _BoomExecutor:
    """Campaign executor that fails the evaluation run."""

    class Config(Fig["_BoomExecutor"]):
        pass

    launches_sagent = True

    def __init__(self, config: Config) -> None:
        del config

    def execute(self, prepared_run: PreparedRun, *, run_id: str) -> ExecutionResult:
        del prepared_run, run_id
        raise RuntimeError("boom")


class _FailedExecutor:
    """Campaign executor that returns a failed result with a reason."""

    class Config(Fig["_FailedExecutor"]):
        pass

    launches_sagent = True

    def __init__(self, config: Config) -> None:
        del config

    def execute(self, prepared_run: PreparedRun, *, run_id: str) -> ExecutionResult:
        del prepared_run
        return ExecutionResult(
            status="failed",
            failure_reason="panel failed",
            run_id=run_id,
        )


def test_runner_records_receipt_failure_reason(tmp_path: Path) -> None:
    config = _config("one")
    config.executor = _FailedExecutor.Config()
    result = EvaluationRunner.run((config,), output_dir=tmp_path)
    execution = result.executions[0]

    assert execution.status == "failed"
    assert execution.receipt is not None
    assert execution.failure_reason == "panel failed"
    assert execution.receipt.failure_reason == "panel failed"


def test_runner_records_a_failed_evaluation(tmp_path: Path) -> None:
    output_dir = tmp_path / "nested" / "receipts"
    config = _config("one")
    config.executor = _BoomExecutor.Config()
    result = EvaluationRunner.run((config,), output_dir=output_dir)
    execution = result.executions[0]

    assert result.status == "failed"
    assert execution.status == "failed"
    assert execution.evaluation_run_id == "evaluation"
    assert execution.run_id == "evaluation-one-r1"
    assert execution.evaluation == "one"
    assert execution.repetition == 1
    assert execution.receipt is None
    assert execution.receipt_ref == str(output_dir / "evaluation-one-r1.json")
    assert execution.failure_reason == "boom"
    assert (output_dir / "evaluation.evaluation.json").is_file()


def test_evaluation_requires_a_research_subject() -> None:
    config = Evaluation.Config(name="one")
    with pytest.raises(ValueError, match="at least one campaign or benchmark"):
        Evaluation(config)


def test_validation_does_not_execute() -> None:
    prepared_run = validate_evaluation(_config("one"))
    assert prepared_run.run_id == "validate-one"


def test_benchmark_evaluation_runs_without_a_campaign_executor(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "bench"
    config.benchmarks = (Benchmark.Config(),)
    executor = BenchmarkRunExecutor.Config()
    executor.dry_run = True
    config.executor = executor
    receipt = run_evaluation(
        Evaluation(config, output_dir=tmp_path),
        run_id="bench-run",
    )
    assert receipt.status == "dry_run"


def _write(path: Path, value: object) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _measured_topic(tmp_path: Path, *, fail: bool = False) -> Benchmark.Config:
    facts_path = _write(
        tmp_path / "benchmark.json",
        {
            "name": "example",
            "objective": "measure",
            "repo": "test",
            "topic": "example",
            "categories": [
                {
                    "name": "example",
                    "objective": "measure",
                    "panels": [
                        {
                            "name": "panel",
                            "objective": "measure",
                            "cases": [{"case_id": "example-1"}],
                        },
                        {
                            "name": "other",
                            "objective": "measure",
                            "cases": [{"case_id": "example-2"}],
                        },
                    ],
                },
            ],
        },
    )
    executor = FakePanelExecutor.Config()
    executor.fail = fail
    panel = Panel.Config()
    panel.executor = executor
    panel.evaluator = FakePanelEvaluator.Config()
    panel.case_provider = FakeCaseProvider.Config()
    other_executor = FakePanelExecutor.Config()
    other_executor.fail = fail
    other = Panel.Config()
    other.executor = other_executor
    other.evaluator = FakePanelEvaluator.Config()
    topic = Benchmark.Config()
    topic.topic = facts_path
    topic.panel_bindings["example/panel"] = panel
    topic.panel_bindings["example/other"] = other
    return topic


def test_evaluation_launches_sagent_without_a_campaign_then_scores_benchmarks(
    tmp_path: Path,
) -> None:
    config = Evaluation.Config()
    config.name = "task"
    config.benchmarks = (_measured_topic(tmp_path),)
    config.executor = NoOpExecutor.Config()
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="task-run")
    assert receipt.status == "complete"
    assert receipt.campaign_id == "task"


def test_evaluation_runs_declared_campaigns_then_benchmarks(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "combo"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    config.benchmarks = (_measured_topic(tmp_path),)
    config.executor = NoOpExecutor.Config()
    receipt = run_evaluation(
        Evaluation(config, output_dir=tmp_path),
        run_id="combo-run",
    )
    assert receipt.status == "complete"


def test_evaluation_panel_selection_applies_with_a_campaign_executor(
    tmp_path: Path,
) -> None:
    config = Evaluation.Config()
    config.name = "combo-live"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    topic = _measured_topic(tmp_path)
    topic.panels = ("other",)
    config.benchmarks = (topic,)
    executor = NoOpExecutor.Config()
    executor.status = "complete"
    config.executor = executor
    receipt = run_evaluation(
        Evaluation(config, output_dir=tmp_path),
        run_id="combo-live",
    )
    assert receipt.status == "complete"
    assert [
        key.removeprefix("example:").removesuffix(".score")
        for key in receipt.metrics
        if key.endswith(".score")
    ] == ["example/other"]


def test_merged_campaign_and_benchmark_keep_a_failed_benchmark(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "combo-fail"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    topic = _measured_topic(tmp_path)
    topic.panels = ("missing",)
    config.benchmarks = (topic,)
    config.executor = NoOpExecutor.Config()
    receipt = run_evaluation(
        Evaluation(config, output_dir=tmp_path),
        run_id="combo-fail",
    )
    assert receipt.status == "failed"


def test_merged_campaign_and_benchmark_keep_an_incomplete_benchmark(
    tmp_path: Path,
) -> None:
    config = Evaluation.Config()
    config.name = "combo-incomplete"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    config.benchmarks = (_measured_topic(tmp_path, fail=True),)
    config.executor = NoOpExecutor.Config()
    receipt = run_evaluation(
        Evaluation(config, output_dir=tmp_path),
        run_id="combo-incomplete",
    )
    assert receipt.status == "incomplete"


def test_evaluation_run_records_prompt_and_input_digests(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.md"
    input_path = tmp_path / "input.json"
    prompt_path.write_text("rendered prompt", encoding="utf-8")
    input_path.write_text("{}", encoding="utf-8")
    prompt = Prompt.Config()
    prompt.blocks["main"] = prompt_path
    config = _config("hashed")
    config.prompt = prompt
    config.inputs = (input_path,)

    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="hashed")

    prompt_sha256 = receipt.provenance["prompt_sha256"]
    prompt_sources = receipt.provenance["prompt_sources"]
    assert isinstance(prompt_sha256, str)
    assert len(prompt_sha256) == 64
    assert prompt_sources == [str(prompt_path)]
    assert receipt.input_digests[input_path.name] == sha256(input_path)


_PHASE_EVENTS: list[str] = []


class _FakeTrackinizerAdapter:
    """Trackinizer adapter fake that records lifecycle steps in call order."""

    class Config(Fig["_FakeTrackinizerAdapter"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def preflight(self) -> None:
        _PHASE_EVENTS.append("preflight")

    def prepare(self) -> None:
        _PHASE_EVENTS.append("prepare")

    def restore(self) -> None:
        _PHASE_EVENTS.append("restore")

    def inspect(self) -> None:
        _PHASE_EVENTS.append("inspect")

    def collect_artifacts(self) -> None:
        _PHASE_EVENTS.append("collect_artifacts")


def test_evaluation_builds_trackinizer_adapter_for_a_sagent_graph(
    tmp_path: Path,
) -> None:
    config = _config("trackinizer-graph")
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "t"
    runtime.trackinizer.graph = graph
    config.runtime = runtime

    evaluation = Evaluation(config, output_dir=tmp_path)
    bind_trackinizer_adapter(evaluation)

    assert isinstance(evaluation.trackinizer_adapter, TrackinizerAdapter)
    assert evaluation.trackinizer_adapter.target is evaluation.target
    no_graph = Evaluation(_config("no-graph"), output_dir=tmp_path)
    bind_trackinizer_adapter(no_graph)
    assert no_graph.trackinizer_adapter is None


def test_evaluation_runs_trackinizer_lifecycle_in_order(tmp_path: Path) -> None:
    _PHASE_EVENTS.clear()
    config = _config("trackinizer-lifecycle")
    runtime = config.runtime
    assert isinstance(runtime, EvaluationRuntime.Config)
    trackinizer = runtime.trackinizer
    assert isinstance(trackinizer, Trackinizer.Config)
    trackinizer.adapter_factory = _FakeTrackinizerAdapter.Config()

    run_evaluation(
        Evaluation(config, output_dir=tmp_path),
        run_id="trackinizer-lifecycle",
    )

    assert _PHASE_EVENTS == ["preflight", "prepare", "inspect", "collect_artifacts"]


def test_render_prompt_hashes_the_evaluation_prompt(tmp_path: Path) -> None:
    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("hello", encoding="utf-8")
    prompt = Prompt.Config()
    prompt.blocks["main"] = prompt_path
    config = _config("prompted")
    config.prompt = prompt
    rendered, sources, digest = render_prompt(Evaluation(config))
    assert rendered == "hello"
    assert sources == (str(prompt_path),)
    assert digest is not None


def test_run_evaluation_requires_an_executor_for_sagent() -> None:
    evaluation = Evaluation(_config("one"))
    evaluation.executor = None
    with pytest.raises(ValueError, match="requires an executor"):
        run_evaluation(evaluation)
    with pytest.raises(ValueError, match="requires an executor"):
        _execute_session(evaluation, prepare_run(evaluation, run_id="r"))


def test_failed_sagent_session_skips_benchmarks(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "failed-session"
    config.benchmarks = (_measured_topic(tmp_path),)
    config.executor = _FailedExecutor.Config()
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="failed")
    assert receipt.status == "failed"


def test_dry_run_session_skips_benchmark_execution(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "dry-session"
    config.benchmarks = (_measured_topic(tmp_path),)
    executor = NoOpExecutor.Config()
    executor.status = "dry_run"
    config.executor = executor
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="dry")
    assert receipt.status == "dry_run"


def test_evaluation_without_session_or_benchmarks_fails() -> None:
    evaluation = Evaluation(_config("one"))
    evaluation.campaigns.clear()
    evaluation.benchmarks = ()
    evaluation.executor = None
    with pytest.raises(ValueError, match="at least one campaign or benchmark"):
        run_evaluation(evaluation, run_id="empty")


class _SkillExecutor:
    class Config(Fig["_SkillExecutor"]):
        pass

    launches_sagent = True

    def __init__(self, config: Config) -> None:
        del config

    def execute(self, prepared_run: PreparedRun, *, run_id: str) -> ExecutionResult:
        del prepared_run
        return ExecutionResult(
            status="complete",
            artifacts={
                "skill_sources": ["skill.md"],
                "skill_digests": {"skill.md": "abc"},
            },
            run_id=run_id,
        )


class _CollectingAdapter:
    class Config(Fig["_CollectingAdapter"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def preflight(self) -> None:
        return None

    def prepare(self) -> None:
        return None

    def inspect(self) -> None:
        return None

    def collect_artifacts(self) -> dict[str, str]:
        return {"collected": "yes"}


def test_receipt_records_skills_model_and_collected_artifacts(tmp_path: Path) -> None:
    config = _config("provenance")
    config.executor = _SkillExecutor.Config()
    runtime = config.runtime
    assert isinstance(runtime, EvaluationRuntime.Config)
    runtime.sagent.model_provider = "openai"
    runtime.sagent.model = "gpt"
    trackinizer = runtime.trackinizer
    assert isinstance(trackinizer, Trackinizer.Config)
    trackinizer.adapter_factory = _CollectingAdapter.Config()
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="prov")
    assert receipt.provenance["skill_sources"] == ["skill.md"]
    assert receipt.provenance["skill_digests"] == {"skill.md": "abc"}
    assert receipt.provenance["sagent_model"] == "openai/gpt"
    assert receipt.artifacts["collected"] == "yes"


def test_evaluation_restores_trackinizer_when_initial_export_is_set(
    tmp_path: Path,
) -> None:
    _PHASE_EVENTS.clear()
    config = _config("trackinizer-restore")
    runtime = config.runtime
    assert isinstance(runtime, EvaluationRuntime.Config)
    trackinizer = runtime.trackinizer
    assert isinstance(trackinizer, Trackinizer.Config)
    trackinizer.adapter_factory = _FakeTrackinizerAdapter.Config()
    trackinizer.initial_export = tmp_path / "seed.jsonl"

    run_evaluation(
        Evaluation(config, output_dir=tmp_path),
        run_id="trackinizer-restore",
    )

    assert _PHASE_EVENTS == [
        "preflight",
        "prepare",
        "restore",
        "inspect",
        "collect_artifacts",
    ]


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
