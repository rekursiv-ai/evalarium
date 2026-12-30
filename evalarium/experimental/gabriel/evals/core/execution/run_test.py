from __future__ import annotations

from typing import TYPE_CHECKING

import json

from configgle import Fig

import pytest

from evalarium.experimental.gabriel.benchmarks.core.benchmark import Benchmark, Panel
from evalarium.experimental.gabriel.campaigns.core.adapters.trackinizer.environment import (
    TrackinizerAdapter,
)
from evalarium.experimental.gabriel.campaigns.core.campaign import Campaign
from evalarium.experimental.gabriel.evals.core.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.batch import EvaluationRunner
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    ExecutionResult,
)
from evalarium.experimental.gabriel.evals.core.execution.executors.benchmark import (
    BenchmarkRunExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.executors.benchmark_test import (
    FakeCaseProvider,
    FakePanelEvaluator,
    FakePanelExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.prepare import (
    bind_trackinizer_adapter,
    prepare_run,
    render_evaluation_prompt,
)
from evalarium.experimental.gabriel.evals.core.execution.run import (
    _execute_session,
    _run_trackinizer_phases,
    run_evaluation,
)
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


class _MissingResultCollector:
    class Config(Fig["_MissingResultCollector"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def collect(self, execution: ExecutionResult, *, run_id: str) -> ExecutionResult:
        del execution, run_id
        raise FileNotFoundError("terminal score missing")


@pytest.mark.parametrize(
    ("execution_failed", "reason"),
    [
        (True, "panel failed"),
        (False, "collector failed: FileNotFoundError: terminal score missing"),
    ],
)
def test_collector_failure_keeps_receipt(
    tmp_path: Path,
    execution_failed: bool,
    reason: str,
) -> None:
    config = _config("collect")
    if execution_failed:
        config.executor = _FailedExecutor.Config()
    config.collector = _MissingResultCollector.Config()

    receipt = run_evaluation(config.make(), output_dir=tmp_path, run_id="collect")

    assert receipt.status == "failed"
    assert receipt.failure_reason == reason
    assert (
        json.loads((tmp_path / "collect.json").read_bytes())["failure_reason"] == reason
    )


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
    prepared_run = prepare_run(
        Evaluation(_config("one").finalized()),
        run_id="validate-one",
    )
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
    _write(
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
    other.cases = ("example-2",)
    other.executor = other_executor
    other.evaluator = FakePanelEvaluator.Config()
    topic = Benchmark.Config()
    topic.name = "example"
    topic.repo = "test"
    topic.panels["example/panel"] = panel
    topic.panels["example/other"] = other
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
    topic.selected_panels = ("other",)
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
    topic.selected_panels = ("missing",)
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

    def preflight(self, *, evidence_dir: Path | None = None) -> None:
        del evidence_dir
        _PHASE_EVENTS.append("preflight")

    def prepare(self, *, evidence_dir: Path | None = None) -> None:
        del evidence_dir
        _PHASE_EVENTS.append("prepare")

    def restore(self, *, evidence_dir: Path | None = None) -> None:
        del evidence_dir
        _PHASE_EVENTS.append("restore")

    def inspect(self, *, evidence_dir: Path | None = None) -> None:
        del evidence_dir
        _PHASE_EVENTS.append("inspect")

    def collect_artifacts(self, *, evidence_dir: Path | None = None) -> None:
        del evidence_dir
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
    evaluation = Evaluation(config)
    rendered, sources, digest = render_evaluation_prompt(
        evaluation.prompt,
        evaluation.campaigns,
    )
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
        fail_inspect: bool = False

    def __init__(self, config: Config) -> None:
        self.fail_inspect = config.fail_inspect

    def preflight(self, *, evidence_dir: Path | None = None) -> None:
        del evidence_dir

    def prepare(self, *, evidence_dir: Path | None = None) -> None:
        del evidence_dir

    def inspect(self, *, evidence_dir: Path | None = None) -> None:
        del evidence_dir
        if self.fail_inspect:
            raise RuntimeError("inspect failed")

    def collect_artifacts(self, *, evidence_dir: Path | None = None) -> dict[str, str]:
        return {"collected": "yes", "evidence_dir": str(evidence_dir)}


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


def test_trackinizer_post_failure_preserves_execution_failure(tmp_path: Path) -> None:
    config = _config("post-failure")
    config.executor = _FailedExecutor.Config()
    adapter = config.runtime.trackinizer.adapter_factory = _CollectingAdapter.Config()
    adapter.fail_inspect = True

    receipt = run_evaluation(config.make(), output_dir=tmp_path, run_id="post")

    assert receipt.status == "failed"
    assert receipt.failure_reason == "panel failed"
    assert receipt.artifacts["collected"] == "yes"
    assert (tmp_path / "post.json").is_file()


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


def test_run_trackinizer_phases_rejects_missing_adapter_and_phase(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="require a trackinizer adapter"):
        _run_trackinizer_phases(None, ("preflight",), evidence_dir=tmp_path)
    with pytest.raises(TypeError, match="does not provide required phase 'missing'"):
        _run_trackinizer_phases(object(), ("missing",), evidence_dir=tmp_path)


def test_primary_execution_exception_wins_over_post_phase_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config("primary-error")
    adapter = config.runtime.trackinizer.adapter_factory = _CollectingAdapter.Config()
    adapter.fail_inspect = True
    seen_calls: list[tuple[object, tuple[str, ...], Path]] = []

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("primary boom")

    def _record(
        adapter_obj: object,
        phases: tuple[str, ...],
        *,
        evidence_dir: Path,
    ) -> dict[str, dict[str, str]]:
        seen_calls.append((adapter_obj, phases, evidence_dir))
        if phases == ("inspect",):
            raise RuntimeError("inspect boom")
        return {}

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.evals.core.execution.run._execute_declared",
        _boom,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.evals.core.execution.run._run_trackinizer_phases",
        _record,
    )

    with pytest.raises(RuntimeError, match="primary boom"):
        run_evaluation(config.make(), output_dir=tmp_path, run_id="boom")

    assert [phases for _, phases, _ in seen_calls] == [
        ("preflight", "prepare"),
        ("inspect",),
        ("collect_artifacts",),
    ]
    assert all(
        path.name == "trackinizer" and "boom" in path.parts for _, _, path in seen_calls
    )
    assert all(obj is not None for obj, _, _ in seen_calls)


_COLLECTED: list[tuple[str, str]] = []


class _CompletedExecutor:
    launches_sagent = True

    class Config(Fig["_CompletedExecutor"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def execute(self, prepared_run: object, *, run_id: str) -> ExecutionResult:
        del prepared_run
        return ExecutionResult(status="completed", run_id=run_id)


class _RecordingCollector:
    class Config(Fig["_RecordingCollector"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def collect(self, execution: ExecutionResult, *, run_id: str) -> ExecutionResult:
        _COLLECTED.append((execution.status, f"{execution.run_id}:{run_id}"))
        return execution


def test_run_evaluation_wires_revisions_post_failure_and_collector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _COLLECTED.clear()
    config = _config("wired")
    repo = tmp_path / "repo"
    repo.mkdir()
    adapter = config.runtime.trackinizer.adapter_factory = _CollectingAdapter.Config()
    adapter.fail_inspect = True
    checked: list[Path] = []

    config.executor = _CompletedExecutor.Config()
    config.collector = _RecordingCollector.Config()

    def _rev(path: Path) -> str:
        checked.append(path)
        return "deadbeef"

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.evals.core.execution.run.checkout_revision",
        _rev,
    )

    evaluation = config.make()
    evaluation.runtime.repositories["sagent"] = repo
    receipt = run_evaluation(evaluation, output_dir=tmp_path)

    assert receipt.run_id.startswith("wired-")
    assert len(receipt.run_id.removeprefix("wired-")) == 8
    assert checked == [repo]
    assert receipt.status == "failed"
    assert (
        receipt.failure_reason
        == "Trackinizer inspect failed: RuntimeError: inspect failed"
    )
    assert _COLLECTED == []

    # Without failing inspect, collector receives the completed execution and run_id.
    adapter.fail_inspect = False
    alt_dir = tmp_path / "alt-out"
    ok_evaluation = config.make()
    ok_evaluation.runtime.repositories["sagent"] = repo
    ok_receipt = run_evaluation(ok_evaluation, output_dir=alt_dir, run_id="ok-run")
    assert ok_receipt.status == "completed"
    assert _COLLECTED == [("completed", "ok-run:ok-run")]
    assert ok_receipt.native_revisions == {"sagent": "deadbeef"}
    assert (alt_dir / "ok-run.json").is_file()
    assert str(ok_receipt.artifacts["evidence_dir"]).startswith(str(alt_dir))


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
