from __future__ import annotations

from typing import TYPE_CHECKING, cast

import json

from configgle import Fig

import pytest

from evalarium.experimental.gabriel.benchmarks.core.benchmark import (
    Benchmark,
    Panel,
)
from evalarium.experimental.gabriel.campaigns.core.adapters.trackinizer.environment import (
    TrackinizerAdapter,
)
from evalarium.experimental.gabriel.campaigns.core.campaign import Campaign
from evalarium.experimental.gabriel.evals.core.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.evidence.receipts import RunReceipt
from evalarium.experimental.gabriel.evals.core.execution.batch import EvaluationRunner
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    BenchmarkSettings,
    ComponentSettings,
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
    _aggregate_bound_receipts,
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
    config.campaign_settings["campaign"] = ComponentSettings(
        session=NoOpExecutor.Config(),
    )
    return config


def test_one_complete_evaluation_runs() -> None:
    evaluation = Evaluation(_config("one"))
    assert (
        prepare_run(
            evaluation.component_contexts["campaign", "campaign"],
            run_id="check",
        ).run_id
        == "check"
    )
    receipt = run_evaluation(evaluation, run_id="run")
    assert receipt.eval_id == "one"
    assert receipt.status == "complete"


def test_named_campaigns_run_as_independent_child_receipts(tmp_path: Path) -> None:
    config = Evaluation.Config(name="nested", benchmarks={})
    config.campaigns["first"] = Campaign.Config(name="first")
    config.campaigns["second"] = Campaign.Config(name="second")
    config.campaign_settings["first"] = ComponentSettings(session=NoOpExecutor.Config())
    config.campaign_settings["second"] = ComponentSettings(
        session=NoOpExecutor.Config(),
    )

    evaluation = Evaluation(config, output_dir=tmp_path)
    receipt = run_evaluation(
        evaluation,
        run_id="nested-run",
    )

    assert receipt.status == "complete"
    component_receipts = cast(
        dict[str, dict[str, object]],
        receipt.artifacts["component_receipts"],
    )
    assert set(component_receipts) == {"first", "second"}
    assert component_receipts["first"]["run_id"] == "nested-run-campaign-first"
    assert component_receipts["second"]["run_id"] == "nested-run-campaign-second"
    assert (tmp_path / "nested-run-campaign-first.json").is_file()
    assert (tmp_path / "nested-run-campaign-second.json").is_file()
    assert (tmp_path / "nested-run.json").is_file()
    assert receipt.eval_id == "nested"
    assert receipt.provenance["base_config_sha256"] == evaluation.base_config_sha256
    assert (
        receipt.provenance["resolved_config_sha256"]
        == evaluation.resolved_config_sha256
    )
    components = receipt.provenance["components"]
    assert isinstance(components, dict)
    assert components["first"] == {
        "run_id": "nested-run-campaign-first",
        "eval_id": "nested.first",
    }
    assert receipt.component("first").run_id == "nested-run-campaign-first"


def test_shared_component_names_keep_separate_receipts(tmp_path: Path) -> None:
    config = Evaluation.Config(name="shared")
    config.campaigns["same"] = Campaign.Config(name="same")
    config.campaign_settings["same"] = ComponentSettings(session=NoOpExecutor.Config())
    config.benchmarks = {"same": Benchmark.Config()}
    receipt = run_evaluation(
        Evaluation(config, output_dir=tmp_path),
        run_id="shared-run",
    )

    component_receipts = receipt.artifacts["component_receipts"]
    assert isinstance(component_receipts, dict)
    assert set(component_receipts) == {
        "campaign:same",
        "benchmark:same",
    }
    assert receipt.component("campaign:same").eval_id == "shared.campaign:same"
    assert receipt.component("benchmark:same").eval_id == "shared.benchmark:same"


def test_parent_receipt_keeps_child_metrics_and_status(tmp_path: Path) -> None:
    config = Evaluation.Config(name="mixed")
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    failed = NoOpExecutor.Config()
    failed.status = "failed"
    config.campaign_settings["campaign"] = ComponentSettings(session=failed)
    config.benchmarks = {"bench": Benchmark.Config()}
    executor = BenchmarkRunExecutor.Config()
    executor.dry_run = True
    config.benchmark_settings["bench"] = BenchmarkSettings(executor=executor)
    receipt = run_evaluation(
        Evaluation(config, output_dir=tmp_path / "nested" / "out"),
        run_id="mixed-run",
    )

    assert receipt.status == "failed"
    assert receipt.component("campaign").status == "failed"
    assert receipt.component("bench").status == "dry_run"
    assert (tmp_path / "nested" / "out" / "mixed-run.json").is_file()


def test_a_failed_campaign_does_not_block_its_sibling(tmp_path: Path) -> None:
    config = Evaluation.Config(name="siblings")
    config.campaigns["first"] = Campaign.Config(name="first")
    config.campaigns["second"] = Campaign.Config(name="second")
    config.campaign_settings["first"] = ComponentSettings(
        session=_BoomExecutor.Config(),
    )
    config.campaign_settings["second"] = ComponentSettings(
        session=NoOpExecutor.Config(),
    )
    receipt = run_evaluation(
        Evaluation(config, output_dir=tmp_path),
        run_id="siblings",
    )

    assert receipt.status == "failed"
    assert receipt.component("first").status == "failed"
    assert receipt.component("first").failure_reason == "RuntimeError: boom"
    assert receipt.component("second").status == "complete"
    assert (tmp_path / "siblings-campaign-second.json").is_file()


def test_parent_receipt_creates_missing_output_directories(tmp_path: Path) -> None:
    evaluation = Evaluation(_config("one"))
    child = RunReceipt(
        campaign_id="campaign",
        eval_id="one.campaign",
        run_id="child",
        status="complete",
    )
    output_dir = tmp_path / "missing" / "receipts"
    receipt = _aggregate_bound_receipts(
        evaluation,
        {"campaign": child},
        run_id="parent",
        output_dir=output_dir,
    )

    assert receipt.run_id == "parent"
    assert (output_dir / "parent.json").is_file()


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
    repositories = receipt.component("campaign").provenance["native_repositories"]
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
    config.campaign_settings["campaign"].session = _FailedExecutor.Config()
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
        config.campaign_settings["campaign"].session = _FailedExecutor.Config()
    config.campaign_settings["campaign"].collector = _MissingResultCollector.Config()

    receipt = run_evaluation(config.make(), output_dir=tmp_path, run_id="collect")

    assert receipt.status == "failed"
    assert receipt.failure_reason == reason
    assert (
        json.loads((tmp_path / "collect.json").read_bytes())["failure_reason"] == reason
    )


def test_runner_records_a_failed_evaluation(tmp_path: Path) -> None:
    output_dir = tmp_path / "nested" / "receipts"
    config = _config("one")
    config.campaign_settings["campaign"].session = _BoomExecutor.Config()
    result = EvaluationRunner.run((config,), output_dir=output_dir)
    execution = result.executions[0]

    assert result.status == "failed"
    assert execution.status == "failed"
    assert execution.evaluation_run_id == "evaluation"
    assert execution.run_id == "evaluation-one-r1"
    assert execution.evaluation == "one"
    assert execution.repetition == 1
    assert execution.receipt is not None
    assert execution.receipt_ref == str(output_dir / "evaluation-one-r1.json")
    assert execution.failure_reason == "RuntimeError: boom"
    assert (output_dir / "evaluation.evaluation.json").is_file()


def test_evaluation_requires_a_research_subject() -> None:
    config = Evaluation.Config(name="one")
    with pytest.raises(ValueError, match="at least one campaign or benchmark"):
        Evaluation(config)


def test_validation_does_not_execute() -> None:
    prepared_run = prepare_run(
        Evaluation(_config("one").finalized()).component_contexts[
            "campaign",
            "campaign",
        ],
        run_id="validate-one",
    )
    assert prepared_run.run_id == "validate-one"


def test_benchmark_evaluation_runs_without_a_campaign_executor(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "bench"
    config.benchmarks = {"bench": Benchmark.Config()}
    executor = BenchmarkRunExecutor.Config()
    executor.dry_run = True
    config.benchmark_settings["bench"] = BenchmarkSettings(executor=executor)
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
    config.benchmarks = {"bench": _measured_topic(tmp_path)}
    config.benchmark_settings["bench"] = BenchmarkSettings(
        session=NoOpExecutor.Config(),
    )
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="task-run")
    assert receipt.status == "complete"
    assert receipt.component("bench").eval_id == "task.bench"


@pytest.mark.parametrize("campaign_fails", [False, True])
def test_named_benchmark_receives_only_its_own_session_result(
    tmp_path: Path,
    campaign_fails: bool,
) -> None:
    config = Evaluation.Config(
        name="independent",
        campaigns={"campaign": Campaign.Config(name="campaign")},
        benchmarks={
            "plain": _measured_topic(tmp_path),
            "with_session": _measured_topic(tmp_path),
        },
        campaign_settings={
            "campaign": ComponentSettings(
                session=_BoomExecutor.Config()
                if campaign_fails
                else NoOpExecutor.Config(),
            ),
        },
        benchmark_settings={
            "with_session": BenchmarkSettings(session=NoOpExecutor.Config()),
        },
    )

    receipt = run_evaluation(config.make(), output_dir=tmp_path, run_id="independent")

    assert receipt.status == ("failed" if campaign_fails else "complete")
    assert (
        receipt.metrics["with_session.example:example/panel.saw_candidate_manifest"]
        == 1.0
    )
    assert "plain.example:example/panel.saw_candidate_manifest" not in receipt.metrics


def test_evaluation_runs_declared_campaigns_then_benchmarks(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "combo"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    config.campaign_settings["campaign"] = ComponentSettings()
    config.benchmarks = {"bench": _measured_topic(tmp_path)}
    config.campaign_settings["campaign"].session = NoOpExecutor.Config()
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
    config.campaign_settings["campaign"] = ComponentSettings()
    topic = _measured_topic(tmp_path)
    topic.selected_panels = ("other",)
    config.benchmarks = {"bench": topic}
    executor = NoOpExecutor.Config()
    executor.status = "complete"
    config.campaign_settings["campaign"].session = executor
    receipt = run_evaluation(
        Evaluation(config, output_dir=tmp_path),
        run_id="combo-live",
    )
    assert receipt.status == "complete"
    assert [
        key.removeprefix("example:").removesuffix(".score")
        for key in receipt.component("bench").metrics
        if key.endswith(".score")
    ] == ["example/other"]


def test_merged_campaign_and_benchmark_keep_a_failed_benchmark(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "combo-fail"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    config.campaign_settings["campaign"] = ComponentSettings()
    topic = _measured_topic(tmp_path)
    topic.selected_panels = ("missing",)
    config.benchmarks = {"bench": topic}
    config.campaign_settings["campaign"].session = NoOpExecutor.Config()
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
    config.campaign_settings["campaign"] = ComponentSettings()
    config.benchmarks = {"bench": _measured_topic(tmp_path, fail=True)}
    config.campaign_settings["campaign"].session = NoOpExecutor.Config()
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
    config.campaign_settings["campaign"].prompt = prompt
    config.campaign_settings["campaign"].inputs = (input_path,)

    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="hashed")

    receipt = receipt.component("campaign")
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
    config.campaign_settings["campaign"].runtime = runtime

    evaluation = Evaluation(config, output_dir=tmp_path)
    evaluation = evaluation.component_contexts["campaign", "campaign"]
    bind_trackinizer_adapter(evaluation)

    assert isinstance(evaluation.trackinizer_adapter, TrackinizerAdapter)
    assert evaluation.trackinizer_adapter.target is evaluation.target
    no_graph = Evaluation(_config("no-graph"), output_dir=tmp_path)
    no_graph = no_graph.component_contexts["campaign", "campaign"]
    bind_trackinizer_adapter(no_graph)
    assert no_graph.trackinizer_adapter is None


def test_evaluation_runs_trackinizer_lifecycle_in_order(tmp_path: Path) -> None:
    _PHASE_EVENTS.clear()
    config = _config("trackinizer-lifecycle")
    runtime = config.campaign_settings["campaign"].runtime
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
    config.campaign_settings["campaign"].prompt = prompt
    evaluation = Evaluation(config)
    context = evaluation.component_contexts["campaign", "campaign"]
    rendered, sources, digest = render_evaluation_prompt(
        context.prompt,
        context.campaigns,
    )
    assert rendered == "hello"
    assert sources == (str(prompt_path),)
    assert digest is not None


def test_run_evaluation_requires_an_executor_for_sagent() -> None:
    evaluation = Evaluation(_config("one")).component_contexts["campaign", "campaign"]
    evaluation.executor = None
    with pytest.raises(ValueError, match="requires an executor"):
        _execute_session(evaluation, prepare_run(evaluation, run_id="r"))


class _NativeIdExecutor:
    """Campaign executor that records a native session id and a metric."""

    class Config(Fig["_NativeIdExecutor"]):
        pass

    launches_sagent = True

    def __init__(self, config: Config) -> None:
        del config

    def execute(self, prepared_run: PreparedRun, *, run_id: str) -> ExecutionResult:
        del prepared_run
        return ExecutionResult(
            status="complete",
            native_ids={"session": "s1"},
            metrics={"score": 1.0},
            run_id=run_id,
        )


def test_parent_receipt_namespaces_child_metrics_and_native_ids(
    tmp_path: Path,
) -> None:
    config = Evaluation.Config()
    config.name = "ids"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    config.campaign_settings["campaign"] = ComponentSettings(
        session=_NativeIdExecutor.Config(),
    )
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="ids")

    assert receipt.native_ids == {"campaign.session": "s1"}
    assert receipt.metrics["campaign.score"] == 1.0


def test_a_session_benchmark_keeps_a_missing_panel(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "session-missing"
    topic = _measured_topic(tmp_path)
    topic.selected_panels = ("missing",)
    config.benchmarks = {"bench": topic}
    config.benchmark_settings["bench"] = BenchmarkSettings(
        session=NoOpExecutor.Config(),
    )
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="missing")
    assert receipt.status == "failed"
    assert receipt.component("bench").status == "failed"


class _SilentExecutor:
    """Campaign executor that does not start Sagent."""

    class Config(Fig["_SilentExecutor"]):
        pass

    launches_sagent = False

    def __init__(self, config: Config) -> None:
        del config

    def execute(self, prepared_run: PreparedRun, *, run_id: str) -> ExecutionResult:
        del prepared_run
        return ExecutionResult(status="complete", run_id=run_id)


def test_a_component_without_a_session_or_benchmark_fails() -> None:
    config = Evaluation.Config()
    config.name = "silent"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    config.campaign_settings["campaign"] = ComponentSettings(
        session=_SilentExecutor.Config(),
    )
    receipt = run_evaluation(Evaluation(config), run_id="silent")
    assert receipt.status == "failed"
    assert receipt.component("campaign").failure_reason is not None


def test_a_session_benchmark_keeps_a_failed_panel(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "session-fail"
    config.benchmarks = {"bench": _measured_topic(tmp_path, fail=True)}
    config.benchmark_settings["bench"] = BenchmarkSettings(
        session=NoOpExecutor.Config(),
    )
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="session")
    assert receipt.status == "incomplete"
    assert receipt.component("bench").status == "incomplete"


def test_failed_sagent_session_skips_benchmarks(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "failed-session"
    config.benchmarks = {"bench": _measured_topic(tmp_path)}
    config.benchmark_settings["bench"] = BenchmarkSettings(
        session=_FailedExecutor.Config(),
    )
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="failed")
    assert receipt.status == "failed"


def test_dry_run_session_skips_benchmark_execution(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "dry-session"
    config.benchmarks = {"bench": _measured_topic(tmp_path)}
    executor = NoOpExecutor.Config()
    executor.status = "dry_run"
    config.benchmark_settings["bench"] = BenchmarkSettings(session=executor)
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="dry")
    assert receipt.status == "dry_run"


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
    config.campaign_settings["campaign"].session = _SkillExecutor.Config()
    runtime = config.campaign_settings["campaign"].runtime
    assert isinstance(runtime, EvaluationRuntime.Config)
    runtime.sagent.model_provider = "openai"
    runtime.sagent.model = "gpt"
    trackinizer = runtime.trackinizer
    assert isinstance(trackinizer, Trackinizer.Config)
    trackinizer.adapter_factory = _CollectingAdapter.Config()
    receipt = run_evaluation(Evaluation(config, output_dir=tmp_path), run_id="prov")
    receipt = receipt.component("campaign")
    assert receipt.provenance["skill_sources"] == ["skill.md"]
    assert receipt.provenance["skill_digests"] == {"skill.md": "abc"}
    assert receipt.provenance["sagent_model"] == "openai/gpt"
    assert receipt.artifacts["collected"] == "yes"


def test_trackinizer_post_failure_preserves_execution_failure(tmp_path: Path) -> None:
    config = _config("post-failure")
    config.campaign_settings["campaign"].session = _FailedExecutor.Config()
    adapter = config.campaign_settings[
        "campaign"
    ].runtime.trackinizer.adapter_factory = _CollectingAdapter.Config()
    adapter.fail_inspect = True

    receipt = run_evaluation(config.make(), output_dir=tmp_path, run_id="post")

    assert receipt.status == "failed"
    assert receipt.failure_reason == "panel failed"
    assert receipt.component("campaign").artifacts["collected"] == "yes"
    assert (tmp_path / "post.json").is_file()


def test_evaluation_restores_trackinizer_when_initial_export_is_set(
    tmp_path: Path,
) -> None:
    _PHASE_EVENTS.clear()
    config = _config("trackinizer-restore")
    runtime = config.campaign_settings["campaign"].runtime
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
    adapter = config.campaign_settings[
        "campaign"
    ].runtime.trackinizer.adapter_factory = _CollectingAdapter.Config()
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

    receipt = run_evaluation(config.make(), output_dir=tmp_path, run_id="boom")
    assert receipt.failure_reason == "RuntimeError: primary boom"

    assert [phases for _, phases, _ in seen_calls] == [
        ("preflight", "prepare"),
        ("inspect",),
        ("collect_artifacts",),
    ]
    assert all(
        path.name == "trackinizer" and "boom-campaign-campaign" in path.parts
        for _, _, path in seen_calls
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

    def collect(
        self,
        execution: ExecutionResult,
        *,
        run_id: str,
    ) -> ExecutionResult:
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
    adapter = config.campaign_settings[
        "campaign"
    ].runtime.trackinizer.adapter_factory = _CollectingAdapter.Config()
    adapter.fail_inspect = True
    checked: list[Path] = []

    config.campaign_settings["campaign"].session = _CompletedExecutor.Config()
    config.campaign_settings["campaign"].collector = _RecordingCollector.Config()

    def _rev(path: Path) -> str:
        checked.append(path)
        return "deadbeef"

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.evals.core.execution.run.checkout_revision",
        _rev,
    )

    evaluation = config.make()
    evaluation.component_contexts["campaign", "campaign"].runtime.repositories[
        "sagent"
    ] = repo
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
    ok_evaluation.component_contexts["campaign", "campaign"].runtime.repositories[
        "sagent"
    ] = repo
    ok_receipt = run_evaluation(
        ok_evaluation,
        output_dir=alt_dir,
        run_id="ok-run",
    )
    assert ok_receipt.status == "complete"
    assert _COLLECTED == [
        ("completed", "ok-run-campaign-campaign:ok-run-campaign-campaign"),
    ]
    assert ok_receipt.component("campaign").native_revisions == {"sagent": "deadbeef"}
    assert (alt_dir / "ok-run.json").is_file()
    assert str(ok_receipt.component("campaign").artifacts["evidence_dir"]).startswith(
        str(alt_dir),
    )


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
