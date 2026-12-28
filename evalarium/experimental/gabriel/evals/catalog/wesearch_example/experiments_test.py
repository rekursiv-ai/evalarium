"""Sidecar tests for the WeSearch example factories."""

from pathlib import Path
from typing import Final

from evalarium.experimental.gabriel.benchmarks.core.definition.benchmark import (
    Benchmark,
)
from evalarium.experimental.gabriel.campaigns.core.execution.executor import (
    KnowOpExecutor,
)
from evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments import (
    oscillator,
    protocol,
    wcxb,
    webmainbench,
)
from evalarium.experimental.gabriel.evals.core import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.evaluation import render_prompt
from evalarium.experimental.gabriel.evals.core.execution.launch import (
    stamp_run_identity,
)
from evalarium.experimental.gabriel.evals.core.execution.prepared_run import prepare_run
from evalarium.experimental.gabriel.shared.prompts import Prompt
from evalarium.experimental.gabriel.shared.runtime import (
    EvaluationRuntime,
    KnowOpSession,
    TrackinizerGraph,
)


_CWD: Final[Path] = Path(__file__).resolve().parent

_FACTORY = "evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments"
_QUESTIONS_PATH = _CWD / "inputs" / "questions.json"


def _stamped(factory_name: str) -> Evaluation.Config:
    factory = {"webmainbench": webmainbench, "wcxb": wcxb, "oscillator": oscillator}[
        factory_name
    ]
    config = factory()
    stamp_run_identity(config, f"{_FACTORY}.{factory_name}")
    return config


def test_webmainbench_factory_measures_extraction_without_sagent() -> None:
    evaluation = _stamped("webmainbench")
    built = evaluation.make()
    assert evaluation.name == "wesearch_example.webmainbench"
    assert evaluation.doc == webmainbench.__doc__
    assert not evaluation.campaigns
    assert len(evaluation.benchmarks) == 1
    benchmark = evaluation.benchmarks[0]
    assert isinstance(benchmark, Benchmark.Config)
    topic = benchmark.topic
    assert topic is not None
    assert topic.parent.name == "web_knowledge_access"
    assert built.executor is None
    assert not built.launches_sagent


def test_wcxb_factory_starts_sagent_and_scores_both_benchmarks() -> None:
    evaluation = _stamped("wcxb")
    built = evaluation.make()
    assert evaluation.name == "wesearch_example.wcxb"
    assert not evaluation.campaigns
    names: list[str] = []
    for item in evaluation.benchmarks:
        assert isinstance(item, Benchmark.Config)
        if item.topic is not None:
            names.append(item.topic.parent.name)
    assert tuple(names) == ("web_knowledge_access", "agentic_research")
    assert isinstance(built.executor, KnowOpExecutor)
    assert built.executor.session_name == ""
    assert built.launches_sagent
    assert built.runtime.knowop.profile == ""
    assert evaluation.session_paths["WESEARCH_RESULT_DIR"] == "wcxb-pages"
    assert built.runtime.knowop.session_environment["WESEARCH_QUESTIONS_PATH"] == str(
        _QUESTIONS_PATH,
    )
    prompt = evaluation.prompt
    assert isinstance(prompt, Prompt.Config)
    assert set(prompt.blocks) == {"wcxb"}
    assert evaluation.skills == ("knowop-run",)


def test_wcxb_prepare_run_declares_per_case_result_dir(tmp_path: Path) -> None:
    config = wcxb()
    stamp_run_identity(config, f"{_FACTORY}.wcxb")
    prepared_run = prepare_run(config.make(), run_id="r", output_dir=tmp_path)
    result_dir = prepared_run.output_dir / "wcxb-pages"
    assert prepared_run.session_env["WESEARCH_QUESTIONS_PATH"] == str(_QUESTIONS_PATH)
    assert prepared_run.session_env["WESEARCH_RESULT_DIR"] == str(result_dir)
    assert result_dir.is_dir()


def test_oscillator_factory_reuses_the_campaign_and_adds_wesearch() -> None:
    evaluation = _stamped("oscillator")
    built = evaluation.make()
    assert evaluation.name == "wesearch_example.oscillator"
    assert set(evaluation.campaigns) == {"oscillator"}
    assert not evaluation.benchmarks
    assert isinstance(built.executor, KnowOpExecutor)
    assert built.launches_sagent
    assert built.runtime.knowop.profile == ""
    prompt = evaluation.prompt
    assert isinstance(prompt, Prompt.Config)
    assert tuple(prompt.blocks) == ("topology", "policy", "deadline", "evaluation")
    assert evaluation.skills == (
        "trax",
        "trax-issue",
        "trax-experiment",
        "trax-belief",
        "trax-codechange",
        "trax-websearch",
        "trax-webresult",
        "trax-paper",
        "priml",
        "configgle",
        "knowop-run",
    )
    evaluation_block = prompt.blocks["evaluation"]
    assert isinstance(evaluation_block, Path)
    assert evaluation_block.name == "oscillator.md"
    rendered, sources, _ = render_prompt(built)
    assert sources[0].endswith("campaign.md")
    assert sources[-1].endswith("oscillator.md")
    assert "WeSearch" in rendered
    runtime = evaluation.runtime
    assert isinstance(runtime, EvaluationRuntime.Config)
    knowop = runtime.knowop
    assert isinstance(knowop, KnowOpSession.Config)
    graph = runtime.trackinizer.graph
    assert isinstance(graph, TrackinizerGraph.Config)
    assert graph.name == "oscillator"
    built_graph = built.runtime.trackinizer.graph
    assert built_graph is not None
    assert (built_graph.profile, built_graph.graph) == ("oscillator", "oscillator")
    assert runtime.budget.max_duration_seconds == 480


def test_protocol_declares_benchmark_and_campaign_arms() -> None:
    evaluations = protocol()
    stamped: list[str] = []
    for factory_name, config in zip(
        ("webmainbench", "wcxb", "oscillator"),
        evaluations,
        strict=True,
    ):
        stamp_run_identity(config, f"{_FACTORY}.{factory_name}")
        stamped.append(config.name)
    assert tuple(stamped) == (
        "wesearch_example.webmainbench",
        "wesearch_example.wcxb",
        "wesearch_example.oscillator",
    )


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
