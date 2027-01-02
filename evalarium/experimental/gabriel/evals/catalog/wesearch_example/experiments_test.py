"""Tests for the nested WeSearch baseline configuration."""

from treekle import json_dumps, json_loads

import pytest

from evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments import (
    baseline,
)
from evalarium.experimental.gabriel.evals.core.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    BenchmarkSettings,
    ComponentSettings,
)


def test_baseline_contains_two_independent_benchmarks_and_one_campaign() -> None:
    config = baseline()
    assert config.name == "wesearch_example.baseline"
    assert set(config.campaigns) == {"oscillator"}
    assert set(config.benchmarks) == {"webmainbench", "wcxb"}

    evaluation = config.make()
    assert set(evaluation.campaigns) == {"oscillator"}
    assert set(evaluation.benchmarks) == {"webmainbench", "wcxb"}
    assert evaluation.benchmarks["webmainbench"].name == ("web_knowledge_access")
    assert evaluation.benchmarks["wcxb"].name == "agentic_research"


def test_baseline_keeps_child_execution_settings_separate() -> None:
    evaluation = baseline().make()
    oscillator = evaluation.component_contexts["campaign", "oscillator"]
    wcxb = evaluation.component_contexts["benchmark", "wcxb"]
    webmainbench = evaluation.component_contexts["benchmark", "webmainbench"]

    assert oscillator.runtime is not wcxb.runtime
    assert wcxb.runtime is not webmainbench.runtime
    assert oscillator.target is not None
    assert wcxb.target is None
    assert wcxb.skills == ("knowop-run",)
    assert webmainbench.skills == ()
    assert webmainbench.executor is None
    assert wcxb.session_paths == {"WESEARCH_RESULT_DIR": "wcxb-pages"}


def test_baseline_can_be_forked_and_round_tripped() -> None:
    reference = baseline()
    fork = reference.copy_tree()
    fork.campaign_settings["oscillator"].runtime.budget.max_duration_seconds = 600
    assert (
        reference.campaign_settings["oscillator"].runtime.budget.max_duration_seconds
        == 480
    )
    assert (
        "campaign_settings['oscillator'].runtime.budget.max_duration_seconds"
        in reference.udiff(
            fork,
            mode="fields",
        )
    )

    restored = json_loads(
        json_dumps(fork, target=Evaluation.Config),
        Evaluation.Config,
        allow_imports=True,
    ).make()
    assert (
        restored.component_contexts[
            "campaign",
            "oscillator",
        ].budget.max_duration_seconds
        == 600
    )
    assert restored.component_contexts["benchmark", "wcxb"].executor is not None


def test_settings_keys_must_match_their_component_kind() -> None:
    config = baseline()
    config.campaign_settings["wcxb"] = ComponentSettings()
    with pytest.raises(ValueError, match="unknown campaign settings keys: wcxb"):
        config.make()

    config = baseline()
    config.benchmark_settings["oscillator"] = BenchmarkSettings()
    with pytest.raises(ValueError, match="unknown benchmark settings keys: oscillator"):
        config.make()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
