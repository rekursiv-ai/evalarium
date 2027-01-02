"""Tests for the evaluation Configgle definition."""

from __future__ import annotations

from typing import TYPE_CHECKING

from configgle import traverse
from treekle import json_dumps, json_loads

import pytest

from evalarium.experimental.gabriel.benchmarks.core.benchmark import (
    Benchmark,
)
from evalarium.experimental.gabriel.campaigns.core.campaign import Campaign
from evalarium.experimental.gabriel.evals.core.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    BenchmarkSettings,
    ComponentSettings,
)
from evalarium.experimental.gabriel.evals.core.execution.executors.knowop import (
    KnowOpExecutor,
)
from evalarium.experimental.gabriel.shared.prompts import Prompt
from evalarium.experimental.gabriel.shared.runtime import (
    EvaluationRuntime,
    ExecutionBudget,
    TrackinizerGraph,
)


if TYPE_CHECKING:
    from pathlib import Path


def _prompt(path: Path) -> Prompt.Config:
    prompt = Prompt.Config()
    prompt.blocks["main"] = path
    return prompt


def _evaluation(tmp_path: Path) -> Evaluation.Config:
    campaign_prompt = tmp_path / "campaign.md"
    evaluation_prompt = tmp_path / "evaluation.md"
    campaign_prompt.write_text("campaign", encoding="utf-8")
    evaluation_prompt.write_text("evaluation", encoding="utf-8")

    campaign = Campaign.Config()
    campaign.name = "campaign"
    campaign.prompt = _prompt(campaign_prompt)

    target = TrackinizerGraph.Config()
    target.name = "baseline"

    evaluation = Evaluation.Config()
    evaluation.name = "roundtrip"
    evaluation.campaigns["campaign"] = campaign
    settings = evaluation.campaign_settings["campaign"] = ComponentSettings()
    settings.prompt = _prompt(evaluation_prompt)
    runtime = evaluation.campaign_settings["campaign"].runtime
    assert isinstance(runtime, EvaluationRuntime.Config)
    runtime.trackinizer.graph = target
    return evaluation


def test_evaluation_config_rejects_unknown_fields() -> None:
    evaluation = Evaluation.Config()
    with pytest.raises(AttributeError):
        evaluation.__setattr__("primary_metrc", "typo")


def test_evaluation_rejects_an_empty_name() -> None:
    config = Evaluation.Config()
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    with pytest.raises(ValueError, match="eval name must not be empty"):
        Evaluation(config)


def test_evaluation_rejects_unnamed_benchmark_tuples() -> None:
    config = Evaluation.Config(name="old")
    object.__setattr__(config, "benchmarks", (Benchmark.Config(),))
    with pytest.raises(TypeError, match="benchmarks must be a named mapping"):
        config.make()


def test_treekle_roundtrip_preserves_evaluation_config(tmp_path: Path) -> None:
    evaluation = _evaluation(tmp_path)
    rebuilt = json_loads(
        json_dumps(evaluation, target=Evaluation.Config),
        Evaluation.Config,
        allow_imports=True,
    )

    assert isinstance(
        rebuilt.campaign_settings["campaign"].runtime,
        EvaluationRuntime.Config,
    )
    target = rebuilt.campaign_settings["campaign"].runtime.trackinizer.graph
    assert isinstance(target, TrackinizerGraph.Config)
    prompt = rebuilt.campaign_settings["campaign"].prompt
    original_prompt = evaluation.campaign_settings["campaign"].prompt
    assert isinstance(prompt, Prompt.Config)
    assert isinstance(original_prompt, Prompt.Config)
    assert tuple(prompt.blocks) == tuple(original_prompt.blocks)
    rebuilt_campaign = rebuilt.campaigns["campaign"].make()
    original_campaign = evaluation.campaigns["campaign"].make()
    assert rebuilt_campaign.prompt is not None
    assert original_campaign.prompt is not None
    assert tuple(block.path for block in rebuilt_campaign.prompt.blocks) == tuple(
        block.path for block in original_campaign.prompt.blocks
    )


def test_traverse_replaces_the_evaluation_budget() -> None:
    evaluation = Evaluation.Config()
    evaluation.name = "budget"
    evaluation.campaigns["campaign"] = Campaign.Config(name="campaign")
    evaluation.campaign_settings["campaign"] = ComponentSettings()
    matches = list(traverse(evaluation, ExecutionBudget.Config))
    assert len(matches) == 1
    replacement = ExecutionBudget.Config()
    replacement.max_duration_seconds = 120
    replacement.max_cost_usd = 1.0
    matches[0].replace(replacement)

    runtime = evaluation.campaign_settings["campaign"].runtime
    assert isinstance(runtime, EvaluationRuntime.Config)
    budget = runtime.budget
    assert isinstance(budget, ExecutionBudget.Config)
    assert budget.max_duration_seconds == 120
    assert budget.max_cost_usd == 1.0


def test_evaluation_make_builds_campaign_and_benchmark_runs() -> None:
    campaign = Evaluation.Config()
    campaign.name = "campaign-eval"
    campaign.campaigns["campaign"] = Campaign.Config(name="campaign")
    campaign.campaign_settings["campaign"] = ComponentSettings(
        session_skills=("priml",),
    )
    made = campaign.make()
    assert isinstance(
        made.component_contexts["campaign", "campaign"].executor,
        KnowOpExecutor,
    )
    assert made.launches_sagent
    unfinished = Evaluation.Config()
    unfinished.name = "campaign-eval"
    unfinished.campaigns["campaign"] = Campaign.Config(name="campaign")
    direct = Evaluation(unfinished)
    assert isinstance(
        direct.component_contexts["campaign", "campaign"].executor,
        KnowOpExecutor,
    )
    assert made.component_contexts["campaign", "campaign"].skills == ("priml",)
    assert made.base_config_sha256
    assert made.resolved_config_sha256 == made.base_config_sha256

    benchmark = Evaluation.Config()
    benchmark.name = "bench-eval"
    benchmark.benchmarks = {"bench": Benchmark.Config()}
    scored = benchmark.make()
    assert scored.component_contexts["benchmark", "bench"].executor is None
    assert not scored.launches_sagent
    assert scored.benchmarks

    with pytest.raises(ValueError, match="must not be empty"):
        Evaluation(Evaluation.Config())

    empty = Evaluation.Config()
    empty.name = "empty"
    with pytest.raises(ValueError, match="at least one campaign or benchmark"):
        empty.make()


def test_evaluation_rejects_unknown_component_settings() -> None:
    campaign = Evaluation.Config()
    campaign.name = "campaign-eval"
    campaign.campaigns["campaign"] = Campaign.Config(name="campaign")
    campaign.campaign_settings["missing"] = ComponentSettings()
    with pytest.raises(ValueError, match="unknown campaign settings keys"):
        campaign.make()

    benchmark = Evaluation.Config()
    benchmark.name = "bench-eval"
    benchmark.benchmarks = {"bench": Benchmark.Config()}
    benchmark.benchmark_settings["missing"] = BenchmarkSettings()
    with pytest.raises(ValueError, match="unknown benchmark settings keys"):
        benchmark.make()


def test_evaluation_keeps_identity_and_output_dir(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "identity"
    config.doc = "Keep this contract."
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    made = Evaluation(config, output_dir=tmp_path)

    assert made.config is config
    assert made.name == "identity"
    assert made.doc == "Keep this contract."
    assert made.output_dir == tmp_path
    context = made.component_contexts["campaign", "campaign"]
    assert context.name == "identity.campaign"
    assert context.output_dir == tmp_path
    assert context.campaigns["campaign"].name == "campaign"


def test_shared_component_names_are_prefixed() -> None:
    config = Evaluation.Config()
    config.name = "shared"
    config.campaigns["same"] = Campaign.Config(name="same")
    config.benchmarks = {"same": Benchmark.Config()}
    made = config.make()

    assert made.component_contexts["campaign", "same"].name == "shared.campaign:same"
    assert made.component_contexts["benchmark", "same"].name == "shared.benchmark:same"
    assert made.component_contexts["benchmark", "same"].benchmarks[0].name == (
        Benchmark.Config().make().name
    )


def test_component_settings_bind_to_the_named_run() -> None:
    config = Evaluation.Config()
    config.name = "bound"
    config.benchmarks = {"bench": Benchmark.Config()}
    settings = config.benchmark_settings["bench"] = BenchmarkSettings()
    settings.runtime.budget.max_duration_seconds = 90
    settings.session_skills = ("knowop-run",)
    made = config.make()
    context = made.component_contexts["benchmark", "bench"]

    assert context.budget.max_duration_seconds == 90
    assert context.skills == ("knowop-run",)
    assert context.name == "bound.bench"
    assert context.benchmarks[0].name == made.benchmarks["bench"].name


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
