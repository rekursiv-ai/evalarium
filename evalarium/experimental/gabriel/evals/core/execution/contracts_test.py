from pathlib import Path

from evalarium.experimental.gabriel.campaigns.core.campaign import Campaign
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    ComponentContext,
    ExecutionResult,
    PreparedRun,
)
from evalarium.experimental.gabriel.shared.runtime import (
    EvaluationRuntime,
    TrackinizerGraph,
)


def _prepared(*, campaigns: dict[str, Campaign] | None = None) -> PreparedRun:
    return PreparedRun(
        campaigns={} if campaigns is None else campaigns,
        run_id="r",
        output_dir=Path("out"),
        rendered_prompt="p",
        prompt_sources=("a.md",),
        prompt_sha256=None,
        skill_sources=(),
        skill_digests={},
        launcher_env={},
        session_env={},
        timeout_seconds=None,
        native_revisions={},
        selected_target=None,
    )


def test_primary_campaign_is_the_first_named_campaign() -> None:
    campaign = Campaign.Config(name="c").make()

    assert _prepared().primary_campaign is None
    assert _prepared(campaigns={"c": campaign}).primary_campaign is campaign


def test_execution_result_roundtrips_through_a_receipt() -> None:
    result = ExecutionResult(
        status="complete",
        artifacts={"log": "l"},
        native_ids={"session": "s"},
        metrics={"score": 1},
        native_revisions={"priml": "abc"},
        input_digests={"in": "d"},
        run_id="r",
        provenance={"config": "h"},
    )
    receipt = result.to_receipt(campaign_id="c", evaluation_id="e", run_id="r")

    restored = ExecutionResult.from_receipt(receipt)

    assert restored.status == "complete"
    assert restored.artifacts == {"log": "l"}
    assert restored.metrics == {"score": 1}
    assert restored.native_ids == {"session": "s"}
    assert restored.native_revisions == {"priml": "abc"}
    assert restored.input_digests == {"in": "d"}
    assert restored.run_id == "r"
    assert restored.provenance == {"config": "h"}


def test_component_context_exposes_its_runtime() -> None:
    runtime = EvaluationRuntime.Config().make()
    graph = TrackinizerGraph.Config(name="baseline").make()
    runtime.trackinizer.graph = graph
    context = ComponentContext(
        name="eval.campaign",
        campaigns={},
        benchmarks=(),
        runtime=runtime,
        executor=None,
        benchmark_executor=None,
        collector=None,
        prompt=None,
        inputs=(),
        skills=(),
        session_paths={},
        output_dir=None,
        base_config_sha256="base",
        resolved_config_sha256="resolved",
    )

    assert not context.launches_sagent
    assert context.target is graph
    assert context.budget is runtime.budget
    assert context.sagent is runtime.sagent


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
