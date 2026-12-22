from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from evalarium.experimental.gabriel.evals.core.config.plan import ExecutionPlan


def _plan() -> ExecutionPlan:
    return ExecutionPlan(
        campaign=None,
        run_id="r",
        output_dir=Path("out"),
        rendered_prompt="p",
        prompt_sources=("a.md",),
        prompt_sha256=None,
        skill_sources=(),
        skill_digests={},
        launcher_env={"A": "1"},
        session_env={},
        timeout_seconds=None,
        native_revisions={},
        selected_target=None,
    )


def test_a_plan_defaults_its_optional_provenance() -> None:
    plan = _plan()

    assert plan.input_digests == {}
    assert plan.treatment_overrides == ()
    assert plan.base_config_sha256 is None
    assert plan.resolved_config_sha256 is None


def test_plans_do_not_share_their_default_digests() -> None:
    plan = _plan()

    assert replace(plan, run_id="s").run_id == "s"
    assert _plan().input_digests is not plan.input_digests


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
