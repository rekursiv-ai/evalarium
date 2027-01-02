from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from configgle import Fig

from evalarium.experimental.gabriel.benchmarks.core.benchmark import Benchmark
from evalarium.experimental.gabriel.campaigns.core.campaign import Campaign
from evalarium.experimental.gabriel.evals.core.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    ComponentSettings,
    PreparedRun,
)
from evalarium.experimental.gabriel.evals.core.execution.prepare import (
    bind_trackinizer_adapter,
    checkout_pythonpath,
    declared_skill_paths,
    input_digests,
    prepare_run,
    render_evaluation_prompt,
    runtime_session_env,
    skill_digests,
)
from evalarium.experimental.gabriel.shared.prompts import Prompt
from evalarium.experimental.gabriel.shared.runtime import (
    EvaluationRuntime,
    TrackinizerGraph,
)


def _prepared_run() -> PreparedRun:
    return PreparedRun(
        campaigns={},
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


def test_a_prepared_run_defaults_its_optional_provenance() -> None:
    prepared_run = _prepared_run()

    assert prepared_run.input_digests == {}
    assert prepared_run.base_config_sha256 is None
    assert prepared_run.resolved_config_sha256 is None


def test_prepared_runs_do_not_share_their_default_digests() -> None:
    prepared_run = _prepared_run()

    assert replace(prepared_run, run_id="s").run_id == "s"
    assert _prepared_run().input_digests is not prepared_run.input_digests


def test_runtime_session_env_is_empty_without_a_target() -> None:
    assert runtime_session_env(_prepared_run()) == {}


def test_runtime_session_env_uses_the_selected_trax_invocation() -> None:
    target = TrackinizerGraph.Config()
    target.name = "g"
    made = target.make()
    made.trax_command = ("trax",)

    env = runtime_session_env(replace(_prepared_run(), selected_target=made))

    assert env["TRAX_EXECUTABLE"] == made.trax_invocation()


def test_runtime_session_env_names_the_chosen_checkouts() -> None:
    env = runtime_session_env(
        replace(
            _prepared_run(),
            native_repositories={
                "priml": Path("/priml"),
                "wesearch": Path("/wesearch"),
            },
        ),
    )

    assert env["PRIML_REPO"] == "/priml"
    assert env["WESEARCH_REPO"] == "/wesearch"


def test_checkout_pythonpath_names_sagent_then_wesearch(tmp_path: Path) -> None:
    sagent = tmp_path / "sagent"
    wesearch = tmp_path / "wesearch"
    sagent_site = sagent / ".venv" / "lib" / "python3.12" / "site-packages"
    sagent_site.mkdir(parents=True)
    wesearch.mkdir()

    path = checkout_pythonpath({"sagent": sagent, "wesearch": wesearch})

    assert path.split(":") == [
        str(sagent.resolve()),
        str(wesearch.resolve()),
        str(sagent_site.resolve()),
    ]


def test_prepare_run_records_prompt_skills_inputs_and_session_paths(
    tmp_path: Path,
) -> None:
    prompt_path = tmp_path / "prompt.md"
    prompt_path.write_text("campaign prompt", encoding="utf-8")
    skill = tmp_path / "SKILL.md"
    skill.write_text("skill", encoding="utf-8")
    missing_skill = tmp_path / "missing-SKILL.md"
    manifest = tmp_path / "manifest.json"
    acquisition = tmp_path / "acquisition.json"
    acquisition.write_text("{}", encoding="utf-8")
    manifest.write_text(
        '{"inputs": {"dataset": {"acquisition": "acquisition.json"}}}',
        encoding="utf-8",
    )
    extra = tmp_path / "extra.json"
    extra.write_text("{}", encoding="utf-8")
    campaign = Campaign.Config()
    campaign.name = "campaign"
    prompt = Prompt.Config()
    prompt.blocks["main"] = prompt_path
    prompt.blocks["input_manifest"] = manifest
    prompt.blocks["acquisition"] = acquisition
    campaign.prompt = prompt
    campaign.skills = (skill, missing_skill)
    config = Evaluation.Config()
    config.name = "prepared"
    config.campaigns["campaign"] = campaign
    config.campaign_settings["campaign"] = ComponentSettings()
    config.campaign_settings["campaign"].inputs = (extra, tmp_path / "absent.json")
    config.campaign_settings["campaign"].session_paths["DATA"] = "data"
    evaluation = Evaluation(config, output_dir=tmp_path / "out").component_contexts[
        "campaign",
        "campaign",
    ]
    evaluation.runtime.repositories["sagent"] = tmp_path / "sagent"
    (tmp_path / "sagent" / ".venv" / "lib" / "python3.14" / "site-packages").mkdir(
        parents=True,
    )
    evaluation.runtime.launcher_environment["PYTHONPATH"] = "existing"
    prepared = prepare_run(evaluation, run_id="r1")

    assert prepared.rendered_prompt == (
        "campaign prompt\n\n"
        '{"inputs": {"dataset": {"acquisition": "acquisition.json"}}}\n\n'
        "{}"
    )
    assert prepared.prompt_sources == (
        str(prompt_path),
        str(manifest),
        str(acquisition),
    )
    assert prepared.skill_sources == (str(skill), str(missing_skill))
    assert str(skill) in prepared.skill_digests
    assert extra.name in prepared.input_digests
    assert acquisition.name not in prepared.input_digests
    assert Path(prepared.session_env["DATA"]).is_dir()
    assert "existing" in prepared.launcher_env["PYTHONPATH"]
    assert declared_skill_paths(evaluation.campaigns) == (skill, missing_skill)
    assert skill_digests(evaluation.campaigns)[str(skill)]
    assert input_digests((extra,), evaluation.campaigns)[extra.name]
    assert render_evaluation_prompt(None, {}) == ("", (), None)


def test_prepare_run_falls_back_when_launcher_env_is_incomplete(tmp_path: Path) -> None:
    config = Evaluation.Config()
    config.name = "fallback"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    config.campaign_settings["campaign"] = ComponentSettings()
    evaluation = Evaluation(config, output_dir=tmp_path).component_contexts[
        "campaign",
        "campaign",
    ]
    evaluation.runtime.launcher_environment_required = ("MISSING_REQUIRED",)
    prepared = prepare_run(evaluation, run_id="r")
    assert prepared.run_id == "r"
    assert prepared.output_dir == tmp_path / "fallback.campaign" / "r"


def test_bind_trackinizer_adapter_skips_library_runs() -> None:
    config = Evaluation.Config()
    config.name = "library"
    config.benchmarks = {"bench": Benchmark.Config()}
    evaluation = Evaluation(config).component_contexts["benchmark", "bench"]
    assert bind_trackinizer_adapter(evaluation) is None
    assert evaluation.trackinizer_adapter is None


def test_input_digests_skip_unreadable_files(tmp_path: Path) -> None:
    readable = tmp_path / "ok.json"
    readable.write_text("{}", encoding="utf-8")
    blocked = tmp_path / "blocked.json"
    blocked.write_text("{}", encoding="utf-8")
    blocked.chmod(0)
    try:
        digests = input_digests((readable, blocked), {})
    finally:
        blocked.chmod(0o644)
    assert readable.name in digests
    assert blocked.name not in digests


class _Adapter:
    class Config(Fig["_Adapter"]):
        pass

    def __init__(self, config: Config) -> None:
        del config


def test_bind_trackinizer_adapter_uses_the_declared_factory() -> None:
    config = Evaluation.Config()
    config.name = "factory"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    config.campaign_settings["campaign"] = ComponentSettings()
    runtime = EvaluationRuntime.Config()
    runtime.trackinizer.adapter_factory = _Adapter.Config()
    config.campaign_settings["campaign"].runtime = runtime
    evaluation = Evaluation(config).component_contexts["campaign", "campaign"]

    adapter = bind_trackinizer_adapter(evaluation)

    assert isinstance(adapter, _Adapter)
    assert evaluation.trackinizer_adapter is adapter


def test_bind_trackinizer_adapter_builds_the_default_adapter() -> None:
    config = Evaluation.Config()
    config.name = "default"
    config.campaigns["campaign"] = Campaign.Config(name="campaign")
    config.campaign_settings["campaign"] = ComponentSettings()
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    runtime.trackinizer.graph = graph
    config.campaign_settings["campaign"].runtime = runtime
    evaluation = Evaluation(config).component_contexts["campaign", "campaign"]

    adapter = bind_trackinizer_adapter(evaluation)

    assert adapter is not None
    assert evaluation.trackinizer_adapter is adapter


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
