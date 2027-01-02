from pathlib import Path

import json

from evalarium.experimental.gabriel.campaigns.core.campaign import Campaign
from evalarium.experimental.gabriel.evals.core.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    ComponentSettings,
)
from evalarium.experimental.gabriel.evals.core.execution.executors.knowop import (
    KnowOpExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.local import (
    apply_local_runtime,
)
from evalarium.experimental.gabriel.shared.runtime import (
    EvaluationRuntime,
    TrackinizerGraph,
    load_local_runtime,
)


def _campaign_evaluation() -> Evaluation.Config:
    config = Evaluation.Config()
    config.name = "eval"
    config.campaigns["c"] = Campaign.Config(name="c")
    config.campaign_settings["c"] = ComponentSettings()
    return config


def test_local_runtime_fills_empty_profile_revision_and_executor_paths(
    tmp_path: Path,
) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps(
            {
                "knowop": {
                    "profile": "local-profile",
                    "executable": str(tmp_path / "knowop"),
                    "cwd": str(tmp_path / "cwd"),
                },
                "trackinizer": {"baseline": {"revision": "rev"}},
            },
        ),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    runtime.trackinizer.graph = graph
    config.campaign_settings["c"].runtime = runtime
    config.campaign_settings["c"].session = KnowOpExecutor.Config()
    made = Evaluation(config)

    apply_local_runtime(made, load_local_runtime(local))
    context = made.component_contexts["campaign", "c"]

    assert context.runtime.knowop.profile == "local-profile"
    assert context.runtime.trackinizer.graph is not None
    assert context.runtime.trackinizer.graph.revision == "rev"
    assert isinstance(context.executor, KnowOpExecutor)
    assert context.executor.knowop == (tmp_path / "knowop").resolve()
    assert context.executor.cwd == (tmp_path / "cwd").resolve()
    # Machine paths stay off Evaluation.Config.
    assert config.campaign_settings["c"].runtime.knowop.profile == ""
    session = config.campaign_settings["c"].session
    assert isinstance(session, KnowOpExecutor.Config)
    assert session.knowop is None
    assert session.cwd is None


def test_local_runtime_keeps_explicit_executor_paths(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps(
            {
                "knowop": {
                    "executable": str(tmp_path / "new-knowop"),
                    "cwd": str(tmp_path / "new-cwd"),
                },
            },
        ),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    executor = KnowOpExecutor.Config()
    executor.knowop = tmp_path / "kept-knowop"
    executor.cwd = tmp_path / "kept-cwd"
    config.campaign_settings["c"].session = executor
    made = Evaluation(config)

    apply_local_runtime(made, load_local_runtime(local))
    context = made.component_contexts["campaign", "c"]

    assert isinstance(context.executor, KnowOpExecutor)
    assert context.executor.knowop == tmp_path / "kept-knowop"
    assert context.executor.cwd == tmp_path / "kept-cwd"


def test_local_machine_paths_fill_runtime_and_graph(tmp_path: Path) -> None:
    trackinizer_repo = tmp_path / "trackinizer"
    trackinizer_repo.mkdir()
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps(
            {
                "knowop": {
                    "host": "gpu",
                    "profile": "p",
                    "repository": str(tmp_path / "knowop"),
                },
                "sagent": {"repository": str(tmp_path / "sagent")},
                "priml": {"repository": str(tmp_path / "priml")},
                "wesearch": {"repository": str(tmp_path / "wesearch")},
                "trackinizer": {
                    "baseline": {
                        "repository": str(trackinizer_repo),
                        "executable": str(tmp_path / "trackinizer-bin"),
                        "trax_executable": str(tmp_path / "trax-bin"),
                        "home": str(tmp_path / "home"),
                        "service_key_dir": str(tmp_path / "keys"),
                        "url": "http://127.0.0.1:9",
                    },
                },
            },
        ),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    runtime.trackinizer.graph = graph
    config.campaign_settings["c"].runtime = runtime
    made = Evaluation(config)

    apply_local_runtime(made, load_local_runtime(local))
    context = made.component_contexts["campaign", "c"]

    assert context.runtime.knowop.host == "gpu"
    assert context.runtime.knowop.profile == "p"
    assert context.runtime.repositories["knowop"] == (tmp_path / "knowop").resolve()
    assert context.runtime.repositories["sagent"] == (tmp_path / "sagent").resolve()
    assert context.runtime.repositories["priml"] == (tmp_path / "priml").resolve()
    assert context.runtime.repositories["wesearch"] == (tmp_path / "wesearch").resolve()
    target = context.runtime.trackinizer.graph
    assert target is not None
    assert target.repository == trackinizer_repo.resolve()
    assert target.home == (tmp_path / "home").resolve()
    assert target.url == "http://127.0.0.1:9"
    assert target.command == (str((tmp_path / "trackinizer-bin").resolve()),)
    assert target.trax_command == (str((tmp_path / "trax-bin").resolve()),)
    assert target.service_key_dir == (tmp_path / "keys").resolve()
    assert context.runtime.trackinizer.deployment.url == "http://127.0.0.1:9"
    assert context.runtime.repositories["trackinizer"] == trackinizer_repo.resolve()


def test_trackinizer_executable_sets_trax_command_when_no_trax_executable(
    tmp_path: Path,
) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps(
            {
                "trackinizer": {
                    "baseline": {"executable": str(tmp_path / "trackinizer-bin")},
                },
            },
        ),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    runtime.trackinizer.graph = graph
    config.campaign_settings["c"].runtime = runtime
    made = Evaluation(config)

    apply_local_runtime(made, load_local_runtime(local))
    context = made.component_contexts["campaign", "c"]

    target = context.runtime.trackinizer.graph
    assert target is not None
    expected = (str((tmp_path / "trackinizer-bin").resolve()),)
    assert target.command == expected
    assert target.trax_command == expected


def test_a_filled_host_is_kept_over_the_local_host(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(json.dumps({"knowop": {"host": "gpu"}}), encoding="utf-8")
    config = _campaign_evaluation()
    made = Evaluation(config)
    context = made.component_contexts["campaign", "c"]
    context.runtime.knowop.host = "preset"

    apply_local_runtime(made, load_local_runtime(local))

    assert context.runtime.knowop.host == "preset"


def test_a_filled_host_is_kept_when_local_has_no_host(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(json.dumps({"values": {"extra": "x"}}), encoding="utf-8")
    config = _campaign_evaluation()
    made = Evaluation(config)
    context = made.component_contexts["campaign", "c"]
    context.runtime.knowop.host = "preset"

    apply_local_runtime(made, load_local_runtime(local))

    assert context.runtime.knowop.host == "preset"


def test_a_filled_profile_is_kept_over_the_local_profile(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps({"knowop": {"profile": "local-profile"}}),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    made = Evaluation(config)
    context = made.component_contexts["campaign", "c"]
    context.runtime.knowop.profile = "preset"

    apply_local_runtime(made, load_local_runtime(local))

    assert context.runtime.knowop.profile == "preset"


def test_a_filled_profile_is_kept_when_local_has_no_profile(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(json.dumps({"values": {"extra": "x"}}), encoding="utf-8")
    config = _campaign_evaluation()
    made = Evaluation(config)
    context = made.component_contexts["campaign", "c"]
    context.runtime.knowop.profile = "preset"

    apply_local_runtime(made, load_local_runtime(local))

    assert context.runtime.knowop.profile == "preset"


def test_a_filled_url_is_kept_over_the_local_url(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps({"trackinizer": {"baseline": {"url": "http://127.0.0.1:9"}}}),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    runtime.trackinizer.graph = graph
    config.campaign_settings["c"].runtime = runtime
    made = Evaluation(config)
    target = made.component_contexts["campaign", "c"].runtime.trackinizer.graph
    assert target is not None
    target.url = "http://preset"

    apply_local_runtime(made, load_local_runtime(local))

    assert target.url == "http://preset"


def test_local_runtime_fills_every_component(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(json.dumps({"knowop": {"host": "gpu"}}), encoding="utf-8")
    config = Evaluation.Config()
    config.name = "eval"
    config.campaigns["first"] = Campaign.Config(name="first")
    config.campaigns["second"] = Campaign.Config(name="second")
    made = Evaluation(config)

    apply_local_runtime(made, load_local_runtime(local))

    assert made.component_contexts["campaign", "first"].runtime.knowop.host == "gpu"
    assert made.component_contexts["campaign", "second"].runtime.knowop.host == "gpu"


def test_missing_trackinizer_target_is_a_noop(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(json.dumps({"trackinizer": {"other": {}}}), encoding="utf-8")
    config = _campaign_evaluation()
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    runtime.trackinizer.graph = graph
    config.campaign_settings["c"].runtime = runtime
    made = Evaluation(config)

    apply_local_runtime(made, load_local_runtime(local))
    context = made.component_contexts["campaign", "c"]

    target = context.runtime.trackinizer.graph
    assert target is not None
    assert target.repository is None


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
