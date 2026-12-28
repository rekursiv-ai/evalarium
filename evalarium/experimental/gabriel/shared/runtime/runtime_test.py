from __future__ import annotations

from typing import TYPE_CHECKING

import shlex

import pytest

from evalarium.experimental.gabriel.shared.runtime import (
    EvaluationRuntime,
    ExecutionBudget,
    KnowOpSession,
    SagentModel,
    Trackinizer,
    TrackinizerDeployment,
    TrackinizerGraph,
    normalize_duration,
)
from evalarium.lib.userdirs import relocated_base_dir_variables


if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        (None, None),
        (0, 0.0),
        ("0.5s", 0.5),
        (90, 90.0),
        ("90", 90.0),
        ("1:30", 90.0),
        ("1:00:30", 3630.0),
        ("8m", 480.0),
        (" 1.5H ", 5400.0),
        ("10 s", 10.0),
    ],
)
def test_durations_parse_to_seconds(
    value: float | str | None,
    seconds: float | None,
) -> None:
    assert normalize_duration(value, "d") == seconds


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        (True, TypeError, "d must be a number"),
        ("1:2:3:4", ValueError, "seconds, H:M:S, or a unit duration"),
        (-1, ValueError, "d must not be negative"),
        ("8d", ValueError, "could not convert"),
    ],
)
def test_malformed_durations_are_refused(
    value: float | str,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        normalize_duration(value, "d")


def test_a_budget_reads_string_durations_at_finalize() -> None:
    config = ExecutionBudget.Config()
    config.max_duration_seconds = "8m"
    config.max_cost_usd = 2.0

    budget = config.make()

    assert (budget.max_duration_seconds, budget.max_cost_usd) == (480.0, 2.0)


@pytest.mark.parametrize("cost", [-1.0, 0.0, float("inf"), float("nan")])
def test_a_budget_cost_must_be_a_finite_amount_above_zero(cost: float) -> None:
    config = ExecutionBudget.Config()
    config.max_cost_usd = cost

    with pytest.raises(
        ValueError,
        match="max_cost_usd must be a finite amount above zero",
    ):
        config.make()


def test_a_budget_cost_below_one_dollar_is_kept() -> None:
    config = ExecutionBudget.Config()
    config.max_cost_usd = 0.5

    budget = config.make()

    assert budget.max_cost_usd == 0.5
    assert budget.sagent_cli_args() == ("--max-budget-usd", "0.5")


def test_an_unbounded_budget_emits_no_sagent_cost_flag() -> None:
    assert ExecutionBudget.Config().make().sagent_cli_args() == ()


def test_a_negative_budget_duration_names_its_setting() -> None:
    config = ExecutionBudget.Config()
    config.max_duration_seconds = -1

    with pytest.raises(ValueError, match=r"^max_duration_seconds\b"):
        config.make()
    with pytest.raises(ValueError, match=r"^time_limit\b"):
        ExecutionBudget.Config().make().bounded_duration(-1)


def test_a_budget_session_and_wait_limits_use_typed_fields() -> None:
    config = ExecutionBudget.Config()
    config.max_duration_seconds = 600
    config.time_limit = "8m"
    config.timeout_seconds = 30
    budget = config.make()

    assert budget.session_limit() == 480
    assert budget.wait_limit() == 30
    empty = ExecutionBudget.Config()
    empty.max_duration_seconds = 120
    assert empty.make().session_limit() == 120
    assert empty.make().wait_limit() is None


def test_a_requested_duration_is_bounded() -> None:
    config = ExecutionBudget.Config()
    config.max_duration_seconds = 600
    budget = config.make()

    assert budget.bounded_duration(None) == 600
    assert budget.bounded_duration(600) == 600
    assert budget.bounded_duration("8:00") == 480
    assert ExecutionBudget.Config().make().bounded_duration("2h") == 7200
    with pytest.raises(ValueError, match="exceeds eval max_duration_seconds"):
        budget.bounded_duration(601)


@pytest.mark.parametrize(
    ("field", "message"),
    [("model_provider", "model_provider must not be empty"), ("model", "model must")],
)
def test_sagent_settings_refuse_empty_names(field: str, message: str) -> None:
    config = SagentModel.Config()
    setattr(config, field, " ")

    with pytest.raises(ValueError, match=message):
        config.make()


def test_sagent_settings_render_their_set_flags() -> None:
    config = SagentModel.Config()
    config.model = "m"
    config.effort = "high"

    assert config.make().as_cli_args() == ("--model", "m", "--effort", "high")
    full = SagentModel.Config()
    full.model_provider = "p"
    assert full.make().as_cli_args() == ("--provider", "p")


def _target() -> TrackinizerGraph.Config:
    config = TrackinizerGraph.Config()
    config.name = "t"
    return config


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": " "}, "name must not be empty"),
        ({"revision": " "}, "revision must not be empty"),
        ({"auth_mode": "other"}, "auth_mode must be"),
    ],
)
def test_a_trackinizer_target_is_checked(
    change: dict[str, object],
    message: str,
) -> None:
    config = _target()
    for name, value in change.items():
        setattr(config, name, value)

    with pytest.raises(ValueError, match=message):
        config.make()


def test_a_bare_target_has_an_empty_environment() -> None:
    target = _target().make()

    assert target.profile == "t"
    assert target.graph == "t"
    assert target.execution_environment() == {
        "TRACKINIZER_PROFILE": "t",
        "TRACKINIZER_GRAPH": "t",
    }
    assert target.secret_execution_environment() == {}
    assert target.trax_invocation() == (
        "env TRACKINIZER_PROFILE=t TRACKINIZER_GRAPH=t trackinizer"
    )
    assert target.auth_mode == "no-auth"
    assert target.capabilities == ("trackinizer.environment_lifecycle.v1",)
    assert target.execution_context() == {
        "active graph profile": "t",
        "graph target": "t",
        "Trackinizer auth mode": "no-auth",
        "Trax executable": target.trax_invocation(),
    }
    assert not target.endpoint_url()
    assert target.identity() == ((), "t", "t", "no-auth")


def test_a_target_keeps_an_explicit_profile_and_graph() -> None:
    config = _target()
    config.profile = "p"
    config.graph = "g"

    target = config.make()

    assert (target.name, target.profile, target.graph) == ("t", "p", "g")


def test_a_full_target_describes_its_client(tmp_path: Path) -> None:
    config = _target()
    config.profile = "p"
    config.graph = "g"
    config.auth_mode = "authenticated"
    config.service_key_name = "k"
    config.database_args = ("--datadir", "d")
    target = config.make()
    target.trax_environment_unset = ("PYTHONPATH",)
    target.url = "http://h:1"
    target.readiness_kind = "Issue"
    target.readiness_min_rows = 2
    target.trax_command = ("bin/trax", "--x")
    target.repository = tmp_path / "repo"
    target.home = tmp_path / "home"
    target.service_key_dir = tmp_path / "keys"
    environment = {
        **relocated_base_dir_variables(tmp_path / "home", bases=("config",)),
        "TRACKINIZER_URL": "http://h:1",
        "TRACKINIZER_PROFILE": "p",
        "TRACKINIZER_GRAPH": "g",
        "TRACKINIZER_TOKEN_FILE": str(tmp_path / "keys" / "k"),
    }

    assert target.execution_environment() == environment
    invocation = shlex.join(
        [
            "env",
            "-u",
            "PYTHONPATH",
            *(f"{name}={value}" for name, value in environment.items()),
            "bin/trax",
            "--x",
        ],
    )
    assert target.trax_invocation() == invocation
    assert target.execution_context() == {
        "Trackinizer source": str(tmp_path / "repo"),
        "active graph profile": "p",
        "Trackinizer URL": "http://h:1",
        "graph target": "g",
        "Trackinizer auth mode": "authenticated",
        "Trackinizer home": str(tmp_path / "home"),
        "Trackinizer readiness probe": "Issue >= 2 rows",
        "Trax executable": invocation,
    }
    assert target.identity() == (("--datadir", "d"), "p", "g", "authenticated")
    assert target.endpoint_url() == "http://h:1"


def test_a_target_keeps_its_destination_fields() -> None:
    config = _target()
    config.auth_mode = "no-auth"
    config.revision = "r"
    config.capabilities = ("export",)

    target = config.make()
    target.allow_dirty = True

    assert target.config == config.finalized()
    assert (
        target.auth_mode,
        target.revision,
        target.capabilities,
        target.allow_dirty,
    ) == ("no-auth", "r", ("export",), True)


def test_a_service_key_needs_both_its_directory_and_name(tmp_path: Path) -> None:
    named = _target()
    named.service_key_name = "k"
    placed = _target().make()
    placed.service_key_dir = tmp_path

    named_target = named.make()
    assert "TRACKINIZER_TOKEN_FILE" not in named_target.execution_environment()
    assert named_target.secret_execution_environment() == {}
    assert "TRACKINIZER_TOKEN_FILE" not in placed.execution_environment()
    assert placed.secret_execution_environment() == {}


def test_the_server_command_stands_in_for_trax() -> None:
    target = _target().make()
    target.command = ("server",)
    target.trax_command = ()

    assert target.trax_invocation() == (
        "env TRACKINIZER_PROFILE=t TRACKINIZER_GRAPH=t server"
    )


def test_the_service_key_is_a_secret(tmp_path: Path) -> None:
    config = _target()
    config.service_key_name = "k"
    target = config.make()
    target.service_key_dir = tmp_path

    with pytest.raises(RuntimeError, match="service key was not created"):
        target.secret_execution_environment()
    (tmp_path / "k").write_text("  \n")
    with pytest.raises(RuntimeError, match="service key is empty"):
        target.secret_execution_environment()
    (tmp_path / "k").write_text("tok\n")
    assert target.secret_execution_environment() == {"TRACKINIZER_TOKEN": "tok"}


def test_knowop_runtime_keeps_its_declared_fields() -> None:
    config = KnowOpSession.Config()
    config.profile = "p"
    config.connection_check = True

    runtime = config.make()

    assert runtime.profile == "p"
    assert runtime.connection_check
    assert (runtime.host, runtime.placement, runtime.session_environment_mode) == (
        "",
        "",
        "prompt",
    )


def test_a_binding_makes_its_parts() -> None:
    binding = EvaluationRuntime.Config().make()

    assert isinstance(binding.knowop, KnowOpSession)
    assert isinstance(binding.sagent, SagentModel)
    assert isinstance(binding.budget, ExecutionBudget)
    assert isinstance(binding.trackinizer, Trackinizer)
    assert isinstance(binding.trackinizer.deployment, TrackinizerDeployment)
    assert binding.trackinizer.graph is None
    assert binding.repositories == {}


def test_trackinizer_keeps_declared_settings(tmp_path: Path) -> None:
    config = Trackinizer.Config()
    config.trax_environment_unset = ("PYTHONPATH",)
    config.readiness_kind = "Belief"
    config.readiness_min_rows = 1
    config.initial_export = tmp_path / "seed.jsonl"
    config.final_export = True
    config.deployment.start_server = True
    config.deployment.isolate_datadir_per_run = True
    config.deployment.url = "http://127.0.0.1:8892"

    trackinizer = config.make()

    assert trackinizer.trax_environment_unset == ("PYTHONPATH",)
    assert trackinizer.readiness_kind == "Belief"
    assert trackinizer.readiness_min_rows == 1
    assert trackinizer.initial_export == tmp_path / "seed.jsonl"
    assert trackinizer.final_export
    assert trackinizer.deployment.start_server
    assert trackinizer.deployment.isolate_datadir_per_run
    assert trackinizer.deployment.url == "http://127.0.0.1:8892"


def test_restore_adds_the_logical_restore_capability(tmp_path: Path) -> None:
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    config = Trackinizer.Config()
    config.graph = graph
    config.initial_export = tmp_path / "seed.jsonl"

    trackinizer = config.make()

    assert trackinizer.graph is not None
    assert trackinizer.graph.capabilities == (
        "trackinizer.environment_lifecycle.v1",
        "trackinizer.logical_restore.v1",
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"readiness_min_rows": -1}, "readiness_min_rows"),
        ({"trax_environment_unset": ("",)}, "environment names"),
        ({"trax_environment_unset": ("A=B",)}, "environment names"),
        ({"readiness_kind": " "}, "readiness_kind"),
    ],
)
def test_trackinizer_is_checked(change: dict[str, object], message: str) -> None:
    config = Trackinizer.Config()
    for name, value in change.items():
        setattr(config, name, value)

    with pytest.raises(ValueError, match=message):
        config.make()


def test_the_launcher_environment_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/bin")
    monkeypatch.setenv("LANG", "C")
    monkeypatch.delenv("LC_ALL", raising=False)
    monkeypatch.setenv("SECRET", "s")
    runtime = EvaluationRuntime.Config().make()
    runtime.launcher_environment["EXTRA"] = "e"

    env = runtime.local_launcher_environment()

    assert (env["PATH"], env["LANG"], env["EXTRA"]) == ("/bin", "C", "e")
    assert env["HOME"]
    assert "LC_ALL" not in env
    assert "SECRET" not in env


def test_the_launcher_needs_its_required_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PATH")
    runtime = EvaluationRuntime.Config().make()
    runtime.launcher_environment_required = ("HOME", "PATH", "NEEDED")
    runtime.launcher_environment["NEEDED"] = ""

    with pytest.raises(ValueError, match="variables: PATH, NEEDED"):
        runtime.local_launcher_environment()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
