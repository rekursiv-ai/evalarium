from __future__ import annotations

from pathlib import Path

import shlex

import pytest

from evalarium.experimental.gabriel.campaigns.core.config.runtime import (
    ExecutionBudget,
    KnowOpRuntime,
    NativeRuntimeTarget,
    RuntimeBinding,
    SagentSettings,
    TrackinizerTarget,
    normalize_duration,
)
from evalarium.lib.userdirs import relocated_base_dir_variables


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


def test_a_budget_cost_must_not_be_negative() -> None:
    config = ExecutionBudget.Config()
    config.max_cost_usd = -1.0

    with pytest.raises(ValueError, match="max_cost_usd must not be negative"):
        config.make()


@pytest.mark.parametrize("cost", [0.0, 0.5])
def test_a_budget_cost_below_one_dollar_is_kept(cost: float) -> None:
    config = ExecutionBudget.Config()
    config.max_cost_usd = cost

    assert config.make().max_cost_usd == cost
    assert ExecutionBudget.from_controls({}, budget_usd=cost).max_cost_usd == cost


def test_a_negative_budget_duration_names_its_setting() -> None:
    config = ExecutionBudget.Config()
    config.max_duration_seconds = -1

    with pytest.raises(ValueError, match=r"^max_duration_seconds\b"):
        config.make()
    with pytest.raises(ValueError, match=r"^max_duration_seconds\b"):
        ExecutionBudget.from_controls({"resource_budget": {"max_duration_seconds": -1}})
    with pytest.raises(ValueError, match=r"^time_limit\b"):
        ExecutionBudget.Config().make().bounded_duration(-1)


@pytest.mark.parametrize(
    ("controls", "budget_usd", "duration", "cost"),
    [
        ({}, None, None, None),
        ({"resource_budget": None}, 3.0, None, 3.0),
        (
            {"resource_budget": {"max_duration_seconds": "10m", "max_cost_usd": 2.0}},
            3.0,
            600.0,
            2.0,
        ),
        ({"resource_budget": {"max_cost_usd": 5.0}}, 3.0, None, 3.0),
        ({"resource_budget": {"max_cost_usd": 5.0}}, None, None, 5.0),
    ],
)
def test_a_budget_reads_eval_controls(
    controls: dict[str, object],
    budget_usd: float | None,
    duration: float | None,
    cost: float | None,
) -> None:
    budget = ExecutionBudget.from_controls(controls, budget_usd=budget_usd)

    assert (budget.max_duration_seconds, budget.max_cost_usd) == (duration, cost)


def test_a_negative_budget_is_refused() -> None:
    with pytest.raises(ValueError, match="budget_usd must not be negative"):
        ExecutionBudget.from_controls({}, budget_usd=-1.0)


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
    config = SagentSettings.Config()
    setattr(config, field, " ")

    with pytest.raises(ValueError, match=message):
        config.make()


def test_sagent_settings_render_their_set_flags() -> None:
    config = SagentSettings.Config()
    config.model = "m"
    config.effort = "high"
    config.extra_args = ("--x",)

    assert config.make().as_cli_args() == ("--model", "m", "--effort", "high", "--x")
    full = SagentSettings.Config()
    full.model_provider = "p"
    assert full.make().as_cli_args() == ("--provider", "p")


def _native() -> NativeRuntimeTarget.Config:
    config = NativeRuntimeTarget.Config()
    config.owner = "priml"
    config.revision = "abc"
    config.repository = Path("/repo")
    config.python = Path("/py")
    return config


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"owner": " "}, "owner and revision"),
        ({"revision": " "}, "owner and revision"),
        ({"repository": None}, "must be an absolute path"),
        ({"repository": Path("rel")}, "must be an absolute path"),
        ({"python": None}, "needs a python or executable"),
        ({"approved_dirty_patch_sha256": "x"}, "must be a SHA-256 hex digest"),
        ({"approved_dirty_patch_sha256": "a" * 64}, "requires allow_dirty=True"),
    ],
)
def test_a_native_runtime_is_checked(change: dict[str, object], message: str) -> None:
    config = _native()
    for name, value in change.items():
        setattr(config, name, value)

    with pytest.raises(ValueError, match=message):
        config.make()


def test_a_native_runtime_keeps_its_fields() -> None:
    config = _native()
    config.python = None
    config.executable = Path("/bin/x")
    config.allow_dirty = True
    config.approved_dirty_patch_sha256 = "A" * 64
    config.source_paths = (Path("/repo/src"),)
    config.imports = ("priml",)
    config.capabilities = ("train",)
    config.source_branch = "main"
    config.allowed_untracked_prefixes = ("out/",)

    runtime = config.make()

    assert runtime.config == config
    assert (runtime.owner, runtime.repository, runtime.revision) == (
        "priml",
        Path("/repo"),
        "abc",
    )
    assert (runtime.python, runtime.executable) == (None, Path("/bin/x"))
    assert runtime.approved_dirty_patch_sha256 == "A" * 64
    assert (
        runtime.source_paths,
        runtime.imports,
        runtime.capabilities,
        runtime.source_branch,
        runtime.allow_dirty,
        runtime.allowed_untracked_prefixes,
    ) == ((Path("/repo/src"),), ("priml",), ("train",), "main", True, ("out/",))
    assert _native().make().python == Path("/py")


def _target() -> TrackinizerTarget.Config:
    config = TrackinizerTarget.Config()
    config.name = "t"
    return config


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": " "}, "name must not be empty"),
        ({"readiness_min_rows": -1}, "readiness_min_rows must not be negative"),
        ({"repository": Path("rel")}, "repository path must be absolute"),
        ({"home": Path("rel")}, "home path must be absolute"),
        ({"service_key_dir": Path("rel")}, "service_key_dir path must be absolute"),
        ({"revision": " "}, "revision must not be empty"),
        ({"auth_mode": "other"}, "auth_mode must be"),
        ({"trax_command": ("trax", "")}, "must not contain empty arguments"),
        ({"trax_environment_unset": ("A=B",)}, "must be non-empty names"),
        ({"trax_environment_unset": ("",)}, "must be non-empty names"),
        ({"readiness_kind": " "}, "readiness_kind must not be empty"),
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

    assert target.execution_environment() == {}
    assert target.secret_execution_environment() == {}
    assert target.trax_invocation() == "env trax"
    assert target.execution_context() == {"Trax executable": "env trax"}
    assert not target.endpoint_url()
    assert target.identity() == ((), "", "", "", "")


def test_a_full_target_describes_its_client(tmp_path: Path) -> None:
    config = _target()
    config.trax_command = ("bin/trax", "--x")
    config.trax_environment_unset = ("PYTHONPATH",)
    config.url = "http://h:1"
    config.profile = "p"
    config.graph = "g"
    config.auth_mode = "authenticated"
    config.repository = tmp_path / "repo"
    config.home = tmp_path / "home"
    config.service_key_dir = tmp_path / "keys"
    config.service_key_name = "k"
    config.readiness_kind = "Issue"
    config.readiness_min_rows = 2
    config.database_args = ("--datadir", "d")
    target = config.make()
    environment = {
        **relocated_base_dir_variables(tmp_path / "home", bases=("config",)),
        "TRACKINIZER_URL": "http://h:1",
        "TRACKINIZER_PROFILE": "p",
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
    assert target.identity() == (
        ("--datadir", "d"),
        "p",
        "http://h:1",
        "g",
        "authenticated",
    )
    assert target.endpoint_url() == "http://h:1"


def test_a_target_keeps_its_lifecycle_fields(tmp_path: Path) -> None:
    config = _target()
    config.auth_mode = "no-auth"
    config.revision = "r"
    config.source_branch = "main"
    config.capabilities = ("export",)
    config.start_server = True
    config.allow_dirty = True
    config.isolate_datadir_per_run = True
    config.initial_export = tmp_path / "graph.json"
    config.final_export = True

    target = config.make()

    assert target.config == config
    assert (
        target.auth_mode,
        target.revision,
        target.source_branch,
        target.capabilities,
        target.start_server,
        target.allow_dirty,
        target.isolate_datadir_per_run,
        target.initial_export,
        target.final_export,
    ) == (
        "no-auth",
        "r",
        "main",
        ("export",),
        True,
        True,
        True,
        tmp_path / "graph.json",
        True,
    )


def test_a_service_key_needs_both_its_directory_and_name(tmp_path: Path) -> None:
    named = _target()
    named.service_key_name = "k"
    placed = _target()
    placed.service_key_dir = tmp_path

    for config in (named, placed):
        target = config.make()
        assert "TRACKINIZER_TOKEN_FILE" not in target.execution_environment()
        assert target.secret_execution_environment() == {}


def test_the_server_command_stands_in_for_trax() -> None:
    config = _target()
    config.command = ("server",)

    assert config.make().trax_invocation() == "env server"


def test_the_service_key_is_a_secret(tmp_path: Path) -> None:
    config = _target()
    config.service_key_dir = tmp_path
    config.service_key_name = "k"
    target = config.make()

    with pytest.raises(RuntimeError, match="service key was not created"):
        target.secret_execution_environment()
    (tmp_path / "k").write_text("  \n")
    with pytest.raises(RuntimeError, match="service key is empty"):
        target.secret_execution_environment()
    (tmp_path / "k").write_text("tok\n")
    assert target.secret_execution_environment() == {"TRACKINIZER_TOKEN": "tok"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"session_environment_mode": "other"}, "must be 'prompt' or 'native'"),
        ({"shutdown_grace_seconds": -1.0}, "must not be negative"),
    ],
)
def test_knowop_runtime_is_checked(change: dict[str, object], message: str) -> None:
    config = KnowOpRuntime.Config()
    for name, value in change.items():
        setattr(config, name, value)

    with pytest.raises(ValueError, match=message):
        config.make()


def test_knowop_runtime_keeps_its_placement() -> None:
    config = KnowOpRuntime.Config()
    config.profile = "p"
    config.host = "h"
    config.session_environment_mode = "native"

    runtime = config.make()

    assert (runtime.profile, runtime.host) == ("p", "h")
    assert runtime.config.session_environment_mode == "native"


def test_a_binding_makes_its_parts() -> None:
    config = RuntimeBinding.Config()
    config.targets["t"] = _target()
    config.native_runtimes["priml"] = _native()
    config.require_native_runtimes = True
    config.values["k"] = "v"

    binding = config.make()

    assert isinstance(binding.knowop, KnowOpRuntime)
    assert isinstance(binding.sagent, SagentSettings)
    assert binding.targets["t"].name == "t"
    assert binding.native_runtimes["priml"].owner == "priml"
    assert binding.require_native_runtimes
    assert binding.values == {"k": "v"}


def test_the_launcher_environment_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/bin")
    monkeypatch.setenv("LANG", "C")
    monkeypatch.delenv("LC_ALL", raising=False)
    monkeypatch.setenv("SECRET", "s")
    config = RuntimeBinding.Config()
    config.launcher_environment["EXTRA"] = "e"

    env = config.make().local_launcher_environment()

    assert (env["PATH"], env["LANG"], env["EXTRA"]) == ("/bin", "C", "e")
    assert env["HOME"]
    assert "LC_ALL" not in env
    assert "SECRET" not in env


def test_the_launcher_needs_its_required_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PATH")
    config = RuntimeBinding.Config()
    config.launcher_environment_required = ("HOME", "PATH", "NEEDED")
    config.launcher_environment["NEEDED"] = ""

    with pytest.raises(ValueError, match="variables: PATH, NEEDED"):
        config.make().local_launcher_environment()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
