from pathlib import Path

import shlex

import pytest

from evalarium.experimental.gabriel.shared.runtime.trackinizer import (
    Trackinizer,
    TrackinizerDeployment,
    TrackinizerGraph,
)
from evalarium.lib.userdirs import relocated_base_dir_variables


def test_deployment_keeps_declared_fields() -> None:
    config = TrackinizerDeployment.Config()
    config.url = "http://127.0.0.1:8892"
    config.start_server = True
    config.isolate_datadir_per_run = True

    deployment = config.make()

    assert deployment.url == "http://127.0.0.1:8892"
    assert deployment.start_server
    assert deployment.isolate_datadir_per_run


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


def test_a_bare_target_fills_defaults() -> None:
    target = _target().make()

    assert target.profile == "t"
    assert target.graph == "t"
    assert target.auth_mode == "no-auth"
    assert target.capabilities == ("trackinizer.environment_lifecycle.v1",)
    assert target.execution_environment() == {
        "TRACKINIZER_PROFILE": "t",
        "TRACKINIZER_GRAPH": "t",
    }
    assert target.secret_execution_environment() == {}
    assert not target.endpoint_url()
    assert target.identity() == ((), "t", "t", "no-auth")
    assert "Trax executable" in target.execution_context()


def test_a_full_target_describes_its_client(tmp_path: Path) -> None:
    config = _target()
    config.profile = "p"
    config.graph = "g"
    config.auth_mode = "authenticated"
    config.service_key_name = "k"
    config.database_args = ("--datadir", "d")
    config.revision = "r"
    config.capabilities = ("export",)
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
    assert target.execution_context()["Trackinizer source"] == str(tmp_path / "repo")
    assert target.endpoint_url() == "http://h:1"
    target.command = ()
    target.trax_command = ()
    assert target.trax_invocation().endswith(" trax")


def test_the_service_key_is_a_secret(tmp_path: Path) -> None:
    named = _target()
    named.service_key_name = "k"
    placed = _target().make()
    placed.service_key_dir = tmp_path
    assert named.make().secret_execution_environment() == {}
    assert placed.secret_execution_environment() == {}

    config = _target()
    config.service_key_name = "k"
    target = config.make()
    target.service_key_dir = tmp_path
    with pytest.raises(RuntimeError, match="was not created"):
        target.secret_execution_environment()
    (tmp_path / "k").write_text("  \n")
    with pytest.raises(RuntimeError, match="is empty"):
        target.secret_execution_environment()
    (tmp_path / "k").write_text("tok\n")
    assert target.secret_execution_environment() == {"TRACKINIZER_TOKEN": "tok"}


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
    assert trackinizer.graph is None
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


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
