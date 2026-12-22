from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import contextlib
import os
import subprocess

import pytest

from evalarium.campaigns.core.adapters.trackinizer_deployment import (
    LocalTrackinizerDeployment,
)
from evalarium.campaigns.core.config.runtime import TrackinizerTarget
from evalarium.lib.userdirs import relocated_base_dir_variables


if TYPE_CHECKING:
    from treekle import PlainTree


def _target(**fields: object) -> TrackinizerTarget:
    config = TrackinizerTarget.Config()
    config.name = "t"
    config.command = ("trackinizer",)
    for name, value in fields.items():
        setattr(config, name, value)
    return config.make()


@dataclass(slots=True, kw_only=True)
class _Probe:
    """Reports the server down for ``down`` calls, or until ``ready`` has text."""

    down: int = 0
    ready: Path | None = None
    calls: int = 0

    def __call__(self, url: str, timeout: float) -> dict[str, PlainTree]:
        del timeout
        self.calls += 1
        waiting = self.ready is not None and not (
            self.ready.exists() and self.ready.read_text()
        )
        if self.calls <= self.down or waiting:
            raise RuntimeError(f"down: {url}")
        return {"version": "v"}


@dataclass(slots=True, kw_only=True)
class _AwaitServer:
    """Instead of sleeping, waits briefly on the started server process itself."""

    deployment: LocalTrackinizerDeployment | None = None

    def __call__(self, seconds: float) -> None:
        del seconds
        process = None if self.deployment is None else self.deployment._server_process
        if process is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=0.01)


def _deployment(
    target: TrackinizerTarget,
    probe: _Probe,
    *,
    environment: dict[str, str] | None = None,
    real_time: bool = False,
) -> LocalTrackinizerDeployment:
    waits = _AwaitServer()
    deployment = LocalTrackinizerDeployment(
        target,
        environment=environment,
        probe=probe,
        probe_timeout=1.0,
        sleep=waits,
    )
    if real_time:
        waits.deployment = deployment
    return deployment


def _server(tmp_path: Path, body: str) -> tuple[str, ...]:
    script = tmp_path / "server"
    script.write_text(f'#!/bin/sh\necho "$@"\n{body}\n')
    script.chmod(0o755)
    return (str(script),)


def test_shared_databases_are_kept(tmp_path: Path) -> None:
    target = _target(database_args=("--datadir", "/shared"))

    assert _deployment(target, _Probe()).database_args_for_run(tmp_path) == (
        "--datadir",
        "/shared",
    )


def test_an_isolated_run_gets_its_own_database(tmp_path: Path) -> None:
    target = _target(
        database_args=("--engine", "pglite", "--datadir", "/shared", "--x"),
        isolate_datadir_per_run=True,
    )

    args = _deployment(target, _Probe()).database_args_for_run(tmp_path / "run")

    assert args == (
        "--engine",
        "pglite",
        "--datadir",
        str((tmp_path / "run" / "trackinizer-data").resolve()),
        "--x",
    )


@pytest.mark.parametrize("args", [("--engine", "pglite"), ("--datadir",)])
def test_isolation_needs_a_datadir(tmp_path: Path, args: tuple[str, ...]) -> None:
    target = _target(database_args=args, isolate_datadir_per_run=True)

    with pytest.raises(RuntimeError, match="requires --datadir"):
        _deployment(target, _Probe()).database_args_for_run(tmp_path)


def test_a_target_without_a_url_needs_no_server(tmp_path: Path) -> None:
    probe = _Probe()

    _deployment(_target(), probe).ensure_server(evidence_dir=tmp_path, database_args=())

    assert probe.calls == 0


def test_a_running_server_is_reused(tmp_path: Path) -> None:
    deployment = _deployment(_target(url="http://127.0.0.1:1"), _Probe())

    deployment.ensure_server(evidence_dir=tmp_path, database_args=())

    assert not deployment.stop()


def test_an_isolated_run_refuses_a_running_server(tmp_path: Path) -> None:
    target = _target(
        url="http://127.0.0.1:1",
        isolate_datadir_per_run=True,
        start_server=True,
    )

    with pytest.raises(RuntimeError, match="already in use for isolated run"):
        _deployment(target, _Probe()).ensure_server(
            evidence_dir=tmp_path,
            database_args=(),
        )


def test_a_down_server_this_target_does_not_start_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="down"):
        _deployment(_target(url="http://127.0.0.1:1"), _Probe(down=1)).ensure_server(
            evidence_dir=tmp_path,
            database_args=(),
        )


def test_a_server_is_started_and_awaited(tmp_path: Path) -> None:
    keys = tmp_path / "keys"
    target = _target(
        command=_server(tmp_path, "exec sleep 30"),
        url="http://127.0.0.1:8765",
        start_server=True,
        auth_mode="authenticated",
        service_key_name="k",
        service_key_dir=keys,
    )
    probe = _Probe(down=1, ready=tmp_path / "trackinizer-server.log")
    deployment = _deployment(
        target,
        probe,
        environment={"PATH": os.environ["PATH"]},
        real_time=True,
    )

    deployment.ensure_server(evidence_dir=tmp_path, database_args=("--datadir", "d"))
    stopped = deployment.stop()

    assert stopped
    assert probe.calls >= 2
    assert keys.is_dir()
    assert (
        (tmp_path / "trackinizer-server.log")
        .read_text()
        .startswith(
            "--datadir d --host 127.0.0.1 --port 8765 --auth --log-level INFO\n",
        )
    )


def test_a_server_that_exits_is_reported(tmp_path: Path) -> None:
    target = _target(
        command=_server(tmp_path, "exit 1"),
        url="http://127.0.0.1:8765",
        start_server=True,
    )
    deployment = _deployment(target, _Probe(down=1000), real_time=True)

    with pytest.raises(RuntimeError, match="Trackinizer server exited"):
        deployment.ensure_server(evidence_dir=tmp_path, database_args=())
    assert "--no-auth" in (tmp_path / "trackinizer-server.log").read_text()


def test_a_server_that_never_answers_is_stopped(tmp_path: Path) -> None:
    target = _target(
        command=_server(tmp_path, "exec sleep 30"),
        url="http://127.0.0.1:8765",
        start_server=True,
    )
    deployment = _deployment(target, _Probe(down=1000))

    with pytest.raises(RuntimeError, match="did not become ready"):
        deployment.ensure_server(evidence_dir=tmp_path, database_args=())
    assert not deployment.stop()


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"url": "http://host-only"}, "URL with host and port"),
        ({"auth_mode": "authenticated"}, "requires service_key_name"),
    ],
)
def test_a_started_server_needs_an_address_and_keys(
    tmp_path: Path,
    fields: dict[str, object],
    message: str,
) -> None:
    target = _target(**{"url": "http://127.0.0.1:1", "start_server": True, **fields})

    with pytest.raises(RuntimeError, match=message):
        _deployment(target, _Probe(down=1)).ensure_server(
            evidence_dir=tmp_path,
            database_args=(),
        )


def test_a_server_ignoring_termination_is_killed(tmp_path: Path) -> None:
    ready = tmp_path / "ready"
    target = _target(
        command=_server(tmp_path, f"trap '' TERM\necho ok > {ready}\nexec sleep 30"),
        url="http://127.0.0.1:8765",
        start_server=True,
    )
    deployment = _deployment(target, _Probe(down=1, ready=ready), real_time=True)
    deployment.ensure_server(evidence_dir=tmp_path, database_args=())

    assert deployment.stop(grace_seconds=0.1)


@dataclass(slots=True, kw_only=True)
class _Trax:
    calls: list[tuple[list[str], dict[str, str]]] = field(
        default_factory=list[tuple[list[str], dict[str, str]]],
    )

    def __call__(
        self,
        command: list[str],
        *,
        env: dict[str, str],
        **_: object,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((command, env))
        return subprocess.CompletedProcess(command, 0, "", "")


def test_an_authenticated_profile_points_trax_at_the_server(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trax = _Trax()
    monkeypatch.setattr(subprocess, "run", trax)
    (tmp_path / "k").write_text(" token \n")
    target = _target(
        trax_command=("trax", "--x"),
        auth_mode="authenticated",
        profile="p",
        url="http://h:1",
        service_key_name="k",
        service_key_dir=tmp_path,
        home=tmp_path / "home",
        trax_environment_unset=("DROP",),
    )
    monkeypatch.setenv("DROP", "x")

    _deployment(target, _Probe()).configure_profile()

    assert [command for command, _ in trax.calls] == [
        ["trax", "profile", "p", "url", "to", "http://h:1"],
        ["trax", "profile", "p", "token", "to", "token"],
    ]
    environment = trax.calls[0][1]
    assert "DROP" not in environment
    assert (
        environment.items()
        >= relocated_base_dir_variables(tmp_path / "home", bases=("config",)).items()
    )


def test_an_explicit_environment_is_used_as_is(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trax = _Trax()
    monkeypatch.setattr(subprocess, "run", trax)
    (tmp_path / "k").write_text("token")
    target = _target(
        auth_mode="authenticated",
        profile="p",
        url="http://h:1",
        service_key_name="k",
        service_key_dir=tmp_path,
    )

    _deployment(target, _Probe(), environment={"ONLY": "1"}).configure_profile()

    assert trax.calls[0] == (
        ["trackinizer", "profile", "p", "url", "to", "http://h:1"],
        {"ONLY": "1"},
    )


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"url": "http://h:1"}, "requires profile and URL"),
        ({"profile": "p"}, "requires profile and URL"),
        ({"profile": "p", "url": "http://h:1"}, "requires a service key"),
        (
            {"profile": "p", "url": "http://h:1", "service_key_name": "absent"},
            "service key was not created",
        ),
    ],
)
def test_an_authenticated_profile_needs_its_parts(
    tmp_path: Path,
    fields: dict[str, object],
    message: str,
) -> None:
    if "service_key_name" in fields:
        fields = {**fields, "service_key_dir": tmp_path}
    target = _target(auth_mode="authenticated", **fields)

    with pytest.raises(RuntimeError, match=message):
        _deployment(target, _Probe()).configure_profile()


def test_an_unauthenticated_target_needs_no_profile() -> None:
    _deployment(_target(auth_mode="no-auth"), _Probe()).configure_profile()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
