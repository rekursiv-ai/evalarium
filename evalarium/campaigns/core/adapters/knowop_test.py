from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict, Unpack

import signal
import subprocess

import pytest

from evalarium.campaigns.core.adapters import knowop
from evalarium.campaigns.core.adapters.knowop import (
    KnowOpDeploymentError,
    KnowOpExecutionTimeout,
    KnowOpHostConnection,
    KnowOpRunResult,
    KnowOpRunSpec,
    run_knowop,
    validate_knowop_connection,
)


_ID = "123e4567-e89b-12d3-a456-426614174000"


def _done(stdout: str = "", returncode: int = 0, stderr: str = "") -> _Reply:
    return _Reply(stdout=stdout, returncode=returncode, stderr=stderr)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Reply:
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    timeout: bool = False
    writes: str = ""
    ready: Path | None = None
    """Until this file exists, answer as an offline status."""


class _SpecFields(TypedDict, total=False):
    profile: str | None
    host: str | None
    cwd: Path
    remote_cwd: str
    sagent_args: tuple[str, ...]
    system_prompt: str
    time_limit: str
    session_name: str
    session_environment_mode: str
    session_environment: dict[str, str]
    environment: dict[str, str]
    initial_prompt: str
    trax: Path
    wait: bool
    timeout_seconds: float
    launch_attempts: int
    launch_retry_delay_seconds: float
    check_connection: bool


@dataclass(slots=True, kw_only=True)
class _Knowop:
    """A scripted ``subprocess.run``: one reply per call, in order."""

    replies: list[_Reply]
    calls: list[list[str]] = field(default_factory=list[list[str]])
    environments: list[dict[str, str] | None] = field(
        default_factory=list[dict[str, str] | None],
    )

    def __call__(
        self,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        **_: object,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(command)
        self.environments.append(env)
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if reply.ready is not None and not reply.ready.exists():
            return subprocess.CompletedProcess(command, 0, "host: box offline\n", "")
        if reply.writes:
            Path(command[-1]).write_text(reply.writes)
        if reply.timeout:
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(
            command,
            reply.returncode,
            reply.stdout,
            reply.stderr,
        )


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> _Knowop:
    runner = _Knowop(replies=[_done(f"{_ID}\n")])
    monkeypatch.setattr(subprocess, "run", runner)
    return runner


def _spec(tmp_path: Path, **fields: Unpack[_SpecFields]) -> KnowOpRunSpec:
    return KnowOpRunSpec(
        knowop=Path("/opt/knowop/bin/knowop"),
        log_path=tmp_path / "knowop.log",
        launch_retry_delay_seconds=fields.get("launch_retry_delay_seconds", 0.0),
        profile=fields.get("profile"),
        host=fields.get("host"),
        cwd=fields.get("cwd"),
        remote_cwd=fields.get("remote_cwd"),
        sagent_args=fields.get("sagent_args", ()),
        system_prompt=fields.get("system_prompt", ""),
        time_limit=fields.get("time_limit"),
        session_name=fields.get("session_name"),
        session_environment_mode=fields.get("session_environment_mode", "prompt"),
        session_environment=fields.get("session_environment", {}),
        environment=fields.get("environment"),
        initial_prompt=fields.get("initial_prompt"),
        trax=fields.get("trax"),
        wait=fields.get("wait", False),
        timeout_seconds=fields.get("timeout_seconds"),
        launch_attempts=fields.get("launch_attempts", 2),
        check_connection=fields.get("check_connection", False),
    )


def test_sagent_args_pass_through_to_the_native_cli(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    result = run_knowop(
        _spec(
            tmp_path,
            profile="alpha.knowop.ai",
            host="research-box",
            cwd=tmp_path,
            remote_cwd="/workspace/campaign",
            sagent_args=("--model", "openai/sol"),
            system_prompt="Use the verified campaign instructions.",
            time_limit="480",
            session_name="dp-smoke",
        ),
    )

    assert fake.calls == [
        [
            "/opt/knowop/bin/knowop",
            "--profile",
            "alpha.knowop.ai",
            "run",
            "--headless",
            "--name",
            "dp-smoke",
            "--time",
            "8:00",
            "--on",
            "research-box",
            "--cwd",
            "/workspace/campaign",
            "--",
            "--append-system-prompt",
            "Use the verified campaign instructions.",
            "--model",
            "openai/sol",
        ],
    ]
    assert result == KnowOpRunResult(
        session_id=_ID,
        command=tuple(fake.calls[0]),
        returncode=0,
        log_path=tmp_path / "knowop.log",
    )
    assert result.log_path.read_text() == f"{_ID}\n"


def test_native_mode_forwards_the_session_environment(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    run_knowop(
        _spec(
            tmp_path,
            session_environment_mode="native",
            session_environment={"B": "2", "A": "1"},
        ),
    )

    assert fake.calls[0][3:8] == ["--env", "A=1", "--env", "B=2", "--"]


def test_prompt_mode_keeps_the_session_environment_out_of_argv(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    run_knowop(_spec(tmp_path, session_environment={"A": "1"}))

    assert "--env" not in fake.calls[0]


@pytest.mark.parametrize(
    ("limit", "rendered"),
    [("480.0", "8:00"), ("65", "1:05"), ("2-00:00:00", "2-00:00:00")],
)
def test_time_limits_use_knowops_syntax(
    tmp_path: Path,
    fake: _Knowop,
    limit: str,
    rendered: str,
) -> None:
    run_knowop(_spec(tmp_path, time_limit=limit))

    command = fake.calls[0]
    assert command[command.index("--time") + 1] == rendered


@pytest.mark.parametrize("limit", ["0", "1.5", "-60"])
def test_time_limits_must_be_whole_positive_seconds(
    tmp_path: Path,
    fake: _Knowop,
    limit: str,
) -> None:
    with pytest.raises(ValueError, match="positive whole seconds"):
        run_knowop(_spec(tmp_path, time_limit=limit))
    assert fake.calls == []


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"session_environment_mode": "other"}, "must be 'prompt' or 'native'"),
        ({"launch_attempts": 0}, "launch_attempts must be at least one"),
        ({"launch_retry_delay_seconds": -1.0}, "must be non-negative"),
    ],
)
def test_an_inconsistent_spec_is_refused(
    tmp_path: Path,
    fake: _Knowop,
    fields: _SpecFields,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        run_knowop(_spec(tmp_path, **fields))
    assert fake.calls == []


def test_the_launcher_environment_is_explicit(tmp_path: Path, fake: _Knowop) -> None:
    run_knowop(_spec(tmp_path, environment={}))

    assert fake.environments == [{}]


def test_an_initial_prompt_is_delivered_through_trax(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    fake.replies = [_done(f"{_ID}\n"), _done("sent\n")]

    run_knowop(_spec(tmp_path, profile="p", initial_prompt="Begin now."))

    assert fake.calls[1] == [
        "/opt/knowop/bin/trax",
        "--profile",
        "p",
        "send",
        f"Agent#{_ID}",
        "Begin now.",
    ]
    assert (tmp_path / "knowop.log").read_text() == f"{_ID}\nsent\n"


def test_an_explicit_trax_delivers_the_prompt(tmp_path: Path, fake: _Knowop) -> None:
    run_knowop(
        _spec(tmp_path, profile="p", initial_prompt="Go.", trax=Path("/bin/trax")),
    )

    assert fake.calls[1][0] == "/bin/trax"


@pytest.mark.parametrize(
    ("replies", "fields", "error", "message"),
    [
        (
            [_done("no id")],
            {"profile": "p", "initial_prompt": "Go."},
            RuntimeError,
            "session id for initial prompt delivery",
        ),
        (
            [_done(_ID)],
            {"initial_prompt": "Go."},
            ValueError,
            "profile is required for initial prompt delivery",
        ),
        (
            [_done(_ID), _done(returncode=1)],
            {"profile": "p", "initial_prompt": "Go."},
            subprocess.CalledProcessError,
            "",
        ),
        ([_done("no id")], {"profile": "p", "wait": True}, RuntimeError, "wait"),
        (
            [_done(_ID)],
            {"wait": True},
            ValueError,
            "profile is required for waiting for a session",
        ),
        (
            [_done(_ID), _done(returncode=2)],
            {"profile": "p", "wait": True},
            subprocess.CalledProcessError,
            "",
        ),
    ],
)
def test_follow_up_commands_need_a_session_and_profile(
    tmp_path: Path,
    fake: _Knowop,
    *,
    replies: list[_Reply],
    fields: _SpecFields,
    error: type[Exception],
    message: str,
) -> None:
    fake.replies = replies

    with pytest.raises(error, match=message or None):
        run_knowop(_spec(tmp_path, **fields))


def test_waiting_uses_the_native_session_reference(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    fake.replies = [_done(f"{_ID}\n"), _done("done\n")]

    result = run_knowop(_spec(tmp_path, profile="p", wait=True))

    assert fake.calls[1] == [
        "/opt/knowop/bin/knowop",
        "--profile",
        "p",
        "session",
        "wait",
        _ID,
    ]
    assert result.waited
    assert (tmp_path / "knowop.log").read_text() == f"{_ID}\ndone\n"


def test_a_timed_out_wait_keeps_the_journal_and_stops_the_session(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    fake.replies = [
        _done(f"{_ID}\n"),
        _Reply(timeout=True),
        _Reply(stdout="downloaded\n", writes='{"session": "captured"}\n'),
        _done("stopped\n"),
    ]

    with pytest.raises(KnowOpExecutionTimeout, match="was stopped") as raised:
        run_knowop(_spec(tmp_path, profile="p", wait=True, timeout_seconds=1.0))

    journal = tmp_path / "knowop.session.jsonl"
    assert (raised.value.session_id, raised.value.session_log) == (_ID, journal)
    assert journal.read_text() == '{"session": "captured"}\n'
    assert fake.calls[2][-3:] == [_ID, "-o", str(journal)]
    assert fake.calls[3] == [
        "/opt/knowop/bin/knowop",
        "--profile",
        "p",
        "run",
        "--stop",
        _ID,
    ]
    assert (tmp_path / "knowop.log").read_text() == f"{_ID}\n\nstopped\n"


@pytest.mark.parametrize(
    "download",
    [_Reply(returncode=1), _Reply(timeout=True), _Reply()],
)
def test_a_failed_journal_download_is_not_kept(
    tmp_path: Path,
    fake: _Knowop,
    download: _Reply,
) -> None:
    fake.replies = [_done(_ID), _Reply(timeout=True), download, _done()]

    with pytest.raises(KnowOpExecutionTimeout) as raised:
        run_knowop(_spec(tmp_path, profile="p", wait=True))

    assert raised.value.session_log is None


def test_a_journal_needs_a_profile(tmp_path: Path) -> None:
    spec = _spec(tmp_path)

    assert (
        knowop._download_session(spec, session_id=_ID, destination=tmp_path / "j")
        is None
    )


def test_a_launch_timeout_is_reported(tmp_path: Path, fake: _Knowop) -> None:
    fake.replies = [_Reply(timeout=True)]

    with pytest.raises(KnowOpExecutionTimeout, match="before returning a session"):
        run_knowop(_spec(tmp_path, timeout_seconds=2.0))


def test_only_a_pre_session_transport_failure_is_retried(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    fake.replies = [
        _done(returncode=1, stderr="Temporary failure in name resolution"),
        _done(f"{_ID}\n"),
    ]

    result = run_knowop(_spec(tmp_path, launch_attempts=3))

    assert (result.session_id, len(fake.calls)) == (_ID, 2)


@pytest.mark.parametrize(
    "reply",
    [
        _done(returncode=1, stderr="invalid --host value"),
        _done(f"{_ID}\n", returncode=1, stderr="Connection refused"),
    ],
)
def test_other_failures_are_not_retried(
    tmp_path: Path,
    fake: _Knowop,
    reply: _Reply,
) -> None:
    fake.replies = [reply]

    with pytest.raises(subprocess.CalledProcessError):
        run_knowop(_spec(tmp_path, launch_attempts=3))
    assert len(fake.calls) == 1


def test_the_last_attempt_is_final(tmp_path: Path, fake: _Knowop) -> None:
    fake.replies = [_done(returncode=1, stderr="network is unreachable")]

    with pytest.raises(subprocess.CalledProcessError):
        run_knowop(_spec(tmp_path, launch_attempts=2))
    assert len(fake.calls) == 2


def test_an_old_server_rejecting_native_environment_is_explained(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    fake.replies = [_done(returncode=1, stderr="422 extra_forbidden environment")]

    with pytest.raises(KnowOpDeploymentError, match=r"ProcessSpec\.environment"):
        run_knowop(_spec(tmp_path, session_environment_mode="native"))
    with pytest.raises(subprocess.CalledProcessError):
        run_knowop(_spec(tmp_path))


@pytest.mark.parametrize(
    ("host", "status", "message"),
    [
        ("research-box", "host: research-box offline\n", "is not online"),
        ("research-box", "host: research-box-2 online\n", "is not online"),
        (None, "host: x online\n", "no online current host"),
    ],
)
def test_the_connection_check_needs_the_host_online(
    tmp_path: Path,
    fake: _Knowop,
    host: str | None,
    status: str,
    message: str,
) -> None:
    fake.replies = [_done(status)]

    with pytest.raises(KnowOpDeploymentError, match=message):
        run_knowop(_spec(tmp_path, host=host, check_connection=True))


@pytest.mark.parametrize(
    ("host", "status"),
    [
        ("research-box", "host: research-box online, knowop 1.0\n"),
        (None, "host: laptop online (this computer)\n"),
    ],
)
def test_an_online_host_passes_the_check(
    tmp_path: Path,
    fake: _Knowop,
    host: str | None,
    status: str,
) -> None:
    fake.replies = [_done(status)]

    validate_knowop_connection(_spec(tmp_path, host=host, profile="p"))

    assert fake.calls == [["/opt/knowop/bin/knowop", "--profile", "p", "status"]]


def test_a_failed_status_is_a_deployment_error(tmp_path: Path, fake: _Knowop) -> None:
    fake.replies = [_done(returncode=1, stderr=" down ")]

    with pytest.raises(KnowOpDeploymentError, match=r"status failed .*: down$"):
        validate_knowop_connection(_spec(tmp_path))


def _script(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "knowop"
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


def _start(
    tmp_path: Path,
    knowop_path: Path,
    *,
    timeout_seconds: float = 5.0,
) -> KnowOpHostConnection:
    return KnowOpHostConnection.start(
        knowop=knowop_path,
        profile="p",
        host="box",
        environment={"PATH": "/usr/bin:/bin"},
        log_path=tmp_path / "logs" / "host.log",
        timeout_seconds=timeout_seconds,
        sleep=_no_sleep,
    )


def _no_sleep(seconds: float) -> None:
    del seconds


def test_a_host_connection_waits_until_online(tmp_path: Path, fake: _Knowop) -> None:
    knowop_path = _script(tmp_path, "exec sleep 30")
    fake.replies = [_done("host: box offline\n"), _done("host: box online\n")]

    connection = _start(tmp_path, knowop_path)

    assert connection.log_path == tmp_path / "logs" / "host.log"
    assert fake.calls == [[str(knowop_path), "--profile", "p", "status"]] * 2
    connection.stop()
    connection.stop()


def test_a_host_that_never_comes_online_is_refused(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    fake.replies = [_done("host: box offline\n")]

    with pytest.raises(KnowOpDeploymentError, match="'box' did not become online"):
        _start(tmp_path, _script(tmp_path, "exec sleep 30"), timeout_seconds=0.05)


def test_an_exited_connection_is_refused(tmp_path: Path, fake: _Knowop) -> None:
    del fake
    knowop_path = _script(tmp_path, "exit 1")

    with pytest.raises(KnowOpDeploymentError, match="host connection exited"):
        _start(tmp_path, knowop_path)


def test_a_connection_ignoring_interrupts_is_terminated(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    ready = tmp_path / "ready"
    fake.replies = [_Reply(stdout="host: box online\n", ready=ready)]
    connection = _start(
        tmp_path,
        _script(tmp_path, f"trap '' INT\ntouch {ready}\nexec sleep 30"),
    )

    connection.stop(grace_seconds=0.2)

    assert connection._process.returncode == -signal.SIGTERM


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
