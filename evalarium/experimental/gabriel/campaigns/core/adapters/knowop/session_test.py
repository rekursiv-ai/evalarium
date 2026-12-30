from __future__ import annotations

# pyright: reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false
from dataclasses import dataclass, field
from io import BufferedWriter
from pathlib import Path
from typing import TypedDict, Unpack, cast

import os
import signal
import subprocess
import time

import pytest

from evalarium.experimental.gabriel.campaigns.core.adapters.knowop import session
from evalarium.experimental.gabriel.campaigns.core.adapters.knowop.run import run_knowop
from evalarium.experimental.gabriel.campaigns.core.adapters.knowop.session import (
    KnowOpDeploymentError,
    KnowOpExecutionTimeout,
    KnowOpHostConnection,
    KnowOpRunResult,
    KnowOpRunSpec,
    validate_knowop_connection,
)


_ID = "123e4567-e89b-12d3-a456-426614174000"
_KNOWOP = "/opt/knowop/bin/knowop"


def _done(stdout: str = "", returncode: int = 0, stderr: str = "") -> _Reply:
    return _Reply(stdout=stdout, returncode=returncode, stderr=stderr)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Reply:
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    timeout: bool = False
    writes: str = ""


class _SpecFields(TypedDict, total=False):
    profile: str
    host: str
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
    kwargs: list[dict[str, object]] = field(default_factory=list[dict[str, object]])

    def __call__(
        self,
        command: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(command)
        self.kwargs.append(kwargs)
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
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
        knowop=Path(_KNOWOP),
        log_path=tmp_path / "knowop.log",
        launch_retry_delay_seconds=fields.get("launch_retry_delay_seconds", 0.0),
        profile=fields.get("profile", ""),
        host=fields.get("host", ""),
        cwd=fields.get("cwd"),
        remote_cwd=fields.get("remote_cwd", ""),
        sagent_args=fields.get("sagent_args", ()),
        system_prompt=fields.get("system_prompt", ""),
        time_limit=fields.get("time_limit", ""),
        session_name=fields.get("session_name", ""),
        session_environment_mode=fields.get("session_environment_mode", "prompt"),
        session_environment=fields.get("session_environment", {}),
        environment=fields.get("environment"),
        initial_prompt=fields.get("initial_prompt", ""),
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
            _KNOWOP,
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
    assert fake.kwargs == [
        {
            "cwd": tmp_path,
            "env": dict(os.environ),
            "capture_output": True,
            "text": True,
            "timeout": None,
            "check": False,
        },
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

    assert fake.calls == [[_KNOWOP, "run", "--headless", "--"]]


@pytest.mark.parametrize(
    ("limit", "rendered"),
    [("480.0", "8:00"), ("65", "1:05"), ("1", "0:01"), ("2-00:00:00", "2-00:00:00")],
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

    assert [kwargs["env"] for kwargs in fake.kwargs] == [{}]


def test_the_log_defaults_to_the_working_folder(
    tmp_path: Path,
    fake: _Knowop,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del fake
    monkeypatch.chdir(tmp_path)

    result = run_knowop(KnowOpRunSpec(knowop=Path(_KNOWOP)))

    assert result.log_path == tmp_path / "knowop-run.log"
    assert result.log_path.read_text() == f"{_ID}\n"


def test_a_nested_log_folder_is_created_once(tmp_path: Path, fake: _Knowop) -> None:
    del fake
    spec = KnowOpRunSpec(knowop=Path(_KNOWOP), log_path=tmp_path / "a" / "b" / "r.log")

    run_knowop(spec)
    run_knowop(spec)

    assert (tmp_path / "a" / "b" / "r.log").read_text() == f"{_ID}\n"


def test_a_mixed_case_session_id_is_captured(tmp_path: Path, fake: _Knowop) -> None:
    session_id = "123E4567-e89B-12d3-A456-42661417aBcD"
    fake.replies = [_done(f"started {session_id}\n")]

    assert run_knowop(_spec(tmp_path)).session_id == session_id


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


def test_the_log_accumulates_prompt_and_wait_output(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    fake.replies = [_done(f"{_ID}\n"), _done("sent\n"), _done("host: alpha online\n")]

    run_knowop(_spec(tmp_path, profile="p", initial_prompt="Go.", wait=True))

    assert (tmp_path / "knowop.log").read_text() == f"{_ID}\nsent\nhost: alpha online\n"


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
        ([_done("no id")], {"profile": "p", "wait": True}, RuntimeError, "wait"),
        (
            [_done(_ID)],
            {"wait": True},
            ValueError,
            "profile is required for waiting for a session",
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

    with pytest.raises(error, match=message):
        run_knowop(_spec(tmp_path, **fields))


@pytest.mark.parametrize(
    "fields",
    [{"profile": "p", "initial_prompt": "Go."}, {"profile": "p", "wait": True}],
)
def test_a_failed_follow_up_command_is_raised_with_the_log(
    tmp_path: Path,
    fake: _Knowop,
    fields: _SpecFields,
) -> None:
    fake.replies = [_done(f"{_ID}\n"), _done("lost\n", returncode=2, stderr="err\n")]

    with pytest.raises(subprocess.CalledProcessError) as raised:
        run_knowop(_spec(tmp_path, **fields))

    failed = raised.value
    assert (
        failed.returncode,
        cast(list[str], failed.cmd),
        cast(str, failed.output),
    ) == (2, fake.calls[1], f"{_ID}\nlost\nerr\n")
    assert (tmp_path / "knowop.log").read_text() == f"{_ID}\nlost\nerr\n"


def test_waiting_uses_the_native_session_reference(
    tmp_path: Path,
    fake: _Knowop,
) -> None:
    fake.replies = [_done(f"{_ID}\n"), _done("host: alpha online\n")]

    result = run_knowop(_spec(tmp_path, profile="p", wait=True))

    assert fake.calls[1] == [_KNOWOP, "--profile", "p", "status"]
    assert result.waited
    assert (tmp_path / "knowop.log").read_text() == f"{_ID}\nhost: alpha online\n"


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
    assert fake.calls[2:] == [
        [_KNOWOP, "--profile", "p", "session", "download", _ID, "-o", str(journal)],
        [_KNOWOP, "--profile", "p", "run", "--stop", _ID],
    ]
    timeouts = [kwargs["timeout"] for kwargs in fake.kwargs]
    assert timeouts[0] == 1.0
    assert isinstance(timeouts[1], float)
    assert 0 < timeouts[1] <= 1.0
    assert timeouts[2:] == [30, 30]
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
        run_knowop(_spec(tmp_path, profile="p", wait=True, timeout_seconds=1.0))

    assert raised.value.session_log is None


def test_a_journal_needs_a_profile(tmp_path: Path) -> None:
    spec = _spec(tmp_path)

    assert (
        session.download_session(spec, session_id=_ID, destination=tmp_path / "j")
        is None
    )


def test_a_launch_timeout_is_reported(tmp_path: Path, fake: _Knowop) -> None:
    fake.replies = [_Reply(timeout=True)]

    with pytest.raises(KnowOpExecutionTimeout, match="before returning a session"):
        run_knowop(_spec(tmp_path, timeout_seconds=2.0))


@pytest.mark.parametrize(
    "failure",
    [
        "Temporary failure in name resolution",
        "Name or service not known",
        "Connection refused",
        "Network is unreachable",
        "httpx.ConnectError",
    ],
)
def test_only_a_pre_session_transport_failure_is_retried(
    tmp_path: Path,
    fake: _Knowop,
    failure: str,
) -> None:
    fake.replies = [_done(returncode=1, stderr=failure), _done(f"{_ID}\n")]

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

    with pytest.raises(subprocess.CalledProcessError) as raised:
        run_knowop(_spec(tmp_path, launch_attempts=3))

    failed = raised.value
    assert (
        failed.returncode,
        cast(list[str], failed.cmd),
        cast(str, failed.output),
    ) == (1, fake.calls[0], reply.stdout + reply.stderr)
    assert len(fake.calls) == 1


@pytest.mark.parametrize("attempts", [1, 2])
def test_the_last_attempt_is_final(
    tmp_path: Path,
    fake: _Knowop,
    attempts: int,
) -> None:
    fake.replies = [_done(returncode=1, stderr="network is unreachable")]

    with pytest.raises(subprocess.CalledProcessError):
        run_knowop(_spec(tmp_path, launch_attempts=attempts))
    assert fake.calls == [[_KNOWOP, "run", "--headless", "--"]] * attempts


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
        ("", "host: x online\n", "no online current host"),
    ],
)
def test_the_connection_check_needs_the_host_online(
    tmp_path: Path,
    fake: _Knowop,
    host: str,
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
        ("research-box", "knowop 1.0\nhost: research-box online\n"),
        ("", "host: laptop online (this computer)\n"),
        ("", "knowop 1.0\nhost: laptop online (this computer)\n"),
    ],
)
def test_an_online_host_passes_the_check(
    tmp_path: Path,
    fake: _Knowop,
    host: str,
    status: str,
) -> None:
    fake.replies = [_done(status)]

    validate_knowop_connection(_spec(tmp_path, host=host, profile="p"))

    assert fake.calls == [[_KNOWOP, "--profile", "p", "status"]]


def test_a_failed_status_is_a_deployment_error(tmp_path: Path, fake: _Knowop) -> None:
    fake.replies = [_done(returncode=1, stderr=" down ")]

    with pytest.raises(KnowOpDeploymentError, match=r"status failed .*: down$"):
        validate_knowop_connection(_spec(tmp_path))


@dataclass(slots=True, kw_only=True)
class _Process:
    """A connection process whose ``wait`` times out ``stubborn`` times."""

    returncode: int | None = None
    stubborn: int = 0
    terminated: bool = False
    signals: list[int] = field(default_factory=list[int])
    waits: list[float | None] = field(default_factory=list[float | None])

    def poll(self) -> int | None:
        return self.returncode

    def send_signal(self, sig: int) -> None:
        self.signals.append(sig)

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        self.waits.append(timeout)
        if self.stubborn:
            self.stubborn -= 1
            raise subprocess.TimeoutExpired("knowop", timeout or 0.0)
        self.returncode = -signal.SIGTERM if self.terminated else -signal.SIGINT
        return self.returncode


@dataclass(slots=True, kw_only=True)
class _Popen:
    """A recording ``subprocess.Popen`` that hands back one process."""

    process: _Process = field(default_factory=_Process)
    calls: list[tuple[list[str], dict[str, object]]] = field(
        default_factory=list[tuple[list[str], dict[str, object]]],
    )

    def __call__(self, command: list[str], **kwargs: object) -> _Process:
        self.calls.append((command, kwargs))
        return self.process


@dataclass(slots=True, kw_only=True)
class _Clock:
    """A ``time.monotonic`` that steps through ``readings``, then holds the last."""

    readings: list[float]

    def __call__(self) -> float:
        return self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]


@dataclass(slots=True, kw_only=True)
class _Sleeps:
    seconds: list[float] = field(default_factory=list[float])

    def __call__(self, seconds: float) -> None:
        self.seconds.append(seconds)


@pytest.fixture
def popen(monkeypatch: pytest.MonkeyPatch) -> _Popen:
    launcher = _Popen()
    monkeypatch.setattr(subprocess, "Popen", launcher)
    return launcher


def _start(
    log_path: Path,
    *,
    sleep: _Sleeps,
    timeout_seconds: float = 5.0,
) -> KnowOpHostConnection:
    return KnowOpHostConnection.start(
        knowop=Path(_KNOWOP),
        profile="p",
        host="box",
        environment={"PATH": "/usr/bin:/bin"},
        log_path=log_path,
        timeout_seconds=timeout_seconds,
        sleep=sleep,
    )


def test_a_host_connection_waits_until_online(
    tmp_path: Path,
    fake: _Knowop,
    popen: _Popen,
) -> None:
    fake.replies = [_done("host: box offline\n"), _done("host: box online\n")]
    log_path = tmp_path / "logs" / "host" / "host.log"
    sleeps = _Sleeps()

    connection = _start(log_path, sleep=sleeps)

    assert connection.log_path == log_path
    [(command, kwargs)] = popen.calls
    handle = kwargs.pop("stdout")
    assert isinstance(handle, BufferedWriter)
    assert (handle.name, handle.closed) == (str(log_path), True)
    assert (command, kwargs) == (
        [
            _KNOWOP,
            "--profile",
            "p",
            "connect",
            "--foreground",
            "--name",
            "box",
            "--force-user-env",
        ],
        {"env": {"PATH": "/usr/bin:/bin"}, "stderr": subprocess.STDOUT, "text": True},
    )
    status = {
        "env": {"PATH": "/usr/bin:/bin"},
        "capture_output": True,
        "text": True,
        "check": False,
        "timeout": 10,
    }
    assert (fake.calls, fake.kwargs) == (
        [[_KNOWOP, "--profile", "p", "status"]] * 2,
        [status] * 2,
    )
    assert sleeps.seconds == [0.5]
    connection.stop()
    connection.stop()
    assert (popen.process.signals, popen.process.waits) == ([signal.SIGINT], [10.0])
    popen.process = _Process()
    assert _start(log_path, sleep=sleeps).log_path == log_path


def test_a_host_not_online_by_the_default_deadline_is_refused(
    tmp_path: Path,
    fake: _Knowop,
    popen: _Popen,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake.replies = [_done("host: box online\n")]
    monkeypatch.setattr(time, "monotonic", _Clock(readings=[0.0, 30.0]))

    with pytest.raises(KnowOpDeploymentError, match="'box' did not become online"):
        KnowOpHostConnection.start(
            knowop=Path(_KNOWOP),
            profile="p",
            host="box",
            environment={},
            log_path=tmp_path / "host.log",
            sleep=_Sleeps(),
        )
    assert fake.calls == []
    assert (popen.process.signals, popen.process.waits) == ([signal.SIGINT], [10])


def test_an_exited_connection_is_refused(
    tmp_path: Path,
    fake: _Knowop,
    popen: _Popen,
) -> None:
    del fake
    popen.process.returncode = 1

    with pytest.raises(KnowOpDeploymentError, match="host connection exited"):
        _start(tmp_path / "host.log", sleep=_Sleeps())


def test_a_connection_ignoring_interrupts_is_terminated(
    tmp_path: Path,
    fake: _Knowop,
    popen: _Popen,
) -> None:
    fake.replies = [_done("host: box online\n")]
    popen.process.stubborn = 1
    connection = _start(tmp_path / "host.log", sleep=_Sleeps())

    connection.stop(grace_seconds=0.2)

    process = popen.process
    assert (process.signals, process.waits, process.terminated) == (
        [signal.SIGINT],
        [0.2, 0.2],
        True,
    )


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
