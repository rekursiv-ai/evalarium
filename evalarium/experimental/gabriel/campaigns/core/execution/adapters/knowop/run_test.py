from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess, TimeoutExpired

import time

import pytest

from evalarium.experimental.gabriel.campaigns.core.execution.adapters.knowop import run
from evalarium.experimental.gabriel.campaigns.core.execution.adapters.knowop.run import (
    _is_transient_transport_error,
    _launch,
    _session_ended,
    _wait_for_session,
)
from evalarium.experimental.gabriel.campaigns.core.execution.adapters.knowop.session import (
    KnowOpRunSpec,
)


def _skip_sleep(delay: float) -> None:
    del delay


def _spec(
    tmp_path: Path,
    *,
    launch_attempts: int = 2,
    launch_retry_delay_seconds: float = 1.0,
    timeout_seconds: float | None = None,
) -> KnowOpRunSpec:
    return KnowOpRunSpec(
        knowop=tmp_path / "knowop",
        profile="p",
        log_path=tmp_path / "run.log",
        launch_attempts=launch_attempts,
        launch_retry_delay_seconds=launch_retry_delay_seconds,
        timeout_seconds=timeout_seconds,
    )


def test_transient_transport_errors_are_recognized() -> None:
    assert _is_transient_transport_error("Connection refused")
    assert not _is_transient_transport_error("session created")


def test_launch_retries_only_a_pre_session_transport_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = {"count": 0}
    slept: list[float] = []

    def fake_launch(spec: KnowOpRunSpec, command: list[str]) -> CompletedProcess[str]:
        del spec
        attempts["count"] += 1
        if attempts["count"] == 1:
            return CompletedProcess(command, 1, "", "connection refused")
        return CompletedProcess(command, 0, "ok", "")

    monkeypatch.setattr(run, "launch_once", fake_launch)
    completed = _launch(
        _spec(tmp_path, launch_attempts=2, launch_retry_delay_seconds=0.5),
        ["knowop", "run"],
        sleep=slept.append,
    )

    assert completed.returncode == 0
    assert attempts["count"] == 2
    assert slept == [0.5]


def test_launch_does_not_retry_success_session_or_hard_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[object, object]] = []

    def record(
        spec: KnowOpRunSpec,
        command: list[str],
        *,
        returncode: int,
        stdout: str,
        stderr: str,
    ) -> CompletedProcess[str]:
        calls.append((spec, command))
        return CompletedProcess(command, returncode, stdout, stderr)

    spec = _spec(tmp_path, launch_attempts=3, launch_retry_delay_seconds=0.5)
    command = ["knowop", "run"]

    def succeed(
        got_spec: KnowOpRunSpec,
        got_command: list[str],
    ) -> CompletedProcess[str]:
        return record(got_spec, got_command, returncode=0, stdout="ok", stderr="")

    def skip_sleep(delay: float) -> None:
        del delay

    monkeypatch.setattr(run, "launch_once", succeed)
    assert _launch(spec, command, sleep=skip_sleep).returncode == 0
    assert calls == [(spec, command)]

    calls.clear()

    def session_created(
        got_spec: KnowOpRunSpec,
        got_command: list[str],
    ) -> CompletedProcess[str]:
        return record(
            got_spec,
            got_command,
            returncode=1,
            stdout="session 12345678-aaaa-4aaa-8aaa-aaaaaaaaaaaa\n",
            stderr="connection refused",
        )

    monkeypatch.setattr(run, "launch_once", session_created)
    assert _launch(spec, command, sleep=skip_sleep).returncode == 1
    assert len(calls) == 1

    calls.clear()

    def hard_failure(
        got_spec: KnowOpRunSpec,
        got_command: list[str],
    ) -> CompletedProcess[str]:
        return record(
            got_spec,
            got_command,
            returncode=1,
            stdout="",
            stderr="permission denied",
        )

    monkeypatch.setattr(run, "launch_once", hard_failure)
    assert _launch(spec, command, sleep=skip_sleep).returncode == 1
    assert len(calls) == 1


def test_launch_uses_the_final_attempt_after_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = {"count": 0}
    spec = _spec(tmp_path, launch_attempts=2, launch_retry_delay_seconds=0.25)
    command = ["knowop", "run"]

    def fake_launch(
        got_spec: KnowOpRunSpec,
        got_command: list[str],
    ) -> CompletedProcess[str]:
        assert got_spec is spec
        assert got_command is command
        attempts["count"] += 1
        return CompletedProcess(got_command, 1, "", "connection refused")

    monkeypatch.setattr(run, "launch_once", fake_launch)
    slept: list[float] = []
    completed = _launch(spec, command, sleep=slept.append)

    assert completed.returncode == 1
    assert attempts["count"] == 2
    assert slept == [0.25]


def test_session_ended_handles_empty_and_unreadable_journals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def empty(spec: KnowOpRunSpec, *, session_id: str, destination: Path) -> Path:
        del spec, session_id
        destination.write_text("", encoding="utf-8")
        return destination

    monkeypatch.setattr(run, "download_session", empty)
    assert not _session_ended(_spec(tmp_path), "session-1")

    def unreadable(spec: KnowOpRunSpec, *, session_id: str, destination: Path) -> Path:
        del spec, session_id
        destination.write_text('{"outcome": "answered"}\n', encoding="utf-8")
        destination.chmod(0)
        return destination

    monkeypatch.setattr(run, "download_session", unreadable)
    assert not _session_ended(_spec(tmp_path), "session-1")


def test_wait_raises_when_status_fails_or_the_deadline_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed(
        spec: KnowOpRunSpec,
        command: list[str],
        timeout: float | None = None,
    ) -> CompletedProcess[str]:
        del spec, timeout
        return CompletedProcess(command, 2, "", "status failed")

    monkeypatch.setattr(run, "_run", failed)
    with pytest.raises(CalledProcessError):
        _wait_for_session(
            _spec(tmp_path),
            session_id="12345678-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            log_path=tmp_path / "run.log",
            logged="",
            sleep=_skip_sleep,
        )

    def still_running(
        spec: KnowOpRunSpec,
        command: list[str],
        timeout: float | None = None,
    ) -> CompletedProcess[str]:
        del spec, timeout
        return CompletedProcess(command, 0, "run: 12345678\n", "")

    monkeypatch.setattr(run, "_run", still_running)

    def still_open(spec: KnowOpRunSpec, session: str) -> bool:
        del spec, session
        return False

    times = iter((0.0, 0.0, 10.0, 10.0))

    def fake_monotonic() -> float:
        return next(times, 10.0)

    monkeypatch.setattr(run, "_session_ended", still_open)
    monkeypatch.setattr(time, "monotonic", fake_monotonic)
    with pytest.raises(TimeoutExpired):
        _wait_for_session(
            _spec(tmp_path, timeout_seconds=1),
            session_id="12345678-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            log_path=tmp_path / "run.log",
            logged="",
            sleep=_skip_sleep,
        )


def test_session_ended_reads_the_downloaded_journal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_download(
        spec: KnowOpRunSpec,
        *,
        session_id: str,
        destination: Path,
    ) -> Path:
        del spec, session_id
        destination.write_text('{"outcome": "answered"}\n', encoding="utf-8")
        return destination

    monkeypatch.setattr(run, "download_session", fake_download)

    assert _session_ended(_spec(tmp_path), "session-1")

    def missing(
        spec: KnowOpRunSpec,
        *,
        session_id: str,
        destination: Path,
    ) -> Path | None:
        del spec, session_id, destination
        return None

    monkeypatch.setattr(run, "download_session", missing)
    assert not _session_ended(_spec(tmp_path), "session-1")


def test_wait_returns_when_the_session_journal_has_ended(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def still_running(
        spec: KnowOpRunSpec,
        command: list[str],
        timeout: float | None = None,
    ) -> CompletedProcess[str]:
        del spec, timeout
        return CompletedProcess(command, 0, "run: 12345678\n", "")

    def ended(spec: KnowOpRunSpec, session: str) -> bool:
        del spec, session
        return True

    monkeypatch.setattr(run, "_run", still_running)
    monkeypatch.setattr(run, "_session_ended", ended)
    _wait_for_session(
        _spec(tmp_path),
        session_id="12345678-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        log_path=tmp_path / "run.log",
        logged="",
        sleep=_skip_sleep,
    )


def test_wait_returns_when_status_drops_the_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_path = tmp_path / "run.log"
    calls = {"count": 0}

    def fake_run(
        spec: KnowOpRunSpec,
        command: list[str],
        timeout: float | None = None,
    ) -> CompletedProcess[str]:
        del spec, timeout
        calls["count"] += 1
        stdout = "run: 12345678\n" if calls["count"] == 1 else "idle\n"
        return CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(run, "_run", fake_run)
    slept: list[float] = []
    _wait_for_session(
        _spec(tmp_path),
        session_id="12345678-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        log_path=log_path,
        logged="",
        sleep=slept.append,
    )

    assert calls["count"] == 2
    assert slept == [1.0]
    assert "idle" in log_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
