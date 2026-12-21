from pathlib import Path

import pytest

from evalarium.campaigns.core.adapters import knowop


def test_knowop_passes_sagent_args_to_native_cli(tmp_path: Path, monkeypatch) -> None:
    seen = {}

    class Completed:
        returncode = 0
        stdout = "123e4567-e89b-12d3-a456-426614174000\n"
        stderr = ""

    def fake_run(command, **kwargs):
        seen["command"] = command
        seen["kwargs"] = kwargs
        return Completed()

    monkeypatch.setattr(knowop.subprocess, "run", fake_run)
    result = knowop.run_knowop(
        knowop.KnowOpRunSpec(
            knowop=Path("/usr/bin/knowop"),
            profile="alpha.knowop.ai",
            host="research-box",
            cwd=tmp_path,
            remote_cwd="/workspace/campaign",
            sagent_args=("--model", "openai/sol", "--max-budget-usd", "1"),
            system_prompt="Use the verified campaign instructions.",
            time_limit="480",
            log_path=tmp_path / "knowop.log",
        ),
    )

    assert seen["command"] == [
        "/usr/bin/knowop",
        "--profile",
        "alpha.knowop.ai",
        "run",
        "--headless",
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
        "--max-budget-usd",
        "1",
    ]
    assert result.session_id == "123e4567-e89b-12d3-a456-426614174000"
    assert result.log_path.read_text(encoding="utf-8").startswith(result.session_id)


def test_knowop_normalizes_numeric_seconds(tmp_path: Path, monkeypatch) -> None:
    seen = {}

    class Completed:
        returncode = 0
        stdout = "123e4567-e89b-12d3-a456-426614174000\n"
        stderr = ""

    def fake_run(command, **kwargs):
        seen["command"] = command
        return Completed()

    monkeypatch.setattr(knowop.subprocess, "run", fake_run)
    knowop.run_knowop(
        knowop.KnowOpRunSpec(
            knowop=Path("knowop"),
            time_limit="480.0",
            log_path=tmp_path / "knowop.log",
        ),
    )

    command = seen["command"]
    assert command[command.index("--time") + 1] == "8:00"


def test_knowop_delivers_initial_prompt_through_native_trax(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls = []

    class Completed:
        returncode = 0
        stdout = "123e4567-e89b-12d3-a456-426614174000\n"
        stderr = ""

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return Completed()

    monkeypatch.setattr(knowop.subprocess, "run", fake_run)
    knowop.run_knowop(
        knowop.KnowOpRunSpec(
            knowop=Path("/opt/knowop/.venv/bin/knowop"),
            profile="alpha.knowop.ai",
            initial_prompt="Begin now.",
            session_name="dp-smoke",
            log_path=tmp_path / "knowop.log",
        ),
    )

    assert calls[0][0][4:7] == ["--headless", "--name", "dp-smoke"]
    assert calls[1][0] == [
        "/opt/knowop/.venv/bin/trax",
        "--profile",
        "alpha.knowop.ai",
        "send",
        "Agent#123e4567-e89b-12d3-a456-426614174000",
        "Begin now.",
    ]


def test_knowop_waits_with_native_session_reference(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls = []

    class Completed:
        returncode = 0
        stdout = "123e4567-e89b-12d3-a456-426614174000\n"
        stderr = ""

    def fake_run(command, **kwargs):
        calls.append(command)
        return Completed()

    monkeypatch.setattr(knowop.subprocess, "run", fake_run)
    knowop.run_knowop(
        knowop.KnowOpRunSpec(
            knowop=Path("/opt/knowop/.venv/bin/knowop"),
            profile="alpha.knowop.ai",
            wait=True,
            log_path=tmp_path / "knowop.log",
        ),
    )

    assert calls[1] == [
        "/opt/knowop/.venv/bin/knowop",
        "--profile",
        "alpha.knowop.ai",
        "session",
        "wait",
        "123e4567-e89b-12d3-a456-426614174000",
    ]


def test_knowop_explains_old_server_rejecting_native_environment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class Completed:
        returncode = 1
        stdout = ""
        stderr = "422 extra_forbidden environment"

    monkeypatch.setattr(knowop.subprocess, "run", lambda *args, **kwargs: Completed())

    with pytest.raises(knowop.KnowOpDeploymentError, match="ProcessSpec.environment"):
        knowop.run_knowop(
            knowop.KnowOpRunSpec(
                knowop=Path("knowop"),
                session_environment_mode="native",
                session_environment={"XDG_CONFIG_HOME": "/tmp/campaign"},
                log_path=tmp_path / "knowop.log",
            ),
        )


def test_knowop_preserves_explicit_empty_launcher_environment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    seen = {}

    class Completed:
        returncode = 0
        stdout = "123e4567-e89b-12d3-a456-426614174000\n"
        stderr = ""

    def fake_run(command, **kwargs):
        seen["environment"] = kwargs["env"]
        return Completed()

    monkeypatch.setattr(knowop.subprocess, "run", fake_run)
    knowop.run_knowop(
        knowop.KnowOpRunSpec(
            knowop=Path("knowop"),
            environment={},
            log_path=tmp_path / "knowop.log",
        ),
    )

    assert seen["environment"] == {}


def test_knowop_retries_only_pre_session_transport_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls = []

    class Failed:
        returncode = 1
        stdout = ""
        stderr = "Temporary failure in name resolution"

    class Succeeded:
        returncode = 0
        stdout = "123e4567-e89b-12d3-a456-426614174000\n"
        stderr = ""

    monkeypatch.setattr(
        knowop.subprocess,
        "run",
        lambda command, **kwargs: (
            calls.append(command) or (Failed() if len(calls) == 1 else Succeeded())
        ),
    )
    result = knowop.run_knowop(
        knowop.KnowOpRunSpec(
            knowop=Path("knowop"),
            launch_attempts=2,
            launch_retry_delay_seconds=0,
            log_path=tmp_path / "knowop.log",
        ),
    )

    assert result.session_id == "123e4567-e89b-12d3-a456-426614174000"
    assert len(calls) == 2


def test_knowop_does_not_retry_application_failure(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class Failed:
        returncode = 1
        stdout = ""
        stderr = "invalid --host value"

    monkeypatch.setattr(
        knowop.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or Failed(),
    )
    with pytest.raises(Exception):
        knowop.run_knowop(
            knowop.KnowOpRunSpec(
                knowop=Path("knowop"),
                launch_attempts=2,
                launch_retry_delay_seconds=0,
                log_path=tmp_path / "knowop.log",
            ),
        )
    assert len(calls) == 1


def test_knowop_connection_check_rejects_offline_selected_host(
    tmp_path: Path,
    monkeypatch,
) -> None:
    class Completed:
        returncode = 0
        stdout = "host: research-box offline\n"
        stderr = ""

    monkeypatch.setattr(knowop.subprocess, "run", lambda *args, **kwargs: Completed())
    with pytest.raises(knowop.KnowOpDeploymentError, match="research-box.*not online"):
        knowop.run_knowop(
            knowop.KnowOpRunSpec(
                knowop=Path("knowop"),
                profile="alpha.knowop.ai",
                host="research-box",
                check_connection=True,
                log_path=tmp_path / "knowop.log",
            ),
        )


def test_knowop_connection_check_accepts_online_selected_host(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls = []

    class Completed:
        returncode = 0
        stdout = "host: research-box online, knowop 1.0\n123e4567-e89b-12d3-a456-426614174000\n"
        stderr = ""

    monkeypatch.setattr(
        knowop.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or Completed(),
    )
    result = knowop.run_knowop(
        knowop.KnowOpRunSpec(
            knowop=Path("knowop"),
            profile="alpha.knowop.ai",
            host="research-box",
            check_connection=True,
            log_path=tmp_path / "knowop.log",
        ),
    )
    assert result.session_id == "123e4567-e89b-12d3-a456-426614174000"
    assert calls[0][-1] == "status"
    assert calls[1][calls[1].index("run") :] == [
        "run",
        "--headless",
        "--on",
        "research-box",
        "--",
    ]


def test_knowop_stops_session_when_wait_times_out(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class Started:
        returncode = 0
        stdout = "123e4567-e89b-12d3-a456-426614174000\n"
        stderr = ""

    class Stopped:
        returncode = 0
        stdout = "stopped\n"
        stderr = ""

    def fake_run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            return Started()
        if len(calls) == 2:
            raise knowop.subprocess.TimeoutExpired(command, 1)
        if len(calls) == 3:
            Path(command[-1]).write_text('{"session": "captured"}\n')
            return Stopped()
        return Stopped()

    monkeypatch.setattr(knowop.subprocess, "run", fake_run)
    with pytest.raises(knowop.KnowOpExecutionTimeout, match="was stopped") as raised:
        knowop.run_knowop(
            knowop.KnowOpRunSpec(
                knowop=Path("/opt/knowop/bin/knowop"),
                profile="alpha.knowop.ai",
                wait=True,
                timeout_seconds=1,
                log_path=tmp_path / "knowop.log",
            ),
        )

    assert raised.value.session_id == "123e4567-e89b-12d3-a456-426614174000"
    assert raised.value.session_log == tmp_path / "knowop.session.jsonl"
    assert raised.value.session_log.read_text() == '{"session": "captured"}\n'
    assert calls[2][-3:] == [
        "123e4567-e89b-12d3-a456-426614174000",
        "-o",
        str(tmp_path / "knowop.session.jsonl"),
    ]
    assert calls[3] == [
        "/opt/knowop/bin/knowop",
        "--profile",
        "alpha.knowop.ai",
        "run",
        "--stop",
        "123e4567-e89b-12d3-a456-426614174000",
    ]
