"""Thin binding to KnowOp's native Sagent launcher.

KnowOp owns session creation, host placement, time limits, identity, and
stopping. This module only constructs the documented ``knowop run`` command,
passes Sagent arguments through unchanged, and captures the native session id.

When ``session_environment_mode`` is ``native``, the caller must select a
KnowOp runtime declaring ``knowop.process_environment.v1``. That capability is
implemented by the native transport; this adapter does not reimplement it.
Prompt mode is an explicit compatibility path for older servers and does not
forward environment variables.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import os
import re
import signal
import subprocess
import time


_SESSION_ID = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}\b",
)

NATIVE_SESSION_ENVIRONMENT_CAPABILITY = "knowop.process_environment.v1"


class KnowOpDeploymentError(RuntimeError):
    """The selected KnowOp server cannot provide the requested transport.

    Rekursiv needs a distinct error so a failed deployment or unsupported
    native capability becomes clear campaign evidence. KnowOp still owns the
    underlying server error and transport behavior.
    """


class KnowOpExecutionTimeout(TimeoutError):  # noqa: N818 -- existing public exception name
    """A native KnowOp launch or wait exceeded its operator timeout.

    Rekursiv carries the session id and downloaded journal so a timed-out run
    remains visible in its receipt. KnowOp still owns stopping the session.
    """

    def __init__(
        self,
        message: str,
        *,
        session_id: str | None = None,
        session_log: Path | None = None,
    ) -> None:
        """Keep native session evidence attached to the timeout."""
        super().__init__(message)
        self.session_id = session_id
        self.session_log = session_log


class KnowOpHostConnection:
    """Own one foreground host connection for a native campaign run.

    Rekursiv needs this deployment handle when a campaign requests a managed
    host: it starts the documented KnowOp connection, waits for the selected
    host to become online, and stops that connection during cleanup. KnowOp
    owns the host service and connection protocol.

    Possible cleanup: move shared host readiness to a deployment layer.
    """

    def __init__(self, process: subprocess.Popen, log_path: Path) -> None:
        """Remember the native process and its campaign log."""
        self._process = process
        self.log_path = log_path

    @classmethod
    def start(
        cls,
        *,
        knowop: Path,
        profile: str,
        host: str,
        environment: Mapping[str, str],
        log_path: Path,
        timeout_seconds: float = 30.0,
    ) -> KnowOpHostConnection:
        """Start the native connection and wait for the selected host online.

        Rekursiv needs this readiness boundary so it does not submit a
        campaign to an offline host. The command and host state remain
        KnowOp-owned; this method only coordinates them for the campaign.
        """
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(knowop),
            "--profile",
            profile,
            "connect",
            "--foreground",
            "--name",
            host,
            "--force-user-env",
        ]
        handle = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(  # noqa: S603 -- validated KnowOp CLI
            command,
            env=dict(environment),
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if process.poll() is not None:
                handle.close()
                raise KnowOpDeploymentError(
                    f"KnowOp host connection exited; see {log_path}",
                )
            status = subprocess.run(  # noqa: S603 -- validated KnowOp CLI
                [str(knowop), "--profile", profile, "status"],
                env=dict(environment),
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            marker = re.compile(
                rf"^host:\s+{re.escape(host)}\s+online(?:,|\s|$)",
                re.MULTILINE,
            )
            if marker.search(status.stdout + status.stderr):
                handle.close()
                return cls(process, log_path)
            time.sleep(0.5)
        process.send_signal(signal.SIGINT)
        process.wait(timeout=10)
        handle.close()
        raise KnowOpDeploymentError(
            f"KnowOp host {host!r} did not become online; see {log_path}",
        )

    def stop(self) -> None:
        """Stop the managed native connection during campaign cleanup."""
        if self._process.poll() is None:
            self._process.send_signal(signal.SIGINT)
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                self._process.wait(timeout=10)


@dataclass(frozen=True, slots=True)
class KnowOpRunSpec:
    """Inputs for one native ``knowop run`` invocation.

    ``sagent_args`` are deliberately opaque. Sagent parses them; Rekursiv does
    not duplicate Sagent's provider, model, tool, or budget configuration.

    Rekursiv needs this typed boundary to combine campaign settings with the
    native KnowOp command. KnowOp and Sagent still own the meaning of the
    command flags and session fields.
    """

    knowop: Path
    sagent_args: tuple[str, ...] = ()
    cwd: Path | None = None
    profile: str | None = None
    host: str | None = None
    check_connection: bool = False
    remote_cwd: str | None = None
    environment: Mapping[str, str] | None = None
    """Environment for the local KnowOp launcher, not the remote session."""
    session_environment: Mapping[str, str] = field(default_factory=dict)
    """Explicit non-secret environment to carry into the remote session."""
    session_environment_mode: str = "prompt"
    """Whether to use native ``--env`` or the system-prompt channel."""
    system_prompt: str = ""
    """Campaign instructions appended through KnowOp's native Sagent flag."""
    initial_prompt: str | None = None
    """First user task delivered through KnowOp's native session relay."""
    session_name: str | None = None
    """Optional Chat name for the native session."""
    trax: Path | None = None
    """Native ``trax`` executable used for session input delivery."""
    time_limit: str | None = None
    """KnowOp's native wall-clock limit, passed before the ``--`` separator."""
    timeout_seconds: float | None = None
    launch_attempts: int = 2
    launch_retry_delay_seconds: float = 1.0
    wait: bool = False
    log_path: Path | None = None


@dataclass(frozen=True, slots=True)
class KnowOpRunResult:
    """Native KnowOp identity and process facts, not a duplicate session model.

    Rekursiv needs these facts for receipts and failure evidence. KnowOp remains
    the source of truth for the session itself.
    """

    session_id: str | None
    command: tuple[str, ...]
    returncode: int
    log_path: Path
    waited: bool = False


def run_knowop(spec: KnowOpRunSpec) -> KnowOpRunResult:
    """Run Sagent through KnowOp's documented CLI boundary.

    KnowOp remains responsible for session lifecycle and remote execution. This
    function waits only for the launcher process and records its output; it
    never supervises the agent session itself.

    Rekursiv needs this bridge because its runtime manifest is not a KnowOp
    command line. This function translates the manifest, preserves launch
    output, and coordinates native wait/download/stop commands when the
    campaign asks for completion evidence. KnowOp still performs the actual
    session work.

    Possible cleanup: move shared launch supervision and log handling to core.
    """
    command = [str(spec.knowop)]
    if spec.profile:
        command.extend(("--profile", spec.profile))
    if spec.check_connection:
        validate_knowop_connection(spec)
    command.extend(("run", "--headless"))
    if spec.session_name:
        command.extend(("--name", spec.session_name))
    if spec.time_limit:
        command.extend(("--time", _knowop_time_limit(spec.time_limit)))
    if spec.session_environment_mode not in {"prompt", "native"}:
        raise ValueError("session_environment_mode must be 'prompt' or 'native'")
    if spec.session_environment_mode == "native":
        for name, value in sorted(spec.session_environment.items()):
            command.extend(("--env", f"{name}={value}"))
    if spec.host:
        command.extend(("--on", spec.host))
    if spec.remote_cwd:
        command.extend(("--cwd", spec.remote_cwd))
    sagent_args = list(spec.sagent_args)
    if spec.system_prompt:
        sagent_args[0:0] = ["--append-system-prompt", spec.system_prompt]
    command.extend(("--", *sagent_args))

    log_path = (spec.log_path or Path("knowop-run.log")).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # ``None`` means inherit the operator environment for backwards
    # compatibility; an explicit empty mapping means inherit nothing.  Using
    # ``or`` here would silently reintroduce credentials and unrelated shell
    # state into a reproducible campaign launch.
    environment = dict(os.environ if spec.environment is None else spec.environment)
    if spec.launch_attempts < 1:
        raise ValueError("launch_attempts must be at least one")
    if spec.launch_retry_delay_seconds < 0:
        raise ValueError("launch_retry_delay_seconds must be non-negative")
    completed = None
    output = ""
    for attempt in range(spec.launch_attempts):
        try:
            completed = subprocess.run(  # noqa: S603 -- validated KnowOp CLI
                command,
                cwd=str(spec.cwd) if spec.cwd else None,
                env=environment,
                capture_output=True,
                text=True,
                timeout=spec.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise KnowOpExecutionTimeout(
                f"KnowOp launch exceeded {spec.timeout_seconds}s before returning a session",
            ) from error
        output = completed.stdout + completed.stderr
        # A KnowOp request can fail before a session is created when the
        # operator's network/DNS path briefly drops. Retry only that narrow
        # pre-session transport failure; never retry a response that returned
        # a session id, or an application/configuration error.
        if completed.returncode == 0 or next(_SESSION_ID.finditer(output), None):
            break
        if attempt + 1 >= spec.launch_attempts or not _is_transient_transport_error(
            output,
        ):
            break
        if spec.launch_retry_delay_seconds:
            time.sleep(spec.launch_retry_delay_seconds)
    assert completed is not None
    log_path.write_text(output, encoding="utf-8")
    if completed.returncode and spec.session_environment_mode == "native":
        lowered = output.lower()
        if "422" in lowered and "environment" in lowered:
            raise KnowOpDeploymentError(
                "KnowOp server rejected native session environment forwarding. "
                "Upgrade the selected KnowOp server to the ProcessSpec.environment "
                "revision, or declare prompt mode and provision the host connection "
                "with the campaign environment before launching.",
            )
    session_id = next((match.group(0) for match in _SESSION_ID.finditer(output)), None)
    if completed.returncode:
        raise subprocess.CalledProcessError(
            completed.returncode,
            command,
            output=output,
        )
    send_output = ""
    if spec.initial_prompt:
        if session_id is None:
            raise RuntimeError(
                "KnowOp did not return a session id for initial prompt delivery",
            )
        if not spec.profile:
            raise ValueError("KnowOp profile is required for initial prompt delivery")
        trax = spec.trax or spec.knowop.with_name("trax")
        send_command = [
            str(trax),
            "--profile",
            spec.profile,
            "send",
            f"Agent#{session_id}",
            spec.initial_prompt,
        ]
        sent = subprocess.run(  # noqa: S603 -- validated KnowOp CLI
            send_command,
            cwd=str(spec.cwd) if spec.cwd else None,
            env=environment,
            capture_output=True,
            text=True,
            timeout=spec.timeout_seconds,
            check=False,
        )
        send_output = sent.stdout + sent.stderr
        log_path.write_text(output + send_output, encoding="utf-8")
        if sent.returncode:
            raise subprocess.CalledProcessError(
                sent.returncode,
                send_command,
                output=output + send_output,
            )
    if spec.wait:
        if session_id is None:
            raise RuntimeError("KnowOp cannot wait without a session id")
        if not spec.profile:
            raise ValueError("KnowOp profile is required when waiting for a session")
        wait_command = [
            str(spec.knowop),
            "--profile",
            spec.profile,
            "session",
            "wait",
            session_id,
        ]
        try:
            waited = subprocess.run(  # noqa: S603 -- validated KnowOp CLI
                wait_command,
                cwd=str(spec.cwd) if spec.cwd else None,
                env=environment,
                capture_output=True,
                text=True,
                timeout=spec.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            session_log = _download_session(
                spec,
                session_id=session_id,
                destination=log_path.with_name(f"{log_path.stem}.session.jsonl"),
            )
            stop_command = [
                str(spec.knowop),
                "--profile",
                spec.profile,
                "run",
                "--stop",
                session_id,
            ]
            stopped = subprocess.run(  # noqa: S603 -- validated KnowOp CLI
                stop_command,
                cwd=str(spec.cwd) if spec.cwd else None,
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            stop_output = stopped.stdout + stopped.stderr
            log_path.write_text(
                output + send_output + f"\n{stop_output}",
                encoding="utf-8",
            )
            raise KnowOpExecutionTimeout(
                f"KnowOp session {session_id} exceeded {spec.timeout_seconds}s and was stopped",
                session_id=session_id,
                session_log=session_log,
            ) from error
        wait_output = waited.stdout + waited.stderr
        log_path.write_text(output + send_output + wait_output, encoding="utf-8")
        if waited.returncode:
            raise subprocess.CalledProcessError(
                waited.returncode,
                wait_command,
                output=output + send_output + wait_output,
            )
    return KnowOpRunResult(
        session_id,
        tuple(command),
        completed.returncode,
        log_path,
        waited=spec.wait,
    )


def _download_session(
    spec: KnowOpRunSpec,
    *,
    session_id: str,
    destination: Path,
) -> Path | None:
    """Preserve the native session journal before a timed-out wait is stopped.

    Rekursiv needs the journal for failure evidence; the download format and
    session records remain KnowOp-owned.

    Possible cleanup: share timeout artifact preservation in core.
    """
    if not spec.profile:
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(spec.knowop),
        "--profile",
        spec.profile,
        "session",
        "download",
        session_id,
        "-o",
        str(destination),
    ]
    try:
        downloaded = subprocess.run(  # noqa: S603 -- validated KnowOp CLI
            command,
            cwd=str(spec.cwd) if spec.cwd else None,
            env=dict(os.environ if spec.environment is None else spec.environment),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return destination if downloaded.returncode == 0 and destination.is_file() else None


def validate_knowop_connection(spec: KnowOpRunSpec) -> None:
    """Fail before launch when the selected native host is offline.

    Rekursiv needs this campaign preflight to avoid creating a run that could
    never execute. It calls KnowOp's status command rather than reimplementing
    KnowOp's host registry or connection protocol.

    Possible cleanup: use a native readiness API if KnowOp exposes one.
    """
    command = [str(spec.knowop)]
    if spec.profile:
        command.extend(("--profile", spec.profile))
    command.append("status")
    result = subprocess.run(  # noqa: S603 -- validated KnowOp CLI
        command,
        cwd=str(spec.cwd) if spec.cwd else None,
        env=dict(os.environ if spec.environment is None else spec.environment),
        capture_output=True,
        text=True,
        timeout=spec.timeout_seconds,
        check=False,
    )
    output = result.stdout + result.stderr
    if result.returncode:
        raise KnowOpDeploymentError(
            f"KnowOp status failed before session launch: {output.strip()}",
        )
    if spec.host:
        marker = re.compile(
            rf"^host:\s+{re.escape(spec.host)}\s+online(?:,|\s|$)",
            re.MULTILINE,
        )
        if not marker.search(output):
            raise KnowOpDeploymentError(
                f"KnowOp host {spec.host!r} is not online; connect the approved host first",
            )
    elif not re.search(
        r"^host:\s+\S+\s+online.*\(this computer\)",
        output,
        re.MULTILINE,
    ):
        raise KnowOpDeploymentError(
            "KnowOp has no online current host; connect the approved computer first",
        )


def _is_transient_transport_error(output: str) -> bool:
    """Recognize only pre-session connectivity failures as retryable.

    Rekursiv owns this narrow campaign retry policy because it must never
    retry a session that KnowOp already created. KnowOp remains responsible
    for reporting the transport error text.
    """
    text = output.lower()
    return any(
        marker in text
        for marker in (
            "temporary failure in name resolution",
            "name or service not known",
            "connection refused",
            "network is unreachable",
            "connecterror",
        )
    )


def _knowop_time_limit(value: str) -> str:
    """Normalize campaign seconds to KnowOp's duration syntax.

    Rekursiv budgets are numeric strings, while KnowOp's public CLI accepts
    Slurm-style ``minutes:seconds`` values. This is only boundary formatting;
    KnowOp enforces the resulting wall-clock limit.
    """
    text = str(value).strip()
    try:
        seconds = float(text)
    except ValueError:
        return text
    if not seconds.is_integer() or seconds <= 0:
        raise ValueError(f"KnowOp time limit must be positive whole seconds: {value!r}")
    minutes, remainder = divmod(int(seconds), 60)
    return f"{minutes}:{remainder:02d}"


__all__ = [
    "KnowOpDeploymentError",
    "KnowOpExecutionTimeout",
    "KnowOpRunResult",
    "KnowOpRunSpec",
    "run_knowop",
    "validate_knowop_connection",
]
