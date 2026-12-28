"""Sequence one native KnowOp Sagent launch.

KnowOp owns the CLI. Trackinizer owns ``trax send``. This module keeps the
existing launch sequence: optional connection check, headless launch with a
pre-session transport retry, optional first prompt, optional wait, and timeout
journal download plus stop.
"""
# pyright: reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import re
import subprocess
import tempfile
import time

from evalarium.experimental.gabriel.campaigns.core.execution.adapters.knowop.session import (
    KnowOpDeploymentError,
    KnowOpExecutionTimeout,
    KnowOpRunResult,
    KnowOpRunSpec,
    _run,
    download_session,
    launch_once,
    run_command,
    session_id as parse_session_id,
    status_command,
    stop_command,
    validate_knowop_connection,
)
from evalarium.experimental.gabriel.campaigns.core.execution.adapters.trackinizer.send import (
    send_agent_prompt,
)


if TYPE_CHECKING:
    from collections.abc import Callable


def run_knowop(
    spec: KnowOpRunSpec,
) -> KnowOpRunResult:  # pragma: no cover -- live KnowOp launch boundary.
    """Run Sagent through KnowOp's documented CLI boundary.

    KnowOp remains responsible for session lifecycle and remote execution. This
    translates the spec into ``knowop run``, keeps the launcher's output, and,
    when asked, delivers the first prompt and waits for the session, stopping it
    and keeping its journal if the wait times out.

    Args:
      spec: The launch.

    Returns:
      result: The session id, command, and log.

    Raises:
      ValueError: If the spec is inconsistent.
      KnowOpDeploymentError: If the host is offline, or the server rejects
        native environment forwarding.
      KnowOpExecutionTimeout: If the launch or wait times out.
      RuntimeError: If no session id came back for a prompt or wait.
      subprocess.CalledProcessError: If a KnowOp command fails.

    """
    if spec.session_environment_mode not in {"prompt", "native"}:
        raise ValueError(
            "session_environment_mode must be 'prompt' or 'native'",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    if spec.launch_attempts < 1:
        raise ValueError(
            "launch_attempts must be at least one",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    if spec.launch_retry_delay_seconds < 0:
        raise ValueError(
            "launch_retry_delay_seconds must be non-negative",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    if spec.check_connection:
        validate_knowop_connection(spec)
    command = run_command(spec)
    log_path = (spec.log_path or Path("knowop-run.log")).expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    completed = _launch(spec, command, sleep=time.sleep)
    output = completed.stdout + completed.stderr
    log_path.write_bytes(output.encode())
    if completed.returncode:
        lowered = output.lower()
        if (
            spec.session_environment_mode == "native"
            and "422" in lowered
            and "environment" in lowered
        ):
            # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
            raise KnowOpDeploymentError(
                "KnowOp server rejected native session environment forwarding. "
                "Upgrade the selected KnowOp server to the ProcessSpec.environment "
                "revision, or declare prompt mode and provision the host connection "
                "with the campaign environment before launching.",
            )
            # pragma: no mutate end
        raise subprocess.CalledProcessError(
            completed.returncode,
            command,
            output=output,
        )
    session_id = parse_session_id(output)
    if spec.initial_prompt:
        if session_id is None:
            raise RuntimeError(
                "KnowOp did not return a session id for initial prompt delivery",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        trax = spec.trax or spec.knowop.with_name("trax")
        sent = send_agent_prompt(
            trax=trax,
            profile=spec.profile,
            session_id=session_id,
            prompt=spec.initial_prompt,
            cwd=spec.cwd,
            environment=spec.environment,
            timeout_seconds=spec.timeout_seconds,
        )
        prompt_output = sent.stdout + sent.stderr
        log_path.write_bytes((output + prompt_output).encode())
        if sent.returncode:
            raise subprocess.CalledProcessError(
                sent.returncode,
                sent.args,
                output=output + prompt_output,
            )
        output += prompt_output
    if spec.wait:
        if session_id is None:
            raise RuntimeError(
                "KnowOp cannot wait without a session id",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        try:
            _wait_for_session(
                spec,
                session_id=session_id,
                log_path=log_path,
                logged=output,
                sleep=time.sleep,
            )
        except subprocess.TimeoutExpired as error:
            session_log = download_session(
                spec,
                session_id=session_id,
                destination=log_path.with_name(f"{log_path.stem}.session.jsonl"),
            )
            stopped = _run(spec, stop_command(spec, session_id), timeout=30)
            log_path.write_bytes(
                f"{output}\n{stopped.stdout + stopped.stderr}".encode(),
            )
            raise KnowOpExecutionTimeout(
                f"KnowOp session {session_id} exceeded {spec.timeout_seconds}s "
                "and was stopped",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                session_id=session_id,
                session_log=session_log,
            ) from error
    return KnowOpRunResult(
        session_id=session_id,
        command=tuple(command),
        returncode=completed.returncode,
        log_path=log_path,
        waited=spec.wait,
    )


def _wait_for_session(
    spec: KnowOpRunSpec,
    *,
    session_id: str,
    log_path: Path,
    logged: str,
    sleep: Callable[[float], None],
) -> None:
    """Wait until KnowOp status no longer lists the session as a live run."""
    prefix = session_id[:8]
    deadline = (
        None
        if spec.timeout_seconds is None
        else time.monotonic() + spec.timeout_seconds
    )
    output = logged
    while True:
        remaining = None if deadline is None else max(0.1, deadline - time.monotonic())
        completed = _run(
            spec,
            status_command(spec, needed="waiting for a session"),
            timeout=remaining,
        )
        chunk = completed.stdout + completed.stderr
        output += chunk
        log_path.write_bytes(output.encode())
        if completed.returncode:
            raise subprocess.CalledProcessError(
                completed.returncode,
                completed.args,
                output=output,
            )
        if re.search(rf"run:\s+{re.escape(prefix)}\b", chunk) is None:
            return
        if _session_ended(spec, session_id):
            return
        if deadline is not None and time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(completed.args, spec.timeout_seconds or 0)
        sleep(1.0)


def _session_ended(spec: KnowOpRunSpec, session_id: str) -> bool:
    """Return whether the downloaded session journal already ended."""
    with tempfile.TemporaryDirectory(prefix="run-") as directory:
        destination = Path(directory) / f"knowop-session-{session_id}.jsonl"
        journal = download_session(spec, session_id=session_id, destination=destination)
        if journal is None or not journal.is_file():
            return False
        try:
            lines = [
                line
                for line in journal.read_text(encoding="utf-8").splitlines()
                if line
            ]
        except OSError:
            return False
        if not lines:
            return False
        last = lines[-1]
        return "message_ended" in last or '"outcome": "answered"' in last


# KnowOp may fail before creating a session when the network or DNS briefly drops. A
# launch that printed a session id, or failed for any other reason, is never retried, so
# a created session is never duplicated.
def _launch(
    spec: KnowOpRunSpec,
    command: list[str],
    *,
    sleep: Callable[[float], None],
) -> subprocess.CompletedProcess[str]:
    """Run ``knowop run``, retrying only a pre-session transport failure."""
    for _ in range(spec.launch_attempts - 1):
        completed = launch_once(spec, command)
        output = completed.stdout + completed.stderr
        if (
            completed.returncode == 0
            or parse_session_id(output) is not None
            or not _is_transient_transport_error(output)
        ):
            return completed
        sleep(spec.launch_retry_delay_seconds)
    return launch_once(spec, command)


def _is_transient_transport_error(output: str) -> bool:
    """Recognize only pre-session connectivity failures as retryable."""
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


__all__ = ["run_knowop"]
