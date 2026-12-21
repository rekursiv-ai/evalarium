"""Cheap native KnowOp GPU deployment preflight.

This checks the broker/node/container boundary before a campaign spends its
Sagent budget.  It deliberately submits only the native ``true`` command and
does not duplicate KnowOp's scheduler, job records, or log semantics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import os
import re
import subprocess
import time

from .knowop import KnowOpDeploymentError


_JOB_ID = re.compile(r"(?:job\s*:\s*)?(\d+)\b", re.IGNORECASE)
_STATE = re.compile(r"^state:\s*(\w+)", re.IGNORECASE | re.MULTILINE)
_TERMINAL = {"completed", "failed", "cancelled", "canceled"}


@dataclass(frozen=True, slots=True)
class KnowOpGpuPreflightSpec:
    """Native inputs for a minimal scheduler/image check."""

    knowop: Path
    profile: str | None = None
    cwd: Path | None = None
    environment: Mapping[str, str] | None = None
    campaign: str | None = None
    label: str = "rekursiv-gpu-preflight"
    gpus: int = 1
    minutes: int = 1
    timeout_seconds: float = 120.0
    poll_seconds: float = 1.0


@dataclass(frozen=True, slots=True)
class KnowOpGpuPreflightResult:
    """Evidence returned by the native smoke job."""

    job_id: int
    state: str
    output: str
    logs: str


def run_knowop_gpu_preflight(spec: KnowOpGpuPreflightSpec) -> KnowOpGpuPreflightResult:
    """Submit and drain a minimal native GPU job before campaign launch.

    No node is selected here: KnowOp's scheduler is the authority.  A failed
    smoke job is a deployment error, not a campaign result, and includes the
    native status/log text for durable recording by the caller.
    """
    if spec.gpus < 1:
        raise ValueError("gpus must be at least one")
    if spec.minutes < 1:
        raise ValueError("minutes must be at least one")
    if spec.timeout_seconds <= 0 or spec.poll_seconds <= 0:
        raise ValueError("preflight timeouts must be positive")

    environment = dict(os.environ if spec.environment is None else spec.environment)
    command = [str(spec.knowop)]
    if spec.profile:
        command.extend(("--profile", spec.profile))
    command.extend(
        (
            "job",
            "submit",
            "--gpus",
            str(spec.gpus),
            "--minutes",
            str(spec.minutes),
            "--label",
            spec.label,
        ),
    )
    if spec.campaign:
        command.extend(("--campaign", spec.campaign))
    command.extend(("--", "true"))
    submitted = subprocess.run(  # noqa: S603 -- validated KnowOp CLI
        command,
        cwd=str(spec.cwd) if spec.cwd else None,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=min(spec.timeout_seconds, 30.0),
    )
    output = submitted.stdout + submitted.stderr
    if submitted.returncode:
        raise KnowOpDeploymentError(
            f"KnowOp GPU preflight submission failed: {output.strip()}",
        )
    match = _JOB_ID.search(output)
    if match is None:
        raise KnowOpDeploymentError(
            f"KnowOp GPU preflight returned no job id: {output.strip()}",
        )
    job_id = int(match.group(1))

    deadline = time.monotonic() + spec.timeout_seconds
    status_output = ""
    state = "unknown"
    while time.monotonic() < deadline:
        status = _run_readonly(spec, ("job", "status", str(job_id)))
        status_output = status
        found = _STATE.search(status)
        state = found.group(1).lower() if found else "unknown"
        if state in _TERMINAL:
            break
        time.sleep(spec.poll_seconds)
    else:
        raise KnowOpDeploymentError(
            f"KnowOp GPU preflight job {job_id} did not reach terminal state: "
            f"{status_output.strip()}",
        )

    logs = _run_readonly(spec, ("job", "logs", str(job_id)))
    if state != "completed":
        raise KnowOpDeploymentError(
            f"KnowOp GPU preflight job {job_id} ended {state}: "
            f"{status_output.strip()}\n{logs.strip()}",
        )
    return KnowOpGpuPreflightResult(job_id, state, status_output, logs)


def _run_readonly(spec: KnowOpGpuPreflightSpec, args: tuple[str, ...]) -> str:
    command = [str(spec.knowop)]
    if spec.profile:
        command.extend(("--profile", spec.profile))
    command.extend(args)
    result = subprocess.run(  # noqa: S603 -- validated KnowOp CLI
        command,
        cwd=str(spec.cwd) if spec.cwd else None,
        env=dict(os.environ if spec.environment is None else spec.environment),
        capture_output=True,
        text=True,
        check=False,
        timeout=min(spec.timeout_seconds, 30.0),
    )
    return result.stdout + result.stderr


__all__ = [
    "KnowOpGpuPreflightResult",
    "KnowOpGpuPreflightSpec",
    "run_knowop_gpu_preflight",
]
