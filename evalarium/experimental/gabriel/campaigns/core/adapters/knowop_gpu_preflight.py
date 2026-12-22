"""Cheap native KnowOp GPU deployment preflight.

This checks the broker/node/container boundary before a campaign spends its
Sagent budget.  It deliberately submits only the native ``true`` command and
does not duplicate KnowOp's scheduler, job records, or log semantics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import os
import re
import subprocess
import time

from evalarium.experimental.gabriel.campaigns.core.adapters.knowop import (
    KnowOpDeploymentError,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class KnowOpGpuPreflightSpec:
    """Native inputs for a minimal scheduler/image check."""

    knowop: Path
    profile: str = ""
    cwd: Path | None = None
    environment: Mapping[str, str] | None = None
    campaign: str = ""
    label: str = "rekursiv-gpu-preflight"
    gpus: int = 1
    minutes: int = 1
    timeout_seconds: float = 120.0
    poll_seconds: float = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class KnowOpGpuPreflightResult:
    """Evidence returned by the native smoke job."""

    job_id: int
    state: str
    output: str
    logs: str


def run_knowop_gpu_preflight(
    spec: KnowOpGpuPreflightSpec,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> KnowOpGpuPreflightResult:
    """Submit and drain a minimal native GPU job before campaign launch.

    No node is selected here: KnowOp's scheduler is the authority.

    Args:
      spec: The job's resources and the KnowOp profile to submit it with.
      sleep: Waits between status checks.

    Returns:
      result: The completed job's id, status, and logs.

    Raises:
      ValueError: If a resource or timeout is not positive.
      KnowOpDeploymentError: If submission fails, or the job does not complete
        in time; it carries KnowOp's status and log text for the caller.

    """
    # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
    if spec.gpus < 1:
        raise ValueError("gpus must be at least one")
    if spec.minutes < 1:
        raise ValueError("minutes must be at least one")
    if spec.timeout_seconds <= 0 or spec.poll_seconds <= 0:
        raise ValueError("preflight timeouts must be positive")
    # pragma: no mutate end
    submit = ["job", "submit", "--gpus", str(spec.gpus), "--minutes", str(spec.minutes)]
    submit.extend(("--label", spec.label))
    if spec.campaign:
        submit.extend(("--campaign", spec.campaign))
    submitted = _run(spec, (*submit, "--", "true"))
    output = submitted.stdout + submitted.stderr
    if submitted.returncode:
        raise KnowOpDeploymentError(
            f"KnowOp GPU preflight submission failed: {output.strip()}",
        )
    found = re.search(r"(\d+)\b", output)
    if found is None:
        raise KnowOpDeploymentError(
            f"KnowOp GPU preflight returned no job id: {output.strip()}",
        )
    job_id = int(found.group(1))
    status, state = _await_terminal(spec, job_id, sleep=sleep)
    logs = _output(_run(spec, ("job", "logs", str(job_id))))
    if state != "completed":
        raise KnowOpDeploymentError(
            f"KnowOp GPU preflight job {job_id} ended {state}: "
            f"{status.strip()}\n{logs.strip()}",
        )
    return KnowOpGpuPreflightResult(
        job_id=job_id,
        state=state,
        output=status,
        logs=logs,
    )


def _await_terminal(
    spec: KnowOpGpuPreflightSpec,
    job_id: int,
    *,
    sleep: Callable[[float], None],
) -> tuple[str, str]:
    """Poll a job's status until it ends; return the status text and state."""
    deadline = time.monotonic() + spec.timeout_seconds
    while True:
        status = _output(_run(spec, ("job", "status", str(job_id))))
        found = re.search(
            r"^state:\s*(completed|failed|cancelled|canceled)\b",  # pragma: no mutate[case-insensitive] -- IGNORECASE reads the pattern.
            status,
            re.IGNORECASE | re.MULTILINE,
        )
        if found:
            return status, cast(str, found.group(1)).lower()
        if time.monotonic() >= deadline:
            raise KnowOpDeploymentError(
                f"KnowOp GPU preflight job {job_id} did not reach terminal state: "
                f"{status.strip()}",
            )
        sleep(spec.poll_seconds)


def _run(
    spec: KnowOpGpuPreflightSpec,
    args: tuple[str, ...],
) -> subprocess.CompletedProcess[str]:
    """Run one KnowOp command with the spec's profile, folder, and environment."""
    profile = ("--profile", spec.profile) if spec.profile else ()
    return subprocess.run(  # noqa: S603 -- The argv is the KnowOp CLI's own.
        [str(spec.knowop), *profile, *args],
        cwd=spec.cwd,
        env=dict(os.environ if spec.environment is None else spec.environment),
        capture_output=True,
        text=True,
        check=False,
        timeout=min(spec.timeout_seconds, 30.0),
    )


def _output(completed: subprocess.CompletedProcess[str]) -> str:
    """Return a command's combined output."""
    return completed.stdout + completed.stderr


__all__ = [
    "KnowOpGpuPreflightResult",
    "KnowOpGpuPreflightSpec",
    "run_knowop_gpu_preflight",
]
