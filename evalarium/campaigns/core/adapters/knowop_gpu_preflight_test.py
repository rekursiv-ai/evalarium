from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import subprocess

import pytest

from evalarium.campaigns.core.adapters.knowop import KnowOpDeploymentError
from evalarium.campaigns.core.adapters.knowop_gpu_preflight import (
    KnowOpGpuPreflightResult,
    KnowOpGpuPreflightSpec,
    run_knowop_gpu_preflight,
)


@dataclass(slots=True, kw_only=True)
class _Knowop:
    """A scripted ``subprocess.run`` answering by subcommand."""

    submit: tuple[int, str] = (0, "job: 1491\n")
    states: list[str] = field(default_factory=lambda: ["completed"])
    logs: str = "true\n"
    calls: list[list[str]] = field(default_factory=list[list[str]])

    def __call__(
        self,
        command: list[str],
        **_: object,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(command)
        returncode, stdout = (0, self.logs)
        if "submit" in command:
            returncode, stdout = self.submit
        elif "status" in command:
            stdout = f"state: {self.states.pop(0) if len(self.states) > 1 else self.states[0]}\n"
        return subprocess.CompletedProcess(command, returncode, stdout, "")


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> _Knowop:
    runner = _Knowop()
    monkeypatch.setattr(subprocess, "run", runner)
    return runner


def _spec(**fields: str | float) -> KnowOpGpuPreflightSpec:
    spec = KnowOpGpuPreflightSpec(knowop=Path("knowop"), poll_seconds=0.001)
    return KnowOpGpuPreflightSpec(
        knowop=spec.knowop,
        profile=str(fields["profile"]) if "profile" in fields else None,
        campaign=str(fields["campaign"]) if "campaign" in fields else None,
        gpus=int(fields.get("gpus", spec.gpus)),
        minutes=int(fields.get("minutes", spec.minutes)),
        timeout_seconds=float(fields.get("timeout_seconds", spec.timeout_seconds)),
        poll_seconds=float(fields.get("poll_seconds", spec.poll_seconds)),
    )


def test_the_scheduler_runs_the_job_and_its_logs_are_kept(fake: _Knowop) -> None:
    fake.states = ["pending", "running", "completed"]

    result = run_knowop_gpu_preflight(_spec(profile="p", campaign="c"))

    assert result == KnowOpGpuPreflightResult(
        job_id=1491,
        state="completed",
        output="state: completed\n",
        logs="true\n",
    )
    assert fake.calls[0] == [
        "knowop",
        "--profile",
        "p",
        "job",
        "submit",
        "--gpus",
        "1",
        "--minutes",
        "1",
        "--label",
        "rekursiv-gpu-preflight",
        "--campaign",
        "c",
        "--",
        "true",
    ]
    assert fake.calls[-1] == ["knowop", "--profile", "p", "job", "logs", "1491"]
    assert len(fake.calls) == 5


def test_a_failed_job_keeps_its_log(fake: _Knowop) -> None:
    fake.states = ["failed"]
    fake.logs = "missing image\n"

    with pytest.raises(
        KnowOpDeploymentError,
        match=r"ended failed(?s:.*)missing image",
    ):
        run_knowop_gpu_preflight(_spec())
    assert fake.calls[0][:3] == ["knowop", "job", "submit"]


@pytest.mark.parametrize(
    ("submit", "message"),
    [((1, "denied\n"), "submission failed: denied"), ((0, "ok\n"), "no job id")],
)
def test_a_bad_submission_is_a_deployment_error(
    fake: _Knowop,
    submit: tuple[int, str],
    message: str,
) -> None:
    fake.submit = submit

    with pytest.raises(KnowOpDeploymentError, match=message):
        run_knowop_gpu_preflight(_spec())


def test_a_job_that_never_ends_times_out(fake: _Knowop) -> None:
    fake.states = ["weird"]

    with pytest.raises(KnowOpDeploymentError, match="did not reach terminal state"):
        run_knowop_gpu_preflight(_spec(timeout_seconds=0.01))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"gpus": 0}, "gpus must be at least one"),
        ({"minutes": 0}, "minutes must be at least one"),
        ({"timeout_seconds": 0.0}, "must be positive"),
        ({"poll_seconds": 0.0}, "must be positive"),
    ],
)
def test_resources_and_timeouts_must_be_positive(
    fake: _Knowop,
    fields: dict[str, int | float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        run_knowop_gpu_preflight(_spec(**fields))
    assert fake.calls == []


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
