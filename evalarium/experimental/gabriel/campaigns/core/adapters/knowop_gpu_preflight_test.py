from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import os
import subprocess
import time

import pytest

from evalarium.experimental.gabriel.campaigns.core.adapters.knowop import (
    KnowOpDeploymentError,
)
from evalarium.experimental.gabriel.campaigns.core.adapters.knowop_gpu_preflight import (
    KnowOpGpuPreflightResult,
    KnowOpGpuPreflightSpec,
    run_knowop_gpu_preflight,
)


@dataclass(slots=True, kw_only=True)
class _Knowop:
    """A scripted ``subprocess.run`` answering by subcommand."""

    submit: tuple[int, str] = (0, "job: 1491\n")
    statuses: list[str] = field(default_factory=lambda: ["state: completed\n"])
    logs: str = "true\n"
    calls: list[list[str]] = field(default_factory=list[list[str]])
    options: list[dict[str, object]] = field(default_factory=list[dict[str, object]])

    def __call__(
        self,
        command: list[str],
        **options: object,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append(command)
        self.options.append(options)
        returncode, stdout = (0, self.logs)
        if "submit" in command:
            returncode, stdout = self.submit
        elif "status" in command:
            stdout = (
                self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            )
        return subprocess.CompletedProcess(command, returncode, stdout, "")


@dataclass(slots=True, kw_only=True)
class _Clock:
    """A monotonic clock that only a recorded sleep advances."""

    now: float = 0.0
    sleeps: list[float] = field(default_factory=list[float])

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> _Knowop:
    runner = _Knowop()
    monkeypatch.setattr(subprocess, "run", runner)
    return runner


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(time, "monotonic", clock.monotonic)
    return clock


def test_the_scheduler_runs_the_job_and_its_logs_are_kept(
    fake: _Knowop,
    clock: _Clock,
) -> None:
    fake.statuses = ["state: pending\n", "job: 1491\nState: COMPLETED\n"]
    spec = KnowOpGpuPreflightSpec(
        knowop=Path("knowop"),
        profile="p",
        cwd=Path("work"),
        environment={"A": "1"},
        campaign="c",
        gpus=2,
        minutes=3,
        poll_seconds=0.5,
    )

    result = run_knowop_gpu_preflight(spec, sleep=clock.sleep)

    assert result == KnowOpGpuPreflightResult(
        job_id=1491,
        state="completed",
        output="job: 1491\nState: COMPLETED\n",
        logs="true\n",
    )
    profile = ["knowop", "--profile", "p", "job"]
    assert fake.calls == [
        [
            *profile,
            "submit",
            "--gpus",
            "2",
            "--minutes",
            "3",
            "--label",
            "rekursiv-gpu-preflight",
            "--campaign",
            "c",
            "--",
            "true",
        ],
        [*profile, "status", "1491"],
        [*profile, "status", "1491"],
        [*profile, "logs", "1491"],
    ]
    assert fake.options == 4 * [
        {
            "cwd": Path("work"),
            "env": {"A": "1"},
            "capture_output": True,
            "text": True,
            "check": False,
            "timeout": 30.0,
        },
    ]
    assert clock.sleeps == [0.5]


@pytest.mark.parametrize("state", ["failed", "cancelled", "canceled"])
def test_a_job_that_does_not_complete_keeps_its_log(
    fake: _Knowop,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    state: str,
) -> None:
    monkeypatch.setenv("PREFLIGHT_PARENT", "1")
    fake.statuses = [f"state: {state}\n"]
    fake.logs = "missing image\n"

    with pytest.raises(
        KnowOpDeploymentError,
        match=rf"ended {state}(?s:.*)missing image",
    ):
        run_knowop_gpu_preflight(
            KnowOpGpuPreflightSpec(knowop=Path("knowop"), timeout_seconds=5.0),
            sleep=clock.sleep,
        )
    assert fake.calls[0] == [
        "knowop",
        "job",
        "submit",
        "--gpus",
        "1",
        "--minutes",
        "1",
        "--label",
        "rekursiv-gpu-preflight",
        "--",
        "true",
    ]
    assert [options["env"] for options in fake.options] == 3 * [dict(os.environ)]
    assert {options["cwd"] for options in fake.options} == {None}
    assert {options["timeout"] for options in fake.options} == {5.0}
    assert clock.sleeps == []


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
        run_knowop_gpu_preflight(
            KnowOpGpuPreflightSpec(knowop=Path("knowop"), timeout_seconds=0.5),
        )
    assert len(fake.calls) == 1


def test_a_job_that_never_ends_times_out(fake: _Knowop, clock: _Clock) -> None:
    fake.statuses = ["no state yet\n", "state: weird\n"]
    spec = KnowOpGpuPreflightSpec(
        knowop=Path("knowop"),
        timeout_seconds=2.0,
        poll_seconds=1.0,
    )

    with pytest.raises(KnowOpDeploymentError, match="terminal state: state: weird"):
        run_knowop_gpu_preflight(spec, sleep=clock.sleep)
    assert [call[1:] for call in fake.calls[1:]] == 3 * [["job", "status", "1491"]]
    assert clock.sleeps == [1.0, 1.0]


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (KnowOpGpuPreflightSpec(knowop=Path("k"), gpus=0), "gpus"),
        (KnowOpGpuPreflightSpec(knowop=Path("k"), minutes=0), "minutes"),
        (KnowOpGpuPreflightSpec(knowop=Path("k"), timeout_seconds=0.0), "timeouts"),
        (KnowOpGpuPreflightSpec(knowop=Path("k"), poll_seconds=0.0), "timeouts"),
    ],
)
def test_resources_and_timeouts_must_be_positive(
    fake: _Knowop,
    spec: KnowOpGpuPreflightSpec,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        run_knowop_gpu_preflight(spec)
    assert fake.calls == []


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
