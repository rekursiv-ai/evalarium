from pathlib import Path
from types import SimpleNamespace

import pytest

from evalarium.campaigns.core.adapters import knowop_gpu_preflight as preflight
from evalarium.campaigns.core.adapters.knowop import KnowOpDeploymentError


def test_gpu_preflight_uses_scheduler_and_drains_native_job(monkeypatch):
    calls: list[list[str]] = []

    def run(command, **kwargs):
        del kwargs
        calls.append(command)
        if "submit" in command:
            return SimpleNamespace(returncode=0, stdout="1491\n", stderr="")
        if "status" in command:
            return SimpleNamespace(returncode=0, stdout="state: completed\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="true\n", stderr="")

    monkeypatch.setattr(preflight.subprocess, "run", run)
    result = preflight.run_knowop_gpu_preflight(
        preflight.KnowOpGpuPreflightSpec(
            knowop=Path("knowop"),
            profile="alpha.knowop.ai",
            campaign="Issue#401",
        ),
    )

    assert result.job_id == 1491
    assert result.state == "completed"
    assert calls[0] == [
        "knowop",
        "--profile",
        "alpha.knowop.ai",
        "job",
        "submit",
        "--gpus",
        "1",
        "--minutes",
        "1",
        "--label",
        "rekursiv-gpu-preflight",
        "--campaign",
        "Issue#401",
        "--",
        "true",
    ]
    assert "--node" not in calls[0]


def test_gpu_preflight_preserves_native_failure_log(monkeypatch):
    def run(command, **kwargs):
        del kwargs
        if "submit" in command:
            return SimpleNamespace(returncode=0, stdout="1492\n", stderr="")
        if "status" in command:
            return SimpleNamespace(returncode=0, stdout="state: failed\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="missing image\n", stderr="")

    monkeypatch.setattr(preflight.subprocess, "run", run)
    with pytest.raises(KnowOpDeploymentError, match="missing image"):
        preflight.run_knowop_gpu_preflight(
            preflight.KnowOpGpuPreflightSpec(knowop=Path("knowop")),
        )
