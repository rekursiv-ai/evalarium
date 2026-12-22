from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from subprocess import Popen
from typing import cast

import os
import signal
import subprocess
import sys

import pytest

from evalarium.experimental.gabriel.campaigns.core.adapters.priml import (
    NativeExperimentRef,
    NativeRunArtifacts,
)
from evalarium.experimental.gabriel.campaigns.core.evidence.references import (
    FactoryReference,
)
from evalarium.experimental.gabriel.campaigns.core.runtime import execution
from evalarium.experimental.gabriel.campaigns.core.runtime.execution import (
    NativeRunOptions,
    _terminate,
    run_native,
)


# A stand-in ``priml`` launcher: unless $BARE, it writes what PriML writes into
# $OUT; it prints to both streams, then exits with $CODE after $SLEEP seconds.
_LAUNCHER = """
import os, pathlib, sys, time
out = pathlib.Path(os.environ["OUT"])
if not os.environ.get("BARE"):
    (out / "config.json").write_text("{}")
    (out / "nested").mkdir()
    (out / "nested" / "metrics.json").write_text("{}")
    (out / "nested" / "results.json").write_text("{}")
    (out / "nested" / "checkpoints").mkdir()
print("warned", file=sys.stderr, flush=True)
print("launched", " ".join(sys.argv[1:]), os.environ.get("PYTHONPATH", ""))
sys.stdout.flush()
if os.environ.get("CLOSE"):
    os.close(1)
    os.close(2)
time.sleep(float(os.environ.get("SLEEP", "0")))
sys.exit(int(os.environ.get("CODE", "0")))
"""


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "src"
    (root / "priml").mkdir(parents=True)
    (root / "priml" / "__init__.py").write_text("")
    (root / "priml" / "__main__.py").write_text(_LAUNCHER)
    return root


def _options(
    tmp_path: Path,
    source: Path | None,
    *,
    timeout: float = 30.0,
    **environment: str,
) -> NativeRunOptions:
    out = tmp_path / "runs" / "out"
    return NativeRunOptions(
        experiment=NativeExperimentRef(
            factory=FactoryReference(owner="priml", name="m:f"),
            overrides=("a=1",),
        ),
        python=Path(sys.executable),
        output_dir=out,
        timeout_seconds=timeout,
        environment={**os.environ, "OUT": str(out), **environment},
        priml_source=source,
    )


def test_a_run_logs_output_and_finds_artifacts(tmp_path: Path, source: Path) -> None:
    artifacts = run_native(_options(tmp_path, source, PYTHONPATH="/extra"))

    out = tmp_path / "runs" / "out"
    assert artifacts == NativeRunArtifacts(
        run_dir=out,
        log=out / "priml.log",
        config=out / "config.json",
        metrics=out / "nested" / "metrics.json",
        results=out / "nested" / "results.json",
        checkpoints=out / "nested" / "checkpoints",
    )
    log = (out / "priml.log").read_text()
    assert log.startswith(f"$ {sys.executable} -m priml m.f --override a=1\n")
    assert f"launched m.f --override a=1 {source}{os.pathsep}/extra" in log
    assert "warned" in log


def test_the_output_folder_must_be_new(tmp_path: Path, source: Path) -> None:
    (tmp_path / "runs" / "out").mkdir(parents=True)

    with pytest.raises(FileExistsError):
        run_native(_options(tmp_path, source))


def test_the_source_must_be_a_priml_checkout(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="PriML source is invalid"):
        run_native(_options(tmp_path, tmp_path / "nowhere"))


def test_a_failing_launcher_raises(tmp_path: Path, source: Path) -> None:
    with pytest.raises(subprocess.CalledProcessError) as raised:
        run_native(_options(tmp_path, source, CODE="3"))

    assert (raised.value.returncode, cast("list[str]", raised.value.cmd)) == (
        3,
        [sys.executable, "-m", "priml", "m.f", "--override", "a=1"],
    )
    assert "launched" in (tmp_path / "runs" / "out" / "priml.log").read_text()


def test_a_run_reaching_its_deadline_times_out(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(execution, "time", _Clock(start=100.0, later=110.0))

    with pytest.raises(subprocess.TimeoutExpired) as raised:
        run_native(_options(tmp_path, source, timeout=10.0))

    assert (cast("list[str]", raised.value.cmd), raised.value.timeout) == (
        [sys.executable, "-m", "priml", "m.f", "--override", "a=1"],
        10.0,
    )


def test_the_exit_wait_gets_only_the_remaining_time(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(execution, "time", _Clock(start=100.0, later=110.0))

    with pytest.raises(subprocess.TimeoutExpired) as raised:
        run_native(_options(tmp_path, source, timeout=10.05, SLEEP="0.3", CLOSE="1"))

    assert raised.value.timeout == 10.05 - 10.0


def test_a_launcher_exiting_within_the_remaining_time_succeeds(
    tmp_path: Path,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(execution, "time", _Clock(start=100.0, later=110.0))

    artifacts = run_native(
        _options(tmp_path, source, timeout=15.0, SLEEP="0.05", CLOSE="1"),
    )

    assert artifacts.run_dir == tmp_path / "runs" / "out"


def test_a_slow_launcher_is_stopped(tmp_path: Path, source: Path) -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        run_native(_options(tmp_path, source, timeout=0.05, SLEEP="30"))


def test_without_a_source_the_environment_decides(tmp_path: Path, source: Path) -> None:
    out = tmp_path / "runs" / "out"

    artifacts = run_native(_options(tmp_path, None, PYTHONPATH=str(source), BARE="1"))

    assert artifacts == NativeRunArtifacts(run_dir=out, log=out / "priml.log")
    assert f"launched m.f --override a=1 {source}" in (out / "priml.log").read_text()


def test_a_process_ignoring_sigterm_is_killed() -> None:
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
                " print(flush=True); time.sleep(30)"
            ),
        ],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    assert process.stdout is not None
    process.stdout.readline()

    _terminate(process, grace_seconds=0.05)

    assert process.returncode == -signal.SIGKILL
    process.stdout.close()


def test_terminating_a_finished_process_does_nothing() -> None:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()

    _terminate(process)

    assert process.returncode == 0


def test_a_vanished_group_is_still_escalated_and_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    signals = _GoneGroup()
    waits = _StubbornWait(process=process, reap=process.wait)
    monkeypatch.setattr(os, "killpg", signals)
    monkeypatch.setattr(process, "wait", waits)

    _terminate(process)

    assert signals.sent == [
        (process.pid, signal.SIGTERM),
        (process.pid, signal.SIGKILL),
    ]
    assert waits.timeouts == [5.0, None]
    assert process.returncode == -signal.SIGKILL


@dataclass(slots=True, kw_only=True)
class _Clock:
    """A monotonic clock read once at ``start``, then at ``later`` ever after."""

    start: float
    later: float
    reads: int = 0

    def monotonic(self) -> float:
        self.reads += 1
        return self.start if self.reads == 1 else self.later


@dataclass(slots=True, kw_only=True)
class _GoneGroup:
    """Records each process-group signal, as if the group had already exited."""

    sent: list[tuple[int, int]] = field(default_factory=list[tuple[int, int]])

    def __call__(self, pgid: int, sig: int) -> None:
        self.sent.append((pgid, sig))
        raise ProcessLookupError


@dataclass(slots=True, kw_only=True)
class _StubbornWait:
    """Records each wait; a bounded one times out, an unbounded one reaps."""

    process: Popen[bytes]
    reap: Callable[[], int]
    timeouts: list[float | None] = field(default_factory=list[float | None])

    def __call__(self, timeout: float | None = None) -> int:
        self.timeouts.append(timeout)
        if timeout is not None:
            raise subprocess.TimeoutExpired(self.process.args, timeout)
        self.process.kill()
        return self.reap()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
