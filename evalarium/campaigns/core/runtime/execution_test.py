from __future__ import annotations

from pathlib import Path

import os
import signal
import subprocess
import sys

import pytest

from evalarium.campaigns.core.adapters.priml import (
    NativeExperimentRef,
    NativeRunArtifacts,
)
from evalarium.campaigns.core.evidence.references import FactoryReference
from evalarium.campaigns.core.runtime.execution import (
    NativeRunOptions,
    _terminate,
    run_native,
)


# A stand-in ``priml`` launcher: it writes what PriML writes into $OUT, prints,
# then exits with $CODE after $SLEEP seconds.
_LAUNCHER = """
import os, pathlib, sys, time
out = pathlib.Path(os.environ["OUT"])
(out / "config.json").write_text("{}")
(out / "nested").mkdir()
(out / "nested" / "metrics.json").write_text("{}")
(out / "nested" / "checkpoints").mkdir()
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
    out = tmp_path / "out"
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

    out = tmp_path / "out"
    assert artifacts == NativeRunArtifacts(
        run_dir=out,
        log=out / "priml.log",
        config=out / "config.json",
        metrics=out / "nested" / "metrics.json",
        checkpoints=out / "nested" / "checkpoints",
    )
    log = (out / "priml.log").read_text()
    assert log.startswith(f"$ {sys.executable} -m priml m.f --override a=1\n")
    assert f"launched m.f --override a=1 {source}{os.pathsep}/extra" in log


def test_the_output_folder_must_be_new(tmp_path: Path, source: Path) -> None:
    (tmp_path / "out").mkdir()

    with pytest.raises(FileExistsError):
        run_native(_options(tmp_path, source))


def test_the_source_must_be_a_priml_checkout(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="PriML source is invalid"):
        run_native(_options(tmp_path, tmp_path / "nowhere"))


def test_a_failing_launcher_raises(tmp_path: Path, source: Path) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        run_native(_options(tmp_path, source, CODE="3"))

    assert "launched" in (tmp_path / "out" / "priml.log").read_text()


def test_a_slow_launcher_is_stopped(tmp_path: Path, source: Path) -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        run_native(_options(tmp_path, source, timeout=0.05, SLEEP="30"))


def test_without_a_source_the_environment_decides(tmp_path: Path, source: Path) -> None:
    run_native(_options(tmp_path, None, PYTHONPATH=str(source)))

    assert (
        f"launched m.f --override a=1 {source}"
        in (tmp_path / "out" / "priml.log").read_text()
    )


def test_a_launcher_that_closes_its_output_is_still_timed(
    tmp_path: Path,
    source: Path,
) -> None:
    with pytest.raises(subprocess.TimeoutExpired):
        run_native(_options(tmp_path, source, timeout=0.3, SLEEP="30", CLOSE="1"))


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

    _terminate(process, grace_seconds=0.2)

    assert process.returncode == -signal.SIGKILL
    process.stdout.close()


def test_terminating_a_finished_process_does_nothing() -> None:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()

    _terminate(process)

    assert process.returncode == 0


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
