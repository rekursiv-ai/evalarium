"""Thin process supervision for the native PriML launcher."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, BinaryIO, cast

import contextlib
import os
import selectors
import signal
import subprocess
import time

from evalarium.experimental.gabriel.campaigns.core.adapters.priml import (
    NativeExperimentRef,
    NativeRunArtifacts,
    build_native_command,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeRunOptions:
    """Inputs needed to invoke one native PriML experiment."""

    experiment: NativeExperimentRef
    python: Path
    output_dir: Path
    timeout_seconds: float = 300.0
    environment: Mapping[str, str] | None = None
    priml_source: Path | None = None


def run_native(options: NativeRunOptions) -> NativeRunArtifacts:
    """Run PriML through its public launcher and preserve native artifacts.

    Args:
      options: The experiment, interpreter, output folder, and limits.

    Returns:
      artifacts: The run's log, and the config, metrics, results, and
        checkpoints it wrote.

    Raises:
      RuntimeError: If ``priml_source`` is not a PriML checkout.
      subprocess.CalledProcessError: If the launcher fails.
      subprocess.TimeoutExpired: If the launcher outlives the timeout.

    """
    output_dir = options.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True)
    environment = dict(options.environment or os.environ)
    if options.priml_source is not None:
        source = options.priml_source.expanduser().resolve()
        if not (source / "priml" / "__init__.py").is_file():
            raise RuntimeError(f"PriML source is invalid: {source}")
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(source), environment.get("PYTHONPATH"))),
        )
    log_path = output_dir / "priml.log"
    with log_path.open("wb") as log:
        _run_logged(
            build_native_command(options.python, options.experiment),
            env=environment,
            log=log,
            timeout_seconds=options.timeout_seconds,
        )
    return NativeRunArtifacts(
        run_dir=output_dir,
        log=log_path,
        config=_first(
            output_dir,
            "config.json",
            directory=False,  # pragma: no mutate[truthiness] -- Only truth matters.
        ),
        metrics=_first(
            output_dir,
            "metrics.json",
            directory=False,  # pragma: no mutate[truthiness] -- Only truth matters.
        ),
        results=_first(
            output_dir,
            "results.json",
            directory=False,  # pragma: no mutate[truthiness] -- Only truth matters.
        ),
        checkpoints=_first(output_dir, "checkpoints", directory=True),
    )


def _first(root: Path, name: str, *, directory: bool) -> Path | None:
    """Return ``root/name``, else the first match below it, of the given kind."""
    for path in (root / name, *root.rglob(name)):
        if path.is_dir() if directory else path.is_file():
            return path
    return None


def _run_logged(
    command: list[str],
    *,
    env: Mapping[str, str],
    log: BinaryIO,
    timeout_seconds: float,
) -> None:
    """Run ``command``, copying its output to ``log``, within the timeout."""
    log.write(f"$ {' '.join(command)}\n".encode())
    log.flush()
    started = time.monotonic()
    process = subprocess.Popen(  # noqa: S603 -- The command is the PriML launcher's own argv.
        command,
        env=dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    stdout = cast("IO[bytes]", process.stdout)
    selector = selectors.DefaultSelector()
    selector.register(stdout, selectors.EVENT_READ)
    try:
        while selector.get_map():
            remaining = timeout_seconds - (time.monotonic() - started)
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout_seconds)
            for key, _ in selector.select(timeout=remaining):
                if chunk := os.read(key.fd, 4096):
                    log.write(chunk)
                    log.flush()
                else:
                    selector.unregister(key.fileobj)
        return_code = process.wait(
            timeout=max(0.0, timeout_seconds - (time.monotonic() - started)),
        )
    finally:
        selector.close()
        _terminate(process)
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def _terminate(process: subprocess.Popen[bytes], *, grace_seconds: float = 5.0) -> None:
    """Stop a still-running process group: politely, then by force."""
    if process.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


__all__ = ["NativeRunOptions", "run_native"]
