"""Thin process supervision for the native PriML launcher."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import os
import selectors
import signal
import subprocess
import time

from evalarium.campaigns.core.adapters.priml import (
    NativeExperimentRef,
    NativeRunArtifacts,
    build_native_command,
)


__all__ = ["NativeRunOptions", "run", "run_native"]


@dataclass(frozen=True, slots=True)
class NativeRunOptions:
    """Inputs needed to invoke one native PriML experiment."""

    experiment: NativeExperimentRef
    python: Path
    output_dir: Path
    timeout_seconds: float = 300.0
    environment: Mapping[str, str] | None = None
    priml_source: Path | None = None


def run_native(options: NativeRunOptions) -> NativeRunArtifacts:
    """Run PriML through its public launcher and preserve native artifacts."""
    output_dir = options.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    environment = dict(options.environment or os.environ)
    if options.priml_source is not None:
        source = options.priml_source.expanduser().resolve()
        if not (source / "priml" / "__init__.py").is_file():
            raise RuntimeError(f"PriML source is invalid: {source}")
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(source), environment.get("PYTHONPATH", ""))),
        )

    command = build_native_command(options.python, options.experiment)
    log_path = output_dir / "priml.log"
    with log_path.open("w", encoding="utf-8") as log:
        _run_logged(
            command,
            env=environment,
            log=log,
            timeout_seconds=options.timeout_seconds,
        )

    return NativeRunArtifacts(
        run_dir=output_dir,
        log=log_path,
        config=_first_file(output_dir, "config.json"),
        metrics=_first_file(output_dir, "metrics.json"),
        results=_first_file(output_dir, "results.json"),
        checkpoints=_first_directory(output_dir, "checkpoints"),
    )


def run(options: NativeRunOptions) -> NativeRunArtifacts:
    """Canonical execution entry point; delegates to PriML unchanged."""
    return run_native(options)


def _first_file(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_file():
        return direct
    return next((path for path in root.rglob(name) if path.is_file()), None)


def _first_directory(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_dir():
        return direct
    return next((path for path in root.rglob(name) if path.is_dir()), None)


def _run_logged(
    command: list[str],
    *,
    env: Mapping[str, str],
    log: TextIO,
    timeout_seconds: float,
) -> None:
    log.write(f"$ {' '.join(command)}\n")
    log.flush()
    started = time.monotonic()
    process = subprocess.Popen(  # noqa: S603 -- validated native command
        command,
        env=dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    assert process.stdout is not None
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    try:
        while True:
            elapsed = time.monotonic() - started
            if elapsed >= timeout_seconds:
                _terminate(process)
                raise subprocess.TimeoutExpired(command, timeout_seconds)
            for key, _ in selector.select(timeout=min(1.0, timeout_seconds - elapsed)):
                chunk = os.read(key.fd, 4096)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                log.write(chunk.decode("utf-8", errors="replace"))
                log.flush()
            return_code = process.poll()
            if return_code is not None:
                while True:
                    chunk = os.read(process.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    log.write(chunk.decode("utf-8", errors="replace"))
                    log.flush()
                if return_code:
                    raise subprocess.CalledProcessError(return_code, command)
                return
    finally:
        selector.close()
        if process.poll() is None:
            _terminate(process)


def _terminate(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
