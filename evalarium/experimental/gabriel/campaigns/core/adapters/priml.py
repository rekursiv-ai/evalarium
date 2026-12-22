"""References and command construction for native PriML experiments.

PriML owns experiment configuration, execution, metrics, checkpoints, and
scoring. This module only identifies a native factory and builds the command
that PriML already supports.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import os
import subprocess

from evalarium.experimental.gabriel.campaigns.core.evidence.references import (
    FactoryReference,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeExperimentRef:
    """A PriML-owned factory plus typed Configgle overrides.

    The factory is stored in Rekursiv's ``module:attribute`` form so manifests
    can be read without importing PriML; ``build_native_command`` converts it to
    PriML's dotted form at launch. PriML still owns the factory, config, and
    override behavior; this class only carries the selection to the adapter.
    """

    factory: FactoryReference
    overrides: tuple[str, ...] = ()

    def cli_factory(self) -> str:
        """Return the dotted factory syntax accepted by ``python -m priml``.

        Returns:
          factory: ``module.attribute``.

        """
        return self.factory.name.replace(":", ".", 1)


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeRunArtifacts:
    """References to artifacts emitted by PriML, not a second result model.

    PriML creates and defines these files; this class only points at the files
    the campaign runner found, so a receipt can name them.
    """

    run_dir: Path
    log: Path | None = None
    config: Path | None = None
    metrics: Path | None = None
    results: Path | None = None
    checkpoints: Path | None = None


def build_native_command(python: Path, experiment: NativeExperimentRef) -> list[str]:
    """Build PriML's public launcher command without executing it.

    Args:
      python: The interpreter with PriML installed.
      experiment: The factory and its overrides.

    Returns:
      command: ``python -m priml FACTORY`` with one ``--override`` per override.

    """
    command = [str(python), "-m", "priml", experiment.cli_factory()]
    for override in experiment.overrides:
        command.extend(("--override", override))
    return command


def validate_native_factory(
    python: Path,
    experiment: NativeExperimentRef,
    *,
    source: Path | None = None,
) -> None:
    """Check that the declared PriML factory imports, before allocating work.

    Only the declared symbol is imported through the selected interpreter; the
    experiment is neither configured nor run, and PriML still owns full factory
    validation.

    Args:
      python: The interpreter with PriML installed.
      experiment: The factory to import.
      source: A PriML checkout to import from, put first on ``PYTHONPATH``.

    Raises:
      RuntimeError: If the interpreter cannot run or the factory does not import.

    """
    environment = dict(os.environ)
    cwd = None
    if source is not None:
        cwd = source.expanduser().resolve()
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(cwd), environment.get("PYTHONPATH"))),
        )
    module, _, attribute = experiment.factory.name.partition(":")
    code = (
        "import importlib; "
        f"factory = importlib.import_module({module!r}); "
        f"getattr(factory, {attribute!r})"
    )
    try:
        completed = subprocess.run(  # noqa: S603 -- The interpreter is the selected PriML one.
            [str(python), "-c", code],
            cwd=cwd,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise RuntimeError(
            f"PriML factory {experiment.factory.name!r} is not importable: {error}",
        ) from error
    if completed.returncode:
        raise RuntimeError(
            f"PriML factory {experiment.factory.name!r} is not importable: "
            f"{completed.stderr.strip()}",
        )


__all__ = [
    "NativeExperimentRef",
    "NativeRunArtifacts",
    "build_native_command",
    "validate_native_factory",
]
