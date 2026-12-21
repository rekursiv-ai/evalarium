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

from evalarium.campaigns.core.evidence.references import FactoryReference


__all__ = [
    "NativeExperimentRef",
    "NativeRunArtifacts",
    "build_native_command",
    "validate_native_factory",
]


@dataclass(frozen=True, slots=True)
class NativeExperimentRef:
    """A PriML-owned factory plus typed Configgle overrides.

    The factory is stored in Rekursiv's ``module:attribute`` form so manifests
    can be read without importing PriML.  PriML's CLI uses dotted references;
    :func:`build_native_command` performs that mechanical conversion at launch.

    Rekursiv needs this small reference because campaigns select native
    experiments declaratively. PriML still owns the factory, config, and
    override behavior; this class only carries the selection to the adapter.
    """

    factory: FactoryReference
    overrides: tuple[str, ...] = ()

    def cli_factory(self) -> str:
        """Return the dotted factory syntax accepted by ``python -m priml``.

        Rekursiv stores ``module:attribute`` because that is unambiguous in a
        manifest; PriML's public CLI requires ``module.attribute``. This is
        only that format translation, not PriML factory logic.
        """
        return self.factory.name.replace(":", ".", 1)


@dataclass(frozen=True, slots=True)
class NativeRunArtifacts:
    """References to artifacts emitted by PriML, not a second result model.

    Rekursiv needs a stable way to put native files into its receipt. PriML
    remains responsible for creating and defining these files; this class only
    points at files the campaign runner found.
    """

    run_dir: Path
    log: Path | None = None
    config: Path | None = None
    metrics: Path | None = None
    results: Path | None = None
    checkpoints: Path | None = None


def build_native_command(python: Path, experiment: NativeExperimentRef) -> list[str]:
    """Build PriML's public launcher command without executing it.

    Rekursiv needs this bridge because its treatment overrides are already
    resolved in a campaign, while PriML accepts them as repeated CLI flags.
    The native PriML launcher still parses and applies the flags.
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
    """Validate the declared PriML factory before allocating native work.

    Rekursiv needs this early check so a missing selected factory is reported
    before it creates the run directory. PriML remains the owner of full
    factory validation: this check only imports the declared symbol through
    the selected interpreter; it does not construct a second experiment
    configuration or run the experiment.
    """
    environment = dict(os.environ)
    if source is not None:
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(
                None,
                (str(source.expanduser().resolve()), environment.get("PYTHONPATH", "")),
            ),
        )
    module, _, attribute = experiment.factory.name.partition(":")
    code = (
        "import importlib; "
        f"factory = importlib.import_module({module!r}); "
        f"getattr(factory, {attribute!r})"
    )
    try:
        subprocess.run(  # noqa: S603 -- validated Python interpreter
            [str(python), "-c", code],
            cwd=str(source.expanduser().resolve()) if source else None,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        detail = (
            error.stderr.strip()
            if isinstance(error, subprocess.CalledProcessError)
            else str(error)
        )
        raise RuntimeError(
            f"PriML factory {experiment.factory.name!r} is not importable: {detail}",
        ) from error
