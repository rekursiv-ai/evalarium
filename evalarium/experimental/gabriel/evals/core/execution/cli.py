r"""Launch a Configgle-based campaign/eval factory with CLI overrides.

Resolves the factory with ``configgle.launch.resolve_config``, applies
overrides with ``configgle.apply_overrides``, runs it, and writes a
``rekursiv.run_receipt.v1`` local control receipt.

Examples:
  python -m evalarium.experimental.gabriel.evals.core.execution \
      evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments.baseline \
      --output-dir /opt/scratch/runs/pilot-out

"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import argparse
import importlib
import inspect

from configgle import apply_overrides
from configgle.launch import resolve_config

from evalarium.experimental.gabriel.evals.core import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    BenchmarkSettings,
    ComponentSettings,
)
from evalarium.experimental.gabriel.evals.core.execution.local import (
    apply_local_runtime,
)
from evalarium.experimental.gabriel.evals.core.execution.run import run_evaluation
from evalarium.experimental.gabriel.shared.runtime import (
    LocalRuntimeData,
    load_local_runtime,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from evalarium.experimental.gabriel.evals.core.evidence.receipts import RunReceipt


def run_factory(
    factory_path: str,
    *,
    overrides: Sequence[str] = (),
    local_runtime: Path | None = None,
    output_dir: Path | None = None,
    run_id: str | None = None,
) -> RunReceipt:
    """Resolve, override, and run an evaluation factory.

    Args:
      factory_path: Dotted path to a zero-argument factory.
      overrides: ``PATH=VALUE`` config overrides.
      local_runtime: A ``runtime.local.json`` whose machine paths overlay the config.
      output_dir: Where receipts go.
      run_id: The run's id; generated when not given.

    Returns:
      receipt: The run's receipt.

    """
    config, local, resolved_output_dir = _configure(
        factory_path,
        overrides=overrides,
        local_runtime=local_runtime,
        output_dir=output_dir,
    )
    return _run(config, run_id=run_id, output_dir=resolved_output_dir, local=local)


def main(argv: Sequence[str] | None = None) -> int:
    """Run, print, or diff an evaluation factory from the command line.

    Args:
      argv: Command-line arguments; the process's by default.

    Returns:
      status: The process exit code.

    """
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast("Flags", parser.parse_args(argv))
    config, local, resolved_output_dir = _configure(
        flags.config,
        overrides=flags.override,
        local_runtime=flags.local_runtime,
        output_dir=flags.output_dir,
    )
    if flags.diff_with is not None:
        other = _evaluation(flags.diff_with)
        stamp_run_identity(other, flags.diff_with)
        text = config.udiff(other.finalized(), mode="fields")
    elif flags.print_only:
        text = config.pformat()
    else:
        receipt = _run(
            config,
            run_id=flags.run_id,
            output_dir=resolved_output_dir,
            local=local,
        )
        text = f"{receipt.status}: eval={receipt.eval_id} run_id={receipt.run_id}"
    print(text)  # noqa: T201 -- The CLI writes its result to stdout.
    return 0


class Flags(Protocol):
    """Parsed command-line flags."""

    config: str
    override: list[str]
    local_runtime: Path | None
    output_dir: Path | None
    run_id: str | None
    print_only: bool
    diff_with: str | None


def derive_evaluation_name(factory_path: str) -> str:
    """Return the receipt id for a factory path.

    Args:
      factory_path: Dotted path to a zero-argument evaluation factory.

    Returns:
      name: ``<catalog>.<factory>``, such as ``wesearch_example.oscillator``.

    """
    module_name, function_name = factory_path.rsplit(".", 1)
    parts = module_name.split(".")
    family = (
        parts[parts.index("experiments") - 1] if "experiments" in parts else parts[-1]
    )
    return f"{family}.{function_name}"


def stamp_run_identity(config: Evaluation.Config, factory_path: str) -> None:
    """Fill a blank evaluation name and docstring from the factory.

    An explicit ``name`` or ``doc`` wins. Overrides applied before this call
    therefore keep their values.

    Args:
      config: Evaluation config returned by the factory.
      factory_path: Dotted path used to resolve that factory.

    """
    module_name, function_name = factory_path.rsplit(".", 1)
    if not config.name.strip():
        config.name = derive_evaluation_name(factory_path)
    if not config.doc.strip():
        function = cast(
            object,
            getattr(importlib.import_module(module_name), function_name),
        )
        docstring = inspect.getdoc(function) if callable(function) else None
        if docstring is not None and docstring:
            config.doc = docstring


def _configure(
    factory_path: str,
    *,
    overrides: Sequence[str],
    local_runtime: Path | None,
    output_dir: Path | None,
) -> tuple[Evaluation.Config, LocalRuntimeData | None, Path | None]:
    """Resolve a factory, apply overrides, load local runtime once, and resolve output."""
    config = _evaluation(factory_path)
    for override in overrides:
        path, separator, raw = override.partition("=")
        group, _, suffix = path.partition(".")
        if group not in {"campaign_settings", "benchmark_settings"}:
            apply_overrides(config, [override])
            continue
        name, _, field = suffix.partition(".runtime.")
        if not separator or not name or not field:
            raise ValueError(
                f"Expected a component runtime override, got {override!r}. "
                "Use <settings map>.<component>.runtime.<field>=<value>.",
            )
        if group == "campaign_settings" and name in config.campaigns:
            runtime = config.campaign_settings.setdefault(
                name,
                ComponentSettings(),
            ).runtime
        elif group == "benchmark_settings" and name in config.benchmarks:
            runtime = config.benchmark_settings.setdefault(
                name,
                BenchmarkSettings(),
            ).runtime
        else:
            raise ValueError(f"Unknown component in override {override!r}")
        apply_overrides(runtime, [f"{field}={raw}"])
    stamp_run_identity(config, factory_path)
    config = config.finalized()
    local = load_local_runtime(local_runtime) if local_runtime is not None else None
    resolved_output_dir = (
        output_dir.expanduser().resolve() if output_dir is not None else None
    )
    if resolved_output_dir is None and local is not None and local.scratch_dir:
        resolved_output_dir = Path(local.scratch_dir).expanduser().resolve()
    return config, local, resolved_output_dir


def _run(
    config: Evaluation.Config,
    *,
    run_id: str | None,
    output_dir: Path | None,
    local: LocalRuntimeData | None = None,
) -> RunReceipt:
    """Run a configured evaluation and return its factual receipt."""
    eval_run = config.make()
    if local is not None:
        apply_local_runtime(eval_run, local)
    return run_evaluation(eval_run, run_id=run_id, output_dir=output_dir)


__all__ = ["main", "run_factory"]


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "config",
        help="Dotted path to a zero-arg factory returning Evaluation.Config.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help=(
            "Override a config field (repeatable). For component runtime overrides, "
            "use campaign_settings.<name>.runtime.<field> or "
            "benchmark_settings.<name>.runtime.<field>."
        ),
    )
    parser.add_argument(
        "--local-runtime",
        type=Path,
        default=None,
        help="Optional gitignored runtime.local.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write RunReceipt JSON.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run identifier.",
    )
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Pretty-print the finalized config and exit.",
    )
    parser.add_argument(
        "--diff-with",
        default=None,
        help="Compare this config against another factory path (mode='fields').",
    )


def _evaluation(factory_path: str) -> Evaluation.Config:
    """Resolve a factory that must return an evaluation config."""
    config = resolve_config(factory_path)
    if not isinstance(config, Evaluation.Config):
        raise TypeError(
            f"'{factory_path}' returned {type(config).__name__}, "
            "expected Evaluation.Config",
        )
    return config
