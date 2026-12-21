r"""Launch a Configgle-based campaign/eval factory with CLI overrides.

Built directly on ``configgle.launch.resolve_config`` and
``configgle.apply_overrides``. Emits a standard ``rekursiv.run_receipt.v1``
``RunReceipt`` (with a ``treekle``-serialized config snapshot in provenance) and
an ``EvalReport``.

Example::

    python -m evalarium.campaigns.core.runtime.launch \\
        evalarium.experimental.evals.systemone_aircopbench.experiments.systemone \\
        --override budget.max_cost_usd=2.0 \\
        --output-dir .scratch/pilot-out
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import argparse
import sys

from configgle import apply_overrides
from configgle.launch import resolve_config

from evalarium.campaigns.core.config import (
    KnowOpRuntime,
    RuntimeBinding,
    load_local_runtime,
)
from evalarium.campaigns.core.evidence.receipts import (
    RunReceipt,
    load_receipts,
    merge_receipts,
)
from evalarium.evals.core import Evaluation
from evalarium.evals.core.reporting import build_comparison, write_comparison


if TYPE_CHECKING:
    from collections.abc import Sequence


def run_factory(
    factory_path: str,
    *,
    overrides: Sequence[str] = (),
    local_runtime: Path | None = None,
    output_dir: Path | None = None,
    run_id: str | None = None,
    print_only: bool = False,
    diff_with: str | None = None,
) -> RunReceipt | None:
    """Resolve, override, optionally diff/print, and execute a factory."""
    config = resolve_config(factory_path)
    if overrides:
        apply_overrides(config, list(overrides))
    if not isinstance(config, Evaluation.Config):
        raise TypeError(
            f"'{factory_path}' returned {type(config).__name__}, "
            "expected Evaluation.Config",
        )
    if local_runtime is not None:
        local = load_local_runtime(local_runtime)
        if isinstance(config.runtime, RuntimeBinding.Config):
            config.runtime.values.update(local.values)
            if local.knowop_host and isinstance(
                config.runtime.knowop,
                KnowOpRuntime.Config,
            ):
                config.runtime.knowop.host = local.knowop_host
    if output_dir is not None:
        config.output_dir = output_dir.expanduser().resolve()

    if diff_with is not None:
        other = resolve_config(diff_with)
        if not isinstance(other, Evaluation.Config):
            raise TypeError(
                f"'{diff_with}' returned {type(other).__name__}, "
                "expected Evaluation.Config",
            )
        print(config.udiff(other, mode="fields"))  # noqa: T201 -- CLI stdout
        return None

    if print_only:
        print(config.pformat())  # noqa: T201 -- CLI stdout
        return None

    eval_run = config.make()
    receipt = eval_run.run(run_id=run_id)

    if config.output_dir is not None:
        existing = load_receipts(config.output_dir)
        all_receipts = merge_receipts(existing, (receipt,))
        report = build_comparison(eval_run, all_receipts)
        write_comparison(report, config.output_dir / "report.json")

    return receipt


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for launching Configgle factories."""
    parser = argparse.ArgumentParser(
        description="Launch a Configgle-based Rekursiv eval factory.",
    )
    parser.add_argument(
        "config",
        help="Dotted path to a zero-arg factory returning Evaluation.Config.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Override a nested config field (repeatable).",
    )
    parser.add_argument(
        "--local-runtime",
        type=Path,
        default=None,
        help="Optional gitignored runtime.local.yaml loaded safely via treekle.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write RunReceipt JSON and report.json.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run identifier.",
    )
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="Pretty-print the finalized config diff and exit.",
    )
    parser.add_argument(
        "--diff-with",
        default=None,
        help="Compare this config against another factory path (mode='fields').",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and launch the requested Configgle factory."""
    parser = build_parser()
    args = parser.parse_args(argv)
    receipt = run_factory(
        args.config,
        overrides=args.override,
        local_runtime=args.local_runtime,
        output_dir=args.output_dir,
        run_id=args.run_id,
        print_only=args.print_only,
        diff_with=args.diff_with,
    )
    if receipt is not None:
        print(  # noqa: T201 -- CLI stdout
            f"{receipt.status}: eval={receipt.eval_id} "
            f"treatment={receipt.treatment} run_id={receipt.run_id}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


__all__ = ["build_parser", "main", "run_factory"]
