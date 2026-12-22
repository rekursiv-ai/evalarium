"""Validate a package's Configgle factories and benchmark manifests.

Each factory module is imported and each zero-argument factory it exports is
called and built; an evaluation ``protocol`` also has its arm controls
checked. Each ``facts.json`` holding a benchmark is loaded and its case
lineage checked. Nothing is executed beyond building configs.

Examples:
  python -m evalarium.experimental.gabriel.validation
  python -m evalarium.experimental.gabriel.validation --json --include-benchmarks

"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import util
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

import argparse
import importlib
import inspect
import json

from configgle import Makeable
from treekle import PlainTree, from_plain, json_loads

from evalarium.experimental.gabriel.benchmarks.core import load_benchmark
from evalarium.experimental.gabriel.benchmarks.core.definitions import (
    validate_case_lineage,
)
from evalarium.experimental.gabriel.evals.core import (
    Evaluation,
    EvaluationProtocolRunner,
)


if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


@dataclass(frozen=True, slots=True, kw_only=True)
class PackageValidation:
    """Validation result for one Configgle factory or benchmark manifest."""

    kind: str
    """``campaign_config``, ``eval_config``, ``eval_config_wip``,
    ``benchmark_config``, or ``benchmark``."""

    name: str
    """The factory's dotted path, or the benchmark's name."""

    path: str
    """The file it came from."""

    status: str
    """``active``, ``invalid``, or a benchmark's declared status."""

    valid: bool
    """Whether it built or loaded cleanly."""

    error: str = ""
    """Why it did not, if it did not."""


def validate_repository(package: str) -> tuple[PackageValidation, ...]:
    """Validate a package's factories and its benchmark ``facts.json`` files.

    Args:
      package: The package's import name, e.g. ``evalarium``.

    Returns:
      results: One result per factory, then one per benchmark manifest.

    """
    root = _package_root(package)
    results = list(validate_configgle_factories(package))
    for base in (root / "benchmarks", root / "experimental" / "benchmarks"):
        for path in sorted(base.rglob("facts.json")):
            if "_archive" in path.parts:
                continue
            try:
                facts = json_loads(path.read_bytes(), _Facts)
            except (OSError, ValueError):
                continue
            if "benchmark" in facts:
                results.append(_validate_benchmark(path))
    return tuple(results)


def validate_configgle_factories(package: str) -> tuple[PackageValidation, ...]:
    """Discover and build a package's zero-argument Configgle factories.

    Factories live in ``campaigns/instances/*/campaign.py``,
    ``evals/*/experiments.py``, and ``benchmarks/**/configs.py``, and their
    ``experimental`` twins; modules directly in ``core`` and anything under
    ``_archive`` are skipped.

    Args:
      package: The package's import name, e.g. ``evalarium``.

    Returns:
      results: One result per factory, or per module that failed to import.

    """
    root = _package_root(package)
    experimental = root / "experimental"
    patterns: tuple[tuple[str, Iterable[Path]], ...] = (
        ("campaign_config", (root / "campaigns" / "instances").glob("*/campaign.py")),
        ("campaign_config", (experimental / "campaigns").glob("*/campaign.py")),
        ("eval_config", (root / "evals").glob("*/experiments.py")),
        ("eval_config", (experimental / "evals").glob("*/experiments.py")),
        (
            "eval_config_wip",
            (experimental / "evals" / "_in_progress").glob("*/experiments.py"),
        ),
        ("benchmark_config", (root / "benchmarks").rglob("configs.py")),
        ("benchmark_config", (experimental / "benchmarks").rglob("configs.py")),
    )
    results: list[PackageValidation] = []
    for kind, paths in patterns:
        for path in sorted(paths):
            if "_archive" in path.parts or path.parent.name == "core":
                continue
            module = ".".join((package, *path.relative_to(root).with_suffix("").parts))
            results.extend(_validate_factory_module(kind, module, path))
    return tuple(results)


def main(argv: Sequence[str] | None = None) -> int:
    """Validate the package from the command line.

    Args:
      argv: Command-line arguments; the process's by default.

    Returns:
      status: 0 when every factory and manifest is valid, else 1.

    """
    parser = argparse.ArgumentParser(
        description=(
            __doc__
            or ""  # pragma: no mutate[diagnostic-text] -- Help text is for people.
        ).strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast("Flags", parser.parse_args(argv))
    results = (
        validate_repository(flags.package)
        if flags.include_benchmarks
        else validate_configgle_factories(flags.package)
    )
    if flags.as_json:
        text = json.dumps([asdict(item) for item in results], indent=2, sort_keys=True)
    else:
        text = "\n".join(
            f"{'OK' if item.valid else 'ERROR':5} {item.status:10} {item.kind:16} "
            f"{item.name} ({item.path})"
            + (f"\n      {item.error}" if item.error else "")
            for item in results
        )
    print(text)  # noqa: T201 -- The CLI writes its report to stdout.
    return 0 if all(item.valid for item in results) else 1


class Flags(Protocol):
    """Parsed command-line flags."""

    package: str
    as_json: bool
    include_benchmarks: bool


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--package",
        default=__name__.rpartition(".validation.")[0],
        help="Import name of the package to validate (default: this one).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print the results as JSON.",
    )
    parser.add_argument(
        "--include-benchmarks",
        action="store_true",
        help="Also validate benchmark facts.json manifests.",
    )


class _Facts(TypedDict, total=False):
    """The part of a ``facts.json`` that marks it as a benchmark's."""

    benchmark: dict[str, PlainTree]


def _package_root(package: str) -> Path:
    """Return the directory holding ``package``."""
    spec = util.find_spec(package)
    if spec is None or spec.submodule_search_locations is None:
        raise ValueError(f"{package!r} is not an importable package")
    return Path(spec.submodule_search_locations[0])


def _validate_factory_module(
    kind: str,
    module_name: str,
    path: Path,
) -> list[PackageValidation]:
    """Build every zero-argument factory a module exports."""
    try:
        module = importlib.import_module(module_name)
    except Exception as error:  # noqa: BLE001 -- Any import error is a finding.
        return [_invalid(kind, module_name, path, error)]
    exported = from_plain(vars(module).get("__all__"), tuple[str, ...], default=None)
    names = exported or tuple(name for name in vars(module) if not name.startswith("_"))
    found: list[PackageValidation] = []
    for attr in names:
        factory: object = getattr(module, attr, None)
        if not callable(factory) or isinstance(factory, type):
            continue
        try:
            inspect.signature(factory).bind()
        except (TypeError, ValueError):
            continue
        name = f"{module_name}.{attr}"
        try:
            config: object = factory()
            if not isinstance(config, Makeable):
                continue
            config.make()
            if (
                kind.startswith("eval_config")
                and attr == "protocol"
                and isinstance(config, Evaluation.Config)
            ):
                EvaluationProtocolRunner.validate_controls(config)
        except Exception as error:  # noqa: BLE001 -- Any factory error is a finding.
            found.append(_invalid(kind, name, path, error))
            continue
        found.append(
            PackageValidation(
                kind=kind,
                name=name,
                path=str(path),
                status="active",
                valid=True,
            ),
        )
    return found


def _validate_benchmark(path: Path) -> PackageValidation:
    """Load a benchmark manifest and check its case lineage."""
    try:
        benchmark = load_benchmark(path)
        validate_case_lineage(path, benchmark)
    except Exception as error:  # noqa: BLE001 -- Any manifest error is a finding.
        return _invalid("benchmark", path.parent.name, path, error)
    return PackageValidation(
        kind="benchmark",
        name=benchmark.name,
        path=str(path),
        status=benchmark.status or "active",
        valid=True,
    )


def _invalid(kind: str, name: str, path: Path, error: Exception) -> PackageValidation:
    """Report ``error`` as the reason ``name`` is invalid."""
    return PackageValidation(
        kind=kind,
        name=name,
        path=str(path),
        status="invalid",
        valid=False,
        error=str(error),
    )


__all__ = [
    "PackageValidation",
    "main",
    "validate_configgle_factories",
    "validate_repository",
]
