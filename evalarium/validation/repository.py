"""Validate repository-owned Configgle factories and benchmark manifests."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import argparse
import importlib
import json

from configgle import Makeable

from evalarium.benchmarks.core import load_benchmark
from evalarium.benchmarks.core.definitions import validate_case_lineage
from evalarium.evals.core import EvaluationProtocolRunner


@dataclass(frozen=True, slots=True)
class PackageValidation:
    """Validation result for one Configgle factory or benchmark manifest."""

    kind: str
    name: str
    path: str
    status: str
    valid: bool
    error: str | None = None


def _package_root(root: Path) -> Path:
    root = root.expanduser().resolve()
    return root / "evalarium" if (root / "evalarium" / "campaigns").is_dir() else root


def validate_repository(root: Path) -> tuple[PackageValidation, ...]:
    """Validate Configgle factories and plain-data benchmark manifests."""
    root = root.expanduser().resolve()
    pkg_root = _package_root(root)
    results: list[PackageValidation] = list(validate_configgle_factories(root))
    for base in (pkg_root / "benchmarks", pkg_root / "experimental" / "benchmarks"):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("facts.json")):
            if "_archive" in path.parts:
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(raw, dict) and isinstance(raw.get("benchmark"), dict):
                results.append(_validate_benchmark(path))
    return tuple(results)


def validate_configgle_factories(root: Path) -> tuple[PackageValidation, ...]:
    """Discover and validate zero-arg Configgle factories without execution."""
    root = root.expanduser().resolve()
    pkg_root = _package_root(root)
    module_prefix = "evalarium." if pkg_root.name == "evalarium" else ""
    results: list[PackageValidation] = []
    patterns = (
        (
            "campaign_config",
            (pkg_root / "campaigns" / "instances").glob("*/campaign.py"),
        ),
        (
            "campaign_config",
            (pkg_root / "experimental" / "campaigns").glob("*/campaign.py"),
        ),
        ("eval_config", (pkg_root / "evals").glob("*/experiments.py")),
        ("eval_config", (pkg_root / "experimental" / "evals").glob("*/experiments.py")),
        (
            "eval_config_wip",
            (pkg_root / "experimental" / "evals" / "_in_progress").glob(
                "*/experiments.py",
            ),
        ),
        ("benchmark_config", (pkg_root / "benchmarks").rglob("configs.py")),
        (
            "benchmark_config",
            (pkg_root / "experimental" / "benchmarks").rglob("configs.py"),
        ),
    )
    for kind, paths in patterns:
        for path in sorted(paths):
            if "_archive" in path.parts or path.parent.name == "core":
                continue
            rel = path.relative_to(pkg_root).with_suffix("")
            module_name = f"{module_prefix}{'.'.join(rel.parts)}"
            results.extend(_validate_factory_module(kind, module_name, path))
    return tuple(results)


def _validate_factory_module(
    kind: str,
    module_name: str,
    path: Path,
) -> list[PackageValidation]:
    try:
        module = importlib.import_module(module_name)
    except Exception as error:  # noqa: BLE001 -- report any import error
        return [
            PackageValidation(
                kind,
                module_name,
                str(path),
                "invalid",
                False,
                str(error),
            ),
        ]
    exported = getattr(module, "__all__", None) or [
        name for name in vars(module) if not name.startswith("_")
    ]
    found: list[PackageValidation] = []
    for attr in exported:
        fn: Any = getattr(module, attr, None)
        if not callable(fn) or isinstance(fn, type):
            continue
        try:
            cfg = fn()
        except TypeError:
            continue
        except Exception as error:  # noqa: BLE001 -- report factory errors
            found.append(
                PackageValidation(
                    kind,
                    f"{module_name}.{attr}",
                    str(path),
                    "invalid",
                    False,
                    str(error),
                ),
            )
            continue
        if not isinstance(cfg, Makeable):
            continue
        try:
            cfg.make()
            if kind.startswith("eval_config") and attr == "protocol":
                EvaluationProtocolRunner.validate_controls(cfg)
            found.append(
                PackageValidation(
                    kind,
                    f"{module_name}.{attr}",
                    str(path),
                    "active",
                    True,
                ),
            )
        except Exception as error:  # noqa: BLE001 -- report factory errors
            found.append(
                PackageValidation(
                    kind,
                    f"{module_name}.{attr}",
                    str(path),
                    "invalid",
                    False,
                    str(error),
                ),
            )
    return found


def _validate_benchmark(path: Path) -> PackageValidation:
    try:
        benchmark = load_benchmark(path)
        validate_case_lineage(path, benchmark)
        return PackageValidation(
            "benchmark",
            benchmark.name,
            str(path),
            benchmark.status or "active",
            True,
        )
    except Exception as error:  # noqa: BLE001 -- report manifest errors
        return PackageValidation(
            "benchmark",
            path.parent.name,
            str(path),
            "invalid",
            False,
            str(error),
        )


def main(argv: list[str] | None = None) -> int:
    """Run repository validation from the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--factories-only", action="store_true")
    parser.add_argument("--include-legacy", action="store_true")
    args = parser.parse_args(argv)
    factories = validate_configgle_factories(args.root)
    results = (
        factories
        if (args.factories_only or not args.include_legacy)
        else (*factories, *validate_repository(args.root))
    )
    if args.as_json:
        print(json.dumps([asdict(item) for item in results], indent=2, sort_keys=True))  # noqa: T201
    else:
        for item in results:
            marker = "OK" if item.valid else "ERROR"
            print(
                f"{marker:5} {item.status:10} {item.kind:16} {item.name} ({item.path})",
            )
            if item.error:
                print(f"      {item.error}")  # noqa: T201
    return 0 if all(item.valid for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
