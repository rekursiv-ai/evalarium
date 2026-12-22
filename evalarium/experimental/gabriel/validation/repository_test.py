from __future__ import annotations

from pathlib import Path

import json
import uuid

import pytest

from evalarium.experimental.gabriel.validation.repository import (
    PackageValidation,
    main,
    validate_configgle_factories,
    validate_repository,
)


_GOOD = """
from configgle import Fig


class Thing:
    class Config(Fig["Thing"]):
        fail: bool = False
        '''Whether building fails.'''

    def __init__(self, config: Config) -> None:
        if config.fail:
            raise ValueError("cannot build")


def good():
    return Thing.Config()
"""

_FACTORIES = (
    _GOOD
    + """

def unbuildable():
    config = Thing.Config()
    config.fail = True
    return config


def broken():
    raise TypeError("bad factory")


def needs(value):
    return value


def plain():
    return 1


def unlisted():
    return Thing.Config()


Config = Thing.Config


__all__ = [
    "Config",
    "Thing",
    "broken",
    "good",
    "missing",
    "needs",
    "plain",
    "unbuildable",
]
"""
)

_PROTOCOL = """
from evalarium.experimental.gabriel.evals.core import EvalComponent, Evaluation
from evalarium.experimental.gabriel.evals.core.config.treatments import TreatmentSpec


def protocol():
    config = Evaluation.Config()
    config.name = "e"
    config.objective = "o"
    component = EvalComponent.Config()
    component.kind = "benchmark"
    component.name = "c"
    config.components["c"] = component
    for name in ("a", "b"):
        arm = TreatmentSpec.Config()
        arm.name = name
        arm.description = name
        config.treatments.append(arm)
    config.controls["{control}"] = 1
    return config


_hidden = protocol
"""

_BENCHMARK = {"schema": "rekursiv.benchmark.v1", "name": "b", "objective": "o"}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, Path]:
    """Make an importable package laid out like evalarium, under a fresh name."""
    name = f"pkg_{uuid.uuid4().hex}"
    root = tmp_path / name
    _write(root / "__init__.py", "")
    monkeypatch.syspath_prepend(str(tmp_path))
    return name, root


def _module(root: Path, relative: str, text: str) -> None:
    path = root / relative
    for parent in path.relative_to(root).parents:
        _write(root / parent / "__init__.py", "")
    _write(path, text)


def _results(
    results: tuple[PackageValidation, ...],
    root: Path,
) -> dict[str, tuple[str, str, str]]:
    return {
        item.name.split(".", 1)[1]: (
            item.kind,
            item.error or item.status,
            Path(item.path).relative_to(root).as_posix(),
        )
        for item in results
    }


def test_factories_are_built_and_reported(package: tuple[str, Path]) -> None:
    name, root = package
    campaign = "campaigns/instances/a/campaign.py"
    _module(root, campaign, _FACTORIES)
    _module(root, "campaigns/instances/b/campaign.py", "raise ImportError('nope')")
    _module(root, "evals/e/experiments.py", _PROTOCOL.replace("{control}", "c"))
    _module(root, "experimental/evals/v/experiments.py", _GOOD)
    _module(
        root,
        "experimental/evals/_in_progress/w/experiments.py",
        "from evalarium.experimental.gabriel.evals.core import Evaluation\n\n\n"
        "def protocol():\n    return Evaluation.Config()\n",
    )
    _module(root, "experimental/campaigns/x/campaign.py", _GOOD)
    _module(root, "benchmarks/x/configs.py", _GOOD)
    _module(root, "benchmarks/core/configs.py", "raise ImportError('core')")
    _module(root, "benchmarks/_archive/y/configs.py", "raise ImportError('old')")
    _module(root, "experimental/benchmarks/z/configs.py", _GOOD)

    results = validate_configgle_factories(name)

    assert _results(results, root) == {
        "campaigns.instances.a.campaign.good": ("campaign_config", "active", campaign),
        "campaigns.instances.a.campaign.unbuildable": (
            "campaign_config",
            "cannot build",
            campaign,
        ),
        "campaigns.instances.a.campaign.broken": (
            "campaign_config",
            "bad factory",
            campaign,
        ),
        "campaigns.instances.b.campaign": (
            "campaign_config",
            "nope",
            "campaigns/instances/b/campaign.py",
        ),
        "experimental.campaigns.x.campaign.good": (
            "campaign_config",
            "active",
            "experimental/campaigns/x/campaign.py",
        ),
        "evals.e.experiments.protocol": (
            "eval_config",
            "active",
            "evals/e/experiments.py",
        ),
        "experimental.evals.v.experiments.good": (
            "eval_config",
            "active",
            "experimental/evals/v/experiments.py",
        ),
        "experimental.evals._in_progress.w.experiments.protocol": (
            "eval_config_wip",
            "eval name and objective must not be empty",
            "experimental/evals/_in_progress/w/experiments.py",
        ),
        "benchmarks.x.configs.good": (
            "benchmark_config",
            "active",
            "benchmarks/x/configs.py",
        ),
        "experimental.benchmarks.z.configs.good": (
            "benchmark_config",
            "active",
            "experimental/benchmarks/z/configs.py",
        ),
    }
    assert {item.valid for item in results if item.status == "active"} == {True}
    assert {item.valid for item in results if item.status == "invalid"} == {False}


def test_only_a_protocol_has_its_arm_controls_checked(
    package: tuple[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name, root = package
    protocol = _PROTOCOL.replace("{control}", "c") + "\n\nunchecked = protocol\n"
    _module(root, "evals/e/experiments.py", protocol)
    _module(root, "evals/f/experiments.py", _GOOD)
    checked: list[str] = []

    def validate_controls(config: object) -> None:
        checked.append(type(config).__qualname__)
        raise ValueError("arms differ")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.validation.repository.EvaluationProtocolRunner.validate_controls",
        validate_controls,
    )

    results = validate_configgle_factories(name)

    assert checked == ["Evaluation.Config"]
    assert _results(results, root) == {
        "evals.e.experiments.protocol": (
            "eval_config",
            "arms differ",
            "evals/e/experiments.py",
        ),
        "evals.e.experiments.unchecked": (
            "eval_config",
            "active",
            "evals/e/experiments.py",
        ),
        "evals.f.experiments.good": ("eval_config", "active", "evals/f/experiments.py"),
    }


def test_benchmark_manifests_are_loaded(package: tuple[str, Path]) -> None:
    name, root = package
    _write(root / "benchmarks/ok/facts.json", json.dumps({"benchmark": _BENCHMARK}))
    _write(root / "benchmarks/bad/facts.json", json.dumps({"benchmark": {"x": 1}}))
    _write(root / "benchmarks/broken/facts.json", "{not json")
    _write(root / "benchmarks/list/facts.json", json.dumps(["benchmark"]))
    _write(root / "benchmarks/other/facts.json", json.dumps({"files": {}}))
    _write(root / "benchmarks/_archive/old/facts.json", "{}")
    _write(
        root / "experimental/benchmarks/_archive/facts.json",
        json.dumps({"benchmark": _BENCHMARK}),
    )
    _write(
        root / "experimental/benchmarks/e/facts.json",
        json.dumps({"benchmark": {**_BENCHMARK, "name": "e"}}),
    )

    results = validate_repository(name)

    assert [
        (
            item.kind,
            item.name,
            Path(item.path).relative_to(root).as_posix(),
            item.status,
            item.valid,
        )
        for item in results
    ] == [
        ("benchmark", "bad", "benchmarks/bad/facts.json", "invalid", False),
        ("benchmark", "b", "benchmarks/ok/facts.json", "active", True),
        ("benchmark", "e", "experimental/benchmarks/e/facts.json", "active", True),
    ]
    assert results[0].error


def test_a_benchmark_has_its_case_lineage_checked(
    package: tuple[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name, root = package
    manifest = root / "benchmarks/ok/facts.json"
    _write(manifest, json.dumps({"benchmark": _BENCHMARK}))
    checked: list[Path] = []

    def validate_case_lineage(path: Path, benchmark: object) -> None:
        del benchmark
        checked.append(path)
        raise ValueError("orphan case")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.validation.repository.validate_case_lineage",
        validate_case_lineage,
    )

    assert validate_repository(name) == (
        PackageValidation(
            kind="benchmark",
            name="ok",
            path=str(manifest),
            status="invalid",
            valid=False,
            error="orphan case",
        ),
    )
    assert checked == [manifest]


def test_a_missing_package_is_rejected() -> None:
    with pytest.raises(ValueError, match="'absent_pkg_x' is not an importable package"):
        validate_repository("absent_pkg_x")


def test_the_cli_reports_and_fails_on_an_invalid_factory(
    package: tuple[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    name, root = package
    for leaf in ("b", "c"):
        _module(
            root,
            f"campaigns/instances/{leaf}/campaign.py",
            "raise ImportError('nope')",
        )
    _write(root / "benchmarks/ok/facts.json", json.dumps({"benchmark": _BENCHMARK}))

    assert main(["--package", name]) == 1

    assert capsys.readouterr().out == "".join(
        f"ERROR invalid    campaign_config  {name}.campaigns.instances.{leaf}.campaign"
        f" ({root}/campaigns/instances/{leaf}/campaign.py)\n      nope\n"
        for leaf in ("b", "c")
    )


def test_the_cli_writes_json_and_can_include_benchmarks(
    package: tuple[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    name, root = package
    manifest = root / "benchmarks/ok/facts.json"
    _write(manifest, json.dumps({"benchmark": _BENCHMARK}))

    assert main(["--package", name, "--json", "--include-benchmarks"]) == 0

    assert capsys.readouterr().out == (
        "[\n"
        "  {\n"
        '    "error": "",\n'
        '    "kind": "benchmark",\n'
        '    "name": "b",\n'
        f'    "path": "{manifest}",\n'
        '    "status": "active",\n'
        '    "valid": true\n'
        "  }\n"
        "]\n"
    )


def test_the_cli_help_shows_the_module_examples(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])

    assert (
        "  python -m evalarium.experimental.gabriel.validation --json --include-benchmarks\n"
        in capsys.readouterr().out
    )


def test_the_cli_defaults_to_this_package(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[str] = []

    def factories(package: str) -> tuple[PackageValidation, ...]:
        seen.append(package)
        return (
            PackageValidation(
                kind="k",
                name="n",
                path="p",
                status="active",
                valid=True,
            ),
        )

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.validation.repository.validate_configgle_factories",
        factories,
    )

    assert main([]) == 0

    assert seen == ["evalarium.experimental.gabriel"]
    assert capsys.readouterr().out == "OK    active     k                n (p)\n"


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
