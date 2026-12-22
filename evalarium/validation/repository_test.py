from __future__ import annotations

from typing import TYPE_CHECKING

import json
import uuid

from treekle import PlainTree, json_loads

import pytest

from evalarium.validation.repository import (
    PackageValidation,
    main,
    validate_configgle_factories,
    validate_repository,
)


if TYPE_CHECKING:
    from pathlib import Path


_FACTORIES = """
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


__all__ = ["Thing", "broken", "good", "missing", "needs", "plain", "unbuildable"]
"""

_PROTOCOL = """
from evalarium.evals.core import EvalComponent, Evaluation
from evalarium.evals.core.config.treatments import TreatmentSpec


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


def _results(results: tuple[PackageValidation, ...]) -> dict[str, tuple[str, str]]:
    return {
        item.name.split(".", 1)[1]: (item.kind, item.error or item.status)
        for item in results
    }


def test_factories_are_built_and_reported(package: tuple[str, Path]) -> None:
    name, root = package
    _module(root, "campaigns/instances/a/campaign.py", _FACTORIES)
    _module(root, "campaigns/instances/b/campaign.py", "raise ImportError('nope')")
    _module(root, "evals/e/experiments.py", _PROTOCOL.replace("{control}", "c"))
    _module(
        root,
        "experimental/evals/_in_progress/w/experiments.py",
        "from evalarium.evals.core import Evaluation\n\n\n"
        "def protocol():\n    return Evaluation.Config()\n",
    )
    _module(root, "experimental/campaigns/x/campaign.py", "")
    _module(root, "benchmarks/x/configs.py", "def good():\n    return 1\n")
    _module(root, "benchmarks/core/configs.py", "raise ImportError('core')")
    _module(root, "benchmarks/_archive/y/configs.py", "raise ImportError('old')")
    _module(root, "experimental/benchmarks/z/configs.py", "")

    results = validate_configgle_factories(name)

    assert _results(results) == {
        "campaigns.instances.a.campaign.good": ("campaign_config", "active"),
        "campaigns.instances.a.campaign.unbuildable": (
            "campaign_config",
            "cannot build",
        ),
        "campaigns.instances.a.campaign.broken": ("campaign_config", "bad factory"),
        "campaigns.instances.b.campaign": ("campaign_config", "nope"),
        "evals.e.experiments.protocol": ("eval_config", "active"),
        "experimental.evals._in_progress.w.experiments.protocol": (
            "eval_config_wip",
            "eval name and objective must not be empty",
        ),
    }
    assert {item.valid for item in results if item.status == "active"} == {True}
    assert {item.valid for item in results if item.status == "invalid"} == {False}


def test_a_protocol_has_its_arm_controls_checked(
    package: tuple[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name, root = package
    _module(root, "evals/e/experiments.py", _PROTOCOL.replace("{control}", "c"))
    checked: list[str] = []

    def validate_controls(config: object) -> None:
        checked.append(type(config).__qualname__)
        raise ValueError("arms differ")

    monkeypatch.setattr(
        "evalarium.validation.repository.EvaluationProtocolRunner.validate_controls",
        validate_controls,
    )

    (result,) = validate_configgle_factories(name)

    assert checked == ["Evaluation.Config"]
    assert (result.valid, result.error) == (False, "arms differ")


def test_benchmark_manifests_are_loaded(package: tuple[str, Path]) -> None:
    name, root = package
    _write(root / "benchmarks/ok/facts.json", json.dumps({"benchmark": _BENCHMARK}))
    _write(root / "benchmarks/bad/facts.json", json.dumps({"benchmark": {"x": 1}}))
    _write(root / "benchmarks/other/facts.json", json.dumps({"files": {}}))
    _write(root / "benchmarks/text/facts.json", "{not json")
    _write(root / "benchmarks/_archive/old/facts.json", "{}")
    _write(
        root / "experimental/benchmarks/_archive/facts.json",
        json.dumps({"benchmark": _BENCHMARK}),
    )

    results = validate_repository(name)

    assert [(item.kind, item.name, item.status, item.valid) for item in results] == [
        ("benchmark", "bad", "invalid", False),
        ("benchmark", "b", "active", True),
    ]
    assert results[0].error


def test_a_missing_package_is_rejected() -> None:
    with pytest.raises(ValueError, match="'absent_pkg_x' is not an importable package"):
        validate_repository("absent_pkg_x")


def test_the_cli_reports_and_fails_on_an_invalid_factory(
    package: tuple[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    name, root = package
    _module(root, "campaigns/instances/b/campaign.py", "raise ImportError('nope')")

    assert main(["--package", name]) == 1

    out = capsys.readouterr().out
    assert out.startswith("ERROR invalid    campaign_config  ")
    assert out.endswith("\n      nope\n")


def test_the_cli_writes_json_and_can_include_benchmarks(
    package: tuple[str, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    name, root = package
    _write(root / "benchmarks/ok/facts.json", json.dumps({"benchmark": _BENCHMARK}))

    assert main(["--package", name, "--json", "--include-benchmarks"]) == 0

    (item,) = json_loads(capsys.readouterr().out, list[dict[str, PlainTree]])
    assert (item["name"], item["valid"], item["error"]) == ("b", True, None)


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
        "evalarium.validation.repository.validate_configgle_factories",
        factories,
    )

    assert main([]) == 0

    assert seen == ["evalarium"]
    assert capsys.readouterr().out == "OK    active     k                n (p)\n"


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
