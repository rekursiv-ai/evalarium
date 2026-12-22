from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from subprocess import CompletedProcess

import os
import subprocess
import sys

import pytest

from evalarium.experimental.gabriel.campaigns.core.adapters.priml import (
    NativeExperimentRef,
    build_native_command,
    validate_native_factory,
)
from evalarium.experimental.gabriel.campaigns.core.evidence.references import (
    FactoryReference,
)


def _ref(name: str = "pkg.mod:factory", *overrides: str) -> NativeExperimentRef:
    return NativeExperimentRef(
        factory=FactoryReference(owner="priml", name=name),
        overrides=overrides,
    )


def test_the_cli_factory_is_dotted() -> None:
    assert _ref("a.b:c.d").cli_factory() == "a.b.c.d"


def test_the_command_runs_the_launcher_with_overrides() -> None:
    assert build_native_command(Path("/py"), _ref("m:f", "a=1", "b=2")) == [
        "/py",
        "-m",
        "priml",
        "m.f",
        "--override",
        "a=1",
        "--override",
        "b=2",
    ]


@pytest.fixture
def source(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "mod.py").write_text("def factory(): ...\n")
    return tmp_path


def test_an_importable_factory_validates(source: Path) -> None:
    validate_native_factory(Path(sys.executable), _ref(), source=source)


@pytest.mark.parametrize("name", ["pkg.mod:absent", "pkg.absent:factory"])
def test_a_missing_factory_is_reported(source: Path, name: str) -> None:
    with pytest.raises(RuntimeError, match=rf"(?s)'{name}' is not importable: .*Error"):
        validate_native_factory(Path(sys.executable), _ref(name), source=source)


def test_a_missing_interpreter_is_reported(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"is not importable: .*No such file"):
        validate_native_factory(tmp_path / "python", _ref())


def test_without_a_source_the_interpreter_path_is_used() -> None:
    with pytest.raises(RuntimeError, match="No module named 'pkg'"):
        validate_native_factory(Path(sys.executable), _ref())


@dataclass(slots=True, kw_only=True)
class _Python:
    """A recording ``subprocess.run`` whose import always succeeds."""

    calls: list[tuple[list[str], dict[str, object]]] = field(
        default_factory=list[tuple[list[str], dict[str, object]]],
    )

    def __call__(self, command: list[str], **kwargs: object) -> CompletedProcess[str]:
        self.calls.append((command, kwargs))
        return CompletedProcess(command, 0, "", "")


@pytest.mark.parametrize(
    ("inherited", "suffix"),
    [(None, ""), (f"/a{os.pathsep}/b", f"{os.pathsep}/a{os.pathsep}/b")],
)
def test_the_source_leads_the_inherited_import_path(
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
    inherited: str | None,
    suffix: str,
) -> None:
    if inherited is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", inherited)
    python = _Python()
    monkeypatch.setattr(subprocess, "run", python)

    validate_native_factory(Path("/py"), _ref(), source=source)

    code = (
        "import importlib; factory = importlib.import_module('pkg.mod'); "
        "getattr(factory, 'factory')"
    )
    assert python.calls == [
        (
            ["/py", "-c", code],
            {
                "cwd": source.resolve(),
                "env": {**os.environ, "PYTHONPATH": f"{source.resolve()}{suffix}"},
                "check": False,
                "capture_output": True,
                "text": True,
            },
        ),
    ]


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
