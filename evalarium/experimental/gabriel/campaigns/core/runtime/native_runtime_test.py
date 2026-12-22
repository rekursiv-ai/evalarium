from __future__ import annotations

from pathlib import Path

import hashlib
import sys

import pytest

from evalarium.experimental.gabriel.campaigns.core.config.runtime import (
    NativeRuntimeTarget,
)
from evalarium.experimental.gabriel.campaigns.core.evidence.revisions import git_output
from evalarium.experimental.gabriel.campaigns.core.runtime.native_runtime import (
    require_capabilities,
    validate_native_runtime,
    validate_native_runtimes,
)


def _git(root: Path, *args: str) -> str:
    return (
        git_output(root, "-c", "user.name=t", "-c", "user.email=t@t", *args)
        .decode()
        .strip()
    )


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("")
    (root / ".gitignore").write_text("__pycache__/\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


def _target(checkout: Path, **fields: object) -> NativeRuntimeTarget:
    config = NativeRuntimeTarget.Config()
    config.owner = "priml"
    config.repository = checkout
    config.revision = _git(checkout, "rev-parse", "HEAD")
    config.python = Path(sys.executable)
    for name, value in fields.items():
        setattr(config, name, value)
    return config.make()


def test_a_clean_pinned_checkout_passes(
    checkout: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (checkout / "pkg" / "__pycache__").mkdir()
    (checkout / "pkg" / "__pycache__" / "ignored.pyc").write_bytes(b"")
    for folder, module, body in (
        ("source", "declared", ""),
        ("inherited", "inherited", ""),
        ("caller", "pkg", "raise ImportError('shadowed')"),
    ):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"{module}.py").write_text(body)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "inherited"))
    monkeypatch.chdir(tmp_path / "caller")

    validate_native_runtime(
        _target(
            checkout,
            imports=("pkg", "declared", "inherited"),
            source_paths=(tmp_path / "source",),
        ),
    )
    validate_native_runtimes(
        {"priml": _target(checkout, executable=Path(sys.executable))},
    )


def test_a_missing_checkout_is_reported(tmp_path: Path) -> None:
    config = NativeRuntimeTarget.Config()
    config.owner = "priml"
    config.repository = tmp_path / "absent"
    config.revision = "r"
    config.python = Path(sys.executable)

    with pytest.raises(FileNotFoundError, match="repository does not exist"):
        validate_native_runtime(config.make())


def test_a_folder_outside_git_cannot_be_inspected(tmp_path: Path) -> None:
    config = NativeRuntimeTarget.Config()
    config.owner = "priml"
    config.repository = tmp_path
    config.revision = "r"
    config.python = Path(sys.executable)

    with pytest.raises(RuntimeError, match="could not inspect priml runtime"):
        validate_native_runtime(config.make())


def test_another_revision_is_refused(checkout: Path) -> None:
    with pytest.raises(RuntimeError, match="priml revision mismatch"):
        validate_native_runtime(_target(checkout, revision="0" * 40))


def test_untracked_files_need_an_allowed_prefix(checkout: Path) -> None:
    (checkout / "outputs").mkdir()
    (checkout / "outputs" / "a").write_text("a")
    (checkout / "stray").write_text("s")

    with pytest.raises(RuntimeError, match=r"untracked files: stray$"):
        validate_native_runtime(
            _target(checkout, allowed_untracked_prefixes=("outputs/",)),
        )
    (checkout / "cacheX").write_text("c")
    validate_native_runtime(
        _target(checkout, allowed_untracked_prefixes=("outputs/", "stray", "cacheX/")),
    )


def test_tracked_changes_need_an_approved_patch(checkout: Path) -> None:
    (checkout / "blob").write_bytes(b"\0a")
    _git(checkout, "add", "blob")
    _git(checkout, "commit", "-q", "-m", "blob")
    (checkout / "blob").write_bytes(b"\0b")
    _git(checkout, "add", "blob")
    (checkout / "pkg" / "__init__.py").write_text("x = 1\n")
    patch = git_output(checkout, "diff", "--binary", "HEAD")
    digest = hashlib.sha256(patch).hexdigest()

    with pytest.raises(RuntimeError, match="has unapproved changes"):
        validate_native_runtime(_target(checkout))
    with pytest.raises(RuntimeError, match="needs approved_dirty_patch_sha256"):
        validate_native_runtime(_target(checkout, allow_dirty=True))
    with pytest.raises(RuntimeError, match="dirty patch mismatch"):
        validate_native_runtime(
            _target(checkout, allow_dirty=True, approved_dirty_patch_sha256="0" * 64),
        )
    validate_native_runtime(
        _target(checkout, allow_dirty=True, approved_dirty_patch_sha256=digest),
    )


@pytest.mark.parametrize("field", ["executable", "python"])
def test_entrypoints_must_exist(checkout: Path, field: str) -> None:
    with pytest.raises(FileNotFoundError, match=f"priml {field} does not exist"):
        validate_native_runtime(_target(checkout, **{field: checkout / "absent"}))


def test_imports_need_a_python(checkout: Path) -> None:
    target = _target(
        checkout,
        python=None,
        executable=Path(sys.executable),
        imports=("json",),
    )

    with pytest.raises(ValueError, match="imports require a python entrypoint"):
        validate_native_runtime(target)


def test_a_failing_import_reports_the_interpreter_error(checkout: Path) -> None:
    with pytest.raises(RuntimeError, match="capability check failed") as raised:
        validate_native_runtime(_target(checkout, imports=("absent_mod",)))

    assert str(raised.value).endswith(
        "ModuleNotFoundError: No module named 'absent_mod'",
    )


def test_an_unrunnable_python_is_reported(checkout: Path) -> None:
    (checkout / "python").write_text("")
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-q", "-m", "python")

    with pytest.raises(
        RuntimeError,
        match=r"(?s)capability check failed: .*Permission",
    ):
        validate_native_runtime(
            _target(checkout, python=checkout / "python", imports=("json",)),
        )


def test_every_runtime_failure_is_named(checkout: Path) -> None:
    with pytest.raises(RuntimeError, match="native runtime 'bad' is invalid"):
        validate_native_runtimes({"bad": _target(checkout, revision="x")})


def test_missing_capabilities_are_listed() -> None:
    require_capabilities(("a", "b"), ["a"], owner="KnowOp")
    with pytest.raises(RuntimeError, match=r"KnowOp runtime is missing .*: c, d"):
        require_capabilities({"a"}, ("d", "a", "c"), owner="KnowOp")


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
