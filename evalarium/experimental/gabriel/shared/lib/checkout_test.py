"""Tests for Evalarium source checkout detection."""

from pathlib import Path

import pytest

from evalarium.experimental.gabriel.shared.lib.checkout import (
    is_evalarium_checkout_path,
)


@pytest.mark.parametrize("prefix", [(), ("loop",)], ids=["standalone", "monorepo"])
def test_evalarium_checkout_paths(tmp_path: Path, prefix: tuple[str, ...]) -> None:
    repo = tmp_path / "repo"
    package = repo.joinpath(*prefix, "evalarium")
    module = package / "nested" / "assets.py"
    module.parent.mkdir(parents=True)
    module.touch()
    (repo / "pyproject.toml").touch()
    (package / "pyproject.toml").touch()
    alias = tmp_path / "alias"
    alias.symlink_to(repo, target_is_directory=True)

    assert is_evalarium_checkout_path(repo, module=module)
    assert is_evalarium_checkout_path(alias / "data", module=module)
    assert not is_evalarium_checkout_path(tmp_path / "cache", module=module)


def test_evalarium_checkout_requires_the_module_to_be_in_the_package(
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "evalarium").mkdir()
    module = tmp_path / "assets.py"
    module.touch()

    assert not is_evalarium_checkout_path(tmp_path / "data", module=module)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
