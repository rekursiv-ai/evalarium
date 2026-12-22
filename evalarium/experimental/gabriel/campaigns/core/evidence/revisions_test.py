from __future__ import annotations

from typing import TYPE_CHECKING

import hashlib
import os
import subprocess

import pytest

from evalarium.experimental.gabriel.campaigns.core.evidence.revisions import (
    git_revision,
    git_state,
)


if TYPE_CHECKING:
    from pathlib import Path


def _git(root: Path, *args: str) -> str:
    return subprocess.run(  # noqa: S603 -- Tests pass fixed git subcommands.
        [  # noqa: S607 -- Git is found on PATH.
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _worktree_sha256(*files: tuple[bytes, bytes]) -> str:
    digest = hashlib.sha256()
    for name, content in files:
        digest.update(
            name + b"\0" + hashlib.sha256(content).hexdigest().encode() + b"\0",
        )
    return digest.hexdigest()


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "a.txt").write_text("a")
    (root / ".gitignore").write_text("ignored\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


def test_git_revision_is_head(checkout: Path) -> None:
    assert git_revision(checkout) == _git(checkout, "rev-parse", "HEAD")


def test_outside_a_checkout_there_is_no_revision(tmp_path: Path) -> None:
    assert git_revision(tmp_path / "absent") is None
    assert git_state(tmp_path / "absent") is None


def test_a_clean_checkout_digests_its_files(checkout: Path) -> None:
    state = git_state(checkout)

    assert state == {
        "commit": _git(checkout, "rev-parse", "HEAD"),
        "dirty": False,
        "status": [],
        "worktree_sha256": _worktree_sha256(
            (b".gitignore", b"ignored\n"),
            (b"a.txt", b"a"),
        ),
        "file_count": 2,
    }


def test_untracked_and_deleted_files_change_the_state(checkout: Path) -> None:
    clean = git_state(checkout)
    (checkout / "sub").mkdir()
    (checkout / "sub" / "new.txt").write_text("n")
    (checkout / "ignored").write_text("skip")
    (checkout / "a.txt").unlink()

    state = git_state(checkout)

    assert clean is not None
    assert state is not None
    assert state["dirty"]
    assert sorted(state["status"]) == [" D a.txt", "?? sub/new.txt"]
    assert state["file_count"] == 2
    assert state["worktree_sha256"] != clean["worktree_sha256"]


def test_a_file_name_that_is_not_utf8_is_digested(checkout: Path) -> None:
    (checkout / os.fsdecode(b"\xff")).write_bytes(b"x")

    state = git_state(checkout)

    expected = _worktree_sha256(
        (b".gitignore", b"ignored\n"),
        (b"a.txt", b"a"),
        (b"\xff", b"x"),
    )
    assert state is not None
    assert (state["worktree_sha256"], state["file_count"]) == (expected, 3)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
