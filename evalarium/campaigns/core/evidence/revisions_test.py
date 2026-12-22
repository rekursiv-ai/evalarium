from __future__ import annotations

from typing import TYPE_CHECKING

import hashlib
import subprocess

import pytest

from evalarium.campaigns.core.evidence.revisions import git_revision, git_state


if TYPE_CHECKING:
    from pathlib import Path


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        [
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

    expected = hashlib.sha256(b".gitignore\0ignored\n\0a.txt\0a\0").hexdigest()
    assert state == {
        "commit": _git(checkout, "rev-parse", "HEAD"),
        "dirty": False,
        "status": [],
        "worktree_sha256": expected,
        "file_count": 2,
    }


def test_untracked_and_deleted_files_change_the_state(checkout: Path) -> None:
    clean = git_state(checkout)
    (checkout / "new.txt").write_text("n")
    (checkout / "ignored").write_text("skip")
    (checkout / "a.txt").unlink()

    state = git_state(checkout)

    assert clean is not None
    assert state is not None
    assert state["dirty"]
    assert sorted(state["status"]) == [" D a.txt", "?? new.txt"]
    assert state["file_count"] == 2
    assert state["worktree_sha256"] != clean["worktree_sha256"]
