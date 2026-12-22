"""Source and artifact revision identity."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, TypedDict

import hashlib
import subprocess


if TYPE_CHECKING:
    from pathlib import Path


class GitState(TypedDict):
    """A checkout's commit and a digest of every file it would commit."""

    commit: str | None
    dirty: bool
    status: list[str]
    worktree_sha256: str
    file_count: int


def git_revision(path: Path) -> str | None:
    """Return a checkout's HEAD commit.

    Args:
      path: Any path inside the checkout.

    Returns:
      commit: The commit, or ``None`` outside a Git checkout.

    """
    try:
        return git_output(path, "rev-parse", "HEAD").decode().strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state(path: Path) -> GitState | None:
    """Describe a checkout, including uncommitted tracked and untracked content.

    Args:
      path: The checkout's root.

    Returns:
      state: Its commit, status lines, and a digest over the name and content
        of every tracked or untracked, unignored file; ``None`` outside a Git
        checkout.

    """
    root = path.expanduser().resolve()
    try:
        head = git_output(root, "rev-parse", "HEAD").decode().strip()
        status = git_output(
            root,
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ).decode()
        names = git_output(
            root,
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ).split(b"\0")
        digest = hashlib.sha256()
        file_count = 0
        for name in sorted(item for item in names if item):
            candidate = root / name.decode("utf-8", errors="surrogateescape")
            if not candidate.is_file():
                continue
            digest.update(name + b"\0")
            with candidate.open("rb") as stream:
                for chunk in iter(partial(stream.read, 1 << 20), b""):
                    digest.update(chunk)
            digest.update(b"\0")
            file_count += 1
    except (OSError, UnicodeError, subprocess.CalledProcessError):
        return None
    return {
        "commit": head or None,
        "dirty": bool(status),
        "status": status.splitlines(),
        "worktree_sha256": digest.hexdigest(),
        "file_count": file_count,
    }


def git_output(root: Path, *args: str) -> bytes:
    """Return the output of one ``git`` command run in a checkout.

    Args:
      root: The checkout.
      *args: The git subcommand and its arguments.

    Returns:
      stdout: What the command printed.

    Raises:
      OSError: If git cannot run.
      subprocess.CalledProcessError: If the command fails.

    """
    return subprocess.run(  # noqa: S603 -- Callers pass fixed git subcommands.
        ["git", "-C", str(root), *args],  # noqa: S607 -- Git is found on PATH.
        check=True,
        capture_output=True,
    ).stdout


__all__ = ["GitState", "git_output", "git_revision", "git_state"]
