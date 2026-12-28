"""Git inspection and capability checks for native checkouts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import subprocess


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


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


def checkout_revision(repository: Path) -> str | None:
    """Return ``HEAD`` for a git checkout, or ``None`` when it cannot be read.

    Args:
      repository: The local checkout.

    Returns:
      revision: The resolved commit, or ``None`` when git cannot read it.

    """
    try:
        return git_output(repository, "rev-parse", "HEAD").decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def require_capabilities(
    provided: Iterable[str],
    required: Iterable[str],
    *,
    owner: str,
) -> None:
    """Fail when required native capabilities are unavailable.

    Capability names are versioned contracts owned by the native repository.
    The exact checkout revision remains the authoritative implementation
    identity; branch names are only explanatory metadata.

    Args:
      provided: The capabilities the runtime declares.
      required: The capabilities the caller needs.
      owner: The runtime's owner, for the error.

    Raises:
      RuntimeError: Naming each required capability not provided.

    """
    missing = sorted(set(required) - set(provided))
    if missing:
        raise RuntimeError(
            f"{owner} runtime is missing required capabilities: {', '.join(missing)}",
        )


__all__ = ["checkout_revision", "git_output", "require_capabilities"]
