"""Deterministic descriptions and copies of campaign artifacts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import shutil

from evalarium.experimental.gabriel.benchmarks.core.acquisition.cache import sha256


if TYPE_CHECKING:
    from pathlib import Path

    from treekle import PlainTree


def describe(path: Path, *, root: Path) -> dict[str, PlainTree]:
    """Describe a file or directory with content hashes and relative paths.

    Args:
      path: The artifact.
      root: The directory paths are given relative to, when under it.

    Returns:
      description: A file's digest and size, a directory's files, or that the
        path is missing.

    """
    resolved = path.expanduser().resolve()
    relative = (
        str(resolved.relative_to(root.resolve()))
        if resolved.is_relative_to(root.resolve())
        else str(resolved)
    )
    if resolved.is_file():
        return {
            "path": relative,
            "kind": "file",
            "sha256": sha256(resolved),
            "bytes": resolved.stat().st_size,
        }
    if resolved.is_dir():
        files: list[PlainTree] = [
            describe(child, root=root)
            for child in sorted(resolved.rglob("*"))
            if child.is_file()
        ]
        return {"path": relative, "kind": "directory", "files": files}
    return {"path": relative, "kind": "missing"}


def copy_if_exists(source: Path, destination: Path) -> Path | None:
    """Copy a run artifact without failing when an optional artifact is absent.

    Args:
      source: The file or directory to copy; sockets inside are skipped.
      destination: Where to copy it; its parent is created.

    Returns:
      copied: The resolved destination, or ``None`` if there was nothing to copy.

    """
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if source.is_dir():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            source,
            destination,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("*.sock", "*.sock.lock"),
        )
    elif source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    else:
        return None
    return destination


__all__ = ["copy_if_exists", "describe"]
