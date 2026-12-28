"""Locate the Evalarium source checkout in either repository layout."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path


def is_evalarium_checkout_path(path: Path, *, module: Path) -> bool:
    """Check whether a destination resolves inside the module's source checkout.

    Args:
      path: The destination to check, which need not exist yet.
      module: The absolute, resolved path to an Evalarium module.

    Returns:
      inside: Whether the destination is at or below the checkout root. False
        if the module is not in a standalone or monorepo Evalarium checkout.

    """
    parents = module.parents
    for parent in parents:
        if (parent / "pyproject.toml").is_file() and (
            parent / "evalarium" in parents or parent / "loop" / "evalarium" in parents
        ):
            return path.resolve().is_relative_to(parent)
    return False
