"""Small bindings for Sagent's native command-line argument shapes."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable


def tool_args(tools: Iterable[str]) -> tuple[str, ...]:
    """Encode one native ``--tools`` option containing all requested tools.

    Args:
      tools: The tool names.

    Returns:
      args: ``--tools`` followed by every name.

    Raises:
      ValueError: If there is no tool, or a name is empty.

    """
    names = tuple(tools)
    if not names or any(not name.strip() for name in names):
        raise ValueError(
            "Sagent requires at least one non-empty tool name",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    return ("--tools", *names)


__all__ = ["tool_args"]
