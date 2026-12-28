"""Render declared prompt blocks into markdown."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from pathlib import Path

    from evalarium.experimental.gabriel.shared.prompts.definition.prompt import Prompt


def render_prompts(*prompts: Prompt | None) -> tuple[str, tuple[Path, ...]]:
    """Render prompt blocks in order, skipping missing files.

    Args:
      prompts: Prompts to join. ``None`` entries are skipped.

    Returns:
      rendered: The joined markdown.
      sources: The files that contributed text, in render order.

    ``separator_before`` is inserted only after some text already exists, so
    one prompt and a sequence of prompts share the same join rule.

    """
    chunks: list[str] = []
    sources: list[Path] = []
    for prompt in prompts:
        if prompt is None:
            continue
        for block in prompt.blocks:
            if not block.path.is_file():
                continue
            text = block.path.read_bytes().decode()
            separator = block.separator_before if chunks else ""
            chunks.append(separator + text)
            sources.append(block.path)
    return "".join(chunks), tuple(sources)


__all__ = ["render_prompts"]
