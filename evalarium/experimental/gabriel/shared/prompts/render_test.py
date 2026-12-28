"""Tests for rendering declared prompt blocks."""

from pathlib import Path

from evalarium.experimental.gabriel.shared.prompts.definition.prompt import (
    Prompt,
    PromptBlock,
)
from evalarium.experimental.gabriel.shared.prompts.render import render_prompts


def test_render_prompts_joins_one_prompt_in_block_order(tmp_path: Path) -> None:
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("first")
    second.write_text("second")
    second_block = PromptBlock.Config()
    second_block.path = second
    second_block.separator_before = "|\n\n"
    config = Prompt.Config()
    config.blocks["first"] = first
    config.blocks["second"] = second_block

    assert render_prompts(config.make()) == ("first|\n\nsecond", (first, second))


def test_render_prompts_keeps_the_separator_between_prompts(tmp_path: Path) -> None:
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("first")
    second.write_text("second")
    campaign = Prompt.Config()
    campaign.blocks["campaign"] = first
    second_block = PromptBlock.Config()
    second_block.path = second
    second_block.separator_before = "||"
    evaluation = Prompt.Config()
    evaluation.blocks["eval"] = second_block

    rendered, sources = render_prompts(campaign.make(), evaluation.make())

    assert rendered == "first||second"
    assert sources == (first, second)


def test_render_prompts_skips_missing_prompts_and_files(tmp_path: Path) -> None:
    missing = tmp_path / "missing.md"
    present = tmp_path / "present.md"
    present.write_text("present")
    config = Prompt.Config()
    config.blocks["missing"] = missing
    config.blocks["present"] = present

    assert render_prompts(None, config.make()) == ("present", (present,))


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
