"""Sidecar tests for the Oscillator campaign declaration."""

from pathlib import Path

from evalarium.experimental.gabriel.campaigns.catalog.oscillator.campaign import (
    oscillator,
)
from evalarium.experimental.gabriel.shared.prompts import Prompt, render_prompts


def test_oscillator_declaration() -> None:
    campaign = oscillator()
    assert campaign.name == "oscillator"
    built = campaign.make()
    assert isinstance(built.prompt, Prompt)
    rendered, sources = render_prompts(built.prompt)
    assert "oscillator" in rendered.lower()
    prompt = campaign.prompt
    assert isinstance(prompt, Prompt.Config)
    block = prompt.blocks["campaign"]
    assert isinstance(block, Path)
    assert sources == (block,)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
