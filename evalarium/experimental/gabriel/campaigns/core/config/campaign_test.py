from __future__ import annotations

from pathlib import Path

import pytest

from evalarium.experimental.gabriel.campaigns.core.config.campaign import (
    Campaign,
    PromptBlock,
    PromptProfile,
)


def _campaign() -> Campaign.Config:
    config = Campaign.Config()
    config.name = "c"
    config.description = "d"
    config.substrate_owner = "priml"
    config.substrate_factory = "m:f"
    return config


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("name", "name and description"),
        ("description", "name and description"),
        ("substrate_owner", "substrate_owner and substrate_factory"),
        ("substrate_factory", "substrate_owner and substrate_factory"),
    ],
)
def test_a_campaign_needs_its_identity(field: str, message: str) -> None:
    config = _campaign()
    setattr(config, field, " ")

    with pytest.raises(ValueError, match=message):
        config.make()


def test_a_campaign_keeps_its_config() -> None:
    campaign = _campaign().make()

    assert (
        campaign.name,
        campaign.description,
        campaign.substrate_owner,
        campaign.substrate_factory,
    ) == ("c", "d", "priml", "m:f")
    assert campaign.config.execution_mode == "native_cli"


def _block(block_id: str = "b", kind: str = "policy") -> PromptBlock.Config:
    config = PromptBlock.Config()
    config.id = block_id
    config.kind = kind
    config.path = Path(f"{block_id}.md")
    return config


@pytest.mark.parametrize(
    ("block_id", "kind", "path", "message"),
    [
        (" ", "policy", Path("p.md"), "id must not be empty"),
        ("b", "other", Path("p.md"), "unsupported prompt block kind: 'other'"),
        ("b", "policy", None, "path must be set"),
    ],
)
def test_a_block_needs_an_id_kind_and_path(
    block_id: str,
    kind: str,
    path: Path | None,
    message: str,
) -> None:
    config = _block(block_id, kind)
    config.path = path

    with pytest.raises(ValueError, match=message):
        config.make()


@pytest.mark.parametrize(
    "kind",
    ["policy", "topology", "role", "integration", "extension"],
)
def test_a_block_keeps_its_fields(kind: str) -> None:
    config = _block(kind=kind)
    config.owner = "sagent"
    config.separator_before = "\n"

    block = config.make()

    assert (block.id, block.kind, block.path, block.owner, block.separator_before) == (
        "b",
        kind,
        Path("b.md"),
        "sagent",
        "\n",
    )


def test_a_profile_lists_its_sources_in_order() -> None:
    config = PromptProfile.Config()
    config.name = "p"
    config.blocks.extend([_block("a"), _block("b")])

    profile = config.make()

    assert profile.name == "p"
    assert profile.sources == (Path("a.md"), Path("b.md"))


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
