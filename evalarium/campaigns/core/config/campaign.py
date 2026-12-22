"""Configgle campaign and prompt-profile specifications."""

from __future__ import annotations

from collections.abc import MutableSequence
from dataclasses import field
from pathlib import Path

from configgle import Fig, Makeable


class Campaign:
    """Reusable autonomous research campaign definition."""

    class Config(Fig["Campaign"]):
        name: str = ""
        """Unique campaign identifier."""

        description: str = ""
        """Short summary of the campaign's research objective."""

        substrate_owner: str = ""
        """Native repository owning the substrate (e.g. 'priml')."""

        substrate_factory: str = ""
        """Dotted module:attribute path to the native substrate factory."""

        prompt: Path | None = None
        """Path to the campaign's primary prompt markdown."""

        skills: tuple[Path, ...] = ()
        """Paths to campaign-owned SKILL.md operating instructions."""

        input_manifest: Path | None = None
        """Path to the campaign's immutable input manifest."""

        authoritative_artifacts: tuple[Path, ...] = ()
        """Evidence-bearing artifacts required by the campaign."""

        execution_mode: str = "native_cli"
        """Execution mode identifier."""

        supported_overrides: tuple[str, ...] = ()
        """Allowlisted native Configgle override paths for this campaign."""

        artifact_policy: str = "log"
        """How native run artifacts are retained."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip() or not config.description.strip():
            raise ValueError(
                "campaign name and description must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if not config.substrate_owner.strip() or not config.substrate_factory.strip():
            raise ValueError(
                "campaign substrate_owner and substrate_factory must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.config = config
        self.name = config.name
        self.description = config.description
        self.substrate_owner = config.substrate_owner
        self.substrate_factory = config.substrate_factory


class PromptBlock:
    """One ordered block inside a versioned prompt profile."""

    class Config(Fig["PromptBlock"]):
        id: str = ""
        """Stable block identifier within the profile."""

        kind: str = "extension"
        """Block kind: policy, topology, role, integration, or extension."""

        path: Path | None = None
        """Path to the markdown source file for this prompt block."""

        owner: str | None = None
        """Optional owning component/repository name."""

        separator_before: str = "\n\n"
        """Separator inserted before this block when rendering."""

    def __init__(self, config: Config) -> None:
        if not config.id.strip():
            raise ValueError(
                "prompt block id must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if config.kind not in {
            "policy",
            "topology",
            "role",
            "integration",
            "extension",
        }:
            raise ValueError(f"unsupported prompt block kind: {config.kind!r}")
        if config.path is None:
            raise ValueError(
                "prompt block path must be set",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.id = config.id
        self.kind = config.kind
        self.path = config.path
        self.owner = config.owner
        self.separator_before = config.separator_before


class PromptProfile:
    """Composable prompt profile replacing YAML block lists."""

    class Config(Fig["PromptProfile"]):
        name: str = ""
        """Logical profile identifier."""

        blocks: MutableSequence[Makeable[PromptBlock]] = field(
            default_factory=list[Makeable[PromptBlock]],
        )
        """Ordered prompt blocks composed into the rendered prompt."""

    def __init__(self, config: Config) -> None:
        self.name = config.name
        self.blocks = tuple(block.make() for block in config.blocks)

    @property
    def sources(self) -> tuple[Path, ...]:
        """Return the ordered prompt source file paths."""
        return tuple(block.path for block in self.blocks)


__all__ = ["Campaign", "PromptBlock", "PromptProfile"]
