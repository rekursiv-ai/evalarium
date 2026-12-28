"""Native skill sources owned by the other Rekursiv repositories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeSkill:
    """One downloadable native skill and the folder Sagent loads it from."""

    name: str
    owner: str
    repo: str
    revision: str
    source_path: str
    install_path: str


_MAIN: Final = "main"

NATIVE_SKILLS: Final[dict[str, NativeSkill]] = {
    skill.name: skill
    for skill in (
        NativeSkill(
            name="trax",
            owner="trackinizer",
            repo="trackinizer",
            revision=_MAIN,
            source_path="trackinizer/trax/docs/skills/trax/SKILL.md",
            install_path="trax/SKILL.md",
        ),
        NativeSkill(
            name="trax-experiment",
            owner="trackinizer",
            repo="trackinizer",
            revision=_MAIN,
            source_path="trackinizer/trax/docs/skills/trax/experiment/SKILL.md",
            install_path="trax/experiment/SKILL.md",
        ),
        NativeSkill(
            name="trax-belief",
            owner="trackinizer",
            repo="trackinizer",
            revision=_MAIN,
            source_path="trackinizer/trax/docs/skills/trax/belief/SKILL.md",
            install_path="trax/belief/SKILL.md",
        ),
        NativeSkill(
            name="trax-issue",
            owner="trackinizer",
            repo="trackinizer",
            revision=_MAIN,
            source_path="trackinizer/trax/docs/skills/trax/issue/SKILL.md",
            install_path="trax/issue/SKILL.md",
        ),
        NativeSkill(
            name="trax-codechange",
            owner="trackinizer",
            repo="trackinizer",
            revision=_MAIN,
            source_path="trackinizer/trax/docs/skills/trax/codechange/SKILL.md",
            install_path="trax/codechange/SKILL.md",
        ),
        NativeSkill(
            name="trax-paper",
            owner="trackinizer",
            repo="trackinizer",
            revision=_MAIN,
            source_path="trackinizer/trax/docs/skills/trax/paper/SKILL.md",
            install_path="trax/paper/SKILL.md",
        ),
        NativeSkill(
            name="trax-agentsession",
            owner="trackinizer",
            repo="trackinizer",
            revision=_MAIN,
            source_path="trackinizer/trax/docs/skills/trax/agentsession/SKILL.md",
            install_path="trax/agentsession/SKILL.md",
        ),
        NativeSkill(
            name="trax-webresult",
            owner="trackinizer",
            repo="trackinizer",
            revision=_MAIN,
            source_path="trackinizer/trax/docs/skills/trax/webresult/SKILL.md",
            install_path="trax/webresult/SKILL.md",
        ),
        NativeSkill(
            name="trax-websearch",
            owner="trackinizer",
            repo="trackinizer",
            revision=_MAIN,
            source_path="trackinizer/trax/docs/skills/trax/websearch/SKILL.md",
            install_path="trax/websearch/SKILL.md",
        ),
        NativeSkill(
            name="knowop-run",
            owner="knowop",
            repo="knowop",
            revision=_MAIN,
            source_path="knowop/skills/agent/SKILL.md",
            install_path="knowop-run/SKILL.md",
        ),
        NativeSkill(
            name="agent-tasks",
            owner="knowop",
            repo="knowop",
            revision=_MAIN,
            source_path="knowop/skills/agent-tasks/SKILL.md",
            install_path="agent-tasks/SKILL.md",
        ),
        NativeSkill(
            name="knowop-job",
            owner="knowop",
            repo="knowop",
            revision=_MAIN,
            source_path="knowop/skills/jobs/SKILL.md",
            install_path="knowop-job/SKILL.md",
        ),
        NativeSkill(
            name="pr",
            owner="knowop",
            repo="knowop",
            revision=_MAIN,
            source_path="knowop/skills/pr/SKILL.md",
            install_path="pr/SKILL.md",
        ),
        NativeSkill(
            name="report-status",
            owner="knowop",
            repo="knowop",
            revision=_MAIN,
            source_path="knowop/skills/report-status/SKILL.md",
            install_path="report-status/SKILL.md",
        ),
        NativeSkill(
            name="knowop-connect",
            owner="knowop",
            repo="knowop",
            revision=_MAIN,
            source_path="knowop/skills/shell/SKILL.md",
            install_path="knowop-connect/SKILL.md",
        ),
        NativeSkill(
            name="priml",
            owner="priml",
            repo="priml",
            revision=_MAIN,
            source_path="docs/SKILL.md",
            install_path="priml/SKILL.md",
        ),
        NativeSkill(
            name="bit-for-bit",
            owner="priml",
            repo="priml",
            revision=_MAIN,
            source_path="docs/skills/bit-for-bit/SKILL.md",
            install_path="bit-for-bit/SKILL.md",
        ),
        NativeSkill(
            name="configgle",
            owner="configgle",
            repo="configgle",
            revision=_MAIN,
            source_path="docs/SKILL.md",
            install_path="configgle/SKILL.md",
        ),
    )
}


def native_skill(name: str) -> NativeSkill:
    """Return the native skill named ``name``."""
    skill = NATIVE_SKILLS.get(name)
    if skill is None:
        known = ", ".join(NATIVE_SKILLS)
        raise KeyError(f"unknown native skill {name!r}; known skills: {known}")
    return skill


def required_native_skills(names: tuple[str, ...]) -> tuple[NativeSkill, ...]:
    """Return the declared native skills, plus ``trax`` when a Trax kind is named.

    Args:
      names: Native skill names declared by an evaluation.

    Returns:
      skills: The resolved native skills, with ``trax`` inserted before the
        first Trax kind skill.

    Raises:
      KeyError: If a named skill is unknown.

    """
    wanted: list[str] = []
    for name in names:
        if name.startswith("trax-") and "trax" not in wanted:
            wanted.append("trax")
        if name not in wanted:
            wanted.append(name)
    return tuple(native_skill(name) for name in wanted)


__all__ = ["NATIVE_SKILLS", "NativeSkill", "native_skill", "required_native_skills"]
