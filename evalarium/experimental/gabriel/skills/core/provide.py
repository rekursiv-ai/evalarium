"""Assemble Evalarium and native skills onto a Sagent session load path.

Native skill bodies stay outside Git. Each launch copies a declared file
from the evaluation's local checkout when that checkout is named, otherwise
it fetches the file from the owning repository's ``main`` branch into the
operator cache, then installs catalog, native, and campaign skills for the
session.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import os
import shutil

from evalarium.experimental.gabriel.shared.lib.checkout import (
    is_evalarium_checkout_path,
)
from evalarium.experimental.gabriel.shared.lib.files import sha256
from evalarium.experimental.gabriel.shared.lib.http import (
    HttpDownloadError,
    stream_file,
)
from evalarium.experimental.gabriel.skills.core.native import (
    NativeSkill,
    required_native_skills,
)
from evalarium.lib.userdirs import cache_dir


_THIS: Final[Path] = Path(__file__).resolve()
_CWD: Final[Path] = _THIS.parent

if TYPE_CHECKING:
    from collections.abc import Mapping


_CATALOG_ROOT: Final[Path] = _CWD.parent / "catalog"


class SkillDownloadError(RuntimeError):
    """A needed native skill could not be downloaded."""


class SkillProvisionError(RuntimeError):
    """The session cannot see the skills this evaluation needs."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ProvidedSkills:
    """Skill folder installed for one Sagent session, with receipt hashes."""

    skills_dir: Path
    sources: tuple[str, ...]
    digests: dict[str, str]


def provide_session_skills(
    *,
    output_dir: Path,
    native_skills: tuple[str, ...],
    campaign_skill_paths: tuple[Path, ...] = (),
    remote_cwd: str = "",
    repositories: Mapping[str, Path] | None = None,
) -> ProvidedSkills:
    """Install catalog, native, and campaign skills for one Sagent session.

    Skills are written to ``output_dir/.sagent/skills``. A remote session whose
    host-side cwd is visible here also receives that folder, because Sagent
    loads ``.sagent/skills`` from the directory it started in.

    Args:
      output_dir: The evaluation run directory that owns the session skills.
      native_skills: Native skill names this evaluation declared.
      campaign_skill_paths: Campaign ``SKILL.md`` files to install.
      remote_cwd: Host-side Sagent cwd when that directory is visible here.
      repositories: Local checkouts keyed by native skill owner.

    Returns:
      provided: The installed skill folder, sources, and digests.

    Raises:
      SkillProvisionError: If a required skill or remote cwd is missing.
      SkillDownloadError: If a native skill cannot be cached outside the
        checkout.

    """
    skills_dir = output_dir / ".sagent" / "skills"
    if skills_dir.exists():
        shutil.rmtree(skills_dir)
    skills_dir.mkdir(parents=True)

    if not _CATALOG_ROOT.is_dir():
        raise SkillProvisionError(
            f"Evalarium catalog skills are missing: {_CATALOG_ROOT}",
        )
    sources = [
        _copy_skill(source, skills_dir / source.name / "SKILL.md")
        for source in sorted(_CATALOG_ROOT.iterdir())
        if source.is_dir() and (source / "SKILL.md").is_file()
    ]

    cache_base = os.environ.get("REKURSIV_DATA_DIR")
    cache_root = (
        Path(cache_base).expanduser()
        if cache_base is not None and cache_base
        else cache_dir() / "rekursiv-ai" / "evalarium"
    )
    skills_root = (cache_root / "skills").resolve()
    if is_evalarium_checkout_path(skills_root, module=_THIS):
        raise SkillDownloadError(
            "downloaded native skills must stay outside the Evalarium checkout",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )

    checkouts = dict(repositories or {})
    for skill in required_native_skills(native_skills):
        local = _local_skill(skill, checkouts)
        if local is not None:
            sources.append(_copy_skill(local, skills_dir / skill.install_path))
            continue
        cached = skills_root / skill.owner / skill.revision / skill.install_path
        url = (
            "https://raw.githubusercontent.com/rekursiv-ai/"
            f"{skill.repo}/{skill.revision}/{skill.source_path}"
        )
        _download_file(url, cached)
        if not cached.is_file():
            raise SkillDownloadError(
                f"native skill {skill.name!r} is missing after download",
            )
        sources.append(_copy_skill(cached, skills_dir / skill.install_path))

    for path in campaign_skill_paths:
        if path.is_file() and path.name != "SKILL.md":
            raise SkillProvisionError(f"campaign skill must be SKILL.md: {path}")
        name = path.parent.name if path.is_file() else path.name
        sources.append(_copy_skill(path, skills_dir / name / "SKILL.md"))

    if remote_cwd:
        remote_root = Path(remote_cwd)
        if not remote_root.is_dir():
            raise SkillProvisionError(
                "remote Sagent cwd is not visible here, so native skills cannot be "  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                f"installed: {remote_root}",
            )
        destination = remote_root / ".sagent" / "skills"
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(skills_dir, destination)

    unique = tuple(dict.fromkeys(sources))
    return ProvidedSkills(
        skills_dir=skills_dir,
        sources=tuple(str(path) for path in unique),
        digests={str(path): sha256(path) for path in unique if path.is_file()},
    )


def _local_skill(skill: NativeSkill, repositories: Mapping[str, Path]) -> Path | None:
    """Return the skill file in a named local checkout, if that checkout is set."""
    repository = repositories.get(skill.owner)
    if repository is None:
        return None
    source = repository / skill.source_path
    if not source.is_file():
        raise SkillProvisionError(
            f"native skill {skill.name!r} is missing from {repository}",
        )
    return source


def _copy_skill(source: Path, destination: Path) -> Path:
    skill_file = source if source.is_file() else source / "SKILL.md"
    if not skill_file.is_file():
        raise SkillProvisionError(f"skill is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(skill_file, destination)
    return destination


def _download_file(url: str, destination: Path) -> None:
    try:
        stream_file(url, destination, timeout=60.0)
    except HttpDownloadError as error:
        raise SkillDownloadError(str(error)) from error


__all__ = [
    "ProvidedSkills",
    "SkillDownloadError",
    "SkillProvisionError",
    "provide_session_skills",
]
