"""Tests for Sagent session skill provision."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from evalarium.experimental.gabriel.shared.lib.checkout import (
    is_evalarium_checkout_path,
)
from evalarium.experimental.gabriel.shared.lib.http import HttpDownloadError
from evalarium.experimental.gabriel.skills.core import provide
from evalarium.experimental.gabriel.skills.core.native import required_native_skills
from evalarium.experimental.gabriel.skills.core.provide import (
    SkillDownloadError,
    SkillProvisionError,
    provide_session_skills,
)


if TYPE_CHECKING:
    from pathlib import Path


def test_required_native_skills_adds_trax_for_a_kind_skill() -> None:
    names = tuple(skill.name for skill in required_native_skills(("trax-experiment",)))
    assert names == ("trax", "trax-experiment")


def test_unknown_native_skill_is_rejected() -> None:
    with pytest.raises(KeyError, match="unknown native skill"):
        required_native_skills(("not-a-skill",))


def test_provide_session_skills_installs_catalog_native_and_campaign_skills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "cache"))
    downloaded: list[str] = []

    def fake_download(url: str, destination: Path) -> None:
        downloaded.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(f"skill from {url}\n", encoding="utf-8")

    monkeypatch.setattr(provide, "_download_file", fake_download)
    campaign_skill = tmp_path / "record-experiment" / "SKILL.md"
    campaign_skill.parent.mkdir()
    campaign_skill.write_text("campaign skill\n", encoding="utf-8")
    remote_cwd = tmp_path / "remote"
    remote_cwd.mkdir()

    provided = provide_session_skills(
        output_dir=tmp_path / "run",
        native_skills=("trax-experiment", "configgle"),
        campaign_skill_paths=(campaign_skill,),
        remote_cwd=str(remote_cwd),
    )

    skills = provided.skills_dir
    assert skills == (tmp_path / "run" / ".sagent" / "skills")
    assert provided.sources
    assert str(skills / "evalarium" / "SKILL.md") in provided.sources
    assert (skills / "evalarium" / "SKILL.md").is_file()
    assert not (skills / "evalarium-evaluation" / "SKILL.md").exists()
    assert not (skills / "evalarium-record" / "SKILL.md").exists()
    assert (skills / "trax" / "SKILL.md").is_file()
    assert (skills / "trax" / "experiment" / "SKILL.md").is_file()
    assert (
        (skills / "configgle" / "SKILL.md")
        .read_text(encoding="utf-8")
        .startswith("skill from ")
    )
    assert (skills / "record-experiment" / "SKILL.md").read_text(
        encoding="utf-8",
    ) == "campaign skill\n"
    assert (remote_cwd / ".sagent" / "skills" / "evalarium" / "SKILL.md").is_file()
    assert str(skills / "configgle" / "SKILL.md") in provided.digests
    assert downloaded == [
        (
            "https://raw.githubusercontent.com/rekursiv-ai/trackinizer/"
            "main/trackinizer/trax/docs/skills/trax/SKILL.md"
        ),
        (
            "https://raw.githubusercontent.com/rekursiv-ai/trackinizer/"
            "main/trackinizer/trax/docs/skills/trax/experiment/SKILL.md"
        ),
        "https://raw.githubusercontent.com/rekursiv-ai/configgle/main/docs/SKILL.md",
    ]
    cache_root = (tmp_path / "cache" / "skills").resolve()
    assert (cache_root / "configgle" / "main" / "configgle" / "SKILL.md").is_file()


def test_provide_session_skills_refuses_a_checkout_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pytestconfig: pytest.Config,
) -> None:
    def fail_download(url: str, destination: Path) -> None:
        raise AssertionError(f"unexpected download {url} -> {destination}")

    repo = pytestconfig.rootpath
    assert is_evalarium_checkout_path(repo, module=provide._THIS)
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(repo / "data"))
    monkeypatch.setattr(provide, "_download_file", fail_download)

    with pytest.raises(SkillDownloadError, match="outside the Evalarium checkout"):
        provide_session_skills(output_dir=tmp_path / "run", native_skills=("trax",))


def test_provide_session_skills_copies_from_a_named_local_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "cache"))
    priml = tmp_path / "priml"
    skill = priml / "docs" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("local priml skill\n", encoding="utf-8")

    provided = provide_session_skills(
        output_dir=tmp_path / "run",
        native_skills=("priml",),
        repositories={"priml": priml},
    )

    installed = provided.skills_dir / "priml" / "SKILL.md"
    assert installed.read_text(encoding="utf-8") == "local priml skill\n"


def test_provide_session_skills_requires_a_visible_remote_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "cache"))

    def fake_download(url: str, destination: Path) -> None:
        del url
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("skill\n", encoding="utf-8")

    monkeypatch.setattr(provide, "_download_file", fake_download)

    with pytest.raises(SkillProvisionError, match="not visible here"):
        provide_session_skills(
            output_dir=tmp_path / "run",
            native_skills=(),
            remote_cwd=str(tmp_path / "missing-remote"),
        )


def test_provide_session_skills_replaces_an_existing_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "cache"))
    stale = tmp_path / "run" / ".sagent" / "skills" / "stale"
    stale.mkdir(parents=True)
    (stale / "SKILL.md").write_text("old", encoding="utf-8")
    remote = tmp_path / "remote"
    remote_skills = remote / ".sagent" / "skills"
    remote_skills.mkdir(parents=True)
    (remote_skills / "old.md").write_text("old", encoding="utf-8")

    provided = provide_session_skills(
        output_dir=tmp_path / "run",
        native_skills=(),
        remote_cwd=str(remote),
    )

    assert not (provided.skills_dir / "stale").exists()
    assert not (remote_skills / "old.md").exists()
    assert (remote_skills / "evalarium" / "SKILL.md").is_file()


def test_provide_session_skills_rejects_bad_campaign_and_local_skills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "cache"))
    wrong = tmp_path / "campaign" / "README.md"
    wrong.parent.mkdir()
    wrong.write_text("nope", encoding="utf-8")
    with pytest.raises(SkillProvisionError, match=r"must be SKILL\.md"):
        provide_session_skills(
            output_dir=tmp_path / "run",
            native_skills=(),
            campaign_skill_paths=(wrong,),
        )

    missing_campaign = tmp_path / "missing-campaign" / "SKILL.md"
    with pytest.raises(SkillProvisionError, match="skill is missing"):
        provide_session_skills(
            output_dir=tmp_path / "run-2",
            native_skills=(),
            campaign_skill_paths=(missing_campaign,),
        )

    priml = tmp_path / "priml"
    priml.mkdir()
    with pytest.raises(SkillProvisionError, match="missing from"):
        provide_session_skills(
            output_dir=tmp_path / "run-3",
            native_skills=("priml",),
            repositories={"priml": priml},
        )


def test_provide_session_skills_requires_the_downloaded_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "cache"))

    def skip_download(url: str, destination: Path) -> None:
        del url, destination

    monkeypatch.setattr(provide, "_download_file", skip_download)
    with pytest.raises(SkillDownloadError, match="missing after download"):
        provide_session_skills(output_dir=tmp_path / "run", native_skills=("priml",))


def test_download_file_wraps_http_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:

    def fail(url: str, destination: Path, *, timeout: float) -> None:
        del url, destination, timeout
        raise HttpDownloadError("offline")

    monkeypatch.setattr(provide, "stream_file", fail)
    with pytest.raises(SkillDownloadError, match="offline"):
        provide._download_file("https://example.test/skill", tmp_path / "SKILL.md")


def test_missing_catalog_skills_are_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(provide, "_CATALOG_ROOT", tmp_path / "missing-catalog")
    with pytest.raises(SkillProvisionError, match="catalog skills are missing"):
        provide_session_skills(output_dir=tmp_path / "run", native_skills=())


def test_provide_session_skills_uses_the_user_cache_when_data_dir_is_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", "")
    monkeypatch.setattr(provide, "cache_dir", lambda: tmp_path / "user-cache")

    def fake_download(url: str, destination: Path) -> None:
        del url
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("cached skill\n", encoding="utf-8")

    monkeypatch.setattr(provide, "_download_file", fake_download)
    provide_session_skills(output_dir=tmp_path / "run", native_skills=("priml",))

    cached = (
        tmp_path
        / "user-cache"
        / "rekursiv-ai"
        / "evalarium"
        / "skills"
        / "priml"
        / "main"
        / "priml"
        / "SKILL.md"
    )
    assert cached.is_file()


def test_provide_session_skills_uses_the_user_cache_when_data_dir_is_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REKURSIV_DATA_DIR", raising=False)
    monkeypatch.setattr(provide, "cache_dir", lambda: tmp_path / "user-cache")

    def fake_download(url: str, destination: Path) -> None:
        del url
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("cached skill\n", encoding="utf-8")

    monkeypatch.setattr(provide, "_download_file", fake_download)
    provided = provide_session_skills(
        output_dir=tmp_path / "run",
        native_skills=("priml",),
    )

    cached = (
        tmp_path
        / "user-cache"
        / "rekursiv-ai"
        / "evalarium"
        / "skills"
        / "priml"
        / "main"
        / "priml"
        / "SKILL.md"
    )
    assert cached.is_file()
    assert (provided.skills_dir / "priml" / "SKILL.md").read_text(
        encoding="utf-8",
    ) == "cached skill\n"


def test_provide_session_skills_keeps_later_native_skills_after_a_local_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "cache"))
    priml = tmp_path / "priml"
    skill = priml / "docs" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("local priml skill\n", encoding="utf-8")

    def fake_download(url: str, destination: Path) -> None:
        del url
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("downloaded configgle\n", encoding="utf-8")

    monkeypatch.setattr(provide, "_download_file", fake_download)
    provided = provide_session_skills(
        output_dir=tmp_path / "run",
        native_skills=("priml", "configgle"),
        repositories={"priml": priml},
    )

    assert (provided.skills_dir / "priml" / "SKILL.md").read_text(
        encoding="utf-8",
    ) == "local priml skill\n"
    assert (provided.skills_dir / "configgle" / "SKILL.md").read_text(
        encoding="utf-8",
    ) == "downloaded configgle\n"


def test_provide_session_skills_installs_a_campaign_skill_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "cache"))
    skill_dir = tmp_path / "record-experiment"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("from directory\n", encoding="utf-8")

    provided = provide_session_skills(
        output_dir=tmp_path / "run",
        native_skills=(),
        campaign_skill_paths=(skill_dir,),
    )

    assert (provided.skills_dir / "record-experiment" / "SKILL.md").read_text(
        encoding="utf-8",
    ) == "from directory\n"


def test_catalog_directories_without_skill_files_are_ignored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = tmp_path / "catalog"
    valid = catalog / "evalarium"
    valid.mkdir(parents=True)
    (valid / "SKILL.md").write_text("catalog skill\n", encoding="utf-8")
    (catalog / "empty-dir").mkdir()
    monkeypatch.setattr(provide, "_CATALOG_ROOT", catalog)
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "cache"))

    provided = provide_session_skills(output_dir=tmp_path / "run", native_skills=())

    assert (provided.skills_dir / "evalarium" / "SKILL.md").read_text(
        encoding="utf-8",
    ) == "catalog skill\n"
    assert not (provided.skills_dir / "empty-dir").exists()


def test_provide_session_skills_allows_a_run_without_a_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(provide, "_THIS", tmp_path / "provide.py")
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "cache"))

    provided = provide_session_skills(output_dir=tmp_path / "run", native_skills=())

    assert (provided.skills_dir / "evalarium" / "SKILL.md").is_file()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
