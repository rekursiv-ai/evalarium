from __future__ import annotations

from typing import TYPE_CHECKING

import hashlib

from evalarium.experimental.gabriel.campaigns.core.evidence.artifacts import (
    copy_if_exists,
    describe,
)


if TYPE_CHECKING:
    from pathlib import Path


def test_a_file_is_described_by_digest_and_size(tmp_path: Path) -> None:
    (tmp_path / "f.txt").write_bytes(b"hello")

    assert describe(tmp_path / "f.txt", root=tmp_path) == {
        "path": "f.txt",
        "kind": "file",
        "sha256": hashlib.sha256(b"hello").hexdigest(),
        "bytes": 5,
    }


def test_a_directory_lists_its_files(tmp_path: Path) -> None:
    (tmp_path / "d" / "sub").mkdir(parents=True)
    (tmp_path / "d" / "sub" / "b").write_bytes(b"b")
    (tmp_path / "d" / "a").write_bytes(b"a")

    assert describe(tmp_path / "d", root=tmp_path) == {
        "path": "d",
        "kind": "directory",
        "files": [
            describe(tmp_path / "d" / "a", root=tmp_path),
            describe(tmp_path / "d" / "sub" / "b", root=tmp_path),
        ],
    }


def test_a_path_outside_the_root_stays_absolute(tmp_path: Path) -> None:
    assert describe(tmp_path / "gone", root=tmp_path / "other") == {
        "path": str(tmp_path / "gone"),
        "kind": "missing",
    }


def test_a_file_is_copied_into_new_then_existing_folders(tmp_path: Path) -> None:
    (tmp_path / "f").write_text("x")

    first = copy_if_exists(tmp_path / "f", tmp_path / "out" / "deep" / "g")
    second = copy_if_exists(tmp_path / "f", tmp_path / "out" / "deep" / "h")

    deep = tmp_path / "out" / "deep"
    assert (first, second) == (deep / "g", deep / "h")
    assert ((deep / "g").read_text(), (deep / "h").read_text()) == ("x", "x")


def test_a_directory_is_copied_into_a_new_folder(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "keep").write_text("k")

    copied = copy_if_exists(tmp_path / "d", tmp_path / "out" / "deep" / "d")

    assert copied == tmp_path / "out" / "deep" / "d"
    assert (tmp_path / "out" / "deep" / "d" / "keep").read_text() == "k"


def test_a_directory_is_copied_without_sockets(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "keep").write_text("k")
    (tmp_path / "d" / "s.sock").write_text("")
    (tmp_path / "d" / "s.sock.lock").write_text("")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old").write_text("o")

    copied = copy_if_exists(tmp_path / "d", tmp_path / "out")

    assert copied == tmp_path / "out"
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["keep", "old"]


def test_a_missing_artifact_is_not_copied(tmp_path: Path) -> None:
    assert copy_if_exists(tmp_path / "absent", tmp_path / "out" / "x") is None
    assert not (tmp_path / "out").exists()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
