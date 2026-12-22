from __future__ import annotations

from typing import TYPE_CHECKING

import hashlib
import json

import pytest

from evalarium.experimental.gabriel.campaigns.core.evidence.inputs import (
    InputRef,
    resolve_input,
    verify_input,
    verify_inputs,
)


if TYPE_CHECKING:
    from pathlib import Path


_DIGEST = hashlib.sha256(b"fixture\n").hexdigest()


@pytest.fixture
def fixture_file(tmp_path: Path) -> Path:
    path = tmp_path / "fixture.txt"
    path.write_text("fixture\n")
    return path


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"name": " "}, "name, kind, and source"),
        ({"kind": " "}, "name, kind, and source"),
        ({"source": " "}, "name, kind, and source"),
        ({"digest": " "}, "digest must not be empty"),
    ],
)
def test_an_input_needs_its_identity(fields: dict[str, str], message: str) -> None:
    values = {"name": "n", "kind": "file", "source": "s", **fields}

    with pytest.raises(ValueError, match=message):
        InputRef(
            name=values["name"],
            kind=values["kind"],
            source=values["source"],
            digest=values.get("digest", ""),
        )


def test_a_local_input_is_hashed(fixture_file: Path) -> None:
    ref = InputRef(name="f", kind="file", source=str(fixture_file), digest=_DIGEST)

    assert verify_input(ref) == _DIGEST
    assert verify_inputs([ref]) == {"f": _DIGEST}


def test_a_digest_mismatch_fails(fixture_file: Path) -> None:
    ref = InputRef(name="f", kind="file", source=str(fixture_file), digest="0" * 64)

    with pytest.raises(ValueError, match="input digest mismatch for f"):
        verify_input(ref)


def test_a_missing_local_input_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="input does not exist"):
        verify_input(InputRef(name="f", kind="file", source=str(tmp_path / "x")))


def test_a_resolver_resolves_every_input() -> None:
    class Resolver:
        def resolve(self, ref: InputRef) -> str:
            return f"resolved:{ref.name}"

    ref = InputRef(name="f", kind="file", source="/absent")

    assert resolve_input(ref, Resolver()) == "resolved:f"


def test_a_local_file_resolves_to_its_digest(fixture_file: Path) -> None:
    ref = InputRef(name="f", kind="native-data", source=str(fixture_file))

    assert resolve_input(ref) == _DIGEST


def test_a_native_input_keeps_its_declared_digest() -> None:
    ref = InputRef(name="f", kind="native-data", source="remote", digest="d")

    assert resolve_input(ref) == "d"


@pytest.mark.parametrize(("kind", "owner"), [("native-data", None), ("data", "priml")])
def test_an_undigested_native_input_is_fingerprinted(
    kind: str,
    owner: str | None,
) -> None:
    ref = InputRef(name="f", kind=kind, source="remote", owner=owner)
    declaration = json.dumps(
        {"kind": kind, "name": "f", "owner": owner, "source": "remote"},
        sort_keys=True,
    )

    assert resolve_input(ref) == (
        "declared:" + hashlib.sha256(declaration.encode()).hexdigest()
    )


def test_a_missing_local_input_does_not_resolve(tmp_path: Path) -> None:
    ref = InputRef(name="f", kind="file", source=str(tmp_path / "x"))

    with pytest.raises(FileNotFoundError):
        resolve_input(ref)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
