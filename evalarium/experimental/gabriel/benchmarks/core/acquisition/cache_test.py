from __future__ import annotations

from typing import TYPE_CHECKING

import hashlib

import pytest

from evalarium.experimental.gabriel.benchmarks.core.acquisition.cache import (
    AcquisitionSource,
    CacheAsset,
    CacheVerification,
    resolve_data_root,
    sha256,
    summarize_verifications,
    verify_cache_asset,
)
from evalarium.lib.userdirs import cache_dir


if TYPE_CHECKING:
    from pathlib import Path


_HELLO = hashlib.sha256(b"hello").hexdigest()


def test_the_data_root_variable_wins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path))

    assert resolve_data_root("a", "b") == (tmp_path / "a" / "b").resolve()


@pytest.mark.parametrize("value", ["", None])
def test_the_data_root_defaults_to_the_user_cache(
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
) -> None:
    if value is None:
        monkeypatch.delenv("REKURSIV_DATA_DIR", raising=False)
    else:
        monkeypatch.setenv("REKURSIV_DATA_DIR", value)

    assert (
        resolve_data_root("a")
        == (cache_dir() / "rekursiv-ai" / "evalarium" / "a").resolve()
    )


def test_sha256_hashes_the_file(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"hello")

    assert sha256(path) == _HELLO


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"owner": " "}, "owner, name, and uri"),
        ({"name": " "}, "owner, name, and uri"),
        ({"uri": " "}, "owner, name, and uri"),
        ({"digest": "ab"}, "SHA-256"),
        ({"revision": " "}, "revision must not be empty"),
    ],
)
def test_an_acquisition_source_rejects_bad_fields(
    fields: dict[str, str],
    message: str,
) -> None:
    valid = {"owner": "o", "name": "n", "uri": "u"}

    with pytest.raises(ValueError, match=message):
        AcquisitionSource(**{**valid, **fields})


def test_an_acquisition_source_keeps_valid_fields() -> None:
    source = AcquisitionSource(
        owner="o",
        name="n",
        uri="u",
        digest=_HELLO,
        revision="r",
    )

    assert (source.digest, source.revision, source.kind) == (_HELLO, "r", "dataset")


@pytest.mark.parametrize(
    ("name", "digest", "expected_bytes", "message"),
    [
        (" ", None, None, "name must not be empty"),
        ("n", "ab", None, "SHA-256"),
        ("n", None, -1, "must not be negative"),
    ],
)
def test_a_cache_asset_rejects_bad_fields(
    tmp_path: Path,
    name: str,
    digest: str | None,
    expected_bytes: int | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        CacheAsset(
            name=name,
            path=tmp_path,
            digest=digest,
            expected_bytes=expected_bytes,
        )


def test_a_cache_asset_may_expect_zero_bytes(tmp_path: Path) -> None:
    assert CacheAsset(name="a", path=tmp_path, expected_bytes=0).expected_bytes == 0


def test_a_missing_asset_is_missing(tmp_path: Path) -> None:
    verification = verify_cache_asset(CacheAsset(name="a", path=tmp_path / "x"))

    assert verification == CacheVerification(
        name="a",
        status="missing",
        path=tmp_path / "x",
        reason="asset does not exist",
    )


def test_a_directory_is_a_mismatch(tmp_path: Path) -> None:
    verification = verify_cache_asset(CacheAsset(name="a", path=tmp_path))

    assert verification == CacheVerification(
        name="a",
        status="mismatch",
        path=tmp_path,
        reason="asset is not a file",
    )


@pytest.mark.parametrize(
    ("digest", "expected_bytes", "status", "reason"),
    [
        (None, None, "available", None),
        (_HELLO.upper(), 5, "available", None),
        (_HELLO, 4, "mismatch", "byte count 5 != expected 4"),
        ("0" * 64, 5, "mismatch", "SHA-256 digest does not match"),
    ],
)
def test_a_file_is_checked_against_its_size_and_digest(
    tmp_path: Path,
    digest: str | None,
    expected_bytes: int | None,
    status: str,
    reason: str | None,
) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"hello")

    verification = verify_cache_asset(
        CacheAsset(name="a", path=path, digest=digest, expected_bytes=expected_bytes),
    )

    assert (verification.name, verification.path, verification.status) == (
        "a",
        path,
        status,
    )
    assert (verification.observed_digest, verification.observed_bytes) == (_HELLO, 5)
    if reason is None:
        assert verification.reason is None
    else:
        assert verification.reason is not None
        assert verification.reason.startswith(reason)


def test_a_summary_counts_each_status(tmp_path: Path) -> None:
    present = CacheVerification(
        name="p",
        status="available",
        path=tmp_path,
        observed_digest=_HELLO,
        observed_bytes=5,
    )
    missing = CacheVerification(
        name="m",
        status="missing",
        path=tmp_path,
        reason="gone",
    )
    bad = CacheVerification(name="b", status="mismatch", path=tmp_path)

    summary = summarize_verifications([present, missing, missing, bad, bad])

    assert summary["assets"][:2] == [
        {
            "name": "p",
            "status": "available",
            "path": str(tmp_path),
            "observed_digest": _HELLO,
            "observed_bytes": 5,
            "reason": None,
        },
        {
            "name": "m",
            "status": "missing",
            "path": str(tmp_path),
            "observed_digest": None,
            "observed_bytes": None,
            "reason": "gone",
        },
    ]
    assert (summary["available"], summary["missing"], summary["mismatch"]) == (1, 2, 2)
    assert summary["complete"] is False


@pytest.mark.parametrize(
    ("statuses", "complete"),
    [((), False), (("available",), True), (("available", "missing"), False)],
)
def test_a_summary_is_complete_only_when_every_asset_is_available(
    tmp_path: Path,
    statuses: tuple[str, ...],
    complete: bool,
) -> None:
    results = [
        CacheVerification(name="a", status="available", path=tmp_path)
        if status == "available"
        else CacheVerification(name="a", status="missing", path=tmp_path)
        for status in statuses
    ]

    assert summarize_verifications(results)["complete"] is complete


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
