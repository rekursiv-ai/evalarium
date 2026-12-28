"""Tests for WeSearch slice download and prepare."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import json

import pytest

from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared import download
from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download import (
    AssetDownloadError,
    _evalarium_root,
    _jsonl_has_ids,
    _refuse_repo_destination,
    _wcxb_gold_ready,
    _webmainbench_case_ids,
    download_file,
    ensure_component_assets,
    huggingface_url,
    prepare_webmainbench,
)
from evalarium.experimental.gabriel.shared.lib.http import HttpDownloadError


_THIS: Final[Path] = Path(__file__).resolve()
_CWD: Final[Path] = _THIS.parent


def _skip_memory_check(*, needed_bytes: int = 0) -> None:
    del needed_bytes


def test_huggingface_url_pins_revision() -> None:
    url = huggingface_url("opendatalab/WebMainBench", "abc", "WebMainBench_545.jsonl")
    assert url == (
        "https://huggingface.co/datasets/opendatalab/WebMainBench/resolve/abc/"
        "WebMainBench_545.jsonl"
    )


def test_prepare_webmainbench_keeps_declared_cases_and_strips_gold_markers(
    tmp_path: Path,
) -> None:
    source = tmp_path / "WebMainBench_545.jsonl"
    source.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "track_id": "keep-1",
                        "url": "https://example.test/1",
                        "html": '<p cc-select="gold">Hello</p>',
                        "groundtruth_content": "Hello",
                        "meta": {"language": "en"},
                    },
                ),
                json.dumps(
                    {
                        "track_id": "skip-me",
                        "url": "https://example.test/skip",
                        "html": "<p>Skip</p>",
                        "groundtruth_content": "Skip",
                        "meta": {},
                    },
                ),
                json.dumps(
                    {
                        "track_id": "keep-2",
                        "url": "https://example.test/2",
                        "html": "<p>World</p>",
                        "groundtruth_content": "World",
                        "meta": {},
                    },
                ),
            ],
        )
        + "\n",
        encoding="utf-8",
    )

    prepare_webmainbench(source, tmp_path / "cache", ("keep-1", "keep-2"))

    inputs = (
        tmp_path / "cache" / "artifacts" / "webmainbench" / "inputs.jsonl"
    ).read_text(encoding="utf-8")
    gold = (
        tmp_path / "cache" / "artifacts" / "webmainbench" / "dev_val_gt.jsonl"
    ).read_text(encoding="utf-8")
    assert "skip-me" not in inputs
    assert "cc-select" not in inputs
    assert "groundtruth_content" not in inputs
    assert "keep-1" in inputs
    assert "keep-2" in inputs
    assert "Hello" in gold
    assert "World" in gold


def test_ensure_webmainbench_downloads_the_source_dump_then_keeps_the_slice(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path))
    requested: list[str] = []

    def fake_download(url: str, destination: Path) -> None:
        requested.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(
                {
                    "track_id": "keep-1",
                    "url": "https://example.test/1",
                    "html": '<p cc-select="gold">Hello</p>',
                    "groundtruth_content": "Hello",
                    "meta": {},
                },
            )
            + "\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download.download_file",
        fake_download,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download.require_memory_headroom",
        _skip_memory_check,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download._webmainbench_case_ids",
        lambda: ("keep-1",),
    )

    ensure_component_assets("web_knowledge_access")

    expected = (
        "https://huggingface.co/datasets/opendatalab/WebMainBench/resolve/"
        "5da0972e9b58d0c7891ae75053ced97c268f52e3/WebMainBench_545.jsonl"
    )
    assert requested == [expected]
    cache = (
        tmp_path / "wesearch" / "web_knowledge_access" / "artifacts" / "webmainbench"
    )
    assert (cache / "inputs.jsonl").is_file()
    assert (cache / "dev_val_gt.jsonl").is_file()
    assert not (cache / "WebMainBench_545.jsonl").exists()
    assert "cc-select" not in (cache / "inputs.jsonl").read_text(encoding="utf-8")


def test_ensure_wcxb_downloads_only_the_three_gold_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path))
    requested: list[str] = []

    def fake_download(url: str, destination: Path) -> None:
        requested.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps({"ground_truth": {"title": "t", "main_content": "c"}}),
            encoding="utf-8",
        )

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download.download_file",
        fake_download,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download.require_memory_headroom",
        _skip_memory_check,
    )

    ensure_component_assets("agentic_research")

    assert [url.rsplit("/", 1)[-1] for url in requested] == [
        "2869.json",
        "0361.json",
        "0537.json",
    ]
    gold = (
        tmp_path
        / "wesearch"
        / "agentic_research"
        / "artifacts"
        / "wcxb"
        / "dev"
        / "ground-truth"
    )
    assert (gold / "2869.json").is_file()
    assert not (tmp_path / "wesearch" / "agentic_research" / "html").exists()


def test_ensure_reuses_cached_wcxb_gold(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path))
    gold = (
        tmp_path
        / "wesearch"
        / "agentic_research"
        / "artifacts"
        / "wcxb"
        / "dev"
        / "ground-truth"
    )
    gold.mkdir(parents=True)
    for case_id in ("2869", "0361", "0537"):
        (gold / f"{case_id}.json").write_text(
            json.dumps({"ground_truth": {"title": "t", "main_content": "c"}}),
            encoding="utf-8",
        )

    def fail_download(url: str, destination: Path) -> None:
        raise AssertionError(f"unexpected download {url} -> {destination}")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download.download_file",
        fail_download,
    )

    ensure_component_assets("agentic_research")


def test_ensure_refuses_a_destination_inside_the_repo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _THIS
    while not ((repo / "pyproject.toml").is_file() and (repo / "evalarium").is_dir()):
        if repo.parent == repo:
            pytest.skip("Evalarium checkout root was not found")
        repo = repo.parent
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(repo / "data"))

    with pytest.raises(AssetDownloadError, match="outside the Evalarium checkout"):
        ensure_component_assets("agentic_research")


def test_unknown_component_is_refused() -> None:
    with pytest.raises(AssetDownloadError, match="unknown WeSearch component"):
        ensure_component_assets("not-a-component")


def test_prepare_webmainbench_refuses_an_empty_case_list(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text("{}\n", encoding="utf-8")

    with pytest.raises(AssetDownloadError, match="case list is empty"):
        prepare_webmainbench(source, tmp_path / "cache", ())


def test_download_file_wraps_http_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail(url: str, destination: Path, *, timeout: float) -> None:
        del url, destination, timeout
        raise HttpDownloadError("offline")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download.stream_file",
        fail,
    )

    with pytest.raises(AssetDownloadError, match="offline"):
        download_file("https://example.test/file", tmp_path / "file.bin")


def test_cached_webmainbench_slice_skips_download(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path))
    cache = (
        tmp_path / "wesearch" / "web_knowledge_access" / "artifacts" / "webmainbench"
    )
    cache.mkdir(parents=True)
    (cache / "inputs.jsonl").write_text('{"track_id": "keep-1"}\n', encoding="utf-8")
    (cache / "dev_val_gt.jsonl").write_text(
        '{"track_id": "keep-1"}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download._webmainbench_case_ids",
        lambda: ("keep-1",),
    )

    def fail_download(url: str, destination: Path) -> None:
        raise AssertionError(f"unexpected download {url} -> {destination}")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download.download_file",
        fail_download,
    )

    ensure_component_assets("web_knowledge_access")


def test_unusable_wcxb_gold_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path))

    def fake_download(url: str, destination: Path) -> None:
        del url
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download.download_file",
        fake_download,
    )
    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download.require_memory_headroom",
        _skip_memory_check,
    )

    with pytest.raises(AssetDownloadError, match="unusable"):
        ensure_component_assets("agentic_research")


def test_download_file_writes_the_streamed_body(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake_stream(url: str, destination: Path, *, timeout: float) -> None:
        del url, timeout
        destination.write_text("ok", encoding="utf-8")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.benchmarks.catalog.wesearch.shared.download.stream_file",
        fake_stream,
    )
    destination = tmp_path / "file.bin"
    download_file("https://example.test/file", destination)
    assert destination.read_text(encoding="utf-8") == "ok"


def test_webmainbench_case_ids_come_from_the_declared_manifest() -> None:
    case_ids = _webmainbench_case_ids()
    assert len(case_ids) == 350
    assert case_ids[0]


def _short_case_list(payload: object) -> dict[str, object]:
    del payload
    return {"sources": [{"metadata": {"unit_ids": ["only-one"]}}]}


def test_webmainbench_case_ids_require_a_complete_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def empty_manifest(payload: object) -> dict[str, object]:
        del payload
        return {}

    monkeypatch.setattr(download, "json_loads", empty_manifest)
    with pytest.raises(AssetDownloadError, match="no sources"):
        _webmainbench_case_ids()

    monkeypatch.setattr(download, "json_loads", _short_case_list)
    with pytest.raises(AssetDownloadError, match="350 case IDs"):
        _webmainbench_case_ids()


def test_download_helpers_allow_a_destination_outside_any_checkout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(download, "_THIS", tmp_path / "download.py")
    assert _evalarium_root() is None
    _refuse_repo_destination(tmp_path / "cache")


def test_jsonl_and_wcxb_helpers_reject_incomplete_files(tmp_path: Path) -> None:
    missing = tmp_path / "missing.jsonl"
    assert not _jsonl_has_ids(missing, ("a",))
    path = tmp_path / "rows.jsonl"
    path.write_text('{"track_id": "a"}\n', encoding="utf-8")
    assert _jsonl_has_ids(path, ("a",))
    assert not _jsonl_has_ids(path, ("a", "b"))
    gold = tmp_path / "gold.json"
    assert not _wcxb_gold_ready(gold)
    gold.write_text("{", encoding="utf-8")
    assert not _wcxb_gold_ready(gold)
    gold.write_text('{"ground_truth": {"title": "t"}}', encoding="utf-8")
    assert _wcxb_gold_ready(gold)
    assert _evalarium_root() is not None


def test_prepare_webmainbench_fails_when_a_declared_case_is_missing(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.jsonl"
    source.write_text(
        json.dumps({"track_id": "keep-1", "html": "<p>Hello</p>"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(AssetDownloadError, match="omitted declared cases"):
        prepare_webmainbench(source, tmp_path / "cache", ("keep-1", "missing"))


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
