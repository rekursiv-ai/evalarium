from __future__ import annotations

from typing import TYPE_CHECKING

import json

from treekle import PlainTree, json_loads

import pytest

from evalarium.experimental.gabriel.benchmarks.core.reporting import (
    summary as summary_module,
)
from evalarium.experimental.gabriel.benchmarks.core.reporting.summary import (
    BenchmarkSummary,
    PanelSummary,
    SourceSummary,
    main,
    summarize_benchmark,
)
from evalarium.lib.userdirs import cache_dir


if TYPE_CHECKING:
    from pathlib import Path


def _write(path: Path, data: PlainTree) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _summary(*sources: SourceSummary) -> BenchmarkSummary:
    return BenchmarkSummary(
        name="bench",
        version="1",
        status="ready",
        objective=" Measure things. ",
        cache_root="/cache",
        suites=({"name": "smoke"}, {"name": "holdout"}),
        categories=({"name": "c", "objective": "co"},),
        panels=(
            PanelSummary(
                identity="c/p",
                category="c",
                status="active",
                phase="1",
                cost_tier="low",
                independent_unit="task",
                suite_counts={"smoke": 2},
                cached_bytes=1000,
            ),
            PanelSummary(
                identity="c/q",
                category="c",
                status="planned",
                phase="",
                cost_tier="--",
                independent_unit="--",
                suite_counts={"smoke": 1, "holdout": 3},
            ),
        ),
        sources=sources,
    )


def test_markdown_tables_panels_and_totals() -> None:
    assert _summary().to_markdown() == (
        "## Benchmark Summary: `bench` (v1, `ready`)\n"
        "\n"
        "Measure things.\n"
        "\n"
        "- **External cache root:** `/cache`\n"
        "- **Categories:** 1 | **Panels:** 2\n"
        "\n"
        "### Panels, Suites & Local Cache\n"
        "\n"
        "| Panel | Status | Unit | Cost | smoke | holdout | Cached |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        "| `c/p` | `active` | `task` | low | 2 | -- | 1000 B |\n"
        "| `c/q` | `planned` | `--` | -- | 1 | 3 | not cached |\n"
        "| **Total** |  |  |  | **3** | **3** | **1000 B** |\n"
    )


def test_markdown_lists_pinned_sources() -> None:
    markdown = _summary(
        SourceSummary(
            id="s",
            kind="dataset",
            name="n",
            status="pinned",
            revision="0123456789abcdef",
            code_license="MIT",
        ),
        SourceSummary(id="t", kind="dataset", name="n", status="declared"),
    ).to_markdown()

    assert markdown.endswith(
        "### Pinned Sources & Licenses\n"
        "\n"
        "| Source ID | Status | Revision | Code license | Data license |\n"
        "|---|---|---|---|---|\n"
        "| `s` | `pinned` | `0123456789ab` | MIT | -- |\n"
        "| `t` | `declared` | -- | -- | -- |\n",
    )


@pytest.mark.parametrize(
    ("num_bytes", "text"),
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (1024, "1.0 KB"),
        (1024**2, "1.0 MB"),
        (5 * 1024**2, "5.0 MB"),
        (3 * 1024**3, "3.0 GB"),
        (2 * 1024**4, "2.0 TB"),
    ],
)
def test_cached_bytes_use_the_largest_unit(num_bytes: int, text: str) -> None:
    summary = _summary()
    panel = summary.panels[0]
    sized = BenchmarkSummary(
        name=summary.name,
        version=summary.version,
        status=summary.status,
        objective=summary.objective,
        cache_root=summary.cache_root,
        suites=(),
        categories=(),
        panels=(
            PanelSummary(
                identity=panel.identity,
                category=panel.category,
                status=panel.status,
                phase=panel.phase,
                cost_tier=panel.cost_tier,
                independent_unit=panel.independent_unit,
                cached_bytes=num_bytes,
            ),
        ),
        sources=(),
    )

    assert f"| {text} |" in sized.to_markdown()


def test_a_summary_serializes_with_its_schema() -> None:
    payload = _summary(
        SourceSummary(id="s", kind="dataset", name="n", status="pinned"),
    ).as_dict()

    assert payload == {
        "schema": "rekursiv.benchmark_summary.v1",
        "name": "bench",
        "version": "1",
        "status": "ready",
        "objective": " Measure things. ",
        "cache_root": "/cache",
        "suites": [{"name": "smoke"}, {"name": "holdout"}],
        "categories": [{"name": "c", "objective": "co"}],
        "panels": [
            {
                "identity": "c/p",
                "category": "c",
                "status": "active",
                "phase": "1",
                "cost_tier": "low",
                "independent_unit": "task",
                "suite_counts": {"smoke": 2},
                "cached_bytes": 1000,
            },
            {
                "identity": "c/q",
                "category": "c",
                "status": "planned",
                "phase": "",
                "cost_tier": "--",
                "independent_unit": "--",
                "suite_counts": {"smoke": 1, "holdout": 3},
            },
        ],
        "sources": [{"id": "s", "kind": "dataset", "name": "n", "status": "pinned"}],
    }


def _benchmark(root: Path) -> Path:
    _write(
        root / "provenance.json",
        {
            "schema": "rekursiv.provenance.v1",
            "entries": [
                {
                    "id": "src",
                    "kind": "dataset",
                    "name": "Source",
                    "status": "pinned",
                    "revision": "r1",
                    "metadata": {"code_license": "MIT", "data_license": "CC"},
                },
                {
                    "id": "untyped",
                    "kind": "dataset",
                    "name": "Untyped",
                    "metadata": {"code_license": 3},
                },
                {"id": "cat", "kind": "category_definition", "name": "C"},
            ],
        },
    )
    source = {"id_field": "id", "path": "x.jsonl"}
    _write(
        root / "panels" / "cases.json",
        {
            "schema": "rekursiv.case_manifest.v1",
            "name": "n",
            "benchmark": "bench",
            "revision": "r",
            "sources": [
                {**source, "split": "smoke", "expected_count": 2},
                {**source, "split": "smoke", "expected_count": 1},
                {**source, "split": "holdout", "expected_count": 4},
            ],
        },
    )
    _write(
        root / "panels" / "panel.json",
        {
            "schema": "rekursiv.benchmark_panel.v1",
            "name": "p",
            "objective": "po",
            "category": "c",
            "case_manifests": ["absent.json", "cases.json"],
            "selection": {"source_dir": "data/p", "independent_unit": "task"},
            "metadata": {
                "status": "ready",
                "phase": 2,
                "cost_tier": "high",
                "native_scorer": "s",
            },
        },
    )
    return _write(
        root / "benchmark.json",
        {
            "schema": "rekursiv.benchmark.v1",
            "name": "bench",
            "objective": "o",
            "version": "1",
            "status": "ready",
            "provenance_manifest": "provenance.json",
            "suites": [{"name": "smoke", "tier": "smoke"}],
            "categories": [{"name": "c", "objective": "co"}],
            "panels": [
                {"manifest": "panels/panel.json"},
                {"name": "q", "objective": "qo", "metadata": {"native_scorer": 1}},
            ],
        },
    )


def test_a_summary_reads_the_benchmark_and_its_cache(tmp_path: Path) -> None:
    path = _benchmark(tmp_path / "bench")
    (tmp_path / "cache" / "data" / "p" / "sub").mkdir(parents=True)
    (tmp_path / "cache" / "data" / "p" / "sub" / "f").write_bytes(b"12345")

    summary = summarize_benchmark(path, cache_root=tmp_path / "cache")

    assert (summary.name, summary.version, summary.status) == ("bench", "1", "ready")
    assert summary.cache_root == str(tmp_path / "cache")
    assert summary.suites == ({"name": "smoke", "tier": "smoke", "protected": False},)
    assert summary.categories == ({"name": "c", "objective": "co"},)
    referenced, inline = summary.panels
    assert referenced == PanelSummary(
        identity="c/p",
        category="c",
        status="ready",
        phase="2",
        cost_tier="high",
        independent_unit="task",
        suite_counts={"smoke": 3, "holdout": 4},
        source_dir="data/p",
        cached_bytes=5,
        native_scorer="s",
    )
    assert inline == PanelSummary(
        identity="q",
        category="",
        status="active",
        phase="",
        cost_tier="--",
        independent_unit="--",
    )
    assert summary.sources == (
        SourceSummary(
            id="src",
            kind="dataset",
            name="Source",
            status="pinned",
            revision="r1",
            code_license="MIT",
            data_license="CC",
        ),
        SourceSummary(id="untyped", kind="dataset", name="Untyped", status="declared"),
    )


def test_an_uncached_source_dir_has_no_size(tmp_path: Path) -> None:
    summary = summarize_benchmark(
        _benchmark(tmp_path / "bench"),
        cache_root=tmp_path / "empty",
    )

    assert summary.panels[0].cached_bytes is None


@pytest.mark.parametrize(
    ("cache", "parts"),
    [
        ("${REKURSIV_DATA_DIR}/team//bench/", ("team", "bench")),
        ("${REKURSIV_DATA_DIR}//team/a b", ("team", "a b")),
        ("/elsewhere", ("bench",)),
    ],
)
def test_the_cache_root_comes_from_the_acquisition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cache: str,
    parts: tuple[str, ...],
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path / "data"))
    path = _benchmark(tmp_path / "bench")
    _write(tmp_path / "bench" / "acquisition.json", {"cache": cache})

    summary = summarize_benchmark(path)

    assert summary.cache_root == str((tmp_path / "data").joinpath(*parts))


def test_without_an_acquisition_the_cache_is_named_for_the_benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", "")

    summary = summarize_benchmark(_benchmark(tmp_path / "bench"))

    assert summary.cache_root == str(
        (cache_dir() / "rekursiv-ai" / "evalarium" / "bench").resolve(),
    )


def test_main_prints_markdown_or_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _benchmark(tmp_path / "bench")

    summary = summarize_benchmark(path)

    assert main([str(path)]) == 0
    assert capsys.readouterr().out == summary.to_markdown()
    assert main([str(path), "--json"]) == 0
    text = capsys.readouterr().out
    assert text.startswith('{\n  "schema": ')
    assert text.endswith("}\n")
    assert json_loads(text, dict[str, PlainTree]) == summary.as_dict()


@pytest.mark.parametrize("documented", [True, False])
def test_main_help_describes_the_module(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    documented: bool,
) -> None:
    doc = summary_module.__doc__
    assert doc is not None
    if not documented:
        monkeypatch.setattr(summary_module, "__doc__", None)

    with pytest.raises(SystemExit) as raised:
        main(["--help"])

    assert raised.value.code == 0
    description = capsys.readouterr().out.split("\n\n")[1]
    # Argparse rewraps to the terminal's width, breaking hyphenated words too.
    expected = doc if documented else "positional arguments:"
    assert "".join(description.split()).startswith("".join(expected.split()))


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
