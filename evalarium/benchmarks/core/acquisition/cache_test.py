from pathlib import Path

from evalarium.benchmarks.core import load_benchmark
from evalarium.benchmarks.core.acquisition import (
    CacheAsset,
    resolve_data_root,
    summarize_verifications,
    verify_cache_asset,
)


def test_resolve_data_root_uses_env_and_default(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("REKURSIV_DATA_DIR", str(tmp_path))
    assert (
        resolve_data_root("wesearch", "retrieval")
        == (tmp_path / "wesearch" / "retrieval").resolve()
    )

    monkeypatch.delenv("REKURSIV_DATA_DIR", raising=False)
    assert (
        resolve_data_root("sagent", "pruning")
        == (Path.home() / ".cache" / "rekursiv" / "sagent" / "pruning").resolve()
    )


def test_summarize_verifications_counts_statuses(tmp_path: Path) -> None:
    present = tmp_path / "ok.txt"
    present.write_text("hello", encoding="utf-8")
    summary = summarize_verifications(
        [
            verify_cache_asset(CacheAsset(name="present", path=present)),
            verify_cache_asset(
                CacheAsset(name="missing", path=tmp_path / "missing.txt"),
            ),
        ],
    )
    assert summary["available"] == 1
    assert summary["missing"] == 1
    assert summary["mismatch"] == 0
    assert summary["complete"] is False


def test_load_benchmark_supports_top_level_panel_manifest_ref(tmp_path: Path) -> None:
    import json

    panel_dir = tmp_path / "panels" / "sample"
    panel_dir.mkdir(parents=True)
    (panel_dir / "panel.json").write_text(
        json.dumps(
            {
                "schema": "rekursiv.benchmark_panel.v1",
                "name": "sample",
                "objective": "Test panel loaded via manifest reference.",
            },
        ),
        encoding="utf-8",
    )
    benchmark_path = tmp_path / "benchmark.json"
    benchmark_path.write_text(
        json.dumps(
            {
                "schema": "rekursiv.benchmark.v1",
                "name": "flat-example",
                "objective": "Test top-level panel manifest references.",
                "panels": [{"manifest": "panels/sample/panel.json"}],
            },
        ),
        encoding="utf-8",
    )

    benchmark = load_benchmark(benchmark_path)
    assert [panel.name for panel in benchmark.panels] == ["sample"]
    assert benchmark.panels[0].identity == "sample"
