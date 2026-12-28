from pathlib import Path

import json

from evalarium.experimental.gabriel.campaigns.core.definition.campaign import Campaign
from evalarium.experimental.gabriel.campaigns.core.execution.executor import (
    KnowOpExecutor,
)
from evalarium.experimental.gabriel.evals.core.definition.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.benchmark import (
    BenchmarkRunExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.local_apply import (
    apply_local_machine_paths,
    apply_local_runtime,
)
from evalarium.experimental.gabriel.shared.runtime import (
    EvaluationRuntime,
    TrackinizerGraph,
    load_local_runtime,
)


def _campaign_evaluation() -> Evaluation.Config:
    config = Evaluation.Config()
    config.name = "eval"
    config.campaigns["c"] = Campaign.Config(name="c")
    return config


def test_local_runtime_fills_empty_profile_and_revision(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps(
            {
                "knowop": {
                    "profile": "local-profile",
                    "executable": str(tmp_path / "knowop"),
                },
                "trackinizer": {"baseline": {"revision": "rev"}},
            },
        ),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    runtime.trackinizer.graph = graph
    config.runtime = runtime
    config.executor = KnowOpExecutor.Config()

    apply_local_runtime(config, load_local_runtime(local))

    knowop = config.runtime.knowop
    assert knowop.profile == "local-profile"
    filled = config.runtime.trackinizer.graph
    assert isinstance(filled, TrackinizerGraph.Config)
    assert filled.revision == "rev"
    executor = config.executor
    assert isinstance(executor, KnowOpExecutor.Config)
    assert executor.knowop == (tmp_path / "knowop").resolve()


def test_local_values_fill_budget_and_executor_paths(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps(
            {
                "values": {
                    "time_limit": "8m",
                    "timeout_seconds": "30s",
                    "knowop": str(tmp_path / "knowop"),
                    "cwd": str(tmp_path / "cwd"),
                    "result_path": str(tmp_path / "result.json"),
                    "submit_only": "true",
                    "mode": "library",
                },
            },
        ),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    config.executor = KnowOpExecutor.Config()
    apply_local_runtime(config, load_local_runtime(local))
    budget = config.runtime.budget
    executor = config.executor
    assert budget.time_limit == "8m"
    assert budget.timeout_seconds == "30s"
    assert isinstance(executor, KnowOpExecutor.Config)
    assert executor.knowop == tmp_path / "knowop"
    assert executor.cwd == tmp_path / "cwd"
    assert executor.result_path == tmp_path / "result.json"
    assert executor.submit_only

    bench = Evaluation.Config()
    bench.name = "bench"
    bench.executor = BenchmarkRunExecutor.Config()
    apply_local_runtime(bench, load_local_runtime(local))
    bench_executor = bench.executor
    assert isinstance(bench_executor, BenchmarkRunExecutor.Config)
    assert bench_executor.runtime["mode"] == "library"


def test_local_machine_paths_fill_runtime_and_graph(tmp_path: Path) -> None:
    trackinizer_repo = tmp_path / "trackinizer"
    trackinizer_repo.mkdir()
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps(
            {
                "knowop": {
                    "host": "gpu",
                    "profile": "p",
                    "repository": str(tmp_path / "knowop"),
                },
                "sagent": {"repository": str(tmp_path / "sagent")},
                "priml": {"repository": str(tmp_path / "priml")},
                "wesearch": {"repository": str(tmp_path / "wesearch")},
                "trackinizer": {
                    "baseline": {
                        "repository": str(trackinizer_repo),
                        "executable": str(tmp_path / "trax"),
                        "home": str(tmp_path / "home"),
                        "service_key_dir": str(tmp_path / "keys"),
                        "url": "http://127.0.0.1:9",
                    },
                },
                "values": {
                    "trax": str(tmp_path / "trax-bin"),
                    "service_key_dir": str(tmp_path / "keys2"),
                },
            },
        ),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    runtime.trackinizer.graph = graph
    config.runtime = runtime
    made = Evaluation(config)

    apply_local_machine_paths(made, load_local_runtime(local))

    assert made.runtime.knowop.host == "gpu"
    assert made.runtime.knowop.profile == "p"
    assert made.runtime.repositories["knowop"] == (tmp_path / "knowop").resolve()
    target = made.runtime.trackinizer.graph
    assert target is not None
    assert target.repository == trackinizer_repo.resolve()
    assert target.home == (tmp_path / "home").resolve()
    assert target.url == "http://127.0.0.1:9"
    assert target.trax_command == (str(tmp_path / "trax-bin"),)
    assert target.service_key_dir == (tmp_path / "keys").resolve()
    assert made.runtime.trackinizer.deployment.url == "http://127.0.0.1:9"


def test_empty_local_executor_paths_are_ignored(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps(
            {"values": {"knowop": "", "cwd": "", "result_path": "", "mode": ""}},
        ),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    config.executor = KnowOpExecutor.Config()
    apply_local_runtime(config, load_local_runtime(local))
    executor = config.executor
    assert isinstance(executor, KnowOpExecutor.Config)
    assert executor.knowop is None
    assert executor.cwd is None
    assert executor.result_path is None

    bench = Evaluation.Config()
    bench.name = "bench"
    bench.executor = BenchmarkRunExecutor.Config()
    apply_local_runtime(bench, load_local_runtime(local))
    bench_executor = bench.executor
    assert isinstance(bench_executor, BenchmarkRunExecutor.Config)
    assert "mode" not in bench_executor.runtime


def test_local_values_accept_launcher_cwd_and_submit_aliases(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps(
            {"values": {"launcher_cwd": str(tmp_path / "launch"), "submit_only": "1"}},
        ),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    config.executor = KnowOpExecutor.Config()
    apply_local_runtime(config, load_local_runtime(local))
    executor = config.executor
    assert isinstance(executor, KnowOpExecutor.Config)
    assert executor.cwd == tmp_path / "launch"
    assert executor.submit_only

    local.write_text(
        json.dumps({"values": {"submit_only": "yes", "cwd": str(tmp_path / "other")}}),
        encoding="utf-8",
    )
    kept = _campaign_evaluation()
    kept_executor = KnowOpExecutor.Config()
    kept_executor.cwd = tmp_path / "kept"
    kept.executor = kept_executor
    apply_local_runtime(kept, load_local_runtime(local))
    applied = kept.executor
    assert isinstance(applied, KnowOpExecutor.Config)
    assert applied.cwd == tmp_path / "kept"
    assert applied.submit_only

    bench = Evaluation.Config()
    bench.name = "bench"
    bench_executor = BenchmarkRunExecutor.Config()
    bench_executor.runtime["mode"] = "kept"
    bench.executor = bench_executor
    local.write_text(json.dumps({"values": {"mode": "library"}}), encoding="utf-8")
    apply_local_runtime(bench, load_local_runtime(local))
    applied_bench = bench.executor
    assert isinstance(applied_bench, BenchmarkRunExecutor.Config)
    assert applied_bench.runtime["mode"] == "kept"


def test_local_values_fill_an_empty_service_key_dir(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps({"values": {"service_key_dir": str(tmp_path / "keys")}}),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    runtime.trackinizer.graph = graph
    config.runtime = runtime
    made = Evaluation(config)

    apply_local_machine_paths(made, load_local_runtime(local))

    assert made.runtime.trackinizer.graph is not None
    assert (
        made.runtime.trackinizer.graph.service_key_dir == (tmp_path / "keys").resolve()
    )


def test_existing_service_key_dir_is_kept(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(
        json.dumps({"values": {"service_key_dir": str(tmp_path / "new-keys")}}),
        encoding="utf-8",
    )
    config = _campaign_evaluation()
    runtime = EvaluationRuntime.Config()
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    runtime.trackinizer.graph = graph
    config.runtime = runtime
    made = Evaluation(config)
    assert made.runtime.trackinizer.graph is not None
    made.runtime.trackinizer.graph.service_key_dir = tmp_path / "old-keys"

    apply_local_machine_paths(made, load_local_runtime(local))

    assert made.runtime.trackinizer.graph.service_key_dir == tmp_path / "old-keys"


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
