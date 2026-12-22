from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import json

from configgle import Fig, InlineConfig

import pytest

from evalarium.experimental.gabriel.benchmarks.core.config.configs import (
    CategorySpec,
    PanelSpec,
    TopicSpec,
)
from evalarium.experimental.gabriel.benchmarks.core.definitions.benchmark import (
    BenchmarkCase,
    BenchmarkComponent,
    BenchmarkDefinition,
    PanelDefinition,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
)
from evalarium.experimental.gabriel.campaigns.core.config.runtime import RuntimeBinding
from evalarium.experimental.gabriel.evals.core.config.benchmark import (
    BenchmarkRunExecutor,
)
from evalarium.experimental.gabriel.evals.core.config.evaluation import (
    EvalComponent,
    Evaluation,
)
from evalarium.experimental.gabriel.evals.core.config.treatments import TreatmentSpec


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from treekle import PlainTree


_MODULE = "evalarium.experimental.gabriel.evals.core.config.benchmark_test"


class FakePanelExecutor:
    """Echoes the candidate and runtime it receives."""

    class Config(Fig["FakePanelExecutor"]):
        pass

    def __init__(self, config: Config) -> None:
        self.config = config

    def execute(
        self,
        *,
        panel: PanelDefinition,
        case: BenchmarkCase,
        candidate: Mapping[str, object],
        runtime: Mapping[str, object],
    ) -> BenchmarkExecutionResult:
        del panel, case
        if candidate.get("fail"):
            raise RuntimeError("panel failed")
        return BenchmarkExecutionResult(
            status="complete",
            output={*candidate, *runtime},
        )


class FakePanelEvaluator:
    """Scores every case 0.75 and records what the executor saw."""

    class Config(Fig["FakePanelEvaluator"]):
        pass

    def __init__(self, config: Config) -> None:
        self.config = config

    def evaluate(
        self,
        *,
        panel: PanelDefinition,
        case: BenchmarkCase,
        execution: BenchmarkExecutionResult,
    ) -> CaseEvaluationResult:
        return CaseEvaluationResult(
            benchmark="example",
            panel=panel.identity,
            case_id=case.case_id,
            split=case.split,
            status="complete",
            metrics={
                "score": 0.75,
                **{
                    f"saw_{key}": 1.0
                    for key in (
                        "candidate_manifest",
                        "change",
                        "extra",
                        "knob",
                        "mode",
                        "treatment_factors",
                    )
                    if repr(key) in str(execution.output)
                },
            },
        )


class FakeCaseProvider:
    class Config(Fig["FakeCaseProvider"]):
        pass

    def __init__(self, config: Config) -> None:
        self.config = config

    def cases(
        self,
        *,
        panel: PanelDefinition,
        runtime: Mapping[str, object],
    ) -> Iterable[BenchmarkCase]:
        del runtime
        return (BenchmarkCase(case_id="provided", panel=panel.identity),)


def topic_factory() -> TopicSpec.Config:
    """Return a topic composing one panel with injected adapters."""
    return _topic(manifests=True)


def empty_topic_factory() -> TopicSpec.Config:
    """Return a topic with no categories."""
    config = TopicSpec.Config()
    config.name = "empty"
    config.repo = "r"
    config.objective = "o"
    return config


def definition_factory() -> InlineConfig[BenchmarkDefinition]:
    """Return a config whose ``make`` returns a benchmark definition directly."""
    return InlineConfig(_definition)


def _definition() -> BenchmarkDefinition:
    return BenchmarkDefinition(
        name="direct",
        objective="o",
        components=(BenchmarkComponent(name="c", tasks=("t",)),),
        panels=(
            PanelDefinition(
                name="panel",
                category="direct",
                objective="o",
                cases=(BenchmarkCase(case_id="c1", panel="direct/panel"),),
            ),
        ),
    )


def _topic(*, manifests: bool) -> TopicSpec.Config:
    """Return a topic whose manifests lie in the working folder."""
    panel = PanelSpec.Config()
    panel.name = "panel"
    panel.objective = "po"
    panel.manifest = Path("panel.json")
    panel.executor = FakePanelExecutor.Config()
    panel.evaluator = FakePanelEvaluator.Config()
    panel.case_provider = FakeCaseProvider.Config()
    bare = PanelSpec.Config()
    bare.name = "bare"
    bare.objective = "bo"
    bare.manifest = Path("bare.json")
    category = CategorySpec.Config()
    category.name = "category"
    category.objective = "co"
    category.manifest = Path("category.json") if manifests else None
    category.panels.extend([panel, bare])
    topic = TopicSpec.Config()
    topic.name = "topic"
    topic.repo = "r"
    topic.objective = "to"
    topic.categories.append(category)
    return topic


def _write(path: Path, data: PlainTree) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _benchmark(tmp_path: Path, name: str = "example") -> Path:
    return _write(
        tmp_path / f"{name}.json",
        {
            "schema": "rekursiv.benchmark.v1",
            "name": name,
            "objective": "o",
            "suites": [
                {"name": "first", "panels": [f"{name}/panel"]},
                {"name": "all"},
                {"name": "none", "panels": ["absent"]},
            ],
            "panels": [
                {
                    "name": "panel",
                    "category": name,
                    "objective": "o",
                    "cases": [{"case_id": f"{name}-1"}],
                },
                {"name": "other", "category": name, "objective": "o", "cases": ["x"]},
            ],
        },
    )


def _component(
    name: str = "example",
    *,
    manifest: Path | None = None,
    factory: str | None = None,
    kind: str = "benchmark",
) -> EvalComponent.Config:
    config = EvalComponent.Config()
    config.kind = kind
    config.name = name
    config.manifest = manifest
    config.factory = factory
    return config


def _executor(**fields: object) -> BenchmarkRunExecutor.Config:
    config = BenchmarkRunExecutor.Config()
    for identity in (
        f"{benchmark}/{panel}"
        for benchmark in ("example", "first", "second", "direct")
        for panel in ("panel", "other")
    ):
        config.executors[identity] = FakePanelExecutor.Config()
        config.evaluators[identity] = FakePanelEvaluator.Config()
    for name, value in fields.items():
        setattr(config, name, value)
    return config


def _evaluation(
    tmp_path: Path,
    executor: BenchmarkRunExecutor.Config,
    *,
    benchmark: EvalComponent.Config | None = None,
    benchmarks: dict[str, EvalComponent.Config] | None = None,
) -> Evaluation:
    treatment = TreatmentSpec.Config()
    treatment.name = "baseline"
    treatment.description = "d"
    treatment.changes["change"] = 1
    runtime = RuntimeBinding.Config()
    runtime.values["mode"] = "test"
    config = Evaluation.Config()
    config.name = "bench-eval"
    config.objective = "o"
    config.benchmark = benchmark
    config.benchmarks.update(benchmarks or {})
    config.components["judge"] = _component("judge", kind="judge")
    config.executor = executor
    config.output_dir = tmp_path / "runs"
    config.treatment = treatment
    config.runtime = runtime
    return config.make()


def _executes(run: Evaluation) -> BenchmarkRunExecutor:
    assert isinstance(run.executor, BenchmarkRunExecutor)
    return run.executor


def test_a_manifest_benchmark_runs_its_panels(tmp_path: Path) -> None:
    run = _evaluation(
        tmp_path,
        _executor(candidate={"extra": 1}, runtime={"knob": 2}),
        benchmark=_component(manifest=_benchmark(tmp_path)),
    )

    result = _executes(run).execute(run, run_id="r1")

    assert (result.status, result.run_id) == ("complete", "r1")
    assert result.metrics["example:example/panel.score"] == 0.75
    assert result.metrics["benchmark_complete"] == 1.0
    assert result.metrics["benchmark_count"] == 1.0
    report = Path(str(result.artifacts["benchmark_report"]))
    assert report.is_file()
    assert result.artifacts["benchmark_reports"] == {"example": str(report)}
    assert result.diagnostics == {
        "benchmarks": ["example"],
        "expected_cases": 2,
        "observed_cases": 2,
    }
    for key in ("change", "extra", "knob", "mode", "treatment_factors"):
        assert result.metrics[f"example:example/panel.saw_{key}"] == 1.0


def test_candidate_context_reaches_the_panels_under_the_given_plan(
    tmp_path: Path,
) -> None:
    run = _evaluation(
        tmp_path,
        _executor(),
        benchmark=_component(manifest=_benchmark(tmp_path)),
    )
    plan = run.prepare_plan(run_id="planned")

    result = _executes(run).execute_with_candidate(
        run,
        run_id="r1",
        plan=plan,
        candidate={"candidate_manifest": {}},
    )

    assert (result.status, result.run_id) == ("complete", "r1")
    assert result.metrics["example:example/panel.saw_candidate_manifest"] == 1.0
    assert result.artifacts["benchmark_report"] == str(
        plan.output_dir / "benchmark_example.json",
    )


def test_the_executor_manifest_overrides_the_component(tmp_path: Path) -> None:
    config = _executor(manifest=_benchmark(tmp_path))
    run = _evaluation(tmp_path, config, benchmark=_component())

    result = _executes(run).execute(run, run_id="r1")

    assert result.status == "complete"
    assert _executes(run).config.manifest == tmp_path / "example.json"


def test_named_benchmarks_all_run(tmp_path: Path) -> None:
    run = _evaluation(
        tmp_path,
        _executor(),
        benchmarks={
            name: _component(name, manifest=_benchmark(tmp_path, name))
            for name in ("first", "second")
        },
    )

    result = _executes(run).execute(run, run_id="r1")

    assert result.status == "complete"
    assert result.artifacts["benchmark_reports"] == {
        "first": str(tmp_path / "runs/bench-eval/baseline/r1/benchmark_first.json"),
        "second": str(tmp_path / "runs/bench-eval/baseline/r1/benchmark_second.json"),
    }
    assert "benchmark_report" not in result.artifacts


def test_one_named_component_can_be_selected(tmp_path: Path) -> None:
    run = _evaluation(
        tmp_path,
        _executor(component="second"),
        benchmarks={
            name: _component(name, manifest=_benchmark(tmp_path, name))
            for name in ("first", "second")
        },
    )

    result = _executes(run).execute(run, run_id="r1")

    assert result.diagnostics["benchmarks"] == ["second"]


@pytest.mark.parametrize(
    ("fields", "selected"),
    [
        ({"suite": "first"}, ["example/panel"]),
        ({"suite": "all"}, ["example/other", "example/panel"]),
        ({"panels": ("other",)}, ["example/other"]),
    ],
)
def test_suites_and_panels_select_work(
    tmp_path: Path,
    fields: dict[str, object],
    selected: list[str],
) -> None:
    run = _evaluation(
        tmp_path,
        _executor(**fields),
        benchmark=_component(manifest=_benchmark(tmp_path)),
    )

    result = _executes(run).execute(run, run_id="r1")

    assert (
        sorted(
            key.removeprefix("example:").removesuffix(".score")
            for key in result.metrics
            if key.endswith(".score")
        )
        == selected
    )


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"suite": "absent"}, "ValueError: unknown benchmark suite: 'absent'"),
        ({"suite": "none"}, "ValueError: benchmark selection contains no panels"),
        (
            {"component": "absent"},
            "ValueError: unknown eval benchmark component: 'absent'",
        ),
        ({"candidate": {"fail": True}}, ""),
    ],
)
def test_bad_selections_fail_the_run(
    tmp_path: Path,
    fields: dict[str, object],
    reason: str,
) -> None:
    run = _evaluation(
        tmp_path,
        _executor(**fields),
        benchmark=_component(manifest=_benchmark(tmp_path)),
    )

    result = _executes(run).execute(run, run_id="r1")

    assert (result.status, result.run_id) == (
        "failed" if reason else "incomplete",
        "r1",
    )
    assert (result.failure_reason or "").startswith(reason)


def test_a_component_needs_benchmark_facts(tmp_path: Path) -> None:
    for component, reason in (
        (_component(), "must declare a manifest or a topic factory"),
        (_component(kind="judge"), "requires an eval benchmark component"),
    ):
        run = _evaluation(tmp_path, _executor(), benchmarks={"b": component})

        result = _executes(run).execute(run, run_id="r1")

        assert reason in (result.failure_reason or "")


def test_an_eval_without_benchmarks_fails_the_run(tmp_path: Path) -> None:
    run = _evaluation(tmp_path, _executor())

    result = _executes(run).execute(run, run_id="r1")

    assert "requires an eval benchmark component" in (result.failure_reason or "")


def test_a_factory_may_return_a_definition(tmp_path: Path) -> None:
    executor = _executor()
    executor.executors["direct/panel"] = FakePanelExecutor.Config()
    executor.evaluators["direct/panel"] = FakePanelEvaluator.Config()
    run = _evaluation(
        tmp_path,
        executor,
        benchmark=_component(factory=f"{_MODULE}:definition_factory"),
    )

    result = _executes(run).execute(run, run_id="r1")

    assert result.failure_reason is None
    assert result.metrics["direct:direct/panel.score"] == 0.75


def test_a_topic_factory_injects_its_panel_adapters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    for name, objective in (("panel", "po"), ("bare", "bo")):
        _write(
            tmp_path / f"{name}.json",
            {
                "schema": "rekursiv.benchmark_panel.v1",
                "name": name,
                "objective": objective,
            },
        )
    _write(
        tmp_path / "category.json",
        {
            "schema": "rekursiv.benchmark_category.v1",
            "name": "category",
            "objective": "co",
        },
    )
    run = _evaluation(
        tmp_path,
        BenchmarkRunExecutor.Config(),
        benchmark=_component(factory=f"{_MODULE}.topic_factory"),
    )

    result = _executes(run).execute(run, run_id="r1")

    assert result.metrics["topic:category/panel.score"] == 0.75
    assert result.status == "complete"
    assert result.diagnostics["observed_cases"] == 1


def test_an_empty_topic_falls_back_to_the_manifest(tmp_path: Path) -> None:
    run = _evaluation(
        tmp_path,
        _executor(),
        benchmark=_component(
            factory=f"{_MODULE}.empty_topic_factory",
            manifest=_benchmark(tmp_path),
        ),
    )

    assert _executes(run).execute(run, run_id="r1").status == "complete"


def test_a_dry_run_runs_nothing(tmp_path: Path) -> None:
    run = _evaluation(tmp_path, _executor(dry_run=True))

    result = _executes(run).execute(run, run_id="r1")

    assert (result.status, result.run_id) == ("dry_run", "r1")
    assert list(result.diagnostics) == ["note"]


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
