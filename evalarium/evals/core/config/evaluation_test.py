from pathlib import Path

import json

from configgle import Fig

from evalarium.benchmarks.core.execution import (
    BenchmarkExecutionResult,
    CaseEvaluationResult,
)
from evalarium.campaigns.core.config import Campaign
from evalarium.campaigns.core.evidence.receipts import RunReceipt
from evalarium.evals.core import (
    BenchmarkRunExecutor,
    CampaignBenchmarkPipelineExecutor,
    CandidateManifest,
    EvalComponent,
    Evaluation,
    EvaluationProtocolRunner,
    TreatmentFactor,
    TreatmentSpec,
    build_comparison,
)


def example_benchmark():
    """Configgle benchmark factory used to test component resolution."""
    from evalarium.benchmarks.core.config import BenchmarkSpec

    config = BenchmarkSpec.Config()
    config.name = "example"
    config.repo = "example"
    config.objective = "Example benchmark composition."
    return config


class FakePanelExecutor:
    class Config(Fig["FakePanelExecutor"]):
        pass

    def __init__(self, config: Config) -> None:
        self.config = config

    def execute(self, *, panel, case, candidate, runtime):
        del panel, case, candidate, runtime
        return BenchmarkExecutionResult(status="complete", output={"ok": True})


class FakePanelEvaluator:
    class Config(Fig["FakePanelEvaluator"]):
        pass

    def __init__(self, config: Config) -> None:
        self.config = config

    def evaluate(self, *, panel, case, execution):
        del execution
        return CaseEvaluationResult(
            benchmark="example",
            panel=panel.identity,
            case_id=case.case_id,
            split=case.split,
            status="complete",
            metrics={"score": 0.75},
        )


class FakeCampaignExecutor:
    class Config(Fig["FakeCampaignExecutor"]):
        pass

    def __init__(self, config: Config) -> None:
        self.config = config

    def execute(self, eval_run, *, run_id, plan=None):
        del eval_run, plan
        from evalarium.campaigns.core.runtime.results import ExecutionResult

        return ExecutionResult(
            status="complete",
            artifacts={"candidate": "/tmp/candidate.json"},
            metrics={"primary_score": 0.8},
            run_id=run_id,
        )


class CandidateCheckingPanelExecutor:
    class Config(Fig["CandidateCheckingPanelExecutor"]):
        pass

    def __init__(self, config: Config) -> None:
        self.config = config

    def execute(self, *, panel, case, candidate, runtime):
        del panel, case, runtime
        from evalarium.benchmarks.core.execution import BenchmarkExecutionResult

        if candidate["candidate_manifest"]["metrics"]["primary_score"] != 0.8:
            raise AssertionError("campaign result was not handed to benchmark")
        if candidate["treatment_factors"].get("backend") != "baseline":
            raise AssertionError("typed treatment factor was not handed to benchmark")
        return BenchmarkExecutionResult(status="complete", output={"ok": True})


class FakeCaseProvider:
    class Config(Fig["FakeCaseProvider"]):
        pass

    def __init__(self, config: Config) -> None:
        self.config = config

    def cases(self, *, panel, runtime):
        del panel, runtime
        return ()


def test_eval_can_compose_a_benchmark_without_a_campaign(tmp_path: Path) -> None:
    skill = tmp_path / "benchmark-skill.md"
    skill.write_text("Use the benchmark protocol exactly.\n", encoding="utf-8")

    benchmark = EvalComponent.Config()
    benchmark.kind = "benchmark"
    benchmark.name = "example/topic"
    benchmark.factory = "example.benchmarks.configs.topic"
    benchmark.manifest = tmp_path / "facts.json"
    benchmark.skills = (skill,)

    cfg = Evaluation.Config()
    cfg.name = "benchmark-only"
    cfg.objective = "Measure the example topic."
    cfg.benchmark = benchmark
    cfg.treatment.name = "control"
    cfg.treatment.description = "Control treatment for the benchmark-only eval."

    value = cfg.make()

    assert value.campaign is None
    assert value.benchmark is not None
    assert value.benchmark.kind == "benchmark"
    assert value.benchmark.name == "example/topic"
    assert value.benchmark.factory == "example.benchmarks.configs.topic"
    plan = value.prepare_plan(run_id="skill-provenance")
    assert plan.skill_sources == (str(skill),)
    assert plan.skill_digests[str(skill)]


def test_eval_can_register_future_components() -> None:
    judge = EvalComponent.Config()
    judge.kind = "judge"
    judge.name = "example/judge"

    cfg = Evaluation.Config()
    cfg.name = "future-component"
    cfg.objective = "Exercise a future evaluation component."
    cfg.components = {"judge": judge}
    cfg.treatment.name = "control"
    cfg.treatment.description = "Control treatment for the component eval."

    value = cfg.make()

    assert value.campaign is None
    assert value.benchmark is None
    assert value.components["judge"].kind == "judge"


def test_eval_can_compose_named_benchmark_components() -> None:
    first = EvalComponent.Config()
    first.kind = "benchmark"
    first.name = "example/first"
    second = EvalComponent.Config()
    second.kind = "benchmark"
    second.name = "example/second"

    cfg = Evaluation.Config()
    cfg.name = "multi-benchmark"
    cfg.objective = "Compose multiple reusable benchmark topics."
    cfg.benchmarks = {"first": first, "second": second}
    cfg.treatment.name = "baseline"
    cfg.treatment.description = "Baseline across both topics."

    value = cfg.make()

    assert tuple(value.benchmarks) == ("first", "second")
    assert value.benchmark is None


def test_eval_declares_many_treatments_and_selects_one_invocation() -> None:
    baseline = TreatmentSpec.Config()
    baseline.name = "baseline"
    baseline.description = "Reference arm."
    candidate = TreatmentSpec.Config()
    candidate.name = "candidate"
    candidate.description = "Changed arm."

    cfg = Evaluation.Config()
    cfg.name = "ab-protocol"
    cfg.objective = "Compare two reusable treatment arms."
    benchmark = EvalComponent.Config()
    benchmark.kind = "benchmark"
    benchmark.name = "example/topic"
    cfg.components = {"benchmark": benchmark}
    cfg.treatments = [baseline, candidate]
    cfg.selected_treatment = "candidate"

    value = cfg.make()

    assert tuple(item.name for item in value.treatments) == ("baseline", "candidate")
    assert value.treatment.name == "candidate"

    receipts = (
        RunReceipt(
            campaign_id="ab-protocol",
            run_id="baseline-1",
            status="complete",
            treatment="baseline",
            metrics={"primary_score": 0.5},
        ),
        RunReceipt(
            campaign_id="ab-protocol",
            run_id="candidate-1",
            status="complete",
            treatment="candidate",
            metrics={"primary_score": 0.7},
        ),
    )
    report = build_comparison(value, receipts)
    assert report.complete is True
    assert report.winner == "candidate"


def test_treatment_overrides_resolve_through_configgle_and_are_hashed() -> None:
    baseline = TreatmentSpec.Config()
    baseline.name = "baseline"
    baseline.description = "Reference arm."
    candidate = TreatmentSpec.Config()
    candidate.name = "candidate"
    candidate.description = "Changed model arm."
    candidate.overrides = ("runtime.sagent.model=candidate-model",)

    component = EvalComponent.Config()
    component.kind = "benchmark"
    component.name = "example"

    cfg = Evaluation.Config()
    cfg.name = "typed-treatment-overlay"
    cfg.objective = "Resolve a typed Configgle treatment overlay."
    cfg.components = {"example": component}
    cfg.treatments = [baseline, candidate]
    cfg.selected_treatment = "candidate"

    value = cfg.make()

    assert value.runtime.sagent.model == "candidate-model"
    assert value.treatment.overrides == ("runtime.sagent.model=candidate-model",)
    assert value.base_config_sha256 != value.resolved_config_sha256
    plan = value.prepare_plan(run_id="overlay-1")
    assert plan.treatment_overrides == ("runtime.sagent.model=candidate-model",)
    assert plan.base_config_sha256 != plan.resolved_config_sha256


def test_protocol_runner_resolves_and_runs_each_treatment() -> None:
    baseline = TreatmentSpec.Config()
    baseline.name = "baseline"
    baseline.description = "Reference arm."
    candidate = TreatmentSpec.Config()
    candidate.name = "candidate"
    candidate.description = "Changed model arm."
    candidate.overrides = ("runtime.sagent.model=candidate-model",)

    component = EvalComponent.Config()
    component.kind = "benchmark"
    component.name = "example"

    cfg = Evaluation.Config()
    cfg.name = "protocol-runner"
    cfg.objective = "Run all declared treatment arms."
    cfg.components = {"example": component}
    cfg.treatments = [baseline, candidate]

    receipts = EvaluationProtocolRunner.run(cfg, run_id_prefix="protocol-1")

    assert tuple(receipt.treatment for receipt in receipts) == ("baseline", "candidate")
    assert tuple(receipt.run_id for receipt in receipts) == (
        "protocol-1-baseline",
        "protocol-1-candidate",
    )
    assert receipts[1].provenance["treatment_overrides"] == [
        "runtime.sagent.model=candidate-model",
    ]
    assert (
        receipts[0].provenance["resolved_config_sha256"]
        != receipts[1].provenance["resolved_config_sha256"]
    )
    assert (
        receipts[0].provenance["base_config_sha256"]
        == receipts[1].provenance["base_config_sha256"]
    )


def test_protocol_runner_accepts_explicit_treatment_fields() -> None:
    baseline = TreatmentSpec.Config()
    baseline.name = "baseline"
    baseline.description = "Reference arm."
    candidate = TreatmentSpec.Config()
    candidate.name = "candidate"
    candidate.description = "Changed arm."

    component = EvalComponent.Config()
    component.kind = "benchmark"
    component.name = "example"

    cfg = Evaluation.Config()
    cfg.name = "control-enforcement"
    cfg.objective = "Reject accidental differences."
    cfg.components = {"example": component}
    cfg.treatments = [baseline, candidate]

    # Both arms share the protocol tree, so the runner accepts this baseline.
    EvaluationProtocolRunner.validate_controls(cfg)

    candidate.prompt = Path("candidate-treatment.md")
    EvaluationProtocolRunner.validate_controls(cfg)


def test_eval_runs_treekle_benchmark_through_configgle_executor(tmp_path: Path) -> None:
    manifest = tmp_path / "benchmark.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "rekursiv.benchmark.v1",
                "name": "example",
                "objective": "Measure one example panel.",
                "components": [{"name": "example", "tasks": ["case"]}],
                "panels": [
                    {
                        "name": "panel",
                        "category": "example",
                        "objective": "Measure one example panel.",
                        "cases": [{"case_id": "case-1", "split": "development"}],
                    },
                ],
            },
        ),
        encoding="utf-8",
    )

    benchmark = EvalComponent.Config()
    benchmark.kind = "benchmark"
    benchmark.name = "example"
    benchmark.factory = "evalarium.evals.core.config.evaluation_test.example_benchmark"
    benchmark.manifest = manifest

    executor = BenchmarkRunExecutor.Config()
    executor.executors = {"example/panel": FakePanelExecutor.Config()}
    executor.evaluators = {"example/panel": FakePanelEvaluator.Config()}

    cfg = Evaluation.Config()
    cfg.name = "benchmark-execution"
    cfg.objective = "Run the example benchmark through the eval boundary."
    cfg.benchmark = benchmark
    cfg.executor = executor
    cfg.output_dir = tmp_path / "runs"
    cfg.treatment.name = "baseline"
    cfg.treatment.description = "Benchmark baseline."

    receipt = cfg.make().run(run_id="benchmark-1")

    assert receipt.status == "complete"
    assert receipt.metrics["example:example/panel.score"] == 0.75
    assert Path(receipt.artifacts["benchmark_report"]).is_file()


def test_eval_runs_multiple_named_benchmarks(tmp_path: Path) -> None:
    manifests = []
    for name in ("first", "second"):
        manifest = tmp_path / f"{name}.json"
        manifest.write_text(
            json.dumps(
                {
                    "schema": "rekursiv.benchmark.v1",
                    "name": name,
                    "objective": f"Measure {name}.",
                    "components": [{"name": name, "tasks": ["case"]}],
                    "panels": [
                        {
                            "name": "panel",
                            "category": name,
                            "objective": f"Measure {name}.",
                            "cases": [{"case_id": f"{name}-1"}],
                        },
                    ],
                },
            ),
            encoding="utf-8",
        )
        manifests.append(manifest)

    components = {}
    for name, manifest in zip(("first", "second"), manifests, strict=True):
        component = EvalComponent.Config()
        component.kind = "benchmark"
        component.name = name
        component.factory = (
            "evalarium.evals.core.config.evaluation_test.example_benchmark"
        )
        component.manifest = manifest
        components[name] = component

    executor = BenchmarkRunExecutor.Config()
    executor.executors = {
        "first/panel": FakePanelExecutor.Config(),
        "second/panel": FakePanelExecutor.Config(),
    }
    executor.evaluators = {
        "first/panel": FakePanelEvaluator.Config(),
        "second/panel": FakePanelEvaluator.Config(),
    }

    cfg = Evaluation.Config()
    cfg.name = "multi-benchmark-execution"
    cfg.objective = "Run multiple benchmark components through one eval."
    cfg.benchmarks = components
    cfg.executor = executor
    cfg.output_dir = tmp_path / "runs"
    cfg.treatment.name = "baseline"
    cfg.treatment.description = "Baseline across multiple benchmarks."

    receipt = cfg.make().run(run_id="multi-benchmark-1")

    assert receipt.status == "complete"
    reports = receipt.artifacts["benchmark_reports"]
    assert set(reports) == {"first", "second"}
    assert all(Path(path).is_file() for path in reports.values())


def test_eval_pipeline_passes_campaign_result_to_benchmark(tmp_path: Path) -> None:
    manifest = tmp_path / "benchmark.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "rekursiv.benchmark.v1",
                "name": "example",
                "objective": "Measure one example panel.",
                "components": [{"name": "example", "tasks": ["case"]}],
                "panels": [
                    {
                        "name": "panel",
                        "category": "example",
                        "objective": "Measure one example panel.",
                        "cases": [{"case_id": "case-1"}],
                    },
                ],
            },
        ),
        encoding="utf-8",
    )

    campaign = Campaign.Config()
    campaign.name = "example-campaign"
    campaign.description = "Produce a candidate for the benchmark."
    campaign.substrate_owner = "example"
    campaign.substrate_factory = "example.substrate.factory"

    benchmark = EvalComponent.Config()
    benchmark.kind = "benchmark"
    benchmark.name = "example"
    benchmark.manifest = manifest

    benchmark_executor = BenchmarkRunExecutor.Config()
    benchmark_executor.executors = {
        "example/panel": CandidateCheckingPanelExecutor.Config(),
    }
    benchmark_executor.evaluators = {"example/panel": FakePanelEvaluator.Config()}

    pipeline = CampaignBenchmarkPipelineExecutor.Config()
    pipeline.campaign = FakeCampaignExecutor.Config()
    pipeline.benchmark = benchmark_executor

    cfg = Evaluation.Config()
    cfg.name = "campaign-benchmark-pipeline"
    cfg.objective = "Run a campaign and measure its candidate with a benchmark."
    cfg.campaign = campaign
    cfg.benchmark = benchmark
    cfg.executor = pipeline
    cfg.output_dir = tmp_path / "runs"
    cfg.treatment.name = "baseline"
    cfg.treatment.description = "Pipeline baseline."
    backend_factor = TreatmentFactor.Config()
    backend_factor.name = "backend"
    backend_factor.value = "baseline"
    cfg.treatment.factors = [backend_factor]

    receipt = cfg.make().run(run_id="pipeline-1")

    assert receipt.status == "complete"
    assert receipt.metrics["campaign.primary_score"] == 0.8
    assert receipt.metrics["benchmark.example:example/panel.score"] == 0.75
    assert set(receipt.artifacts) == {"campaign", "benchmark"}


def test_candidate_manifest_round_trips_through_treekle() -> None:
    manifest = CandidateManifest(
        evaluation_id="eval-1",
        run_id="run-1",
        campaign="campaign-1",
        status="complete",
        artifacts={"candidate": "candidate.json"},
        metrics={"score": 0.8},
    )

    rebuilt = CandidateManifest.from_dict(manifest.as_dict())

    assert rebuilt == manifest


def test_treatment_factors_are_typed_and_lookupable() -> None:
    factor = TreatmentFactor.Config()
    factor.name = "backend"
    factor.value = "candidate"
    treatment = TreatmentSpec.Config()
    treatment.name = "candidate"
    treatment.description = "Candidate backend."
    treatment.factors = [factor]

    resolved = treatment.make()

    assert resolved.factor("backend") == "candidate"
    assert resolved.factor("missing", "default") == "default"
    assert resolved.factor_values() == {"backend": "candidate"}


def test_benchmark_bridge_discovers_configgle_panel_bindings() -> None:
    from evalarium.benchmarks.core.config import BenchmarkSpec, CategorySpec, PanelSpec

    panel = PanelSpec.Config()
    panel.name = "panel"
    panel.objective = "Measure the panel."
    panel.executor = FakePanelExecutor.Config()
    panel.evaluator = FakePanelEvaluator.Config()
    panel.case_provider = FakeCaseProvider.Config()
    category = CategorySpec.Config()
    category.name = "category"
    category.objective = "Measure the category."
    category.panels = [panel]
    topic = BenchmarkSpec.Config()
    topic.name = "topic"
    topic.repo = "example"
    topic.objective = "Measure the topic."
    topic.categories = [category]

    composed = topic.make()
    executors, evaluators, providers = BenchmarkRunExecutor._topic_bindings(composed)

    assert set(executors) == {"category/panel"}
    assert set(evaluators) == {"category/panel"}
    assert set(providers) == {"category/panel"}


def test_eval_core_comparison_preserves_resolved_config_hashes() -> None:
    baseline = TreatmentSpec.Config()
    baseline.name = "baseline"
    baseline.description = "Reference arm."
    candidate = TreatmentSpec.Config()
    candidate.name = "candidate"
    candidate.description = "Candidate arm."
    component = EvalComponent.Config()
    component.kind = "benchmark"
    component.name = "example"
    cfg = Evaluation.Config()
    cfg.name = "comparison"
    cfg.objective = "Compare receipt provenance."
    cfg.components = {"example": component}
    cfg.treatments = [baseline, candidate]
    definition = cfg.make()
    receipts = (
        RunReceipt(
            campaign_id="comparison",
            run_id="b",
            status="complete",
            treatment="baseline",
            metrics={"primary_score": 0.5},
            provenance={"resolved_config_sha256": "hash-b"},
        ),
        RunReceipt(
            campaign_id="comparison",
            run_id="c",
            status="complete",
            treatment="candidate",
            metrics={"primary_score": 0.7},
            provenance={"resolved_config_sha256": "hash-c"},
        ),
    )

    report = build_comparison(definition, receipts, require_all_treatments=True)

    assert report.winner == "candidate"
    assert report.config_hashes == (("baseline", "hash-b"), ("candidate", "hash-c"))
