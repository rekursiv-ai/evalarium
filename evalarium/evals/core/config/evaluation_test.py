from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Self, override

import hashlib
import json
import sys

from configgle import Fig, Makes
from treekle import PlainTree, from_plain, json_loads, to_plain

import pytest

from evalarium.campaigns.core.config.campaign import (
    Campaign,
    PromptBlock,
    PromptProfile,
)
from evalarium.campaigns.core.config.runtime import (
    KnowOpRuntime,
    NativeRuntimeTarget,
    RuntimeBinding,
    SagentSettings,
    TrackinizerTarget,
)
from evalarium.campaigns.core.runtime.results import ExecutionResult
from evalarium.evals.core.config import evaluation as evaluation_module
from evalarium.evals.core.config.evaluation import (
    CampaignBenchmarkPipelineExecutor,
    EvalComponent,
    Evaluation,
    EvaluationProtocolRunner,
    NoOpExecutor,
)
from evalarium.evals.core.config.treatments import IntegrationBinding, TreatmentSpec


if TYPE_CHECKING:
    from collections.abc import Mapping

    from evalarium.evals.core.config.plan import ExecutionPlan


class FakeStage:
    """An executor returning a fixed result, and recording any candidate."""

    class Config(Fig["FakeStage"]):
        status: str = "complete"
        """The result's status."""

        score: float = 0.8
        """The result's score metric."""

        candidate: bool = False
        """Whether the stage accepts a campaign candidate."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        del eval_run, plan
        return ExecutionResult(
            status=self.config.status,
            artifacts={"a": 1},
            metrics={"score": self.config.score},
            diagnostics={"d": 1},
            failure_reason=None if self.config.status == "complete" else "bad",
            native_ids={"id": run_id},
            native_revisions={"rev": "r"},
            input_digests={"in": "x"},
            run_id=run_id,
        )


class CandidateStage(FakeStage):
    """A stage that reports the candidate it was handed."""

    class Config(Makes["CandidateStage"], FakeStage.Config):
        pass

    def execute_with_candidate(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan,
        candidate: Mapping[str, PlainTree],
    ) -> ExecutionResult:
        result = self.execute(eval_run, run_id=run_id, plan=plan)
        return ExecutionResult(
            status=result.status,
            metrics={"saw": sorted(candidate)},
            run_id=run_id,
        )


class Lifecycle:
    """A target lifecycle recording the phases it ran."""

    class Config(Fig["Lifecycle"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        self.ran: list[tuple[str, Path | None]] = []

    def preflight(self, *, evidence_dir: Path | None = None) -> dict[str, PlainTree]:
        self.ran.append(("preflight", evidence_dir))
        return {"ok": True}

    def inspect(self, *, evidence_dir: Path | None = None) -> None:
        self.ran.append(("inspect", evidence_dir))


def _treatment(name: str = "baseline", *overrides: str) -> TreatmentSpec.Config:
    config = TreatmentSpec.Config()
    config.name = name
    config.description = f"{name} arm."
    config.overrides = overrides
    return config


def _component(name: str = "example", kind: str = "benchmark") -> EvalComponent.Config:
    config = EvalComponent.Config()
    config.kind = kind
    config.name = name
    return config


def _config(**fields: object) -> Evaluation.Config:
    config = Evaluation.Config()
    config.name = "eval"
    config.objective = "Measure."
    config.components["example"] = _component()
    config.treatment = _treatment()
    for name, value in fields.items():
        setattr(config, name, value)
    return config


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"name": " "}, "name and objective must not be empty"),
        ({"primary_metric": " "}, "primary_metric must not be empty"),
        ({"lifecycle_phases": ("teardown",)}, "unsupported lifecycle phases: teardown"),
        ({"components": {}}, "at least one campaign, benchmark, or component"),
        ({"treatment": TreatmentSpec.Config()}, "requires a treatment arm"),
        (
            {"treatments": [_treatment("a"), _treatment("a")]},
            "treatment names must be unique",
        ),
        (
            {"treatments": [_treatment("a")], "selected_treatment": "b"},
            "selected treatment 'b' is not declared",
        ),
        (
            {"treatments": [_treatment("a")]},
            "invocation treatment 'baseline' is not declared",
        ),
    ],
)
def test_an_evaluation_is_checked(fields: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**fields).make()


def test_the_benchmark_name_is_reserved() -> None:
    config = _config(benchmark=_component("b"))
    config.benchmarks["benchmark"] = _component("other")

    with pytest.raises(ValueError, match="'benchmark' is reserved"):
        config.make()


def test_a_treatment_must_select_a_known_target() -> None:
    target = TrackinizerTarget.Config()
    target.name = "t"
    runtime = RuntimeBinding.Config()
    runtime.targets["t"] = target
    treatment = _treatment()
    treatment.target_name = "absent"

    with pytest.raises(ValueError, match="selects unknown target 'absent'"):
        _config(runtime=runtime, treatment=treatment).make()
    treatment.target_name = "t"
    evaluation = _config(runtime=runtime, treatment=treatment).make()
    assert evaluation.selected_target is evaluation.runtime.targets["t"]
    assert _config().make().selected_target is None


def test_components_compose_without_a_campaign() -> None:
    evaluation = _config(
        benchmark=_component("single"),
        benchmarks={"first": _component("first")},
    ).make()

    assert evaluation.campaign is None
    assert evaluation.benchmark is not None
    assert list(evaluation.benchmarks) == ["first", "single"]
    assert evaluation.components["example"].kind == "benchmark"


@pytest.mark.parametrize(
    ("kind", "name", "factory", "message"),
    [
        (" ", "n", None, "kind and name must not be empty"),
        ("k", " ", None, "kind and name must not be empty"),
        ("k", "n", "module", "module.attribute syntax"),
        ("k", "n", "a-b.c", "module.attribute syntax"),
    ],
)
def test_a_component_is_checked(
    kind: str,
    name: str,
    factory: str | None,
    message: str,
) -> None:
    config = _component(name, kind)
    config.factory = factory

    with pytest.raises(ValueError, match=message):
        config.make()


@pytest.mark.parametrize("factory", ["pkg.mod.attr", "pkg.mod:attr"])
def test_a_component_keeps_its_reference(factory: str) -> None:
    config = _component()
    config.factory = factory
    config.manifest = Path("m.json")
    config.skills = (Path("s.md"),)

    component = config.make()

    assert (component.factory, component.manifest, component.skills) == (
        factory,
        Path("m.json"),
        (Path("s.md"),),
    )


def test_treatments_are_selected_by_name_or_invocation() -> None:
    declared = [_treatment("a"), _treatment("b")]

    first = _config(treatments=declared, treatment=TreatmentSpec.Config()).make()
    named = _config(treatments=declared, selected_treatment="b").make()
    invoked = _config(treatments=declared, treatment=_treatment("b")).make()

    assert [item.name for item in first.treatments] == ["a", "b"]
    assert (first.treatment.name, named.treatment.name, invoked.treatment.name) == (
        "a",
        "b",
        "b",
    )


def test_treatment_overrides_resolve_and_are_hashed() -> None:
    config = _config(
        treatments=[_treatment("a"), _treatment("b", "runtime.sagent.model=m")],
        selected_treatment="b",
    )

    evaluation = config.make()
    plan = evaluation.prepare_plan(run_id="r")

    assert evaluation.runtime.sagent.model == "m"
    assert evaluation.treatment_overrides == ("runtime.sagent.model=m",)
    assert plan.base_config_sha256 == evaluation.base_config_sha256
    assert evaluation.base_config_sha256 != evaluation.resolved_config_sha256


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _profile(*blocks: tuple[str, Path, str]) -> PromptProfile.Config:
    config = PromptProfile.Config()
    for block_id, path, separator in blocks:
        block = PromptBlock.Config()
        block.id = block_id
        block.path = path
        block.separator_before = separator
        config.blocks.append(block)
    return config


def _campaign(tmp_path: Path) -> Campaign.Config:
    config = Campaign.Config()
    config.name = "camp"
    config.description = "d"
    config.substrate_owner = "o"
    config.substrate_factory = "m:f"
    config.prompt = _write(tmp_path / "campaign.md", "C")
    config.skills = (_write(tmp_path / "c-skill.md", "cs"), tmp_path / "absent.md")
    return config


def test_the_prompt_composes_every_source_in_order(tmp_path: Path) -> None:
    treatment = _treatment()
    treatment.prompt_profile = _profile(("t", _write(tmp_path / "t.md", "T"), " | "))
    treatment.prompt = _write(tmp_path / "tp.md", "P")
    config = _config(
        campaign=_campaign(tmp_path),
        prompt_profile=_profile(
            ("e", _write(tmp_path / "e.md", "E"), " + "),
            ("gone", tmp_path / "gone.md", " ? "),
        ),
        prompts=(_write(tmp_path / "x.md", "X"),),
        treatment=treatment,
    )

    rendered, sources, digest = config.make().render_prompt()

    assert rendered == "C + E\n\nX | T\n\nP"
    assert [Path(source).name for source in sources] == [
        "campaign.md",
        "e.md",
        "x.md",
        "t.md",
        "tp.md",
    ]
    assert digest is not None


def test_an_empty_prompt_has_no_digest() -> None:
    assert _config().make().render_prompt() == ("", (), None)


def test_inputs_and_skills_are_hashed_when_present(tmp_path: Path) -> None:
    component = _component()
    component.skills = (_write(tmp_path / "k.md", "k"),)
    config = _config(
        campaign=_campaign(tmp_path),
        inputs=(_write(tmp_path / "in.json", "{}"), tmp_path / "absent.json"),
        skills=(tmp_path / "c-skill.md",),
        components={"example": component},
    )

    evaluation = config.make()

    assert list(evaluation.compute_input_digests()) == ["in.json"]
    assert [path.name for path in evaluation.declared_skill_paths()] == [
        "c-skill.md",
        "absent.md",
        "k.md",
    ]
    assert [Path(path).name for path in evaluation.compute_skill_digests()] == [
        "c-skill.md",
        "k.md",
    ]


def _session(plan: ExecutionPlan) -> Mapping[str, str]:
    return {"RUN": plan.run_id}


def _empty_session(plan: ExecutionPlan) -> Mapping[str, str]:
    del plan
    return dict[str, str]()


def test_the_plan_gathers_environments_and_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = RuntimeBinding.Config()
    runtime.values["time_limit"] = "1m"
    knowop = KnowOpRuntime.Config()
    knowop.session_environment["BASE"] = "1"
    runtime.knowop = knowop
    runtime.launcher_environment["L"] = "1"
    integration = IntegrationBinding.Config()
    integration.name = "i"
    integration.session_env_builder = _session
    quiet = IntegrationBinding.Config()
    quiet.name = "q"
    quiet.session_env_builder = _empty_session
    treatment = _treatment()
    treatment.integrations.extend([integration, quiet])
    evaluation = _config(
        runtime=runtime,
        treatment=treatment,
        output_dir=tmp_path,
    ).make()

    plan = evaluation.prepare_plan(run_id="r", native_revisions={"priml": "abc"})

    assert plan.output_dir == tmp_path / "eval" / "baseline" / "r"
    assert plan.session_env == {"BASE": "1", "RUN": "r"}
    assert plan.launcher_env["L"] == "1"
    assert plan.timeout_seconds == 60.0
    assert plan.native_revisions == {"priml": "abc"}
    monkeypatch.delenv("PATH")
    unchanged = _config(runtime=runtime).make().prepare_plan(run_id="r")
    assert unchanged.launcher_env == {"L": "1"}
    assert unchanged.output_dir == Path(".runs/eval/baseline/r")


def test_the_default_executor_is_a_dry_run(tmp_path: Path) -> None:
    receipt = _config(output_dir=tmp_path).make().run(run_id="r")

    assert (receipt.status, receipt.treatment, receipt.eval_id) == (
        "dry_run",
        "baseline",
        "eval",
    )
    assert receipt.provenance["primary_metric"] == "primary_score"
    written = json_loads((tmp_path / "r.json").read_text(), dict[str, PlainTree])
    assert written["run_id"] == "r"
    assert NoOpExecutor.Config().make().note.startswith("No executor injected")


def _checked(plan: ExecutionPlan) -> None:
    if plan.run_id == "refused":
        raise RuntimeError("integration refused")


def test_a_run_records_its_full_provenance(tmp_path: Path) -> None:
    integration = IntegrationBinding.Config()
    integration.name = "i"
    integration.preflight_check = _checked
    unchecked = IntegrationBinding.Config()
    unchecked.name = "u"
    treatment = _treatment()
    treatment.integrations.extend([unchecked, integration])
    treatment.prompt = _write(tmp_path / "p.md", "P")
    treatment.sagent = SagentSettings.Config()
    treatment.sagent.model_provider = "openai"
    treatment.sagent.model = "m"
    native = NativeRuntimeTarget.Config()
    native.owner = "x"
    native.revision = "r"
    native.repository = tmp_path / "absent"
    native.python = Path(sys.executable)
    runtime = RuntimeBinding.Config()
    runtime.native_runtimes["x"] = native
    stage = FakeStage.Config()
    config = _config(
        treatment=treatment,
        executor=stage,
        lifecycle=Lifecycle.Config(),
        lifecycle_phases=("preflight", "inspect"),
        skills=(_write(tmp_path / "s.md", "s"),),
        output_dir=tmp_path / "out",
        runtime=runtime,
    )

    receipt = config.make().run(run_id="r")

    assert receipt.metrics == {"score": 0.8}
    assert receipt.native_revisions == {"rev": "r"}
    assert receipt.input_digests == {"in": "x"}
    provenance = receipt.provenance
    assert provenance["sagent_model"] == "openai/m"
    assert provenance["prompt_sources"] == [str(tmp_path / "p.md")]
    assert provenance["skill_sources"] == [str(tmp_path / "s.md")]
    assert provenance["lifecycle"] == {"preflight": {"ok": True}}
    assert provenance["diagnostics"] == {"d": 1}
    with pytest.raises(RuntimeError, match="integration refused"):
        config.make().run(run_id="refused")
    runtime.require_native_runtimes = True
    with pytest.raises(RuntimeError, match="native runtime 'x' is invalid"):
        config.make().run(run_id="r2")


def test_validated_native_runtimes_pin_their_revisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validated: list[list[str]] = []

    def validate(runtimes: Mapping[str, NativeRuntimeTarget]) -> None:
        validated.append(list(runtimes))

    monkeypatch.setattr(evaluation_module, "validate_native_runtimes", validate)
    native = NativeRuntimeTarget.Config()
    native.owner = "x"
    native.revision = "abc"
    native.repository = tmp_path
    native.python = Path(sys.executable)
    runtime = RuntimeBinding.Config()
    runtime.native_runtimes["x"] = native
    runtime.require_native_runtimes = True

    receipt = _config(runtime=runtime).make().run(run_id="r")

    assert validated == [["x"]]
    assert receipt.native_revisions == {"x": "abc"}


class Exploding:
    """An executor that always fails."""

    class Config(Fig["Exploding"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        """Raise instead of executing."""
        del eval_run, run_id, plan
        raise RuntimeError("boom")


def test_post_phases_run_even_when_the_executor_fails(tmp_path: Path) -> None:
    evaluation = _config(
        executor=Exploding.Config(),
        lifecycle=Lifecycle.Config(),
        lifecycle_phases=("inspect",),
        output_dir=tmp_path,
    ).make()

    with pytest.raises(RuntimeError, match="boom"):
        evaluation.run(run_id="r")
    assert isinstance(evaluation.lifecycle, Lifecycle)
    assert evaluation.lifecycle.ran == [
        ("inspect", tmp_path / "eval/baseline/r/lifecycle"),
    ]


def test_a_pipeline_needs_both_stages() -> None:
    with pytest.raises(ValueError, match="requires campaign and benchmark"):
        CampaignBenchmarkPipelineExecutor.Config().make()


def _pipeline(
    campaign_status: str = "complete",
    benchmark: FakeStage.Config | None = None,
    *,
    keep_going: bool = False,
) -> CampaignBenchmarkPipelineExecutor.Config:
    config = CampaignBenchmarkPipelineExecutor.Config()
    campaign = FakeStage.Config()
    campaign.status = campaign_status
    config.campaign = campaign
    config.benchmark = benchmark or FakeStage.Config()
    config.run_benchmark_after_campaign_failure = keep_going
    return config


def test_a_pipeline_merges_both_stages(tmp_path: Path) -> None:
    receipt = _config(executor=_pipeline(), output_dir=tmp_path).make().run(run_id="r")

    assert receipt.status == "complete"
    assert receipt.metrics == {"campaign.score": 0.8, "benchmark.score": 0.8}
    assert receipt.native_ids == {"campaign.id": "r", "benchmark.id": "r"}
    assert receipt.artifacts == {"campaign": {"a": 1}, "benchmark": {"a": 1}}


def test_a_pipeline_hands_the_candidate_to_a_candidate_stage(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path)
    campaign.prompt = None
    evaluation = _config(
        campaign=campaign,
        executor=_pipeline(benchmark=CandidateStage.Config()),
    ).make()

    result = evaluation.executor.execute(evaluation, run_id="r")

    assert result.metrics["benchmark.saw"] == ["candidate_manifest"]


def test_an_incomplete_benchmark_makes_the_pipeline_incomplete() -> None:
    benchmark = FakeStage.Config()
    benchmark.status = "failed"
    evaluation = _config(executor=_pipeline(benchmark=benchmark)).make()

    result = evaluation.executor.execute(evaluation, run_id="r")

    assert (result.status, result.failure_reason) == ("incomplete", "bad")


def test_a_failed_campaign_stops_the_pipeline_unless_told_not_to() -> None:
    stopped = _config(executor=_pipeline("failed")).make()
    continued = _config(executor=_pipeline("failed", keep_going=True)).make()

    stop = stopped.executor.execute(stopped, run_id="r")
    keep = continued.executor.execute(continued, run_id="r")

    assert (stop.status, stop.metrics) == ("failed", {"campaign.score": 0.8})
    assert "benchmark" not in stop.artifacts
    assert keep.status == "failed"
    assert keep.metrics["benchmark.score"] == 0.8


def test_the_protocol_runner_runs_every_arm() -> None:
    config = _config(
        treatments=[_treatment("a"), _treatment("b", "runtime.sagent.model=m")],
        treatment=TreatmentSpec.Config(),
    )

    receipts = EvaluationProtocolRunner.run(config, run_id_prefix="p")

    assert [receipt.run_id for receipt in receipts] == ["p-a", "p-b"]
    assert receipts[1].provenance["treatment_overrides"] == ["runtime.sagent.model=m"]
    assert (
        receipts[0].provenance["base_config_sha256"]
        == receipts[1].provenance["base_config_sha256"]
    )
    single = EvaluationProtocolRunner.run(_config())
    assert [receipt.run_id for receipt in single] == ["eval-baseline"]


def test_arms_may_differ_only_where_they_declare() -> None:
    declared = _treatment("b", "runtime.sagent.model=m")
    sneaky = _treatment("b")
    sneaky.target_name = "t"
    differing = _treatment("b")
    differing.prompt = Path("b.md")

    EvaluationProtocolRunner.validate_controls(
        _config(
            treatments=[_treatment("a"), declared],
            treatment=TreatmentSpec.Config(),
        ),
    )
    EvaluationProtocolRunner.validate_controls(
        _config(
            treatments=[_treatment("a"), differing],
            treatment=TreatmentSpec.Config(),
        ),
    )
    other = _config(treatments=[_treatment("a"), _treatment("b")])
    other.treatment = TreatmentSpec.Config()
    other.controls["c"] = 1
    other.inputs = (Path("i.json"),)
    EvaluationProtocolRunner.validate_controls(other)
    derived = _config(
        treatments=[_treatment("a"), _treatment("b", "lifecycle.source=changed")],
        treatment=TreatmentSpec.Config(),
        lifecycle=Mirror.Config(),
    )
    with pytest.raises(
        ValueError,
        match=r"differ outside declared overrides: a vs b: lifecycle\.derived\.0$",
    ):
        EvaluationProtocolRunner.validate_controls(derived)
    EvaluationProtocolRunner.validate_controls(
        _config(
            treatments=[_treatment("a"), _treatment("b", "runtime.sagent.model=x=y")],
            treatment=TreatmentSpec.Config(),
        ),
    )


def test_the_config_digest_is_canonical_json() -> None:
    forward = _config()
    forward.controls.update({"a": 1, "b": 2})
    backward = _config()
    backward.controls.update({"b": 2, "a": 1})

    evaluation = forward.make()

    canonical = json.dumps(
        from_plain(to_plain(evaluation.config), dict[str, PlainTree]),
        sort_keys=True,
        separators=(",", ":"),
    )
    assert (
        evaluation.resolved_config_sha256
        == hashlib.sha256(canonical.encode()).hexdigest()
    )
    assert evaluation.resolved_config_sha256 == backward.make().resolved_config_sha256


def test_a_refinalize_keeps_the_base_digest_and_the_applied_override() -> None:
    config = _config(
        treatments=[_treatment("a"), _treatment("b", "lifecycle.source=changed")],
        selected_treatment="b",
        treatment=TreatmentSpec.Config(),
        lifecycle=Mirror.Config(),
    )
    base = config.copy_tree()

    config.finalize()
    digest = config.base_config_sha256
    config.finalize()

    assert isinstance(config.lifecycle, Mirror.Config)
    assert (config.lifecycle.source, config.lifecycle.derived) == (
        "changed",
        ("changed",),
    )
    assert config.base_config_sha256 == digest
    assert digest == base.finalized().base_config_sha256
    assert digest != config.make().resolved_config_sha256


class Mirror:
    """A component whose finalize copies one field into another."""

    class Config(Fig["Mirror"]):
        source: str = ""
        """The field overrides set."""

        derived: tuple[str, ...] = ()
        """``source`` alone, derived at finalize."""

        @override
        def finalize(self) -> Self:
            self.derived = (self.source,)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.config = config


def test_the_default_executor_reports_a_dry_run() -> None:
    evaluation = _config().make()

    result = NoOpExecutor.Config().make().execute(evaluation, run_id="r")

    assert result == ExecutionResult(
        status="dry_run",
        diagnostics={
            "note": "No executor injected; dry-run only.",
            "treatment": "baseline",
        },
        run_id="r",
    )


def test_the_default_collector_returns_the_execution_unchanged() -> None:
    evaluation = _config().make()
    execution = ExecutionResult(status="complete", run_id="r")

    collected = (
        evaluation_module.PassthroughCollector.Config()
        .make()
        .collect(evaluation, execution=execution, run_id="r")
    )

    assert collected is execution


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_the_plan_carries_the_prompt_skills_and_inputs(tmp_path: Path) -> None:
    benchmark = _component("b")
    benchmark.skills = (_write(tmp_path / "b-skill.md", "bs"),)
    component = _component()
    component.skills = (_write(tmp_path / "k.md", "k"), tmp_path / "c-skill.md")
    evaluation = _config(
        campaign=_campaign(tmp_path),
        benchmark=benchmark,
        components={"example": component},
        inputs=(_write(tmp_path / "in.json", "{}"), tmp_path / "absent.json"),
        skills=(tmp_path / "c-skill.md",),
    ).make()

    plan = evaluation.prepare_plan(run_id="r")

    skills = ("c-skill.md", "absent.md", "b-skill.md", "k.md")
    assert plan.campaign is evaluation.campaign
    assert plan.run_id == "r"
    assert (plan.rendered_prompt, plan.prompt_sources, plan.prompt_sha256) == (
        "C",
        (str(tmp_path / "campaign.md"),),
        _sha("C"),
    )
    assert plan.skill_sources == tuple(str(tmp_path / name) for name in skills)
    assert plan.skill_digests == {
        str(tmp_path / "c-skill.md"): _sha("cs"),
        str(tmp_path / "b-skill.md"): _sha("bs"),
        str(tmp_path / "k.md"): _sha("k"),
    }
    assert plan.input_digests == {"in.json": _sha("{}")}
    assert plan.native_revisions == {}
    assert plan.selected_target is None
    assert plan.treatment_overrides == evaluation.treatment_overrides
    assert plan.base_config_sha256 == evaluation.base_config_sha256
    assert plan.resolved_config_sha256 == evaluation.resolved_config_sha256
    assert plan.launcher_env == evaluation.runtime.local_launcher_environment()
    assert plan.timeout_seconds == evaluation.budget.bounded_duration(None)


def test_the_plan_carries_the_selected_target() -> None:
    target = TrackinizerTarget.Config()
    target.name = "t"
    runtime = RuntimeBinding.Config()
    runtime.targets["t"] = target
    treatment = _treatment()
    treatment.target_name = "t"
    evaluation = _config(runtime=runtime, treatment=treatment).make()

    plan = evaluation.prepare_plan(run_id="r")

    assert plan.selected_target is evaluation.runtime.targets["t"]


def test_the_first_prompt_part_drops_its_separator(tmp_path: Path) -> None:
    campaign = _campaign(tmp_path)
    campaign.prompt = None
    treatment = _treatment()
    treatment.prompt = _write(tmp_path / "tp.md", "P")
    config = _config(
        campaign=campaign,
        prompt_profile=_profile(("e", _write(tmp_path / "e.md", "É"), " + ")),
        treatment=treatment,
    )

    assert config.make().render_prompt() == (
        "É\n\nP",
        (str(tmp_path / "e.md"), str(tmp_path / "tp.md")),
        _sha("É\n\nP"),
    )


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
