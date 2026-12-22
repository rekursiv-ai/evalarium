from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Self, override

import hashlib
import json
import sys

from configgle import Fig, InlineConfig, Makes
from treekle import PlainTree, from_plain, json_loads, to_plain

import pytest

from evalarium.experimental.gabriel.campaigns.core.config.campaign import (
    Campaign,
    PromptBlock,
    PromptProfile,
)
from evalarium.experimental.gabriel.campaigns.core.config.runtime import (
    KnowOpRuntime,
    NativeRuntimeTarget,
    RuntimeBinding,
    SagentSettings,
    TrackinizerTarget,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.results import (
    ExecutionResult,
)
from evalarium.experimental.gabriel.evals.core.config import (
    evaluation as evaluation_module,
)
from evalarium.experimental.gabriel.evals.core.config.evaluation import (
    CampaignBenchmarkPipelineExecutor,
    EvalComponent,
    Evaluation,
    EvaluationProtocolRunner,
    NoOpExecutor,
)
from evalarium.experimental.gabriel.evals.core.config.treatments import (
    IntegrationBinding,
    TreatmentSpec,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from evalarium.experimental.gabriel.evals.core.config.plan import ExecutionPlan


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
        (
            {"lifecycle_phases": ("teardown", "x")},
            "unsupported lifecycle phases: teardown, x",
        ),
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
        """The words of ``source``, derived at finalize."""

        @override
        def finalize(self) -> Self:
            self.derived = tuple(self.source.split())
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


def _made_treatment() -> TreatmentSpec:
    return _treatment().make()


def test_an_evaluation_keeps_its_identity_and_settings() -> None:
    config = _config(
        objective="Measure well.",
        higher_is_better=False,
        benchmark=_component("single"),
    )

    evaluation = config.make()

    assert evaluation.objective == "Measure well."
    assert evaluation.higher_is_better is False
    assert evaluation.benchmarks["single"] is evaluation.benchmark
    assert len(evaluation.base_config_sha256) == 64
    assert len(evaluation.resolved_config_sha256) == 64
    assert evaluation.treatment_overrides == ()


def test_an_inline_treatment_declares_no_overrides() -> None:
    evaluation = _config(treatment=InlineConfig(_made_treatment)).make()

    assert evaluation.treatment.name == "baseline"
    assert evaluation.treatment_overrides == ()


class PhaseRecorder:
    """A target lifecycle implementing every phase, recording each call."""

    class Config(Fig["PhaseRecorder"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        self.ran: list[tuple[str, Path | None]] = []

    def preflight(self, *, evidence_dir: Path | None = None) -> dict[str, PlainTree]:
        return self._record("preflight", evidence_dir)

    def prepare(self, *, evidence_dir: Path | None = None) -> dict[str, PlainTree]:
        return self._record("prepare", evidence_dir)

    def restore(self, *, evidence_dir: Path | None = None) -> dict[str, PlainTree]:
        return self._record("restore", evidence_dir)

    def inspect(self, *, evidence_dir: Path | None = None) -> dict[str, PlainTree]:
        return self._record("inspect", evidence_dir)

    def collect_artifacts(
        self,
        *,
        evidence_dir: Path | None = None,
    ) -> dict[str, PlainTree]:
        return self._record("collect_artifacts", evidence_dir)

    def _record(self, phase: str, evidence_dir: Path | None) -> dict[str, PlainTree]:
        self.ran.append((phase, evidence_dir))
        return {"phase": phase}


class PhaseMarkingStage(FakeStage):
    """A stage that marks, in the lifecycle's record, when it executed."""

    class Config(Makes["PhaseMarkingStage"], FakeStage.Config):
        pass

    @override
    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        assert isinstance(eval_run.lifecycle, PhaseRecorder)
        assert plan is not None
        eval_run.lifecycle.ran.append(("execute", plan.output_dir))
        return super().execute(eval_run, run_id=run_id, plan=plan)


class RecordingCollector:
    """A collector recording the evaluations and run ids it was handed."""

    class Config(Fig["RecordingCollector"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        self.calls: list[tuple[Evaluation, str]] = []

    def collect(
        self,
        eval_run: Evaluation,
        *,
        execution: ExecutionResult,
        run_id: str,
    ) -> ExecutionResult:
        self.calls.append((eval_run, run_id))
        return execution


def _accept_native_runtimes(runtimes: Mapping[str, NativeRuntimeTarget]) -> None:
    del runtimes


def test_pre_phases_run_before_the_executor_and_post_phases_after(
    tmp_path: Path,
) -> None:
    evaluation = _config(
        executor=PhaseMarkingStage.Config(),
        lifecycle=PhaseRecorder.Config(),
        lifecycle_phases=(
            "restore",
            "collect_artifacts",
            "prepare",
            "inspect",
            "preflight",
        ),
        output_dir=tmp_path,
    ).make()

    receipt = evaluation.run(run_id="r")

    evidence = tmp_path / "eval" / "baseline" / "r" / "lifecycle"
    assert isinstance(evaluation.lifecycle, PhaseRecorder)
    assert evaluation.lifecycle.ran == [
        ("restore", evidence),
        ("prepare", evidence),
        ("preflight", evidence),
        ("execute", evidence.parent),
        ("collect_artifacts", evidence),
        ("inspect", evidence),
    ]
    assert receipt.provenance["lifecycle"] == {
        phase: {"phase": phase}
        for phase in ("restore", "prepare", "preflight", "collect_artifacts", "inspect")
    }


def test_a_receipt_carries_every_provenance_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        evaluation_module,
        "validate_native_runtimes",
        _accept_native_runtimes,
    )
    runtime = RuntimeBinding.Config()
    runtime.require_native_runtimes = True
    for name, revision in (("rev", "plan"), ("x", "abc")):
        native = NativeRuntimeTarget.Config()
        native.owner = name
        native.revision = revision
        native.repository = tmp_path
        native.python = Path(sys.executable)
        runtime.native_runtimes[name] = native
    treatment = _treatment()
    treatment.sagent = SagentSettings.Config()
    treatment.sagent.model_provider = "openai"
    skill = _write(tmp_path / "s.md", "s")
    inputs = (_write(tmp_path / "in", "{}"), _write(tmp_path / "other.json", "[]"))
    config = _config(
        campaign=_campaign(tmp_path),
        treatment=treatment,
        executor=FakeStage.Config(),
        collector=RecordingCollector.Config(),
        runtime=runtime,
        skills=(skill,),
        inputs=inputs,
        primary_metric="accuracy",
        higher_is_better=False,
        output_dir=tmp_path / "out",
    )
    evaluation = config.make()

    receipt = evaluation.run(run_id="r")

    assert isinstance(evaluation.collector, RecordingCollector)
    assert evaluation.collector.calls == [(evaluation, "r")]
    assert (
        receipt.campaign_id,
        receipt.eval_id,
        receipt.treatment,
        receipt.run_id,
    ) == ("camp", "eval", "baseline", "r")
    assert receipt.native_revisions == {"rev": "r", "x": "abc"}
    assert receipt.input_digests == {
        "in": "x",
        "other.json": evaluation.compute_input_digests()["other.json"],
    }
    provenance = receipt.provenance
    assert provenance["prompt_sha256"] == evaluation.render_prompt()[2]
    assert provenance["skill_digests"] == evaluation.compute_skill_digests()
    assert str(skill) in evaluation.compute_skill_digests()
    assert provenance["config"] == from_plain(
        to_plain(evaluation.config),
        dict[str, PlainTree],
    )
    assert provenance["treatment_overrides"] == []
    assert provenance["base_config_sha256"] == evaluation.base_config_sha256
    assert provenance["resolved_config_sha256"] == evaluation.resolved_config_sha256
    assert (provenance["primary_metric"], provenance["higher_is_better"]) == (
        "accuracy",
        False,
    )
    assert "sagent_model" not in provenance
    written = json_loads(
        (tmp_path / "out" / "r.json").read_bytes(),
        dict[str, PlainTree],
    )
    assert written["provenance"] == json_loads(
        json.dumps(to_plain(provenance)),
        dict[str, PlainTree],
    )


def test_a_run_without_an_id_names_itself_after_its_treatment(tmp_path: Path) -> None:
    receipt = _config(output_dir=tmp_path).make().run()

    treatment, _, suffix = receipt.run_id.partition("-")
    assert (treatment, len(suffix)) == ("baseline", 8)
    assert int(suffix, 16) >= 0
    assert (tmp_path / f"{receipt.run_id}.json").is_file()
    assert set(receipt.provenance) == {
        "diagnostics",
        "config",
        "treatment_overrides",
        "base_config_sha256",
        "resolved_config_sha256",
        "primary_metric",
        "higher_is_better",
    }


class CampaignRunStage(FakeStage):
    """A campaign stage reporting its own run id and provenance."""

    class Config(Makes["CampaignRunStage"], FakeStage.Config):
        run_id: str = ""
        """The run id it reports; empty reports none."""

    @override
    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        assert isinstance(self.config, CampaignRunStage.Config)
        assert plan is not None
        self.plans.append(plan)
        result = super().execute(eval_run, run_id=run_id, plan=plan)
        return ExecutionResult(
            status="dry_run",
            artifacts=result.artifacts,
            metrics=result.metrics,
            native_ids=result.native_ids,
            native_revisions=result.native_revisions,
            input_digests=result.input_digests,
            provenance={"p": 1},
            run_id=self.config.run_id or None,
        )

    @override
    def __init__(self, config: FakeStage.Config) -> None:
        super().__init__(config)
        self.plans: list[ExecutionPlan] = []


class CandidateRecorder(FakeStage):
    """A benchmark stage recording the plan and candidate it was handed."""

    class Config(Makes["CandidateRecorder"], FakeStage.Config):
        pass

    def execute_with_candidate(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan,
        candidate: Mapping[str, PlainTree],
    ) -> ExecutionResult:
        self.handed.append((eval_run, run_id, plan, dict(candidate)))
        return self.execute(eval_run, run_id=run_id, plan=plan)

    @override
    def __init__(self, config: FakeStage.Config) -> None:
        super().__init__(config)
        self.handed: list[
            tuple[Evaluation, str, ExecutionPlan, dict[str, PlainTree]]
        ] = []


@pytest.mark.parametrize(
    ("with_campaign", "campaign_run", "campaign_name", "manifest_run"),
    [(True, "c-run", "camp", "c-run"), (False, "", "eval", "r")],
)
def test_a_candidate_stage_receives_the_whole_campaign_manifest(
    tmp_path: Path,
    with_campaign: bool,
    campaign_run: str,
    campaign_name: str,
    manifest_run: str,
) -> None:
    pipeline = CampaignBenchmarkPipelineExecutor.Config()
    campaign_stage = CampaignRunStage.Config()
    campaign_stage.run_id = campaign_run
    pipeline.campaign = campaign_stage
    pipeline.benchmark = CandidateRecorder.Config()
    campaign = _campaign(tmp_path) if with_campaign else None
    evaluation = _config(campaign=campaign, executor=pipeline).make()
    plan = evaluation.prepare_plan(run_id="r")
    executor = evaluation.executor
    assert isinstance(executor, CampaignBenchmarkPipelineExecutor)
    assert isinstance(executor.campaign, CampaignRunStage)
    assert isinstance(executor.benchmark, CandidateRecorder)

    result = executor.execute(evaluation, run_id="r", plan=plan)

    assert executor.campaign.plans == [plan]
    manifest: dict[str, PlainTree] = {
        "schema": "rekursiv.candidate_manifest.v1",
        "evaluation_id": "eval",
        "run_id": manifest_run,
        "campaign": campaign_name,
        "status": "dry_run",
        "artifacts": {"a": 1},
        "metrics": {"score": 0.8},
        "native_ids": {"id": "r"},
        "native_revisions": {"rev": "r"},
        "input_digests": {"in": "x"},
        "provenance": {"p": 1},
    }
    assert executor.benchmark.handed == [
        (evaluation, "r", plan, {"candidate_manifest": manifest}),
    ]
    assert (result.status, result.run_id) == ("complete", "r")


def test_an_undeclared_invocation_treatment_applies_its_overrides() -> None:
    evaluation = _config(treatment=_treatment("solo", "runtime.sagent.model=m")).make()

    assert evaluation.treatment_overrides == ("runtime.sagent.model=m",)
    assert evaluation.runtime.sagent.model == "m"


class RecordingStage:
    """A stage returning a result keyed by ``key``, recording every call."""

    class Config(Fig["RecordingStage"]):
        key: str = "c"
        """The key of every result field."""

        status: str = "complete"
        """The result's status."""

        failure_reason: str | None = None
        """The result's failure reason."""

        run_id: str | None = None
        """The result's run id."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.calls: list[tuple[Evaluation, str, ExecutionPlan | None]] = []

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        self.calls.append((eval_run, run_id, plan))
        key = self.config.key
        return ExecutionResult(
            status=self.config.status,
            artifacts={key: 1},
            metrics={key: 1.0},
            diagnostics={key: 2},
            failure_reason=self.config.failure_reason,
            native_ids={key: "i"},
            native_revisions={key: "v"},
            input_digests={key: "d"},
            run_id=self.config.run_id,
        )


def _stage(
    key: str,
    status: str = "complete",
    *,
    failure_reason: str | None = None,
    run_id: str | None = None,
) -> RecordingStage.Config:
    config = RecordingStage.Config()
    config.key = key
    config.status = status
    config.failure_reason = failure_reason
    config.run_id = run_id
    return config


def _recording_pipeline(
    campaign: RecordingStage.Config,
    benchmark: RecordingStage.Config,
    *,
    keep_going: bool = False,
) -> tuple[Evaluation, CampaignBenchmarkPipelineExecutor]:
    config = CampaignBenchmarkPipelineExecutor.Config()
    config.campaign = campaign
    config.benchmark = benchmark
    config.run_benchmark_after_campaign_failure = keep_going
    evaluation = _config(executor=config).make()
    assert isinstance(evaluation.executor, CampaignBenchmarkPipelineExecutor)
    return evaluation, evaluation.executor


def _recorded(stage: object) -> RecordingStage:
    assert isinstance(stage, RecordingStage)
    return stage


@pytest.mark.parametrize("missing", ["campaign", "benchmark"])
def test_a_pipeline_with_one_stage_is_refused(missing: str) -> None:
    config = CampaignBenchmarkPipelineExecutor.Config()
    config.campaign = _stage("c")
    config.benchmark = _stage("b")
    setattr(config, missing, None)

    with pytest.raises(ValueError, match="requires campaign and benchmark"):
        config.make()


@pytest.mark.parametrize(
    ("campaign_reason", "benchmark_reason", "reason"),
    [(None, None, None), ("c-note", None, "c-note"), ("c-note", "b-bad", "b-bad")],
)
def test_a_pipeline_merges_every_field_of_both_stages(
    campaign_reason: str | None,
    benchmark_reason: str | None,
    reason: str | None,
) -> None:
    evaluation, pipeline = _recording_pipeline(
        _stage("c", failure_reason=campaign_reason, run_id="camp-run"),
        _stage("b", failure_reason=benchmark_reason),
    )
    plan = evaluation.prepare_plan(run_id="r")

    result = pipeline.execute(evaluation, run_id="r", plan=plan)

    assert result == ExecutionResult(
        status="complete",
        artifacts={"campaign": {"c": 1}, "benchmark": {"b": 1}},
        metrics={"campaign.c": 1.0, "benchmark.b": 1.0},
        diagnostics={"campaign": {"c": 2}, "benchmark": {"b": 2}},
        failure_reason=reason,
        native_ids={"campaign.c": "i", "benchmark.b": "i"},
        native_revisions={"campaign.c": "v", "benchmark.b": "v"},
        input_digests={"c": "d", "b": "d"},
        run_id="r",
    )
    assert _recorded(pipeline.campaign).calls == [(evaluation, "r", plan)]
    assert _recorded(pipeline.benchmark).calls == [(evaluation, "r", plan)]


def test_both_stages_share_the_plan_the_pipeline_prepares() -> None:
    evaluation, pipeline = _recording_pipeline(_stage("c"), _stage("b"))

    pipeline.execute(evaluation, run_id="r")

    [(_, _, campaign_plan)] = _recorded(pipeline.campaign).calls
    [(_, _, benchmark_plan)] = _recorded(pipeline.benchmark).calls
    assert campaign_plan is not None
    assert campaign_plan.run_id == "r"
    assert benchmark_plan is campaign_plan


@pytest.mark.parametrize(
    ("campaign_status", "benchmark_status", "status"),
    [
        ("dry_run", "complete", "complete"),
        ("complete", "failed", "incomplete"),
        ("dry_run", "dry_run", "incomplete"),
    ],
)
def test_a_successful_campaign_runs_the_benchmark(
    campaign_status: str,
    benchmark_status: str,
    status: str,
) -> None:
    evaluation, pipeline = _recording_pipeline(
        _stage("c", campaign_status),
        _stage("b", benchmark_status),
    )

    result = pipeline.execute(evaluation, run_id="r")

    assert result.status == status
    assert len(_recorded(pipeline.benchmark).calls) == 1


def test_a_failed_campaign_stops_with_only_its_own_result() -> None:
    evaluation, pipeline = _recording_pipeline(
        _stage("c", "failed", failure_reason="c-bad", run_id="camp-run"),
        _stage("b"),
    )

    result = pipeline.execute(evaluation, run_id="r")

    assert result == ExecutionResult(
        status="failed",
        artifacts={"campaign": {"c": 1}},
        metrics={"campaign.c": 1.0},
        diagnostics={"campaign": {"c": 2}},
        failure_reason="c-bad",
        native_ids={"campaign.c": "i"},
        native_revisions={"campaign.c": "v"},
        input_digests={"c": "d"},
        run_id="r",
    )
    assert _recorded(pipeline.benchmark).calls == []


def test_a_failed_campaign_keeps_its_status_when_the_benchmark_runs() -> None:
    evaluation, pipeline = _recording_pipeline(
        _stage("c", "failed", failure_reason="c-bad"),
        _stage("b"),
        keep_going=True,
    )

    result = pipeline.execute(evaluation, run_id="r")

    assert (result.status, result.failure_reason) == ("failed", "c-bad")
    assert len(_recorded(pipeline.benchmark).calls) == 1


class RecordingCandidateStage(RecordingStage):
    """A recording stage that also accepts the campaign's candidate."""

    class Config(Makes["RecordingCandidateStage"], RecordingStage.Config):
        pass

    def execute_with_candidate(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan,
        candidate: Mapping[str, PlainTree],
    ) -> ExecutionResult:
        del candidate
        return self.execute(eval_run, run_id=run_id, plan=plan)


def test_a_candidate_stage_runs_for_the_evaluation_and_run() -> None:
    benchmark = RecordingCandidateStage.Config()
    benchmark.key = "b"
    evaluation, pipeline = _recording_pipeline(_stage("c"), benchmark)
    plan = evaluation.prepare_plan(run_id="r")

    pipeline.execute(evaluation, run_id="r", plan=plan)

    assert _recorded(pipeline.benchmark).calls == [(evaluation, "r", plan)]


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
