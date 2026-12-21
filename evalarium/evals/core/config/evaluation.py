"""Executable evaluation orchestration and the ExecutionPlan handoff contract."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, MutableSequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Self, override, runtime_checkable

import hashlib
import json
import uuid

from configgle import Fig, Makeable, apply_overrides
from treekle import to_plain

from evalarium.campaigns.core.config.campaign import Campaign, PromptProfile
from evalarium.campaigns.core.config.runtime import (
    ExecutionBudget,
    RuntimeBinding,
    TrackinizerTarget,
)
from evalarium.campaigns.core.evidence.receipts import RunReceipt
from evalarium.campaigns.core.evidence.revisions import sha256
from evalarium.campaigns.core.runtime.results import ExecutionResult
from evalarium.evals.core.config.treatments import TreatmentSpec
from evalarium.evals.core.evidence import CandidateManifest


PRE_RUN_LIFECYCLE_PHASES = frozenset({"preflight", "prepare", "restore"})
POST_RUN_LIFECYCLE_PHASES = frozenset(
    {"inspect", "collect_artifacts", "teardown", "cleanup", "close"},
)


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Prepared handoff passed from Evaluation to executors and integrations.

    Built once per run so that rendered prompt bytes, SHA-256 provenance,
    resolved target, timeout bounds, and environments never diverge between
    ``Evaluation.run()`` and the executor that invokes the native CLI.
    """

    eval_run: "Evaluation"
    run_id: str
    output_dir: Path
    rendered_prompt: str
    prompt_sources: tuple[str, ...]
    prompt_sha256: str | None
    skill_sources: tuple[str, ...]
    skill_digests: Mapping[str, str]
    launcher_env: Mapping[str, str]
    session_env: Mapping[str, str]
    timeout_seconds: float | None
    native_revisions: Mapping[str, str]
    selected_target: TrackinizerTarget | None
    input_digests: Mapping[str, str] = field(default_factory=dict)
    treatment_overrides: tuple[str, ...] = ()
    base_config_sha256: str | None = None
    resolved_config_sha256: str | None = None


@runtime_checkable
class ExecutorProtocol(Protocol):
    """Injectable execution backend invoked by Evaluation.run()."""

    def execute(self, eval_run: Evaluation, *, run_id: str) -> ExecutionResult:
        """Execute ``eval_run`` and return a normalized ExecutionResult."""
        ...


@runtime_checkable
class CollectorProtocol(Protocol):
    """Injectable result collector invoked after execution."""

    def collect(
        self,
        eval_run: Evaluation,
        *,
        execution: ExecutionResult,
        run_id: str,
    ) -> ExecutionResult:
        """Collect metrics/artifacts for ``execution`` into a normalized result."""
        ...


class NoOpExecutor:
    """Default dry-run executor returning a skipped ExecutionResult."""

    class Config(Fig["NoOpExecutor"]):
        status: str = "dry_run"
        """Status written to the emitted ExecutionResult."""

        note: str = "No executor injected; dry-run only."
        """Diagnostic message recorded on the result."""

    def __init__(self, config: Config) -> None:
        self.status = config.status
        self.note = config.note

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        """Return a dry-run ExecutionResult without invoking native tools."""
        del plan
        return ExecutionResult(
            status=self.status,
            diagnostics={"note": self.note, "treatment": eval_run.treatment.name},
            run_id=run_id,
        )


class PassthroughCollector:
    """Default collector that leaves ExecutionResult unchanged."""

    class Config(Fig["PassthroughCollector"]):
        pass

    def __init__(self, config: Config) -> None:
        self.config = config

    def collect(
        self,
        eval_run: Evaluation,
        *,
        execution: ExecutionResult,
        run_id: str,
    ) -> ExecutionResult:
        """Return ``execution`` unchanged."""
        del eval_run, run_id
        return execution


class CampaignBenchmarkPipelineExecutor:
    """Sequence an independent campaign executor and benchmark executor.

    This is the evaluation-owned composition boundary. Campaign adapters still
    own swarm/native execution, benchmark adapters still own panel execution
    and scoring, and this class only transfers the campaign result between
    them and merges their normalized receipts.
    """

    class Config(Fig["CampaignBenchmarkPipelineExecutor"]):
        campaign: Makeable[ExecutorProtocol] | None = None
        """Executor for the campaign/swarm stage."""

        benchmark: Makeable[ExecutorProtocol] | None = None
        """Executor for the benchmark stage."""

        run_benchmark_after_campaign_failure: bool = False
        """Whether the benchmark should run after a failed campaign stage."""

    def __init__(self, config: Config) -> None:
        if config.campaign is None or config.benchmark is None:
            raise ValueError(
                "campaign-benchmark pipeline requires campaign and benchmark executors",
            )
        self.campaign = config.campaign.make()
        self.benchmark = config.benchmark.make()
        self.run_benchmark_after_campaign_failure = (
            config.run_benchmark_after_campaign_failure
        )

    @staticmethod
    def _invoke(
        executor: Any,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan,
    ) -> ExecutionResult:
        execute = executor.execute
        try:
            result = execute(eval_run, run_id=run_id, plan=plan)
        except TypeError as error:
            if "unexpected keyword argument 'plan'" not in str(error):
                raise
            result = execute(eval_run, run_id=run_id)
        return (
            result
            if isinstance(result, ExecutionResult)
            else ExecutionResult(
                status="failed",
                failure_reason="pipeline stage must return ExecutionResult",
                run_id=run_id,
            )
        )

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        """Run campaign first, then benchmark against its candidate context."""
        resolved_plan = plan or eval_run.prepare_plan(run_id=run_id)
        campaign_result = self._invoke(
            self.campaign,
            eval_run,
            run_id=run_id,
            plan=resolved_plan,
        )
        if (
            campaign_result.status not in {"complete", "dry_run"}
            and not self.run_benchmark_after_campaign_failure
        ):
            return ExecutionResult(
                status=campaign_result.status,
                artifacts={"campaign": dict(campaign_result.artifacts)},
                metrics={
                    f"campaign.{key}": value
                    for key, value in campaign_result.metrics.items()
                },
                diagnostics={"campaign": dict(campaign_result.diagnostics)},
                failure_reason=campaign_result.failure_reason,
                native_ids={
                    f"campaign.{key}": value
                    for key, value in campaign_result.native_ids.items()
                },
                native_revisions={
                    f"campaign.{key}": value
                    for key, value in campaign_result.native_revisions.items()
                },
                input_digests=dict(campaign_result.input_digests),
                run_id=run_id,
            )

        candidate_manifest = CandidateManifest.from_execution(
            evaluation_id=eval_run.name,
            campaign=eval_run.campaign.name
            if eval_run.campaign is not None
            else eval_run.name,
            run_id=campaign_result.run_id or run_id,
            execution=campaign_result,
        )
        candidate = {"candidate_manifest": candidate_manifest.as_dict()}
        execute_with_candidate = getattr(self.benchmark, "execute_with_candidate", None)
        if callable(execute_with_candidate):
            benchmark_result = execute_with_candidate(
                eval_run,
                run_id=run_id,
                plan=resolved_plan,
                candidate=candidate,
            )
        else:
            benchmark_result = self._invoke(
                self.benchmark,
                eval_run,
                run_id=run_id,
                plan=resolved_plan,
            )

        return ExecutionResult(
            status=(
                "complete"
                if campaign_result.status in {"complete", "dry_run"}
                and benchmark_result.status == "complete"
                else "incomplete"
                if campaign_result.status in {"complete", "dry_run"}
                else campaign_result.status
            ),
            artifacts={
                "campaign": dict(campaign_result.artifacts),
                "benchmark": dict(benchmark_result.artifacts),
            },
            metrics={
                **{
                    f"campaign.{key}": value
                    for key, value in campaign_result.metrics.items()
                },
                **{
                    f"benchmark.{key}": value
                    for key, value in benchmark_result.metrics.items()
                },
            },
            diagnostics={
                "campaign": dict(campaign_result.diagnostics),
                "benchmark": dict(benchmark_result.diagnostics),
            },
            failure_reason=(
                benchmark_result.failure_reason or campaign_result.failure_reason
            ),
            native_ids={
                **{
                    f"campaign.{key}": value
                    for key, value in campaign_result.native_ids.items()
                },
                **{
                    f"benchmark.{key}": value
                    for key, value in benchmark_result.native_ids.items()
                },
            },
            native_revisions={
                **{
                    f"campaign.{key}": value
                    for key, value in campaign_result.native_revisions.items()
                },
                **{
                    f"benchmark.{key}": value
                    for key, value in benchmark_result.native_revisions.items()
                },
            },
            input_digests={
                **dict(campaign_result.input_digests),
                **dict(benchmark_result.input_digests),
            },
            run_id=run_id,
        )


class EvalComponent:
    """Reference to a reusable component composed by an eval.

    Components are references rather than native implementations. This lets an
    eval compose a benchmark, judge, shared input program, or future component
    without making the campaign runtime own that component's model.
    """

    class Config(Fig["EvalComponent"]):
        kind: str = ""
        """Component kind, such as ``benchmark`` or ``judge``."""

        name: str = ""
        """Stable component identity within the eval."""

        factory: str | None = None
        """Optional dotted ``module.attribute`` factory reference."""

        manifest: Path | None = None
        """Optional factual manifest or component metadata path."""

        skills: tuple[Path, ...] = ()
        """Optional component-owned skill files."""

        @override
        def finalize(self) -> Self:
            if not self.kind.strip() or not self.name.strip():
                raise ValueError("eval component kind and name must not be empty")
            if self.factory is not None:
                normalized = self.factory.replace(":", ".", 1)
                module, separator, attribute = normalized.rpartition(".")
                if (
                    not separator
                    or not module
                    or not attribute
                    or any(not part.isidentifier() for part in module.split("."))
                    or any(not part.isidentifier() for part in attribute.split("."))
                ):
                    raise ValueError(
                        "eval component factory must use module.attribute syntax "
                        "(legacy module:attribute is accepted): "
                        f"{self.factory!r}",
                    )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.kind = config.kind
        self.name = config.name
        self.factory = config.factory
        self.manifest = config.manifest
        self.skills = config.skills


class Evaluation:
    """Executable evaluation protocol built around Configgle & Treekle.

    An evaluation may compose a campaign, a benchmark, both, or future typed
    components. Campaign-specific execution remains available through the
    injected executors; the evaluation itself is the composition boundary.
    """

    class Config(Fig["Evaluation"]):
        name: str = ""
        """Evaluation protocol identifier."""

        objective: str = ""
        """Controlled scientific question answered by this eval."""

        campaign: Makeable[Campaign] | None = None
        """Optional swarm campaign being evaluated."""

        benchmark: Makeable[EvalComponent] | None = None
        """Optional holistic benchmark composed by this eval."""

        benchmarks: MutableMapping[str, Makeable[EvalComponent]] = field(
            default_factory=dict,
        )
        """Named benchmark components composed by this eval."""

        components: MutableMapping[str, Makeable[EvalComponent]] = field(
            default_factory=dict,
        )
        """Additional reusable components composed by this eval."""

        runtime: Makeable[RuntimeBinding] = field(default_factory=RuntimeBinding.Config)
        """Operator runtime topology and pinned native checkouts."""

        treatment: Makeable[TreatmentSpec] = field(default_factory=TreatmentSpec.Config)
        """Treatment arm executed by this invocation."""

        treatments: MutableSequence[Makeable[TreatmentSpec]] = field(
            default_factory=list,
        )
        """All treatment arms declared by the evaluation protocol."""

        selected_treatment: str | None = None
        """Optional declared treatment name selected for this invocation."""

        budget: Makeable[ExecutionBudget] = field(
            default_factory=ExecutionBudget.Config,
        )
        """Wall-clock and cost limits enforced on this run."""

        executor: Makeable[ExecutorProtocol] = field(
            default_factory=NoOpExecutor.Config,
        )
        """Injectable native or fake execution backend."""

        collector: Makeable[CollectorProtocol] = field(
            default_factory=PassthroughCollector.Config,
        )
        """Injectable collector normalizing metrics into the receipt."""

        lifecycle: Makeable[Any] | None = None
        """Optional injectable target lifecycle adapter (preflight/prepare/restore/inspect/collect_artifacts)."""

        lifecycle_phases: tuple[str, ...] = ()
        """Ordered lifecycle phases executed around the executor."""

        primary_metric: str = "primary_score"
        """Metric key compared across treatments."""

        higher_is_better: bool = True
        """Whether larger values of primary_metric are better."""

        prompt_profile: Makeable[PromptProfile] | None = None
        """Optional base Configgle PromptProfile shared across arms."""

        prompts: tuple[Path, ...] = ()
        """Ordered eval-level prompt files."""

        skills: tuple[Path, ...] = ()
        """Ordered eval-level skill files."""

        inputs: tuple[Path, ...] = ()
        """Immutable input manifests referenced by this eval."""

        controls: MutableMapping[str, Any] = field(default_factory=dict)
        """Declared experimental controls held fixed across arms."""

        output_dir: Path | None = None
        """Optional directory where RunReceipt JSON is written."""

        @override
        def finalize(self) -> Self:
            return super().finalize()

    def __init__(self, config: Config) -> None:
        if not config.name.strip() or not config.objective.strip():
            raise ValueError("eval name and objective must not be empty")
        if not config.primary_metric.strip():
            raise ValueError("eval primary_metric must not be empty")
        base_snapshot = config.finalized()
        base_snapshot.selected_treatment = None
        base_config_sha256 = self._config_digest(base_snapshot)
        config, treatment_overrides = self._apply_selected_treatment_overrides(config)
        self.config = config
        self.treatment_overrides = treatment_overrides
        self.base_config_sha256 = base_config_sha256
        self.resolved_config_sha256 = self._config_digest(config)
        self.name = config.name
        self.objective = config.objective
        self.campaign = config.campaign.make() if config.campaign is not None else None
        self.benchmark = (
            config.benchmark.make() if config.benchmark is not None else None
        )
        self.benchmarks = {
            key: benchmark.make() for key, benchmark in config.benchmarks.items()
        }
        if self.benchmark is not None:
            if "benchmark" in self.benchmarks:
                raise ValueError("benchmark component name 'benchmark' is reserved")
            self.benchmarks.setdefault(self.benchmark.name, self.benchmark)
        self.components = {
            key: component.make() for key, component in config.components.items()
        }
        if (
            self.campaign is None
            and self.benchmark is None
            and not self.benchmarks
            and not self.components
        ):
            raise ValueError(
                "eval must compose at least one campaign, benchmark, or component",
            )
        declared_treatments = tuple(item.make() for item in config.treatments)
        declared_names = {treatment.name for treatment in declared_treatments}
        if len(declared_names) != len(declared_treatments):
            raise ValueError("evaluation treatment names must be unique")
        raw_selected = config.treatment
        selected = (
            raw_selected.make() if getattr(raw_selected, "name", "").strip() else None
        )
        if declared_treatments:
            if config.selected_treatment is not None:
                if config.selected_treatment not in declared_names:
                    raise ValueError(
                        f"selected treatment {config.selected_treatment!r} is not declared",
                    )
                selected = next(
                    item
                    for item in declared_treatments
                    if item.name == config.selected_treatment
                )
            elif selected is not None:
                if selected.name not in declared_names:
                    raise ValueError(
                        f"invocation treatment {selected.name!r} is not declared",
                    )
            else:
                selected = declared_treatments[0]
        else:
            if selected is None:
                raise ValueError("evaluation requires a treatment arm")
            declared_treatments = (selected,)
        self.treatments = declared_treatments
        self.treatment = selected
        self.runtime = config.runtime.make()
        self.sagent = self.treatment.sagent or self.runtime.sagent
        self.budget = config.budget.make()
        self.executor = config.executor.make()
        self.collector = config.collector.make()
        self.lifecycle = (
            config.lifecycle.make() if config.lifecycle is not None else None
        )
        self.lifecycle_phases = config.lifecycle_phases
        self.primary_metric = config.primary_metric
        self.higher_is_better = config.higher_is_better
        self.output_dir = config.output_dir

        if (
            self.treatment.target_name is not None
            and self.runtime.targets
            and self.treatment.target_name not in self.runtime.targets
        ):
            raise ValueError(
                f"treatment {self.treatment.name!r} selects unknown target "
                f"{self.treatment.target_name!r}",
            )

    @staticmethod
    def _config_digest(config: Config) -> str:
        """Hash a JSON-safe Treekle representation of a Configgle config."""
        plain = to_plain(config, dialect="json")
        encoded = json.dumps(
            plain,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _apply_selected_treatment_overrides(
        config: Config,
    ) -> tuple[Config, tuple[str, ...]]:
        """Resolve the selected arm's typed Configgle overlays on a copy."""
        selected_name = config.selected_treatment
        selected_config = config.treatment
        if selected_name is not None:
            for treatment in config.treatments:
                if getattr(treatment, "name", "") == selected_name:
                    selected_config = treatment
                    break
        overrides = tuple(getattr(selected_config, "overrides", ()))
        if not overrides:
            return config, ()
        resolved = config.finalized()
        apply_overrides(resolved, list(overrides))
        if selected_name is not None:
            resolved.selected_treatment = selected_name
        return resolved, overrides

    @property
    def selected_target(self) -> TrackinizerTarget | None:
        """Return the Trackinizer target selected by this treatment, if any."""
        if self.treatment.target_name is None:
            return None
        return self.runtime.targets.get(self.treatment.target_name)

    def render_prompt(self) -> tuple[str, tuple[str, ...], str | None]:
        """Compose ordered prompt sources and compute their SHA-256 digest."""
        chunks: list[str] = []
        sources: list[str] = []

        def _append(path: Path, separator: str = "\n\n") -> None:
            if not path.is_file():
                return
            text = path.read_text(encoding="utf-8")
            chunks.append((separator + text) if chunks else text)
            sources.append(str(path))

        if self.campaign is not None and self.campaign.config.prompt is not None:
            _append(self.campaign.config.prompt)
        if self.config.prompt_profile is not None:
            profile = self.config.prompt_profile.make()
            for block in profile.blocks:
                _append(block.path, block.separator_before)
        for prompt_path in self.config.prompts:
            _append(prompt_path)
        if self.treatment.config.prompt_profile is not None:
            profile = self.treatment.config.prompt_profile.make()
            for block in profile.blocks:
                _append(block.path, block.separator_before)
        if self.treatment.config.prompt is not None:
            _append(self.treatment.config.prompt)

        if not chunks:
            return "", (), None
        rendered = "".join(chunks)
        digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        return rendered, tuple(sources), digest

    def compute_input_digests(self) -> dict[str, str]:
        """Hash all existing declared input files referenced by this eval."""
        digests: dict[str, str] = {}
        for path in self.config.inputs:
            if path.is_file():
                digests[path.name] = sha256(path)
        return digests

    def declared_skill_paths(self) -> tuple[Path, ...]:
        """Return ordered campaign, eval, and component skill declarations."""
        paths: list[Path] = []
        if self.campaign is not None:
            paths.extend(self.campaign.config.skills)
        paths.extend(self.config.skills)
        if self.benchmark is not None:
            paths.extend(self.benchmark.skills)
        for benchmark in self.benchmarks.values():
            paths.extend(benchmark.skills)
        for component in self.components.values():
            paths.extend(component.skills)
        return tuple(dict.fromkeys(paths))

    def compute_skill_digests(self) -> dict[str, str]:
        """Hash declared local skills without loading them into the prompt."""
        return {
            str(path): sha256(path)
            for path in self.declared_skill_paths()
            if path.is_file()
        }

    def prepare_plan(
        self,
        *,
        run_id: str,
        native_revisions: Mapping[str, str] | None = None,
    ) -> ExecutionPlan:
        """Build the single ExecutionPlan shared by lifecycle, integrations, and executor."""
        rendered_prompt, prompt_sources, prompt_sha256 = self.render_prompt()
        computed_digests = self.compute_input_digests()
        skill_paths = tuple(str(path) for path in self.declared_skill_paths())
        skill_digests = self.compute_skill_digests()
        output_root = self.output_dir or Path(".runs")
        run_output_dir = output_root / self.name / self.treatment.name / run_id
        session_env: dict[str, str] = {
            str(key): str(value)
            for key, value in self.runtime.config.knowop.session_environment.items()
        }
        launcher_env: dict[str, str] = {}
        try:
            launcher_env = self.runtime.local_launcher_environment()
        except ValueError:
            launcher_env = dict(self.runtime.config.launcher_environment)
        timeout_seconds = self.budget.bounded_duration(
            self.runtime.values.get("time_limit"),
        )
        base_plan = ExecutionPlan(
            eval_run=self,
            run_id=run_id,
            output_dir=run_output_dir,
            rendered_prompt=rendered_prompt,
            prompt_sources=prompt_sources,
            prompt_sha256=prompt_sha256,
            skill_sources=skill_paths,
            skill_digests=skill_digests,
            launcher_env=launcher_env,
            session_env=session_env,
            timeout_seconds=timeout_seconds,
            native_revisions=dict(native_revisions or {}),
            selected_target=self.selected_target,
            input_digests=computed_digests,
            treatment_overrides=self.treatment_overrides,
            base_config_sha256=self.base_config_sha256,
            resolved_config_sha256=self.resolved_config_sha256,
        )
        merged_session_env = dict(session_env)
        for integration in self.treatment.integrations:
            if integration.session_env_builder is not None:
                extra = integration.session_env_builder(base_plan)
                merged_session_env.update(
                    {str(key): str(value) for key, value in extra.items()},
                )
        if merged_session_env == session_env:
            return base_plan
        return ExecutionPlan(
            eval_run=self,
            run_id=run_id,
            output_dir=run_output_dir,
            rendered_prompt=rendered_prompt,
            prompt_sources=prompt_sources,
            prompt_sha256=prompt_sha256,
            skill_sources=skill_paths,
            skill_digests=skill_digests,
            launcher_env=launcher_env,
            session_env=merged_session_env,
            timeout_seconds=timeout_seconds,
            native_revisions=dict(native_revisions or {}),
            selected_target=self.selected_target,
            input_digests=computed_digests,
            treatment_overrides=self.treatment_overrides,
            base_config_sha256=self.base_config_sha256,
            resolved_config_sha256=self.resolved_config_sha256,
        )

    def _split_lifecycle_phases(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Partition declared lifecycle phases into pre-run and post-run."""
        pre: list[str] = []
        post: list[str] = []
        for phase in self.lifecycle_phases:
            if phase in POST_RUN_LIFECYCLE_PHASES:
                post.append(phase)
            else:
                pre.append(phase)
        return tuple(pre), tuple(post)

    def _invoke_executor(self, plan: ExecutionPlan) -> ExecutionResult:
        """Invoke the injected executor, passing ``plan`` when supported."""
        execute = self.executor.execute
        try:
            return execute(self, run_id=plan.run_id, plan=plan)  # type: ignore[call-arg]
        except TypeError as error:
            if "unexpected keyword argument 'plan'" not in str(error):
                raise
            return execute(self, run_id=plan.run_id)

    def run(self, *, run_id: str | None = None) -> RunReceipt:
        """Execute the configured arm and emit a standard RunReceipt."""
        resolved_run_id = run_id or f"{self.treatment.name}-{uuid.uuid4().hex[:8]}"

        native_revisions: dict[str, str] = {}
        if self.runtime.require_native_runtimes and self.runtime.native_runtimes:
            from evalarium.campaigns.core.runtime.native_runtime import (  # noqa: PLC0415 -- avoid circular import with runtime
                validate_native_runtimes,
            )

            validate_native_runtimes(self.runtime.native_runtimes)
            native_revisions = {
                name: rt.revision for name, rt in self.runtime.native_runtimes.items()
            }

        plan = self.prepare_plan(
            run_id=resolved_run_id,
            native_revisions=native_revisions,
        )

        for integration in self.treatment.integrations:
            if integration.preflight_check is not None:
                integration.preflight_check(plan)

        pre_phases, post_phases = self._split_lifecycle_phases()
        if self.lifecycle is not None and pre_phases:
            for phase in pre_phases:
                hook = getattr(self.lifecycle, phase, None)
                if callable(hook):
                    hook()

        try:
            execution = self._invoke_executor(plan)
        finally:
            if self.lifecycle is not None and post_phases:
                for phase in post_phases:
                    hook = getattr(self.lifecycle, phase, None)
                    if callable(hook):
                        hook()

        collected = self.collector.collect(
            self,
            execution=execution,
            run_id=resolved_run_id,
        )
        receipt = collected.to_receipt(
            campaign_id=self.campaign.name if self.campaign is not None else self.name,
            evaluation_id=self.name,
            treatment=self.treatment.name,
            run_id=resolved_run_id,
        )
        merged_revisions = {**plan.native_revisions, **dict(receipt.native_revisions)}
        merged_digests = {**plan.input_digests, **dict(receipt.input_digests)}
        provenance = dict(receipt.provenance)
        provenance["config"] = to_plain(self.config, dialect="json")
        provenance["treatment_overrides"] = list(plan.treatment_overrides)
        provenance["base_config_sha256"] = plan.base_config_sha256
        provenance["resolved_config_sha256"] = plan.resolved_config_sha256
        provenance["primary_metric"] = self.primary_metric
        provenance["higher_is_better"] = self.higher_is_better
        if plan.prompt_sources:
            provenance["prompt_sources"] = plan.prompt_sources
        if plan.prompt_sha256 is not None:
            provenance["prompt_sha256"] = plan.prompt_sha256
        if plan.skill_sources:
            provenance["skill_sources"] = plan.skill_sources
        if plan.skill_digests:
            provenance["skill_digests"] = plan.skill_digests
        if self.sagent.model_provider and self.sagent.model:
            provenance["sagent_model"] = (
                f"{self.sagent.model_provider}/{self.sagent.model}"
            )
        final_receipt = RunReceipt(
            campaign_id=receipt.campaign_id,
            run_id=receipt.run_id,
            status=receipt.status,
            native_revisions=merged_revisions,
            input_digests=merged_digests,
            treatment=receipt.treatment,
            native_ids=receipt.native_ids,
            artifacts=receipt.artifacts,
            metrics=receipt.metrics,
            failure_reason=receipt.failure_reason,
            eval_id=receipt.eval_id,
            provenance=provenance,
        )
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            final_receipt.write(self.output_dir / f"{resolved_run_id}.json")
        return final_receipt


class EvaluationProtocolRunner:
    """Execute every declared treatment from one evaluation protocol.

    Each arm receives a fresh finalized Configgle tree, applies only its own
    typed treatment overlays, and emits an independent receipt. This runner
    owns arm expansion; campaign and benchmark executors remain unchanged.
    """

    @staticmethod
    def _plain_paths(value: Any, prefix: str = "") -> dict[str, Any]:
        """Flatten a Treekle plain tree into comparable field paths."""
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            for key, child in value.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                result.update(EvaluationProtocolRunner._plain_paths(child, path))
            return result
        if isinstance(value, (list, tuple)):
            result = {}
            for index, child in enumerate(value):
                result.update(
                    EvaluationProtocolRunner._plain_paths(child, f"{prefix}.{index}"),
                )
            return result
        return {prefix: value}

    @staticmethod
    def _allowed_difference(path: str, overrides: tuple[str, ...]) -> bool:
        override_paths = tuple(override.split("=", 1)[0] for override in overrides)
        return (
            path == "selected_treatment"
            or path.startswith("effective_treatment.")
            or any(
                path == override or path.startswith(f"{override}.")
                for override in override_paths
            )
        )

    @staticmethod
    def _effective_snapshot(evaluation: Evaluation) -> dict[str, Any]:
        """Serialize operational state while excluding arm declarations."""
        config = dict(to_plain(evaluation.config, dialect="json"))
        for key in ("treatments", "treatment", "selected_treatment", "controls"):
            config.pop(key, None)
        treatment = dict(to_plain(evaluation.treatment.config, dialect="json"))
        for key in ("name", "description", "changes", "overrides"):
            treatment.pop(key, None)
        config["effective_treatment"] = treatment
        return config

    @staticmethod
    def validate_controls(config: Evaluation.Config) -> None:
        """Reject undeclared differences between protocol treatment configs.

        The protocol itself is the control group: every serialized field is
        fixed unless a treatment explicitly declares a Configgle override.
        ``selected_treatment`` is orchestration metadata and is ignored as a
        scientific factor.
        """
        base = config.finalized()
        treatments = tuple(base.treatments) or (base.treatment,)
        if len(treatments) < 2:
            return
        snapshots: list[tuple[str, dict[str, Any]]] = []
        for treatment in treatments:
            arm = base.finalized()
            arm.selected_treatment = treatment.name
            resolved = arm.make()
            snapshots.append(
                (
                    treatment.name,
                    EvaluationProtocolRunner._plain_paths(
                        EvaluationProtocolRunner._effective_snapshot(resolved),
                    ),
                ),
            )
        reference_name, reference = snapshots[0]
        for treatment_name, snapshot in snapshots[1:]:
            changed = {
                path
                for path in set(reference) | set(snapshot)
                if reference.get(path) != snapshot.get(path)
            }
            overrides = tuple(
                override
                for treatment in treatments
                if treatment.name in {reference_name, treatment_name}
                for override in getattr(treatment, "overrides", ())
            )
            undeclared = sorted(
                path
                for path in changed
                if not EvaluationProtocolRunner._allowed_difference(path, overrides)
            )
            if undeclared:
                raise ValueError(
                    "treatments differ outside declared overrides: "
                    f"{reference_name} vs {treatment_name}: " + ", ".join(undeclared),
                )

    @staticmethod
    def run(
        config: Evaluation.Config,
        *,
        run_id_prefix: str | None = None,
    ) -> tuple[RunReceipt, ...]:
        """Resolve and execute all protocol treatments in declaration order."""
        base = config.finalized()
        EvaluationProtocolRunner.validate_controls(base)
        declared = tuple(base.treatments)
        if declared:
            treatment_names = tuple(item.name for item in declared)
        else:
            treatment_names = (base.treatment.name,)
        prefix = run_id_prefix or base.name
        receipts: list[RunReceipt] = []
        for treatment_name in treatment_names:
            arm = base.finalized()
            arm.selected_treatment = treatment_name
            receipts.append(arm.make().run(run_id=f"{prefix}-{treatment_name}"))
        return tuple(receipts)


__all__ = [
    "POST_RUN_LIFECYCLE_PHASES",
    "PRE_RUN_LIFECYCLE_PHASES",
    "CollectorProtocol",
    "EvalComponent",
    "Evaluation",
    "EvaluationProtocolRunner",
    "ExecutionPlan",
    "ExecutorProtocol",
    "NoOpExecutor",
    "PassthroughCollector",
]
