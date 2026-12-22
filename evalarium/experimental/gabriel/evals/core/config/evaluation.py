"""Executable evaluation orchestration."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, MutableSequence, Sequence
from dataclasses import field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Self, override, runtime_checkable

import hashlib
import json
import uuid

from configgle import Fig, Makeable, apply_overrides
from treekle import PlainTree, from_plain, to_plain

from evalarium.experimental.gabriel.benchmarks.core.acquisition.cache import sha256
from evalarium.experimental.gabriel.campaigns.core.config.campaign import (
    Campaign,
    PromptProfile,
)
from evalarium.experimental.gabriel.campaigns.core.config.runtime import (
    ExecutionBudget,
    RuntimeBinding,
    TrackinizerTarget,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.capabilities import (
    LIFECYCLE_PHASES,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.lifecycle import (
    run_target_phases,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.native_runtime import (
    validate_native_runtimes,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.results import (
    ExecutionResult,
)
from evalarium.experimental.gabriel.evals.core.config.plan import ExecutionPlan
from evalarium.experimental.gabriel.evals.core.config.treatments import TreatmentSpec
from evalarium.experimental.gabriel.evals.core.evidence import CandidateManifest


if TYPE_CHECKING:
    from evalarium.experimental.gabriel.campaigns.core.evidence.receipts import (
        RunReceipt,
    )


@runtime_checkable
class ExecutorProtocol(Protocol):
    """Injectable execution backend invoked by ``Evaluation.run()``."""

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        """Execute an evaluation run.

        Args:
          eval_run: The evaluation.
          run_id: The run.
          plan: The prepared plan; the executor prepares one when not given.

        Returns:
          result: The normalized execution result.

        """
        ...


@runtime_checkable
class CandidateExecutorProtocol(ExecutorProtocol, Protocol):
    """An executor that can run against a campaign's candidate output."""

    def execute_with_candidate(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan,
        candidate: Mapping[str, PlainTree],
    ) -> ExecutionResult:
        """Execute against the candidate a campaign produced.

        Args:
          eval_run: The evaluation.
          run_id: The run.
          plan: The prepared plan.
          candidate: The campaign's candidate context.

        Returns:
          result: The normalized execution result.

        """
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
        """Collect metrics and artifacts for an execution.

        Args:
          eval_run: The evaluation.
          execution: The executor's result.
          run_id: The run.

        Returns:
          result: The normalized result.

        """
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
        """Return a dry-run result without invoking native tools.

        Args:
          eval_run: The evaluation.
          run_id: The run.
          plan: Unused.

        Returns:
          result: The configured status and note.

        """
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
        del config

    def collect(
        self,
        eval_run: Evaluation,
        *,
        execution: ExecutionResult,
        run_id: str,
    ) -> ExecutionResult:
        """Return the execution unchanged.

        Args:
          eval_run: Unused.
          execution: The executor's result.
          run_id: Unused.

        Returns:
          result: ``execution``.

        """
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
                "campaign-benchmark pipeline requires campaign and benchmark executors",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.campaign = config.campaign.make()
        self.benchmark = config.benchmark.make()
        self.run_benchmark_after_campaign_failure = (
            config.run_benchmark_after_campaign_failure
        )

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        """Run the campaign, then the benchmark against its candidate.

        Args:
          eval_run: The evaluation.
          run_id: The run.
          plan: The prepared plan; prepared here when not given.

        Returns:
          result: Both stages' outputs, keyed ``campaign.`` and ``benchmark.``;
            only the campaign's when it failed and the benchmark does not run.

        """
        resolved_plan = plan or eval_run.prepare_plan(run_id=run_id)
        campaign = self.campaign.execute(eval_run, run_id=run_id, plan=resolved_plan)
        campaign_ok = campaign.status in {"complete", "dry_run"}
        if not campaign_ok and not self.run_benchmark_after_campaign_failure:
            return ExecutionResult(
                status=campaign.status,
                artifacts={"campaign": dict(campaign.artifacts)},
                metrics=_prefixed("campaign", campaign.metrics),
                diagnostics={"campaign": dict(campaign.diagnostics)},
                failure_reason=campaign.failure_reason,
                native_ids=_prefixed("campaign", campaign.native_ids),
                native_revisions=_prefixed("campaign", campaign.native_revisions),
                input_digests=campaign.input_digests,
                run_id=run_id,
            )
        manifest = CandidateManifest.from_execution(
            evaluation_id=eval_run.name,
            campaign=eval_run.campaign.name
            if eval_run.campaign is not None
            else eval_run.name,
            run_id=campaign.run_id or run_id,
            execution=campaign,
        )
        benchmark = (
            self.benchmark.execute_with_candidate(
                eval_run,
                run_id=run_id,
                plan=resolved_plan,
                candidate={"candidate_manifest": manifest.as_dict()},
            )
            if isinstance(self.benchmark, CandidateExecutorProtocol)
            else self.benchmark.execute(eval_run, run_id=run_id, plan=resolved_plan)
        )
        if not campaign_ok:
            status = campaign.status
        elif benchmark.status == "complete":
            status = "complete"
        else:
            status = "incomplete"
        return ExecutionResult(
            status=status,
            artifacts={
                "campaign": dict(campaign.artifacts),
                "benchmark": dict(benchmark.artifacts),
            },
            metrics={
                **_prefixed("campaign", campaign.metrics),
                **_prefixed("benchmark", benchmark.metrics),
            },
            diagnostics={
                "campaign": dict(campaign.diagnostics),
                "benchmark": dict(benchmark.diagnostics),
            },
            failure_reason=benchmark.failure_reason or campaign.failure_reason,
            native_ids={
                **_prefixed("campaign", campaign.native_ids),
                **_prefixed("benchmark", benchmark.native_ids),
            },
            native_revisions={
                **_prefixed("campaign", campaign.native_revisions),
                **_prefixed("benchmark", benchmark.native_revisions),
            },
            input_digests={**campaign.input_digests, **benchmark.input_digests},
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
                module, separator, attribute = self.factory.replace(
                    ":",
                    ".",
                    1,
                ).rpartition(".")
                if not separator or not all(
                    part.isidentifier() for part in (*module.split("."), attribute)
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
            default_factory=dict[str, Makeable[EvalComponent]],
        )
        """Named benchmark components composed by this eval."""

        components: MutableMapping[str, Makeable[EvalComponent]] = field(
            default_factory=dict[str, Makeable[EvalComponent]],
        )
        """Additional reusable components composed by this eval."""

        runtime: Makeable[RuntimeBinding] = field(default_factory=RuntimeBinding.Config)
        """Operator runtime topology and pinned native checkouts."""

        treatment: Makeable[TreatmentSpec] = field(default_factory=TreatmentSpec.Config)
        """Treatment arm executed by this invocation."""

        treatments: MutableSequence[Makeable[TreatmentSpec]] = field(
            default_factory=list[Makeable[TreatmentSpec]],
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

        lifecycle: Makeable[object] | None = None
        """Optional target lifecycle adapter whose methods are the phases."""

        lifecycle_phases: tuple[str, ...] = ()
        """Lifecycle phases run in order: ``preflight``, ``prepare``, and
        ``restore`` before the executor; ``inspect`` and ``collect_artifacts``
        after it, even when it fails."""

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

        controls: MutableMapping[str, PlainTree] = field(
            default_factory=dict[str, PlainTree],
        )
        """Declared experimental controls held fixed across arms."""

        output_dir: Path | None = None
        """Optional directory where RunReceipt JSON is written."""

        base_config_sha256: str = ""
        """Digest of the protocol before the selected arm's overrides; derived."""

        @override
        def finalize(self) -> Self:
            # Overrides apply before the children finalize, so derived fields
            # see them; once applied, a refinalize must not apply them again.
            if not self.base_config_sha256:
                base = self.copy_tree()
                base.selected_treatment = None
                self.base_config_sha256 = _config_digest(base)
                selected = _treatment_config(self)
                if isinstance(selected, TreatmentSpec.Config) and selected.overrides:
                    apply_overrides(self, list(selected.overrides))
            return super().finalize()

    def __init__(self, config: Config) -> None:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        if not config.name.strip() or not config.objective.strip():
            raise ValueError("eval name and objective must not be empty")
        if not config.primary_metric.strip():
            raise ValueError("eval primary_metric must not be empty")
        unknown = [
            phase for phase in config.lifecycle_phases if phase not in LIFECYCLE_PHASES
        ]
        if unknown:
            raise ValueError("unsupported lifecycle phases: " + ", ".join(unknown))
        # pragma: no mutate end
        self.base_config_sha256 = config.base_config_sha256
        selected = _treatment_config(config)
        self.treatment_overrides = (
            selected.overrides if isinstance(selected, TreatmentSpec.Config) else ()
        )
        self.config = config
        self.resolved_config_sha256 = _config_digest(config)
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
                raise ValueError(
                    "benchmark component name 'benchmark' is reserved",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                )
            self.benchmarks.setdefault(self.benchmark.name, self.benchmark)
        self.components = {
            key: component.make() for key, component in config.components.items()
        }
        if self.campaign is None and not self.benchmarks and not self.components:
            raise ValueError(
                "eval must compose at least one campaign, benchmark, or component",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.treatments, self.treatment = _select_treatment(config)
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

    @property
    def selected_target(self) -> TrackinizerTarget | None:
        """The Trackinizer target selected by this treatment, if any."""
        if self.treatment.target_name is None:
            return None
        return self.runtime.targets.get(self.treatment.target_name)

    def render_prompt(self) -> tuple[str, tuple[str, ...], str | None]:
        """Compose the ordered prompt sources and hash them.

        The campaign prompt comes first, then the eval's profile blocks and
        prompts, then the treatment's; a missing file is skipped.

        Returns:
          rendered: The composed prompt.
          sources: The files it came from.
          digest: Its SHA-256 digest, or ``None`` when empty.

        """
        parts: list[tuple[Path, str]] = []
        if self.campaign is not None and self.campaign.config.prompt is not None:
            parts.append((self.campaign.config.prompt, "\n\n"))
        profiles = (self.config.prompt_profile, self.treatment.config.prompt_profile)
        if profiles[0] is not None:
            parts.extend(
                (block.path, block.separator_before)
                for block in profiles[0].make().blocks
            )
        parts.extend((path, "\n\n") for path in self.config.prompts)
        if profiles[1] is not None:
            parts.extend(
                (block.path, block.separator_before)
                for block in profiles[1].make().blocks
            )
        if self.treatment.config.prompt is not None:
            parts.append((self.treatment.config.prompt, "\n\n"))
        chunks: list[str] = []
        sources: list[str] = []
        for path, separator in parts:
            if path.is_file():
                text = path.read_bytes().decode()
                chunks.append(separator + text if chunks else text)
                sources.append(str(path))
        if not chunks:
            return "", (), None
        rendered = "".join(chunks)
        return rendered, tuple(sources), hashlib.sha256(rendered.encode()).hexdigest()

    def compute_input_digests(self) -> dict[str, str]:
        """Hash the declared input files that exist.

        Returns:
          digests: Each input's SHA-256 digest, by file name.

        """
        return {
            path.name: sha256(path) for path in self.config.inputs if path.is_file()
        }

    def declared_skill_paths(self) -> tuple[Path, ...]:
        """Return the campaign, eval, and component skill files, deduplicated.

        Returns:
          paths: The skill files, in declaration order.

        """
        paths: list[Path] = []
        if self.campaign is not None:
            paths.extend(self.campaign.config.skills)
        paths.extend(self.config.skills)
        for component in (*self.benchmarks.values(), *self.components.values()):
            paths.extend(component.skills)
        return tuple(dict.fromkeys(paths))

    def compute_skill_digests(self) -> dict[str, str]:
        """Hash the declared skills that exist, without loading them into the prompt.

        Returns:
          digests: Each skill's SHA-256 digest, by path.

        """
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
        """Build the plan shared by the lifecycle, integrations, and executor.

        Args:
          run_id: The run.
          native_revisions: The pinned native checkouts' revisions.

        Returns:
          plan: The rendered prompt, digests, environments, and limits; each
            treatment integration may add session variables.

        """
        rendered_prompt, prompt_sources, prompt_sha256 = self.render_prompt()
        try:
            launcher_env = self.runtime.local_launcher_environment()
        except ValueError:
            launcher_env = dict(self.runtime.config.launcher_environment)
        plan = ExecutionPlan(
            campaign=self.campaign,
            run_id=run_id,
            output_dir=(self.output_dir or Path(".runs"))
            / self.name
            / self.treatment.name
            / run_id,
            rendered_prompt=rendered_prompt,
            prompt_sources=prompt_sources,
            prompt_sha256=prompt_sha256,
            skill_sources=tuple(str(path) for path in self.declared_skill_paths()),
            skill_digests=self.compute_skill_digests(),
            launcher_env=launcher_env,
            session_env=dict(self.runtime.knowop.config.session_environment),
            timeout_seconds=self.budget.bounded_duration(
                self.runtime.values.get("time_limit"),
            ),
            native_revisions=dict(native_revisions or {}),
            selected_target=self.selected_target,
            input_digests=self.compute_input_digests(),
            treatment_overrides=self.treatment_overrides,
            base_config_sha256=self.base_config_sha256,
            resolved_config_sha256=self.resolved_config_sha256,
        )
        session_env = dict(plan.session_env)
        for integration in self.treatment.integrations:
            if integration.session_env_builder is not None:
                session_env.update(integration.session_env_builder(plan))
        return replace(plan, session_env=session_env)

    def run(self, *, run_id: str | None = None) -> RunReceipt:
        """Execute the configured arm and emit a standard receipt.

        Args:
          run_id: The run; generated from the treatment when not given.

        Returns:
          receipt: The run's outcome, its provenance holding the config,
            prompt and skill digests, and lifecycle evidence; also written to
            the output directory when one is set.

        """
        resolved_run_id = run_id or f"{self.treatment.name}-{uuid.uuid4().hex[:8]}"
        native_revisions: dict[str, str] = {}
        if self.runtime.require_native_runtimes and self.runtime.native_runtimes:
            validate_native_runtimes(self.runtime.native_runtimes)
            native_revisions = {
                name: runtime.revision
                for name, runtime in self.runtime.native_runtimes.items()
            }
        plan = self.prepare_plan(
            run_id=resolved_run_id,
            native_revisions=native_revisions,
        )
        for integration in self.treatment.integrations:
            if integration.preflight_check is not None:
                integration.preflight_check(plan)
        pre = tuple(
            phase
            for phase in self.lifecycle_phases
            if phase in {"preflight", "prepare", "restore"}
        )
        post = tuple(phase for phase in self.lifecycle_phases if phase not in pre)
        evidence_dir = plan.output_dir / "lifecycle"
        lifecycle = run_target_phases(self.lifecycle, pre, evidence_dir=evidence_dir)
        try:
            execution = self.executor.execute(self, run_id=plan.run_id, plan=plan)
        finally:
            lifecycle.update(
                run_target_phases(self.lifecycle, post, evidence_dir=evidence_dir),
            )
        receipt = self.collector.collect(
            self,
            execution=execution,
            run_id=resolved_run_id,
        ).to_receipt(
            campaign_id=self.campaign.name if self.campaign is not None else self.name,
            evaluation_id=self.name,
            treatment=self.treatment.name,
            run_id=resolved_run_id,
        )
        provenance: dict[str, PlainTree] = {
            **receipt.provenance,
            "config": from_plain(to_plain(self.config), dict[str, PlainTree]),
            "treatment_overrides": list(plan.treatment_overrides),
            "base_config_sha256": plan.base_config_sha256,
            "resolved_config_sha256": plan.resolved_config_sha256,
            "primary_metric": self.primary_metric,
            "higher_is_better": self.higher_is_better,
        }
        if plan.prompt_sources:
            provenance["prompt_sources"] = list(plan.prompt_sources)
        if plan.prompt_sha256 is not None:
            provenance["prompt_sha256"] = plan.prompt_sha256
        if plan.skill_sources:
            provenance["skill_sources"] = list(plan.skill_sources)
        if plan.skill_digests:
            provenance["skill_digests"] = dict(plan.skill_digests)
        if lifecycle:
            provenance["lifecycle"] = dict(lifecycle)
        if self.sagent.model_provider and self.sagent.model:
            provenance["sagent_model"] = (
                f"{self.sagent.model_provider}/{self.sagent.model}"
            )
        final_receipt = replace(
            receipt,
            native_revisions={**plan.native_revisions, **receipt.native_revisions},
            input_digests={**plan.input_digests, **receipt.input_digests},
            provenance=provenance,
        )
        if self.output_dir is not None:
            final_receipt.write(self.output_dir / f"{resolved_run_id}.json")
        return final_receipt


def _config_digest(config: Evaluation.Config) -> str:
    """Hash a config tree's JSON form."""
    encoded = json.dumps(
        from_plain(to_plain(config), dict[str, PlainTree]),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def _treatment_config(config: Evaluation.Config) -> Makeable[TreatmentSpec]:
    """Return the selected treatment's config: the named one, else the invocation's."""
    return next(
        (
            treatment
            for treatment in config.treatments
            if isinstance(treatment, TreatmentSpec.Config)
            and treatment.name == config.selected_treatment
        ),
        config.treatment,
    )


def _select_treatment(
    config: Evaluation.Config,
) -> tuple[tuple[TreatmentSpec, ...], TreatmentSpec]:
    """Return the declared treatments and the one this invocation runs."""
    declared = tuple(item.make() for item in config.treatments)
    names = {treatment.name for treatment in declared}
    if len(names) != len(declared):
        raise ValueError(
            "evaluation treatment names must be unique",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    invoked = (
        config.treatment.make()
        if not isinstance(config.treatment, TreatmentSpec.Config)
        or config.treatment.name.strip()
        else None
    )
    if not declared:
        if invoked is None:
            raise ValueError(
                "evaluation requires a treatment arm",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        return (invoked,), invoked
    if config.selected_treatment is not None:
        if config.selected_treatment not in names:
            raise ValueError(
                f"selected treatment {config.selected_treatment!r} is not declared",
            )
        return declared, next(
            t for t in declared if t.name == config.selected_treatment
        )
    if invoked is None:
        return declared, declared[0]
    if invoked.name not in names:
        raise ValueError(f"invocation treatment {invoked.name!r} is not declared")
    return declared, invoked


class EvaluationProtocolRunner:
    """Execute every declared treatment from one evaluation protocol.

    Each arm receives a fresh copy of the protocol, applies only its own typed
    treatment overlays before finalizing, and emits an independent receipt. This runner
    owns arm expansion; campaign and benchmark executors remain unchanged.
    """

    @classmethod
    def validate_controls(cls, config: Evaluation.Config) -> None:
        """Reject undeclared differences between protocol treatment configs.

        The protocol itself is the control group: every serialized field is
        fixed unless a treatment explicitly declares a Configgle override.
        ``selected_treatment`` is orchestration metadata, not a factor.

        Args:
          config: The protocol.

        Raises:
          ValueError: If two arms differ in a field neither overrides.

        """
        base = config.finalized()
        treatments = [
            treatment
            for treatment in (tuple(base.treatments) or (base.treatment,))
            if isinstance(treatment, TreatmentSpec.Config)
        ]
        if len(treatments) < 2:
            return
        snapshots: list[tuple[str, dict[str, PlainTree]]] = []
        for treatment in treatments:
            arm = config.copy_tree()
            arm.selected_treatment = treatment.name
            snapshots.append(
                (
                    treatment.name,
                    _plain_paths(
                        from_plain(to_plain(arm.make().config), dict[str, PlainTree]),
                    ),
                ),
            )
        reference_name, reference = snapshots[0]
        for treatment_name, snapshot in snapshots[1:]:
            overrides = tuple(
                override.partition("=")[0]
                for treatment in treatments
                if treatment.name in {reference_name, treatment_name}
                for override in treatment.overrides
            )
            undeclared = sorted(
                path
                for path in set(reference) | set(snapshot)
                if reference.get(path) != snapshot.get(path)
                and not _allowed_difference(path, overrides)
            )
            if undeclared:
                raise ValueError(
                    "treatments differ outside declared overrides: "
                    f"{reference_name} vs {treatment_name}: "
                    + ", ".join(  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                        undeclared,
                    ),
                )

    @classmethod
    def run(
        cls,
        config: Evaluation.Config,
        *,
        run_id_prefix: str | None = None,
    ) -> tuple[RunReceipt, ...]:
        """Resolve and execute all protocol treatments in declaration order.

        Args:
          config: The protocol.
          run_id_prefix: Each run's id prefix; the evaluation's name by default.

        Returns:
          receipts: One receipt per treatment.

        """
        cls.validate_controls(config)
        base = config.finalized()
        names = [
            treatment.name
            for treatment in (tuple(base.treatments) or (base.treatment,))
            if isinstance(treatment, TreatmentSpec.Config)
        ]
        prefix = run_id_prefix or base.name
        receipts: list[RunReceipt] = []
        for name in names:
            arm = config.copy_tree()
            arm.selected_treatment = name
            receipts.append(arm.make().run(run_id=f"{prefix}-{name}"))
        return tuple(receipts)


def _plain_paths(value: PlainTree, prefix: str = "") -> dict[str, PlainTree]:
    """Flatten a plain tree into its leaves, by dotted path."""
    if isinstance(value, Mapping):
        return {
            path: leaf
            for key, child in value.items()
            for path, leaf in _plain_paths(
                child,
                f"{prefix}.{key}" if prefix else key,
            ).items()
        }
    if isinstance(value, Sequence) and not isinstance(value, str):
        return {
            path: leaf
            for index, child in enumerate(value)
            for path, leaf in _plain_paths(child, f"{prefix}.{index}").items()
        }
    return {prefix: value}


def _allowed_difference(path: str, override_paths: tuple[str, ...]) -> bool:
    """Return whether an arm may differ at ``path``."""
    return path == "selected_treatment" or any(
        path == override or path.startswith(f"{override}.")
        for override in override_paths
    )


__all__ = [
    "CandidateExecutorProtocol",
    "CollectorProtocol",
    "EvalComponent",
    "Evaluation",
    "EvaluationProtocolRunner",
    "ExecutorProtocol",
    "NoOpExecutor",
    "PassthroughCollector",
]


def _prefixed[V](prefix: str, values: Mapping[str, V]) -> dict[str, V]:
    """Return ``values`` with each key prefixed by its stage."""
    return {f"{prefix}.{key}": value for key, value in values.items()}
