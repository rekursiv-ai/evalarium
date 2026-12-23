"""Treatment matrix execution, resumable checkpointing, and paired A/B reporting."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from configgle import Fig, Makeable, apply_overrides
from treekle import PlainTree, from_plain, json_loads, to_plain

from evalarium.experimental.dhanya.models import (
    MessageRecord,
    Score,
    ScoreReason,
    TrialResult,
    TrialStatus,
    Validity,
)
from evalarium.experimental.dhanya.stats import (
    BootstrapInterval,
    cluster_bootstrap_ci,
    paired_cluster_diff,
    pass_at_k,
)
from evalarium.experimental.dhanya.trial import TaskSpec, TrialRunner


if TYPE_CHECKING:
    from collections.abc import Sequence

    from evalarium.experimental.community.campaign import Campaign


__all__ = [
    "MatrixReport",
    "MatrixRunner",
    "PairedComparison",
    "TreatmentSpec",
    "TreatmentSummary",
    "load_trial_receipts",
]


class TreatmentSpec:
    """One candidate variant evaluated across tasks via typed Configgle overrides."""

    class Config(Fig["TreatmentSpec"]):
        """Typed Configgle specification for one treatment arm."""

        name: str = ""
        """Unique treatment identifier (e.g. ``baseline`` or ``with_skill``)."""

        description: str = ""
        """Short summary of what this arm changes."""

        overrides: tuple[str, ...] = ()
        """Configgle ``PATH=VALUE`` overlays applied to the base campaign config."""

        agent_overrides: dict[str, tuple[str, ...]] = field(
            default_factory=dict[str, tuple[str, ...]],
        )
        """Per-agent Configgle ``PATH=VALUE`` overlays keyed by agent name."""

        skills: dict[str, Path | str] = field(default_factory=dict[str, Path | str])
        """Skills injected onto every agent in this treatment arm."""

        prompts: dict[str, Path | str] = field(default_factory=dict[str, Path | str])
        """Additional prompts injected onto every agent in this treatment arm."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip():
            raise ValueError("TreatmentSpec requires a non-empty name.")
        self.name = config.name
        self.description = config.description
        self.overrides = config.overrides
        self.agent_overrides = dict(config.agent_overrides)
        self.skills = dict(config.skills)
        self.prompts = dict(config.prompts)

    def apply_to(self, base_campaign: Campaign.Config) -> Campaign.Config:
        """Clone ``base_campaign`` and apply this treatment's overrides and skills.

        Args:
            base_campaign: Unmodified campaign config template.

        Returns:
            campaign: Cloned campaign config with this arm's overlays applied.

        """
        cloned = base_campaign.copy_tree()
        if self.overrides:
            apply_overrides(cloned, list(self.overrides))
        for agent_name, agent_ovs in self.agent_overrides.items():
            if agent_name not in cloned.agents:
                raise ValueError(
                    f"Treatment {self.name!r} targets unknown agent {agent_name!r}.",
                )
            apply_overrides(cloned.agents[agent_name], list(agent_ovs))
        for key, resource in self.skills.items():
            cloned.skills[key] = resource
            for agent in cloned.agents.values():
                if key not in agent.skills:
                    agent.skills = (*agent.skills, key)
        for key, resource in self.prompts.items():
            cloned.prompts[key] = resource
            for agent in cloned.agents.values():
                if key not in agent.prompts:
                    agent.prompts = (*agent.prompts, key)
        return cloned


@dataclass(frozen=True, slots=True, kw_only=True)
class TreatmentSummary:
    """Aggregate pass rate, score CI, pass@k, and resource usage for one arm."""

    treatment_name: str
    total_trials: int
    valid_trials: int
    infra_errors: int
    pass_rate: float | None
    mean_score: float | None
    score_ci: BootstrapInterval | None
    pass_at_k: Mapping[str, float] = field(default_factory=dict[str, float])
    total_usage: Mapping[str, float] = field(default_factory=dict[str, float])


@dataclass(frozen=True, slots=True, kw_only=True)
class PairedComparison:
    """Paired ``treatment - baseline`` score and pass-rate deltas across shared tasks."""

    baseline_name: str
    treatment_name: str
    shared_tasks: int
    score_diff: BootstrapInterval
    pass_rate_diff: BootstrapInterval


@dataclass(frozen=True, slots=True, kw_only=True)
class MatrixReport:
    """Complete result bundle for a multi-task, multi-treatment evaluation sweep."""

    results: tuple[TrialResult, ...]
    summaries: Mapping[str, TreatmentSummary]
    comparisons: tuple[PairedComparison, ...] = ()

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize the matrix report to a JSON-safe Treekle dictionary."""
        payload = from_plain(to_plain(self, target=type(self)), dict[str, PlainTree])
        return {"schema": "evalarium.dhanya.matrix_report.v1", **payload}


def load_trial_receipts(path: Path) -> list[TrialResult]:
    """Load previously checkpointed ``TrialResult`` rows from a JSONL file.

    Args:
        path: Path to an existing or absent JSONL receipt file.

    Returns:
        receipts: Decoded ``TrialResult`` instances in file order.

    """
    if not path.is_file():
        return []
    loaded: list[TrialResult] = []
    text = path.read_bytes().decode(
        "utf-8",  # pragma: no mutate[case-insensitive] -- Codec names ignore case.
    )
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        loaded.append(_decode_trial_receipt(stripped))
    return loaded


class MatrixRunner:
    """Runs ``treatments x tasks x attempts`` with atomic resume and paired stats."""

    class Config(Fig["MatrixRunner"]):
        """Configuration for multi-treatment matrix evaluation sweeps."""

        attempts: int = 1
        """Number of independent attempts per ``(task, treatment)`` cell."""

        pass_k_values: tuple[int, ...] = (1,)
        """Values of ``k`` reported in each treatment's ``pass@k`` map."""

        baseline_treatment: str | None = None
        """Reference treatment name for paired deltas; defaults to the first arm."""

        bootstrap_resamples: int = 1000
        """Number of cluster bootstrap resamples for CIs and paired deltas."""

        bootstrap_seed: int = 0
        """Deterministic seed for bootstrap resampling."""

        runner: Makeable[TrialRunner] = field(default_factory=TrialRunner.Config)
        """Underlying single-trial runner."""

    def __init__(self, config: Config) -> None:
        if config.attempts < 1:
            raise ValueError("MatrixRunner requires attempts >= 1.")
        if any(k < 1 for k in config.pass_k_values):
            raise ValueError("pass_k_values must all be positive integers.")
        self._attempts = config.attempts
        self._pass_k_values = tuple(sorted(set(config.pass_k_values)))
        self._baseline_treatment = config.baseline_treatment
        self._resamples = config.bootstrap_resamples
        self._seed = config.bootstrap_seed
        self._runner = config.runner.make()

    def run_matrix(
        self,
        tasks: Sequence[TaskSpec],
        treatments: Sequence[TreatmentSpec],
        base_campaign: Campaign.Config,
        *,
        checkpoint_path: Path | None = None,
    ) -> MatrixReport:
        """Execute all missing cells, resuming from ``checkpoint_path`` when present.

        Args:
            tasks: Evaluation tasks included in the sweep.
            treatments: Candidate arms compared across ``tasks``.
            base_campaign: Base ``community.Campaign`` config cloned per arm.
            checkpoint_path: Optional JSONL file used to persist and resume cells.

        Returns:
            report: Complete ``MatrixReport`` with results, summaries, and deltas.

        """
        if not tasks or not treatments:
            raise ValueError("MatrixRunner requires at least one task and treatment.")
        names = [treatment.name for treatment in treatments]
        if len(names) != len(set(names)):
            raise ValueError("Treatment names must be unique.")

        cached: dict[tuple[str, str, int], TrialResult] = {}
        if checkpoint_path is not None:
            for item in load_trial_receipts(checkpoint_path):
                cached[(item.task_name, item.treatment_name, item.attempt)] = item

        ordered_results: list[TrialResult] = []
        by_treatment: dict[str, list[TrialResult]] = defaultdict(list)

        for treatment in treatments:
            treatment_campaign = treatment.apply_to(base_campaign)
            for task in tasks:
                for attempt in range(self._attempts):
                    key = (task.name, treatment.name, attempt)
                    result = cached.get(key)
                    if result is None:
                        result = self._runner.run_task(
                            task,
                            treatment_campaign,
                            treatment_name=treatment.name,
                            attempt=attempt,
                            receipt_path=checkpoint_path,
                        )
                        cached[key] = result
                    ordered_results.append(result)
                    by_treatment[treatment.name].append(result)

        summaries = {
            treatment.name: _summarize_treatment(
                treatment.name,
                by_treatment[treatment.name],
                pass_k_values=self._pass_k_values,
                resamples=self._resamples,
                seed=self._seed,
            )
            for treatment in treatments
        }
        comparisons = _build_comparisons(
            names,
            by_treatment,
            baseline_name=self._baseline_treatment,
            resamples=self._resamples,
            seed=self._seed,
        )
        return MatrixReport(
            results=tuple(ordered_results),
            summaries=summaries,
            comparisons=comparisons,
        )


def _decode_trial_receipt(line: str) -> TrialResult:
    raw = json_loads(line)
    if not isinstance(raw, dict):
        raise TypeError("Trial receipt line must decode to a JSON object.")
    payload = {key: value for key, value in raw.items() if key != "schema"}
    score_raw = payload["score"]
    if not isinstance(score_raw, dict):
        raise TypeError("Trial receipt score must be a JSON object.")
    details_raw = score_raw.get("details", {})
    score = Score(
        value=from_plain(score_raw["value"], float),
        passed=from_plain(score_raw["passed"], bool),
        reason=ScoreReason(from_plain(score_raw["reason"], str)),
        details=from_plain(details_raw, dict[str, PlainTree]),
    )
    messages = tuple(
        MessageRecord(
            sender=from_plain(item["sender"], str),
            recipient=from_plain(item["recipient"], str),
            content=from_plain(item["content"], str),
        )
        for item in from_plain(payload.get("messages", []), list[dict[str, PlainTree]])
    )
    raw_prompt = payload.get("prompt_digest")
    prompt_digest = from_plain(raw_prompt, str) if raw_prompt is not None else None
    raw_failure = payload.get("failure_reason")
    failure_reason = from_plain(raw_failure, str) if raw_failure is not None else None
    return TrialResult(
        task_name=from_plain(payload["task_name"], str),
        treatment_name=from_plain(payload["treatment_name"], str),
        attempt=from_plain(payload["attempt"], int),
        status=TrialStatus(from_plain(payload["status"], str)),
        validity=Validity(from_plain(payload["validity"], str)),
        score=score,
        duration_seconds=from_plain(payload["duration_seconds"], float),
        usage_by_agent=from_plain(
            payload.get("usage_by_agent", {}),
            dict[str, dict[str, float]],
        ),
        total_usage=from_plain(payload.get("total_usage", {}), dict[str, float]),
        messages=messages,
        skill_digests=from_plain(payload.get("skill_digests", {}), dict[str, str]),
        prompt_digest=prompt_digest,
        artifacts=from_plain(payload.get("artifacts", {}), dict[str, str]),
        failure_reason=failure_reason,
    )


def _summarize_treatment(
    treatment_name: str,
    trials: Sequence[TrialResult],
    *,
    pass_k_values: tuple[int, ...],
    resamples: int,
    seed: int,
) -> TreatmentSummary:
    valid = [trial for trial in trials if trial.counted]
    infra_errors = len(trials) - len(valid)
    usage: dict[str, float] = defaultdict(float)
    for trial in trials:
        for unit, amount in trial.total_usage.items():
            usage[unit] += amount
    if not valid:
        return TreatmentSummary(
            treatment_name=treatment_name,
            total_trials=len(trials),
            valid_trials=0,
            infra_errors=infra_errors,
            pass_rate=None,
            mean_score=None,
            score_ci=None,
            pass_at_k={},
            total_usage=dict(usage),
        )
    score_obs = [(trial.task_name, trial.score.value) for trial in valid]
    score_ci = cluster_bootstrap_ci(score_obs, resamples=resamples, seed=seed)
    pass_rate = sum(1.0 for trial in valid if trial.score.passed) / len(valid)

    by_task: dict[str, list[bool]] = defaultdict(list)
    for trial in valid:
        by_task[trial.task_name].append(trial.score.passed)
    pass_k_map: dict[str, float] = {}
    for k in pass_k_values:
        eligible = [outcomes for outcomes in by_task.values() if len(outcomes) >= k]
        if eligible:
            pass_k_map[f"pass@{k}"] = sum(
                pass_at_k(len(outcomes), sum(outcomes), k) for outcomes in eligible
            ) / len(eligible)

    return TreatmentSummary(
        treatment_name=treatment_name,
        total_trials=len(trials),
        valid_trials=len(valid),
        infra_errors=infra_errors,
        pass_rate=pass_rate,
        mean_score=score_ci.mean,
        score_ci=score_ci,
        pass_at_k=pass_k_map,
        total_usage=dict(usage),
    )


def _build_comparisons(
    treatment_names: Sequence[str],
    by_treatment: Mapping[str, Sequence[TrialResult]],
    *,
    baseline_name: str | None,
    resamples: int,
    seed: int,
) -> tuple[PairedComparison, ...]:
    if len(treatment_names) < 2:
        return ()
    anchor = baseline_name or treatment_names[0]
    if anchor not in by_treatment:
        raise ValueError(f"Unknown baseline_treatment: {anchor!r}")
    base_valid = [trial for trial in by_treatment[anchor] if trial.counted]
    if not base_valid:
        return ()
    base_scores = [(trial.task_name, trial.score.value) for trial in base_valid]
    base_passes = [
        (trial.task_name, 1.0 if trial.score.passed else 0.0) for trial in base_valid
    ]
    comparisons: list[PairedComparison] = []
    for name in treatment_names:
        if name == anchor:
            continue
        treat_valid = [trial for trial in by_treatment[name] if trial.counted]
        shared = {trial.task_name for trial in base_valid} & {
            trial.task_name for trial in treat_valid
        }
        if not shared:
            continue
        treat_scores = [(trial.task_name, trial.score.value) for trial in treat_valid]
        treat_passes = [
            (trial.task_name, 1.0 if trial.score.passed else 0.0)
            for trial in treat_valid
        ]
        comparisons.append(
            PairedComparison(
                baseline_name=anchor,
                treatment_name=name,
                shared_tasks=len(shared),
                score_diff=paired_cluster_diff(
                    base_scores,
                    treat_scores,
                    resamples=resamples,
                    seed=seed,
                ),
                pass_rate_diff=paired_cluster_diff(
                    base_passes,
                    treat_passes,
                    resamples=resamples,
                    seed=seed,
                ),
            ),
        )
    return tuple(comparisons)
