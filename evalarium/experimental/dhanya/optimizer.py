"""Closed-loop train/val reflective skill optimizer with Pareto frontier tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import json
import math
import subprocess
import tempfile

from configgle import Fig, Makeable
from treekle import PlainTree, from_plain, to_plain

from evalarium.experimental.dhanya.matrix import MatrixRunner, TreatmentSpec
from evalarium.experimental.dhanya.models import TrialResult, sha256_text


if TYPE_CHECKING:
    from collections.abc import Sequence

    from evalarium.experimental.community.campaign import Campaign
    from evalarium.experimental.dhanya.trial import TaskSpec


__all__ = [
    "CandidateRecord",
    "CommandProposalBackend",
    "OptimizationReport",
    "SkillOptimizer",
    "SkillProposalBackend",
    "compute_pareto_frontier",
    "extract_failure_diagnostics",
    "render_skill_proposal_prompt",
]


@runtime_checkable
class SkillProposalBackend(Protocol):
    """Pluggable proposer rewriting a skill from structured failure diagnostics."""

    def propose(self, *, current_skill: str, feedback: str) -> str:
        """Return a revised candidate skill given ``current_skill`` and ``feedback``."""
        ...


def render_skill_proposal_prompt(
    *,
    current_skill: str,
    feedback: str,
    max_feedback_chars: int = 16_000,
) -> str:
    """Build a reflective skill-evolution prompt from current text and failure logs.

    Args:
        current_skill: Active skill instructions being improved.
        feedback: Structured failure diagnostics and prior rejected-edit notes.
        max_feedback_chars: Positive character cap applied to ``feedback``.

    Returns:
        prompt: Formatted instruction prompt asking for only the revised skill text.

    """
    if max_feedback_chars <= 0:
        raise ValueError("max_feedback_chars must be positive.")
    clipped_feedback = feedback[:max_feedback_chars].strip()
    return (
        "You are optimizing a reusable agent skill document based on evaluation "
        "failures on a training split.\n"
        "Edit the skill to fix the root causes shown in the diagnostics without "
        "overfitting to any single test filename or hardcoded answer.\n"
        "Return ONLY the complete revised skill text with no commentary or code fences.\n\n"
        f"## Current Skill\n{current_skill.strip()}\n\n"
        f"## Failure Diagnostics & Prior Attempts\n{clipped_feedback}"
    )


class CommandProposalBackend:
    """Vendor-neutral CLI skill proposer for ``sagent``, ``claude``, ``codex``, or ``gemini``."""

    class Config(Fig["CommandProposalBackend"]):
        """Configuration for invoking an external LLM CLI as a skill proposer."""

        command: tuple[str, ...] = ()
        """Argv template supporting optional ``{prompt}`` and ``{prompt_file}``."""

        pass_prompt_via_stdin: bool = True
        """Pipe the rendered reflective prompt to stdin when enabled."""

        timeout_seconds: float = 90.0
        """Maximum wall-clock runtime allowed for one proposal call."""

        max_feedback_chars: int = 16_000
        """Maximum diagnostic characters included in the proposal prompt."""

        env: dict[str, str] = field(default_factory=dict[str, str])
        """Optional explicit environment variables for the proposer CLI."""

    def __init__(self, config: Config) -> None:
        if not config.command:
            raise ValueError("CommandProposalBackend requires a non-empty command.")
        if config.timeout_seconds <= 0 or not math.isfinite(config.timeout_seconds):
            raise ValueError("timeout_seconds must be a finite positive number.")
        if config.max_feedback_chars <= 0:
            raise ValueError("max_feedback_chars must be positive.")
        self._command = config.command
        self._pass_prompt_via_stdin = config.pass_prompt_via_stdin
        self._timeout_seconds = config.timeout_seconds
        self._max_feedback_chars = config.max_feedback_chars
        self._env = dict(config.env) if config.env else None

    def propose(self, *, current_skill: str, feedback: str) -> str:
        """Run the external proposer CLI and return cleaned candidate skill text.

        Args:
            current_skill: Active skill instructions to improve.
            feedback: Structured failure diagnostics and rejected-attempt history.

        Returns:
            proposal: Non-empty revised skill text emitted by the proposer CLI.

        """
        prompt = render_skill_proposal_prompt(
            current_skill=current_skill,
            feedback=feedback,
            max_feedback_chars=self._max_feedback_chars,
        )
        with tempfile.TemporaryDirectory(prefix="optimizer-") as tmp:
            prompt_file = Path(tmp) / "prompt.txt"
            prompt_file.write_bytes(
                prompt.encode(
                    "utf-8",  # pragma: no mutate[case-insensitive] -- Codec names ignore case.
                ),
            )
            argv = [
                arg.replace("{prompt}", prompt).replace(
                    "{prompt_file}",
                    str(prompt_file),
                )
                for arg in self._command
            ]
            completed = subprocess.run(  # noqa: S603 -- Caller supplies explicit proposer CLI argv with shell=False.
                argv,
                input=prompt if self._pass_prompt_via_stdin else None,
                env=self._env,
                text=True,
                capture_output=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        if completed.returncode != 0:
            raise RuntimeError(
                f"Proposer command exited with code {completed.returncode}: "
                f"{completed.stderr.strip()[:200]}",
            )
        return _strip_outer_fences(completed.stdout)


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateRecord:
    """Lineage, train/val metrics, latency, and promotion status for one skill version."""

    candidate_id: str
    parent_id: str | None
    skill_digest: str
    skill_text: str
    train_mean_score: float | None
    train_pass_rate: float | None
    val_mean_score: float | None
    val_pass_rate: float | None
    mean_duration_seconds: float
    promoted: bool
    rejection_reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizationReport:
    """Complete lineage, promotion outcome, and Pareto frontier for a skill optimization."""

    skill_key: str
    baseline_id: str
    best_candidate_id: str
    best_skill_text: str
    best_skill_digest: str
    candidates: tuple[CandidateRecord, ...]
    pareto_frontier: tuple[str, ...]

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this optimization report to a JSON-safe Treekle dictionary."""
        payload = from_plain(to_plain(self), dict[str, PlainTree])
        return {"schema": "evalarium.dhanya.optimization_report.v1", **payload}


def compute_pareto_frontier(candidates: Sequence[CandidateRecord]) -> tuple[str, ...]:
    """Return candidate IDs on the ``(val_mean_score ↑, mean_duration_seconds ↓)`` frontier.

    Args:
        candidates: Evaluated candidate records from an optimization run.

    Returns:
        frontier_ids: Non-dominated candidate IDs ordered by descending val score,
            then ascending mean duration, then candidate ID.

    """
    eligible = [
        (item, item.val_mean_score)
        for item in candidates
        if item.val_mean_score is not None and math.isfinite(item.val_mean_score)
    ]
    non_dominated: list[tuple[CandidateRecord, float]] = []
    for cand, cand_score in eligible:
        dominated = any(
            other.candidate_id != cand.candidate_id
            and other_score >= cand_score
            and other.mean_duration_seconds <= cand.mean_duration_seconds
            and (
                other_score > cand_score
                or other.mean_duration_seconds < cand.mean_duration_seconds
            )
            for other, other_score in eligible
        )
        if not dominated:
            non_dominated.append((cand, cand_score))
    non_dominated.sort(
        key=lambda pair: (
            -pair[1],
            pair[0].mean_duration_seconds,
            pair[0].candidate_id,
        ),
    )
    return tuple(pair[0].candidate_id for pair in non_dominated)


def extract_failure_diagnostics(
    results: Sequence[TrialResult],
    *,
    max_examples: int = 5,
    max_details_chars: int = 2400,
) -> str:
    """Summarize failing trials into compact textual feedback for reflective rewriting.

    Args:
        results: Trial results produced on the training split.
        max_examples: Positive cap on how many failing trials to include.
        max_details_chars: Positive cap on serialized ``Score.details`` per trial.

    Returns:
        diagnostics: Human- and LLM-readable bullet summary of observed failures.

    """
    if max_examples < 1:
        raise ValueError("max_examples must be >= 1.")
    if max_details_chars < 1:
        raise ValueError("max_details_chars must be >= 1.")
    failures = [item for item in results if not item.score.passed]
    if not failures:
        return (
            "All training trials passed; tighten clarity and speed without regressing."
        )
    lines: list[str] = []
    for item in failures[:max_examples]:
        score_text = f"{item.score.value:.3f}"
        reason = item.failure_reason or str(item.score.reason)
        details_snippet = (
            json.dumps(dict(item.score.details), sort_keys=True)[:max_details_chars]
            if item.score.details
            else ""
        )
        entry = (
            f"- task={item.task_name} attempt={item.attempt} "
            f"status={item.status} score={score_text} reason={reason}"
        )
        if details_snippet:
            entry = f"{entry} details={details_snippet}"
        lines.append(entry)
    return "\n".join(lines)


class SkillOptimizer:
    """Reflective train/val hill-climber with rejected-edit memory and Pareto tracking."""

    class Config(Fig["SkillOptimizer"]):
        """Configuration for closed-loop skill optimization over ``MatrixRunner``."""

        skill_key: str = "skill"
        """Campaign skill key rewritten across optimization rounds."""

        rounds: int = 3
        """Maximum number of proposal rounds after evaluating the baseline."""

        min_train_gain: float = 0.0
        """Minimum train mean-score gain required before evaluating held-out val."""

        min_val_gain: float = 0.0
        """Strict held-out val mean-score improvement required to promote a candidate."""

        max_rejected_history: int = 5
        """Maximum rejected-attempt summaries passed back into reflective feedback."""

        proposer: Makeable[SkillProposalBackend] | None = None
        """Pluggable proposer generating revised skill text from failure diagnostics."""

        matrix_runner: Makeable[MatrixRunner] = field(
            default_factory=MatrixRunner.Config,
        )
        """Underlying ``MatrixRunner`` evaluating each candidate on train/val splits."""

    def __init__(self, config: Config) -> None:
        if not config.skill_key.strip():
            raise ValueError("SkillOptimizer requires a non-empty skill_key.")
        if config.rounds < 1:
            raise ValueError("SkillOptimizer requires rounds >= 1.")
        if config.min_train_gain < 0.0 or not math.isfinite(config.min_train_gain):
            raise ValueError("min_train_gain must be finite and non-negative.")
        if config.min_val_gain < 0.0 or not math.isfinite(config.min_val_gain):
            raise ValueError("min_val_gain must be finite and non-negative.")
        if config.max_rejected_history < 0:
            raise ValueError("max_rejected_history must be non-negative.")
        if config.proposer is None:
            raise ValueError("SkillOptimizer requires a proposer backend.")
        self._skill_key = config.skill_key
        self._rounds = config.rounds
        self._min_train_gain = config.min_train_gain
        self._min_val_gain = config.min_val_gain
        self._max_rejected_history = config.max_rejected_history
        self._proposer = config.proposer.make()
        self._matrix_runner = config.matrix_runner.make()

    def optimize(
        self,
        *,
        initial_skill: str,
        train_tasks: Sequence[TaskSpec],
        val_tasks: Sequence[TaskSpec],
        base_campaign: Campaign.Config,
        checkpoint_dir: Path | None = None,
    ) -> OptimizationReport:
        """Evolve ``initial_skill`` on ``train_tasks`` and promote only on ``val_tasks``.

        Args:
            initial_skill: Baseline skill text before optimization.
            train_tasks: Non-empty training tasks used to diagnose failures.
            val_tasks: Non-empty held-out validation tasks disjoint from ``train_tasks``.
            base_campaign: Base ``community.Campaign`` config cloned per candidate.
            checkpoint_dir: Optional directory storing per-candidate JSONL checkpoints.

        Returns:
            report: ``OptimizationReport`` with full candidate lineage and Pareto frontier.

        """
        if not train_tasks or not val_tasks:
            raise ValueError("SkillOptimizer requires non-empty train and val splits.")
        overlap = sorted({t.name for t in train_tasks} & {t.name for t in val_tasks})
        if overlap:
            raise ValueError(
                f"train_tasks and val_tasks must be disjoint; overlap={overlap}.",
            )

        base_train = self._evaluate_split(
            candidate_id="baseline",
            split="train",
            skill_text=initial_skill,
            tasks=train_tasks,
            base_campaign=base_campaign,
            checkpoint_dir=checkpoint_dir,
        )
        base_val = self._evaluate_split(
            candidate_id="baseline",
            split="val",
            skill_text=initial_skill,
            tasks=val_tasks,
            base_campaign=base_campaign,
            checkpoint_dir=checkpoint_dir,
        )
        best = CandidateRecord(
            candidate_id="baseline",
            parent_id=None,
            skill_digest=sha256_text(initial_skill),
            skill_text=initial_skill,
            train_mean_score=base_train[0],
            train_pass_rate=base_train[1],
            val_mean_score=base_val[0],
            val_pass_rate=base_val[1],
            mean_duration_seconds=base_val[2],
            promoted=True,
        )
        best_train_results = base_train[3]
        candidates: list[CandidateRecord] = [best]
        seen_digests: set[str] = {best.skill_digest}
        rejected_notes: list[str] = []

        for round_idx in range(1, self._rounds + 1):
            candidate_id = f"round_{round_idx}"
            feedback = _compose_feedback(
                best_train_results,
                rejected_notes=rejected_notes,
                max_rejected_history=self._max_rejected_history,
            )
            try:
                proposed = self._proposer.propose(
                    current_skill=best.skill_text,
                    feedback=feedback,
                ).strip()
            except Exception as exc:  # noqa: BLE001 -- Proposer failures reject only the current round.
                note = f"{candidate_id}: proposer_error ({type(exc).__name__}: {exc})"
                rejected_notes.append(note)
                candidates.append(
                    CandidateRecord(
                        candidate_id=candidate_id,
                        parent_id=best.candidate_id,
                        skill_digest=best.skill_digest,
                        skill_text="",
                        train_mean_score=None,
                        train_pass_rate=None,
                        val_mean_score=None,
                        val_pass_rate=None,
                        mean_duration_seconds=0.0,
                        promoted=False,
                        rejection_reason="proposer_error",
                    ),
                )
                continue

            if not proposed:
                rejected_notes.append(f"{candidate_id}: empty_proposal")
                candidates.append(
                    CandidateRecord(
                        candidate_id=candidate_id,
                        parent_id=best.candidate_id,
                        skill_digest=sha256_text(""),
                        skill_text="",
                        train_mean_score=None,
                        train_pass_rate=None,
                        val_mean_score=None,
                        val_pass_rate=None,
                        mean_duration_seconds=0.0,
                        promoted=False,
                        rejection_reason="empty_proposal",
                    ),
                )
                continue

            digest = sha256_text(proposed)
            if digest in seen_digests:
                rejected_notes.append(f"{candidate_id}: duplicate_skill ({digest[:8]})")
                candidates.append(
                    CandidateRecord(
                        candidate_id=candidate_id,
                        parent_id=best.candidate_id,
                        skill_digest=digest,
                        skill_text=proposed,
                        train_mean_score=None,
                        train_pass_rate=None,
                        val_mean_score=None,
                        val_pass_rate=None,
                        mean_duration_seconds=0.0,
                        promoted=False,
                        rejection_reason="duplicate_skill",
                    ),
                )
                continue
            seen_digests.add(digest)

            train_score, train_pass, train_dur, train_results = self._evaluate_split(
                candidate_id=candidate_id,
                split="train",
                skill_text=proposed,
                tasks=train_tasks,
                base_campaign=base_campaign,
                checkpoint_dir=checkpoint_dir,
            )
            if not _passes_train_gate(
                train_score=train_score,
                best_train_score=best.train_mean_score,
                min_train_gain=self._min_train_gain,
            ):
                rejected_notes.append(
                    f"{candidate_id}: train_gate_failed (train_score={train_score})",
                )
                candidates.append(
                    CandidateRecord(
                        candidate_id=candidate_id,
                        parent_id=best.candidate_id,
                        skill_digest=digest,
                        skill_text=proposed,
                        train_mean_score=train_score,
                        train_pass_rate=train_pass,
                        val_mean_score=None,
                        val_pass_rate=None,
                        mean_duration_seconds=train_dur,
                        promoted=False,
                        rejection_reason="train_gate_failed",
                    ),
                )
                continue

            val_score, val_pass, val_dur, _ = self._evaluate_split(
                candidate_id=candidate_id,
                split="val",
                skill_text=proposed,
                tasks=val_tasks,
                base_campaign=base_campaign,
                checkpoint_dir=checkpoint_dir,
            )
            promoted = _passes_val_gate(
                val_score=val_score,
                best_val_score=best.val_mean_score,
                min_val_gain=self._min_val_gain,
            )
            record = CandidateRecord(
                candidate_id=candidate_id,
                parent_id=best.candidate_id,
                skill_digest=digest,
                skill_text=proposed,
                train_mean_score=train_score,
                train_pass_rate=train_pass,
                val_mean_score=val_score,
                val_pass_rate=val_pass,
                mean_duration_seconds=val_dur,
                promoted=promoted,
                rejection_reason=None if promoted else "val_gate_failed",
            )
            candidates.append(record)
            if promoted:
                best = record
                best_train_results = train_results
            else:
                rejected_notes.append(
                    f"{candidate_id}: val_gate_failed "
                    f"(train={train_score}, val={val_score})",
                )

        frontier = compute_pareto_frontier(candidates)
        return OptimizationReport(
            skill_key=self._skill_key,
            baseline_id="baseline",
            best_candidate_id=best.candidate_id,
            best_skill_text=best.skill_text,
            best_skill_digest=best.skill_digest,
            candidates=tuple(candidates),
            pareto_frontier=frontier,
        )

    def _evaluate_split(
        self,
        *,
        candidate_id: str,
        split: str,
        skill_text: str,
        tasks: Sequence[TaskSpec],
        base_campaign: Campaign.Config,
        checkpoint_dir: Path | None,
    ) -> tuple[float | None, float | None, float, tuple[TrialResult, ...]]:
        arm = TreatmentSpec.Config(
            name=candidate_id,
            skills={self._skill_key: skill_text},
        ).make()
        checkpoint_path = (
            checkpoint_dir / f"{candidate_id}__{split}.jsonl"
            if checkpoint_dir is not None
            else None
        )
        report = self._matrix_runner.run_matrix(
            tasks,
            [arm],
            base_campaign,
            checkpoint_path=checkpoint_path,
        )
        summary = report.summaries[candidate_id]
        durations = [item.duration_seconds for item in report.results]
        mean_dur = sum(durations) / len(durations)
        return summary.mean_score, summary.pass_rate, mean_dur, report.results


def _strip_outer_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return text


def _compose_feedback(
    train_results: Sequence[TrialResult],
    *,
    rejected_notes: Sequence[str],
    max_rejected_history: int,
) -> str:
    diag = extract_failure_diagnostics(train_results)
    if not rejected_notes or max_rejected_history == 0:
        return diag
    recent = "\n".join(f"- {note}" for note in rejected_notes[-max_rejected_history:])
    return f"{diag}\n\n### Rejected Prior Attempts (Do Not Repeat)\n{recent}"


def _passes_train_gate(
    *,
    train_score: float | None,
    best_train_score: float | None,
    min_train_gain: float,
) -> bool:
    if train_score is None:
        return False
    if best_train_score is None:
        return True
    return train_score >= best_train_score + min_train_gain


def _passes_val_gate(
    *,
    val_score: float | None,
    best_val_score: float | None,
    min_val_gain: float,
) -> bool:
    if val_score is None:
        return False
    if best_val_score is None:
        return True
    return val_score > best_val_score + min_val_gain
