"""Hierarchical rubric trees, workspace diff/trajectory auditing, and judge calibration."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import fnmatch
import hashlib
import math
import re

from configgle import Fig, Makeable
from treekle import PlainTree, from_plain, to_plain

from evalarium.experimental.dhanya.contracts import (
    JudgeBackend,
    Verifier,
    parse_judge_verdict,
)
from evalarium.experimental.dhanya.models import Score, ScoreReason, sha256_text
from evalarium.experimental.dhanya.replay import load_session


if TYPE_CHECKING:
    from collections.abc import Sequence


__all__ = [
    "CalibrationExample",
    "CalibrationReport",
    "RubricNode",
    "RubricTreeVerifier",
    "TrajectoryVerifier",
    "WorkspaceDiffVerifier",
    "calibrate_judge",
]


class RubricNode:
    """Weighted node in a hierarchical rubric tree with optional hard gating."""

    class Config(Fig["RubricNode"]):
        """Typed configuration for a leaf or internal rubric tree node."""

        name: str = ""
        """Unique node name within its parent."""

        weight: float = 1.0
        """Positive finite weight applied when aggregating sibling nodes."""

        gate: bool = False
        """When ``True``, failing this node short-circuits parent scoring to ``0.0``."""

        pass_threshold: float = 0.5
        """Minimum weighted score required for an internal node to pass."""

        verifier: Makeable[Verifier] | None = None
        """Leaf verifier executed directly (mutually exclusive with ``children``)."""

        children: tuple[Makeable[RubricNode], ...] = ()
        """Child nodes aggregated by weight (mutually exclusive with ``verifier``)."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip():
            raise ValueError("RubricNode requires a non-empty name.")
        if config.weight <= 0.0 or not math.isfinite(config.weight):
            raise ValueError("RubricNode weight must be finite and positive.")
        if not math.isfinite(config.pass_threshold):
            raise ValueError("RubricNode pass_threshold must be finite.")
        has_verifier = config.verifier is not None
        has_children = bool(config.children)
        if has_verifier == has_children:
            raise ValueError(
                "RubricNode must specify exactly one of verifier or children.",
            )
        self.name = config.name
        self.weight = config.weight
        self.gate = config.gate
        self._pass_threshold = config.pass_threshold
        self._verifier = config.verifier.make() if config.verifier is not None else None
        self._children = tuple(child.make() for child in config.children)
        child_names = [child.name for child in self._children]
        if len(child_names) != len(set(child_names)):
            raise ValueError("RubricNode child names must be unique.")

    def evaluate(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        """Evaluate this rubric node recursively and return a normalized ``Score``.

        Args:
            working_dir: Finished candidate workspace directory.
            artifact_dir: Trial artifact directory passed to leaf verifiers.

        Returns:
            score: Weighted score with full per-child breakdown in ``details``.

        """
        if self._verifier is not None:
            return self._verifier.verify(
                working_dir=working_dir,
                artifact_dir=artifact_dir,
            )

        child_details: dict[str, PlainTree] = {}
        weighted_sum = 0.0
        total_weight = 0.0
        saw_infra_error = False

        for child in self._children:
            score = child.evaluate(
                working_dir=working_dir,
                artifact_dir=artifact_dir,
            )
            child_details[child.name] = _serialize_node_score(child, score)
            if score.reason is ScoreReason.VERIFIER_FAILED:
                saw_infra_error = True
                if child.gate:
                    return Score(
                        value=math.nan,
                        passed=False,
                        reason=ScoreReason.VERIFIER_FAILED,
                        details={"children": child_details},
                    )
                continue
            if child.gate and not score.passed:
                return Score(
                    value=0.0,
                    passed=False,
                    reason=ScoreReason.FAILED,
                    details={"gate_failed": child.name, "children": child_details},
                )
            weighted_sum += child.weight * score.value
            total_weight += child.weight

        if saw_infra_error:
            return Score(
                value=math.nan,
                passed=False,
                reason=ScoreReason.VERIFIER_FAILED,
                details={"children": child_details},
            )
        value = weighted_sum / total_weight
        passed = value >= self._pass_threshold
        return Score(
            value=value,
            passed=passed,
            reason=ScoreReason.PASSED if passed else ScoreReason.FAILED,
            details={"children": child_details},
        )


class RubricTreeVerifier:
    """Evaluates a hierarchical ``RubricNode`` tree as a standard ``Verifier``."""

    class Config(Fig["RubricTreeVerifier"]):
        """Configuration for weighted hierarchical rubric evaluation."""

        root: Makeable[RubricNode] | None = None
        """Root ``RubricNode`` of the evaluation tree."""

        pass_threshold: float = 0.5
        """Minimum root weighted score required for overall pass."""

    def __init__(self, config: Config) -> None:
        if config.root is None:
            raise ValueError("RubricTreeVerifier requires a root RubricNode.")
        if not math.isfinite(config.pass_threshold):
            raise ValueError("pass_threshold must be finite.")
        self._root = config.root.make()
        self._pass_threshold = config.pass_threshold

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        """Execute the root rubric tree and apply ``pass_threshold``.

        Args:
            working_dir: Finished candidate workspace directory.
            artifact_dir: Trial artifact directory passed to leaf verifiers.

        Returns:
            score: Aggregated rubric tree ``Score`` preserving nested node details.

        """
        root_score = self._root.evaluate(
            working_dir=working_dir,
            artifact_dir=artifact_dir,
        )
        details: dict[str, PlainTree] = {
            "root": self._root.name,
            **dict(root_score.details),
        }
        if root_score.reason is ScoreReason.VERIFIER_FAILED:
            return Score(
                value=math.nan,
                passed=False,
                reason=ScoreReason.VERIFIER_FAILED,
                details=details,
            )
        if "gate_failed" in root_score.details:
            return Score(
                value=0.0,
                passed=False,
                reason=ScoreReason.FAILED,
                details=details,
            )
        passed = root_score.value >= self._pass_threshold
        return Score(
            value=root_score.value,
            passed=passed,
            reason=ScoreReason.PASSED if passed else ScoreReason.FAILED,
            details=details,
        )


class WorkspaceDiffVerifier:
    """Audits workspace file edits against a baseline directory and scope rules."""

    class Config(Fig["WorkspaceDiffVerifier"]):
        """Configuration for post-run workspace diff and scope enforcement."""

        baseline_dir: Path | None = None
        """Reference directory snapshotted before candidate execution."""

        excluded_names: tuple[str, ...] = ("__pycache__", ".git", ".pytest_cache")
        """Directory or file names ignored when hashing workspaces."""

        allowed_globs: tuple[str, ...] = ()
        """If non-empty, every changed relative path must match at least one glob."""

        forbidden_globs: tuple[str, ...] = ()
        """Changed relative paths matching any of these globs trigger a violation."""

        allow_deletions: bool = True
        """When ``False``, deleting any baseline file triggers a violation."""

        max_changed_files: int | None = None
        """Optional ceiling on total added, modified, and deleted files."""

    def __init__(self, config: Config) -> None:
        if config.baseline_dir is None:
            raise ValueError("WorkspaceDiffVerifier requires baseline_dir.")
        if config.max_changed_files is not None and config.max_changed_files < 0:
            raise ValueError("max_changed_files must be non-negative when set.")
        self._baseline_dir = config.baseline_dir
        self._excluded_names = set(config.excluded_names)
        self._allowed_globs = config.allowed_globs
        self._forbidden_globs = config.forbidden_globs
        self._allow_deletions = config.allow_deletions
        self._max_changed_files = config.max_changed_files

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        """Compare ``working_dir`` against ``baseline_dir`` and enforce scope rules.

        Args:
            working_dir: Finished candidate workspace directory.
            artifact_dir: Unused trial artifact directory.

        Returns:
            score: ``1.0`` when all edits obey scope rules, ``0.0`` on violations,
                or ``VERIFIER_FAILED`` when ``baseline_dir`` is missing.

        """
        del artifact_dir
        if not self._baseline_dir.is_dir():
            return Score(
                value=math.nan,
                passed=False,
                reason=ScoreReason.VERIFIER_FAILED,
                details={"error": f"missing_baseline_dir:{self._baseline_dir}"},
            )
        base_hashes = _hash_directory(self._baseline_dir, self._excluded_names)
        work_hashes = _hash_directory(working_dir, self._excluded_names)

        added = sorted(path for path in work_hashes if path not in base_hashes)
        deleted = sorted(path for path in base_hashes if path not in work_hashes)
        modified = sorted(
            path
            for path in work_hashes
            if path in base_hashes and work_hashes[path] != base_hashes[path]
        )
        changed = sorted([*added, *modified, *deleted])

        violations: list[str] = []
        if not self._allow_deletions:
            violations.extend(f"deletion_forbidden:{path}" for path in deleted)
        for path in changed:
            if any(fnmatch.fnmatch(path, pat) for pat in self._forbidden_globs):
                violations.append(f"forbidden_path:{path}")
            if self._allowed_globs and not any(
                fnmatch.fnmatch(path, pat) for pat in self._allowed_globs
            ):
                violations.append(f"outside_allowed_scope:{path}")
        if (
            self._max_changed_files is not None
            and len(changed) > self._max_changed_files
        ):
            violations.append(
                f"too_many_changed_files:{len(changed)}>{self._max_changed_files}",
            )

        passed = not violations
        return Score(
            value=1.0 if passed else 0.0,
            passed=passed,
            reason=ScoreReason.PASSED if passed else ScoreReason.FAILED,
            details={
                "added": list(added),
                "modified": list(modified),
                "deleted": list(deleted),
                "changed_count": len(changed),
                "violations": list(violations),
            },
        )


class TrajectoryVerifier:
    """Audits a recorded agent session transcript for tool bounds, loops, and evidence."""

    class Config(Fig["TrajectoryVerifier"]):
        """Configuration for session-transcript trajectory verification."""

        transcript_filename: str = "session.jsonl"
        """Transcript filename searched in ``artifact_dir`` then ``working_dir``."""

        max_tool_calls: int | None = None
        """Optional ceiling on total ``tool_call`` events."""

        forbidden_tools: tuple[str, ...] = ()
        """Tool names that must never be invoked during the run."""

        required_tools: tuple[str, ...] = ()
        """Tool names that must be invoked at least once."""

        max_consecutive_same_tool: int | None = None
        """Optional ceiling on consecutive calls to the exact same tool."""

        required_text_patterns: tuple[str, ...] = ()
        """Regexes that must match somewhere in the transcript event text."""

    def __init__(self, config: Config) -> None:
        if not config.transcript_filename.strip():
            raise ValueError("TrajectoryVerifier requires a non-empty filename.")
        if config.max_tool_calls is not None and config.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be non-negative when set.")
        if (
            config.max_consecutive_same_tool is not None
            and config.max_consecutive_same_tool < 1
        ):
            raise ValueError("max_consecutive_same_tool must be >= 1 when set.")
        self._filename = config.transcript_filename
        self._max_tool_calls = config.max_tool_calls
        self._forbidden_tools = set(config.forbidden_tools)
        self._required_tools = config.required_tools
        self._max_streak = config.max_consecutive_same_tool
        self._patterns = tuple(
            (pattern, re.compile(pattern, re.MULTILINE))
            for pattern in config.required_text_patterns
        )

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        """Load the recorded session transcript and evaluate trajectory policies.

        Args:
            working_dir: Fallback directory searched when absent in ``artifact_dir``.
            artifact_dir: Primary directory searched for ``transcript_filename``.

        Returns:
            score: ``1.0`` when trajectory policies pass, ``0.0`` on violations or
                missing transcript, or ``VERIFIER_FAILED`` on corrupt transcripts.

        """
        target = artifact_dir / self._filename
        if not target.is_file():
            target = working_dir / self._filename
        if not target.is_file():
            return Score(
                value=0.0,
                passed=False,
                reason=ScoreReason.INVALID_OUTPUT,
                details={"error": f"missing_transcript:{self._filename}"},
            )
        try:
            transcript = load_session(target)
        except (OSError, TypeError, ValueError) as exc:
            return Score(
                value=math.nan,
                passed=False,
                reason=ScoreReason.VERIFIER_FAILED,
                details={"error": f"{type(exc).__name__}: {exc}"},
            )

        tool_calls = [
            ev.tool_name
            for ev in transcript.events
            if ev.kind == "tool_call"
            and ev.tool_name is not None
            and ev.tool_name != ""
        ]
        tool_counts = Counter(tool_calls)
        max_streak = _max_consecutive_run(tool_calls)
        combined_text = "\n".join(ev.content for ev in transcript.events)

        violations: list[str] = []
        if self._max_tool_calls is not None and len(tool_calls) > self._max_tool_calls:
            violations.append(
                f"too_many_tool_calls:{len(tool_calls)}>{self._max_tool_calls}",
            )
        violations.extend(
            f"forbidden_tool:{name}"
            for name in sorted(self._forbidden_tools)
            if name in tool_counts
        )
        violations.extend(
            f"missing_required_tool:{name}"
            for name in self._required_tools
            if name not in tool_counts
        )
        if self._max_streak is not None and max_streak > self._max_streak:
            violations.append(
                f"tool_loop_exceeded:{max_streak}>{self._max_streak}",
            )
        for raw_pattern, compiled in self._patterns:
            if compiled.search(combined_text) is None:
                violations.append(f"missing_pattern:{raw_pattern}")

        passed = not violations
        return Score(
            value=1.0 if passed else 0.0,
            passed=passed,
            reason=ScoreReason.PASSED if passed else ScoreReason.FAILED,
            details={
                "event_count": len(transcript.events),
                "tool_call_count": len(tool_calls),
                "max_consecutive_same_tool": max_streak,
                "tool_counts": dict(sorted(tool_counts.items())),
                "violations": list(violations),
            },
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CalibrationExample:
    """One human-labeled example used to calibrate a rubric judge."""

    submission: str
    expected_passed: bool
    label: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class CalibrationReport:
    """Agreement, precision/recall/F1, and Cohen's Kappa for a rubric judge."""

    rubric_digest: str
    total: int
    evaluated: int
    judge_errors: int
    agreement: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    cohens_kappa: float | None
    mismatches: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, PlainTree]:
        """Serialize this calibration report to a JSON-safe Treekle dictionary."""
        payload = from_plain(to_plain(self), dict[str, PlainTree])
        return {"schema": "evalarium.dhanya.calibration_report.v1", **payload}


def calibrate_judge(
    *,
    judge: JudgeBackend,
    rubric: str,
    examples: Sequence[CalibrationExample],
    pass_threshold: float = 0.5,
) -> CalibrationReport:
    """Measure agreement and Cohen's Kappa of ``judge`` against labeled examples.

    Args:
        judge: Pluggable ``JudgeBackend`` under calibration.
        rubric: Grading rubric evaluated on every golden example.
        examples: Non-empty sequence of human-labeled ``CalibrationExample`` items.
        pass_threshold: Score cutoff passed to ``parse_judge_verdict``.

    Returns:
        report: ``CalibrationReport`` with accuracy, F1, Cohen's Kappa, and mismatches.

    """
    if not rubric.strip():
        raise ValueError("calibrate_judge requires a non-empty rubric.")
    if not examples:
        raise ValueError("calibrate_judge requires at least one CalibrationExample.")
    if not math.isfinite(pass_threshold):
        raise ValueError("pass_threshold must be finite.")

    tp = 0
    tn = 0
    fp = 0
    fn = 0
    judge_errors = 0
    mismatches: list[str] = []

    for idx, example in enumerate(examples):
        tag = example.label.strip() or f"example_{idx}"
        try:
            raw = judge.judge(rubric=rubric, submission=example.submission)
            verdict = parse_judge_verdict(raw, pass_threshold=pass_threshold)
        except Exception:  # noqa: BLE001 -- Judge crashes count as judge_errors, not label flips.
            judge_errors += 1
            mismatches.append(f"{tag}:judge_error")
            continue
        if verdict.passed and example.expected_passed:
            tp += 1
        elif not verdict.passed and not example.expected_passed:
            tn += 1
        elif verdict.passed and not example.expected_passed:
            fp += 1
            mismatches.append(f"{tag}:false_positive")
        else:
            fn += 1
            mismatches.append(f"{tag}:false_negative")

    evaluated = tp + tn + fp + fn
    digest = sha256_text(rubric.strip())
    if evaluated == 0:
        return CalibrationReport(
            rubric_digest=digest,
            total=len(examples),
            evaluated=0,
            judge_errors=judge_errors,
            agreement=None,
            precision=None,
            recall=None,
            f1=None,
            cohens_kappa=None,
            mismatches=tuple(mismatches),
        )

    agreement = (tp + tn) / evaluated
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0.0
        else None
    )
    cohens_kappa = _compute_cohens_kappa(tp=tp, tn=tn, fp=fp, fn=fn)
    return CalibrationReport(
        rubric_digest=digest,
        total=len(examples),
        evaluated=evaluated,
        judge_errors=judge_errors,
        agreement=agreement,
        precision=precision,
        recall=recall,
        f1=f1,
        cohens_kappa=cohens_kappa,
        mismatches=tuple(mismatches),
    )


def _serialize_node_score(node: RubricNode, score: Score) -> dict[str, PlainTree]:
    return {
        "weight": node.weight,
        "gate": node.gate,
        "value": score.value if math.isfinite(score.value) else None,
        "passed": score.passed,
        "reason": str(score.reason),
        **({"details": dict(score.details)} if score.details else {}),
    }


def _hash_directory(root: Path, excluded_names: set[str]) -> dict[str, str]:
    if not root.is_dir():
        return {}
    digests: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in excluded_names for part in rel.parts):
            continue
        digests[rel.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def _max_consecutive_run(items: Sequence[str]) -> int:
    best = 0
    current = 0
    previous: str | None = None
    for item in items:
        if item == previous:
            current += 1
        else:
            previous = item
            current = 1
        best = max(best, current)
    return best


def _compute_cohens_kappa(*, tp: int, tn: int, fp: int, fn: int) -> float:
    total = tp + tn + fp + fn
    po = (tp + tn) / total
    p_exp_pos = (tp + fn) / total
    p_pred_pos = (tp + fp) / total
    p_exp_neg = (tn + fp) / total
    p_pred_neg = (tn + fn) / total
    pe = (p_exp_pos * p_pred_pos) + (p_exp_neg * p_pred_neg)
    denom = 1.0 - pe
    if denom == 0.0:
        return 1.0
    return (po - pe) / denom
