"""Workspace setup protocols and isolated deterministic verifiers."""

from __future__ import annotations

from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast, runtime_checkable

import json
import math
import re
import shutil
import subprocess
import tempfile

from configgle import Fig, Makeable
from treekle import json_loads

from evalarium.experimental.dhanya.models import Score, ScoreReason


if TYPE_CHECKING:
    from treekle import PlainTree


__all__ = [
    "CommandJudgeBackend",
    "CommandVerifier",
    "CompositeVerifier",
    "DirectorySetup",
    "FileArtifactVerifier",
    "JudgeBackend",
    "RubricJudgeVerifier",
    "Verifier",
    "WorkspaceSetup",
    "parse_judge_verdict",
    "render_judge_prompt",
]


@runtime_checkable
class WorkspaceSetup(Protocol):
    """Populates an isolated working directory before candidate execution."""

    def prepare(self, working_dir: Path) -> None:
        """Seed ``working_dir`` without exposing hidden grading files."""
        ...


@runtime_checkable
class Verifier(Protocol):
    """Evaluates candidate outputs strictly after agent execution ends."""

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        """Score the finished workspace and collected artifacts."""
        ...


@runtime_checkable
class JudgeBackend(Protocol):
    """Pluggable LLM or rubric judge returning raw structured JSON text."""

    def judge(self, *, rubric: str, submission: str) -> str:
        """Evaluate ``submission`` against ``rubric`` and return JSON text."""
        ...


class DirectorySetup:
    """Copies a local fixture directory into ``working_dir`` with exclusions."""

    class Config(Fig["DirectorySetup"]):
        """Configuration for copying a local task fixture directory."""

        source_dir: Path | None = None
        """Template repository or fixture directory to copy."""

        excluded_names: tuple[str, ...] = ("__pycache__", ".git", ".pytest_cache")
        """File or directory names omitted so hidden or cache files never leak."""

    def __init__(self, config: Config) -> None:
        if config.source_dir is None:
            raise ValueError("DirectorySetup requires source_dir.")
        self._source_dir = config.source_dir
        self._excluded_names = set(config.excluded_names)

    def prepare(self, working_dir: Path) -> None:
        """Copy ``source_dir`` contents into ``working_dir``, skipping exclusions.

        Args:
            working_dir: Destination sandbox directory populated before agent execution.

        """
        if not self._source_dir.is_dir():
            raise FileNotFoundError(f"Setup source_dir not found: {self._source_dir}")
        working_dir.mkdir(parents=True, exist_ok=True)
        for entry in self._source_dir.iterdir():
            if entry.name in self._excluded_names:
                continue
            target = working_dir / entry.name
            if entry.is_dir():
                shutil.copytree(
                    entry,
                    target,
                    ignore=shutil.ignore_patterns(*self._excluded_names),
                    dirs_exist_ok=True,
                )
            else:
                shutil.copy2(entry, target)


class CommandVerifier:
    """Runs an isolated verification command with anti-cheat hidden test staging."""

    class Config(Fig["CommandVerifier"]):
        """Configuration for subprocess-based hidden verification."""

        command: tuple[str, ...] = ()
        """Verification command executed inside the isolated staging copy."""

        hidden_tests_dir: Path | None = None
        """Optional hidden tests overlaid only during post-run verification."""

        hidden_tests_subdir: str = "_hidden_tests"
        """Subdirectory name where ``hidden_tests_dir`` is staged."""

        required_output_pattern: str = ""
        """Optional regex proving tests actually executed (e.g. ``[1-9]\\d* passed``)."""

        timeout_seconds: float = 60.0
        """Maximum wall-clock runtime allowed for verification."""

        env: dict[str, str] = field(default_factory=dict[str, str])
        """Optional explicit environment variables for the verifier command."""

    def __init__(self, config: Config) -> None:
        if not config.command:
            raise ValueError("CommandVerifier requires a non-empty command.")
        if config.timeout_seconds <= 0 or not math.isfinite(config.timeout_seconds):
            raise ValueError("timeout_seconds must be a finite positive number.")
        self._command = config.command
        self._hidden_tests_dir = config.hidden_tests_dir
        self._hidden_tests_subdir = config.hidden_tests_subdir
        self._pattern = (
            re.compile(config.required_output_pattern, re.MULTILINE)
            if config.required_output_pattern
            else None
        )
        self._timeout_seconds = config.timeout_seconds
        self._env = dict(config.env) if config.env else None

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        """Stage a clean copy of ``working_dir`` + hidden tests and run ``command``.

        Args:
            working_dir: Candidate working directory produced during execution.
            artifact_dir: Trial artifact directory for logs and outputs.

        Returns:
            score: Normalized pass/fail score, or ``VERIFIER_FAILED`` on timeout.

        """
        del artifact_dir
        with tempfile.TemporaryDirectory(prefix="evalarium_verify_") as tmp:
            staging_dir = Path(tmp)
            _copy_workspace_for_verification(
                working_dir,
                staging_dir,
                self._hidden_tests_dir,
                self._hidden_tests_subdir,
            )
            try:
                completed = subprocess.run(  # noqa: S603 -- Caller supplies explicit verification argv with shell=False.
                    list(self._command),
                    cwd=staging_dir,
                    env=self._env,
                    text=True,
                    capture_output=True,
                    timeout=self._timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return Score(
                    value=math.nan,
                    passed=False,
                    reason=ScoreReason.VERIFIER_FAILED,
                    details={"error": "verifier_timeout"},
                )
        combined = f"{completed.stdout}\n{completed.stderr}".strip()
        details: dict[str, PlainTree] = {
            "returncode": completed.returncode,
            "stdout_tail": completed.stdout[-500:],
            "stderr_tail": completed.stderr[-500:],
        }
        if completed.returncode != 0:
            return Score(
                value=0.0,
                passed=False,
                reason=ScoreReason.FAILED,
                details=details,
            )
        if self._pattern is not None and self._pattern.search(combined) is None:
            return Score(
                value=0.0,
                passed=False,
                reason=ScoreReason.NO_TESTS_EXECUTED,
                details=details,
            )
        return Score(value=1.0, passed=True, reason=ScoreReason.PASSED, details=details)


class FileArtifactVerifier:
    """Parses a finite numeric reward file from ``artifact_dir`` or ``working_dir``."""

    class Config(Fig["FileArtifactVerifier"]):
        """Configuration for reward-file artifact verification."""

        filename: str = "reward.json"
        """Reward filename to locate (JSON or plain scalar text)."""

        metric_key: str = "reward"
        """JSON key read when the reward file contains a JSON object."""

        pass_threshold: float = 1.0
        """Minimum finite value required for ``passed=True``."""

        search_working_dir: bool = True
        """Fallback to ``working_dir`` when the file is absent in ``artifact_dir``."""

    def __init__(self, config: Config) -> None:
        if not config.filename.strip():
            raise ValueError("FileArtifactVerifier requires a non-empty filename.")
        if not math.isfinite(config.pass_threshold):
            raise ValueError("pass_threshold must be finite.")
        self._filename = config.filename
        self._metric_key = config.metric_key
        self._pass_threshold = config.pass_threshold
        self._search_working_dir = config.search_working_dir

    def _locate(self, working_dir: Path, artifact_dir: Path) -> Path | None:
        candidate = artifact_dir / self._filename
        if candidate.is_file():
            return candidate
        if self._search_working_dir:
            fallback = working_dir / self._filename
            if fallback.is_file():
                return fallback
        return None

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        """Read and validate the finite scalar reward against ``pass_threshold``.

        Args:
            working_dir: Candidate working directory fallback when enabled.
            artifact_dir: Primary artifact directory searched for ``filename``.

        Returns:
            score: Parsed reward score or ``INVALID_OUTPUT``.

        """
        target = self._locate(working_dir, artifact_dir)
        if target is None:
            return Score(
                value=0.0,
                passed=False,
                reason=ScoreReason.INVALID_OUTPUT,
                details={"error": f"missing_reward_file:{self._filename}"},
            )
        text = target.read_text(encoding="utf-8").strip()
        if not text:
            return Score(
                value=0.0,
                passed=False,
                reason=ScoreReason.INVALID_OUTPUT,
                details={"error": f"empty_reward_file:{self._filename}"},
            )
        try:
            parsed: object = (
                json.loads(text) if target.suffix.lower() == ".json" else float(text)
            )
            value = _extract_finite_number(parsed, self._metric_key)
        except (ValueError, TypeError) as exc:
            return Score(
                value=0.0,
                passed=False,
                reason=ScoreReason.INVALID_OUTPUT,
                details={"error": str(exc)},
            )
        passed = value >= self._pass_threshold
        return Score(
            value=value,
            passed=passed,
            reason=ScoreReason.PASSED if passed else ScoreReason.FAILED,
            details={"reward_path": str(target)},
        )


class CompositeVerifier:
    """Combines multiple named verifiers into one normalized score."""

    class Config(Fig["CompositeVerifier"]):
        """Configuration for aggregating multiple verifiers."""

        verifiers: dict[str, Makeable[Verifier]] = field(
            default_factory=dict[str, Makeable[Verifier]],
        )
        """Named sub-verifiers run in declaration order."""

        mode: Literal["all_pass", "mean", "min"] = "all_pass"
        """Aggregation policy across sub-verifier results."""

        pass_threshold: float = 1.0
        """Threshold used by ``mean`` and ``min`` aggregation modes."""

    def __init__(self, config: Config) -> None:
        if not config.verifiers:
            raise ValueError("CompositeVerifier requires at least one verifier.")
        if not math.isfinite(config.pass_threshold):
            raise ValueError("pass_threshold must be finite.")
        self._verifiers = {
            name: verifier.make() for name, verifier in config.verifiers.items()
        }
        self._mode = config.mode
        self._pass_threshold = config.pass_threshold

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        """Execute every sub-verifier and aggregate scores cleanly.

        Args:
            working_dir: Finished candidate workspace directory.
            artifact_dir: Trial artifact directory passed to each sub-verifier.

        Returns:
            score: Aggregated ``Score`` with per-verifier results in ``details``.

        """
        sub_scores: dict[str, Score] = {}
        for name, verifier in self._verifiers.items():
            sub_scores[name] = verifier.verify(
                working_dir=working_dir,
                artifact_dir=artifact_dir,
            )
        details: dict[str, PlainTree] = {
            name: {
                "value": score.value if math.isfinite(score.value) else None,
                "passed": score.passed,
                "reason": str(score.reason),
                **({"details": dict(score.details)} if score.details else {}),
            }
            for name, score in sub_scores.items()
        }
        if any(
            score.reason is ScoreReason.VERIFIER_FAILED for score in sub_scores.values()
        ):
            return Score(
                value=math.nan,
                passed=False,
                reason=ScoreReason.VERIFIER_FAILED,
                details=details,
            )
        values = [score.value for score in sub_scores.values()]
        if self._mode == "all_pass":
            value = sum(values) / len(values)
            passed = all(score.passed for score in sub_scores.values())
        elif self._mode == "min":
            value = min(values)
            passed = value >= self._pass_threshold
        else:
            value = sum(values) / len(values)
            passed = value >= self._pass_threshold
        return Score(
            value=value,
            passed=passed,
            reason=ScoreReason.PASSED if passed else ScoreReason.FAILED,
            details=details,
        )


def render_judge_prompt(
    *,
    rubric: str,
    submission: str,
    max_submission_chars: int = 16_000,
) -> str:
    """Build a strict JSON-verdict grading prompt from ``rubric`` and ``submission``.

    Args:
        rubric: Evaluation criteria presented to the LLM judge.
        submission: Candidate output text to grade.
        max_submission_chars: Positive character cap applied to ``submission``.

    Returns:
        prompt: Formatted grading prompt instructing the judge to emit JSON.

    """
    if max_submission_chars <= 0:
        raise ValueError("max_submission_chars must be positive.")
    clipped = submission[:max_submission_chars]
    return (
        "You are a strict evaluation judge. Grade the candidate submission against "
        "the rubric below.\n"
        "Return ONLY a JSON object with exact keys:\n"
        '  "score": finite float between 0.0 and 1.0,\n'
        '  "passed": boolean,\n'
        '  "explanation": concise 1-2 sentence justification citing concrete evidence.\n\n'
        f"## Rubric\n{rubric.strip()}\n\n"
        f"## Candidate Submission\n{clipped}"
    )


class CommandJudgeBackend:
    """Vendor-neutral CLI LLM judge for ``sagent``, ``claude``, ``codex``, or ``gemini``."""

    class Config(Fig["CommandJudgeBackend"]):
        """Configuration for running an external LLM CLI as a rubric judge."""

        command: tuple[str, ...] = ()
        """Argv template supporting optional ``{prompt}`` and ``{prompt_file}``."""

        pass_prompt_via_stdin: bool = True
        """Pipe the rendered grading prompt to stdin when enabled."""

        timeout_seconds: float = 60.0
        """Maximum wall-clock runtime allowed for one judge call."""

        max_submission_chars: int = 16_000
        """Maximum submission characters included in the grading prompt."""

        env: dict[str, str] = field(default_factory=dict[str, str])
        """Optional explicit environment variables for the judge CLI."""

    def __init__(self, config: Config) -> None:
        if not config.command:
            raise ValueError("CommandJudgeBackend requires a non-empty command.")
        if config.timeout_seconds <= 0 or not math.isfinite(config.timeout_seconds):
            raise ValueError("timeout_seconds must be a finite positive number.")
        if config.max_submission_chars <= 0:
            raise ValueError("max_submission_chars must be positive.")
        self._command = config.command
        self._pass_prompt_via_stdin = config.pass_prompt_via_stdin
        self._timeout_seconds = config.timeout_seconds
        self._max_submission_chars = config.max_submission_chars
        self._env = dict(config.env) if config.env else None

    def judge(self, *, rubric: str, submission: str) -> str:
        """Render the grading prompt, run the CLI judge, and return stdout text.

        Args:
            rubric: Evaluation criteria passed to the CLI judge.
            submission: Candidate text evaluated against ``rubric``.

        Returns:
            stdout: Raw stdout emitted by the judge command.

        """
        prompt = render_judge_prompt(
            rubric=rubric,
            submission=submission,
            max_submission_chars=self._max_submission_chars,
        )
        with tempfile.TemporaryDirectory(prefix="evalarium_judge_") as tmp:
            prompt_file = Path(tmp) / "judge_prompt.txt"
            prompt_file.write_text(prompt, encoding="utf-8")
            argv = [
                arg.replace("{prompt}", prompt).replace(
                    "{prompt_file}",
                    str(prompt_file),
                )
                for arg in self._command
            ]
            completed = subprocess.run(  # noqa: S603 -- Caller supplies explicit judge CLI argv with shell=False.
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
                f"Judge command exited with code {completed.returncode}: "
                f"{completed.stderr.strip()[:200]}",
            )
        return completed.stdout


class RubricJudgeVerifier:
    """Vendor-neutral rubric verifier delegating subjective grading to a judge.

    Invalid or failing judge outputs return ``ScoreReason.VERIFIER_FAILED``
    (``math.nan``) so grader errors never pollute candidate pass rates.
    """

    class Config(Fig["RubricJudgeVerifier"]):
        """Configuration for rubric-based subjective verification."""

        rubric: str = ""
        """Grading instructions passed to the pluggable judge backend."""

        submission_filename: str = "response.md"
        """Candidate submission filename located in ``artifact_dir`` or ``working_dir``."""

        pass_threshold: float = 0.5
        """Fallback score threshold when judge JSON omits an explicit boolean ``passed``."""

        judge: Makeable[JudgeBackend] | None = None
        """Pluggable LLM/rubric judge implementation."""

    def __init__(self, config: Config) -> None:
        if not config.rubric.strip():
            raise ValueError("RubricJudgeVerifier requires a non-empty rubric.")
        if not config.submission_filename.strip():
            raise ValueError("submission_filename must not be empty.")
        if not math.isfinite(config.pass_threshold):
            raise ValueError("pass_threshold must be finite.")
        if config.judge is None:
            raise ValueError("RubricJudgeVerifier requires a judge backend.")
        self._rubric = config.rubric
        self._filename = config.submission_filename
        self._pass_threshold = config.pass_threshold
        self._judge = config.judge.make()

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        """Read candidate submission text and score it via the configured judge.

        Args:
            working_dir: Candidate working directory fallback for ``submission_filename``.
            artifact_dir: Primary artifact directory searched for ``submission_filename``.

        Returns:
            score: Parsed rubric ``Score``, ``INVALID_OUTPUT``, or ``VERIFIER_FAILED``.

        """
        candidate = artifact_dir / self._filename
        if not candidate.is_file():
            candidate = working_dir / self._filename
        if not candidate.is_file():
            return Score(
                value=0.0,
                passed=False,
                reason=ScoreReason.INVALID_OUTPUT,
                details={"error": f"missing_submission:{self._filename}"},
            )
        submission = candidate.read_text(encoding="utf-8").strip()
        if not submission:
            return Score(
                value=0.0,
                passed=False,
                reason=ScoreReason.INVALID_OUTPUT,
                details={"error": f"empty_submission:{self._filename}"},
            )
        try:
            raw_response = self._judge.judge(rubric=self._rubric, submission=submission)
            return parse_judge_verdict(
                raw_response,
                pass_threshold=self._pass_threshold,
            )
        except Exception as exc:  # noqa: BLE001 -- Judge failures are instrument errors, not candidate 0.0 scores.
            return Score(
                value=math.nan,
                passed=False,
                reason=ScoreReason.VERIFIER_FAILED,
                details={"error": f"{type(exc).__name__}: {exc}"},
            )


def parse_judge_verdict(raw_json: str, *, pass_threshold: float = 0.5) -> Score:
    """Parse strict judge JSON text into a ``Score``, failing closed on bad output.

    Args:
        raw_json: Raw JSON (optionally Markdown-fenced) returned by a judge backend.
        pass_threshold: Fallback threshold when the JSON omits boolean ``passed``.

    Returns:
        score: Validated ``Score`` with extracted numeric value, pass flag, and rationale.

    """
    parsed = json_loads(_strip_json_fences(raw_json))
    if not isinstance(parsed, dict):
        raise TypeError("Judge response must be a JSON object.")
    score_value = _extract_finite_number(parsed, "score")
    raw_passed = parsed.get("passed")
    passed = (
        raw_passed if isinstance(raw_passed, bool) else score_value >= pass_threshold
    )
    explanation = parsed.get("explanation")
    details: dict[str, PlainTree] = {
        "explanation": explanation if isinstance(explanation, str) else "",
    }
    return Score(
        value=score_value,
        passed=passed,
        reason=ScoreReason.PASSED if passed else ScoreReason.FAILED,
        details=details,
    )


def _copy_workspace_for_verification(
    working_dir: Path,
    staging_dir: Path,
    hidden_tests_dir: Path | None,
    hidden_tests_subdir: str,
) -> None:
    """Create an isolated copy of ``working_dir`` and overlay hidden tests."""
    if working_dir.is_dir():
        shutil.copytree(working_dir, staging_dir, dirs_exist_ok=True)
    if hidden_tests_dir is not None:
        if not hidden_tests_dir.is_dir():
            raise FileNotFoundError(
                f"Hidden tests directory not found: {hidden_tests_dir}",
            )
        shutil.copytree(
            hidden_tests_dir,
            staging_dir / hidden_tests_subdir,
            dirs_exist_ok=True,
        )


def _extract_finite_number(raw: object, metric_key: str) -> float:
    """Validate and extract a finite scalar reward from parsed JSON."""
    if isinstance(raw, dict):
        mapping = cast("dict[str, object]", raw)
        value: object = mapping.get(metric_key)
    else:
        value = raw
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Non-numeric reward value: {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Non-finite reward value: {numeric!r}")
    return numeric


def _strip_json_fences(raw: str) -> str:
    """Strip optional outer Markdown code fences from LLM JSON responses."""
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return text
