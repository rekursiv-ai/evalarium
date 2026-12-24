from __future__ import annotations

from typing import TYPE_CHECKING

import math
import subprocess
import sys

from configgle import Fig

import pytest

from evalarium.experimental.dhanya.contracts import (
    CommandJudgeBackend,
    CommandVerifier,
    CompositeVerifier,
    DirectorySetup,
    FileArtifactVerifier,
    RubricJudgeVerifier,
    parse_judge_verdict,
    render_judge_prompt,
)
from evalarium.experimental.dhanya.models import Score, ScoreReason


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class _FixedVerifier:
    class Config(Fig["_FixedVerifier"]):
        value: float = 1.0
        passed: bool = True
        reason: str = "passed"

    def __init__(self, config: Config) -> None:
        self._score = Score(
            value=config.value,
            passed=config.passed,
            reason=ScoreReason(config.reason),
        )

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        del working_dir, artifact_dir
        return self._score


def test_directory_setup_copies_tree_and_excludes_hidden_names(tmp_path: Path):
    with pytest.raises(ValueError, match="source_dir"):
        DirectorySetup.Config().make()

    missing = DirectorySetup.Config(source_dir=tmp_path / "nope").make()
    with pytest.raises(FileNotFoundError):
        missing.prepare(tmp_path / "dest")

    src = tmp_path / "src"
    (src / "pkg" / "__pycache__").mkdir(parents=True)
    (src / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (src / "pkg" / "__pycache__" / "mod.pyc").write_bytes(b"pyc")
    (src / "README.md").write_text("hi\n", encoding="utf-8")
    (src / "secret_tests").mkdir()
    (src / "secret_tests" / "test_hidden.py").write_text("assert True\n")

    dest = tmp_path / "work"
    setup = DirectorySetup.Config(
        source_dir=src,
        excluded_names=("__pycache__", "secret_tests"),
    ).make()
    setup.prepare(dest)

    assert (dest / "pkg" / "mod.py").is_file()
    assert (dest / "README.md").is_file()
    assert not (dest / "secret_tests").exists()
    assert not (dest / "pkg" / "__pycache__").exists()


def test_command_verifier_stages_hidden_tests_and_enforces_suite_ran(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(ValueError, match="non-empty command"):
        CommandVerifier.Config().make()
    with pytest.raises(ValueError, match="timeout_seconds"):
        CommandVerifier.Config(command=("pytest",), timeout_seconds=-1.0).make()

    work = tmp_path / "work"
    work.mkdir()
    (work / "app.py").write_text("def f(): return 1\n", encoding="utf-8")
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    (hidden / "test_app.py").write_text("assert True\n", encoding="utf-8")
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()

    missing_hidden = CommandVerifier.Config(
        command=("pytest",),
        hidden_tests_dir=tmp_path / "missing_tests",
    ).make()
    with pytest.raises(FileNotFoundError):
        missing_hidden.verify(working_dir=work, artifact_dir=artifacts)

    staged_files: list[list[str]] = []

    def make_fake(
        returncode: int,
        stdout: str,
        *,
        raise_timeout: bool = False,
    ) -> Callable[..., subprocess.CompletedProcess[str]]:
        def _fake(
            args: list[str],
            *,
            cwd: Path,
            env: dict[str, str] | None,
            text: bool,
            capture_output: bool,
            timeout: float,
            check: bool,
        ) -> subprocess.CompletedProcess[str]:
            del env, text, capture_output, timeout, check
            if raise_timeout:
                raise subprocess.TimeoutExpired(args, 1.0)
            staged_files.append(
                sorted(
                    p.relative_to(cwd).as_posix() for p in cwd.rglob("*") if p.is_file()
                ),
            )
            return subprocess.CompletedProcess(
                args,
                returncode,
                stdout=stdout,
                stderr="",
            )

        return _fake

    verifier = CommandVerifier.Config(
        command=("pytest", "_hidden_tests"),
        hidden_tests_dir=hidden,
        required_output_pattern=r"[1-9]\d*\s+passed",
    ).make()

    monkeypatch.setattr(subprocess, "run", make_fake(0, "3 passed in 0.1s"))
    passed = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert passed.passed is True
    assert passed.reason is ScoreReason.PASSED
    assert "_hidden_tests/test_app.py" in staged_files[-1]
    assert not (work / "_hidden_tests").exists()

    monkeypatch.setattr(subprocess, "run", make_fake(0, "0 collected"))
    empty_run = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert empty_run.passed is False
    assert empty_run.reason is ScoreReason.NO_TESTS_EXECUTED

    monkeypatch.setattr(subprocess, "run", make_fake(1, "1 failed"))
    failed = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert failed.passed is False
    assert failed.reason is ScoreReason.FAILED

    monkeypatch.setattr(subprocess, "run", make_fake(0, "", raise_timeout=True))
    timed_out = verifier.verify(
        working_dir=tmp_path / "nonexistent",
        artifact_dir=artifacts,
    )
    assert timed_out.reason is ScoreReason.VERIFIER_FAILED
    assert math.isnan(timed_out.value)


def test_file_artifact_verifier_validates_scalar_json_and_errors(tmp_path: Path):
    with pytest.raises(ValueError, match="filename"):
        FileArtifactVerifier.Config(filename=" ").make()
    with pytest.raises(ValueError, match="pass_threshold"):
        FileArtifactVerifier.Config(pass_threshold=math.nan).make()

    work = tmp_path / "work"
    artifacts = tmp_path / "artifacts"
    work.mkdir()
    artifacts.mkdir()

    json_verifier = FileArtifactVerifier.Config(
        filename="reward.json",
        metric_key="score",
        pass_threshold=0.8,
        search_working_dir=False,
    ).make()
    assert json_verifier.verify(working_dir=work, artifact_dir=artifacts).reason is (
        ScoreReason.INVALID_OUTPUT
    )

    (artifacts / "reward.json").write_text("", encoding="utf-8")
    assert json_verifier.verify(working_dir=work, artifact_dir=artifacts).reason is (
        ScoreReason.INVALID_OUTPUT
    )

    (artifacts / "reward.json").write_text('{"score": true}', encoding="utf-8")
    assert json_verifier.verify(working_dir=work, artifact_dir=artifacts).reason is (
        ScoreReason.INVALID_OUTPUT
    )

    (artifacts / "reward.json").write_text('{"score": NaN}', encoding="utf-8")
    assert json_verifier.verify(working_dir=work, artifact_dir=artifacts).reason is (
        ScoreReason.INVALID_OUTPUT
    )

    (artifacts / "reward.json").write_text('{"score": 0.5}', encoding="utf-8")
    low = json_verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert low.passed is False
    assert low.reason is ScoreReason.FAILED

    (artifacts / "reward.json").write_text('{"score": 0.9}', encoding="utf-8")
    high = json_verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert high.passed is True
    assert high.value == 0.9

    (work / "reward.txt").write_text("1.0\n", encoding="utf-8")
    txt_verifier = FileArtifactVerifier.Config(filename="reward.txt").make()
    txt_score = txt_verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert txt_score.passed is True
    assert txt_score.value == 1.0

    missing_fallback = FileArtifactVerifier.Config(filename="absent.txt").make()
    assert missing_fallback.verify(working_dir=work, artifact_dir=artifacts).reason is (
        ScoreReason.INVALID_OUTPUT
    )


def test_composite_verifier_modes_and_infra_propagation(tmp_path: Path):
    with pytest.raises(ValueError, match="at least one verifier"):
        CompositeVerifier.Config().make()
    with pytest.raises(ValueError, match="pass_threshold"):
        CompositeVerifier.Config(
            verifiers={"a": _FixedVerifier.Config()},
            pass_threshold=math.inf,
        ).make()

    all_pass = CompositeVerifier.Config(
        verifiers={
            "a": _FixedVerifier.Config(value=1.0, passed=True),
            "b": _FixedVerifier.Config(value=0.4, passed=False, reason="failed"),
        },
        mode="all_pass",
    ).make()
    res_all = all_pass.verify(working_dir=tmp_path, artifact_dir=tmp_path)
    assert res_all.passed is False
    assert math.isclose(res_all.value, 0.7)

    mean_mode = CompositeVerifier.Config(
        verifiers={
            "a": _FixedVerifier.Config(value=1.0, passed=True),
            "b": _FixedVerifier.Config(value=0.6, passed=False, reason="failed"),
        },
        mode="mean",
        pass_threshold=0.75,
    ).make()
    res_mean = mean_mode.verify(working_dir=tmp_path, artifact_dir=tmp_path)
    assert res_mean.passed is True
    assert math.isclose(res_mean.value, 0.8)

    min_mode = CompositeVerifier.Config(
        verifiers={
            "a": _FixedVerifier.Config(value=1.0, passed=True),
            "b": _FixedVerifier.Config(value=0.6, passed=False, reason="failed"),
        },
        mode="min",
        pass_threshold=0.5,
    ).make()
    res_min = min_mode.verify(working_dir=tmp_path, artifact_dir=tmp_path)
    assert res_min.passed is True
    assert math.isclose(res_min.value, 0.6)

    broken = CompositeVerifier.Config(
        verifiers={
            "ok": _FixedVerifier.Config(value=1.0, passed=True),
            "bad": _FixedVerifier.Config(
                value=math.nan,
                passed=False,
                reason="verifier_failed",
            ),
        },
    ).make()
    res_broken = broken.verify(working_dir=tmp_path, artifact_dir=tmp_path)
    assert res_broken.reason is ScoreReason.VERIFIER_FAILED
    assert math.isnan(res_broken.value)


class _StubJudge:
    class Config(Fig["_StubJudge"]):
        response: str = '{"score": 0.9, "passed": true, "explanation": "solid"}'
        fail: bool = False

    def __init__(self, config: Config) -> None:
        self._response = config.response
        self._fail = config.fail

    def judge(self, *, rubric: str, submission: str) -> str:
        del rubric, submission
        if self._fail:
            raise RuntimeError("judge unreachable")
        return self._response


def test_rubric_judge_verifier_validates_scores_and_isolates_judge_errors(
    tmp_path: Path,
):
    with pytest.raises(ValueError, match="rubric"):
        RubricJudgeVerifier.Config(judge=_StubJudge.Config()).make()
    with pytest.raises(ValueError, match="submission_filename"):
        RubricJudgeVerifier.Config(
            rubric="clear",
            submission_filename=" ",
            judge=_StubJudge.Config(),
        ).make()
    with pytest.raises(ValueError, match="pass_threshold"):
        RubricJudgeVerifier.Config(
            rubric="clear",
            pass_threshold=math.nan,
            judge=_StubJudge.Config(),
        ).make()
    with pytest.raises(ValueError, match="judge backend"):
        RubricJudgeVerifier.Config(rubric="clear").make()

    work = tmp_path / "work"
    artifacts = tmp_path / "artifacts"
    work.mkdir()
    artifacts.mkdir()

    verifier = RubricJudgeVerifier.Config(
        rubric="Explain the root cause accurately.",
        judge=_StubJudge.Config(),
    ).make()

    missing = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert missing.reason is ScoreReason.INVALID_OUTPUT

    (work / "response.md").write_text("   ", encoding="utf-8")
    empty = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert empty.reason is ScoreReason.INVALID_OUTPUT

    (work / "response.md").write_text("Root cause was dt_bias.", encoding="utf-8")
    passed = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert passed.passed is True
    assert passed.value == 0.9
    assert passed.details["explanation"] == "solid"

    threshold_verifier = RubricJudgeVerifier.Config(
        rubric="Explain cleanly.",
        pass_threshold=0.75,
        judge=_StubJudge.Config(response='{"score": 0.4}'),
    ).make()
    failed = threshold_verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert failed.passed is False
    assert failed.reason is ScoreReason.FAILED

    non_dict_judge = RubricJudgeVerifier.Config(
        rubric="Explain cleanly.",
        judge=_StubJudge.Config(response="[1, 2]"),
    ).make()
    bad_shape = non_dict_judge.verify(working_dir=work, artifact_dir=artifacts)
    assert bad_shape.reason is ScoreReason.VERIFIER_FAILED
    assert math.isnan(bad_shape.value)

    crashing_judge = RubricJudgeVerifier.Config(
        rubric="Explain cleanly.",
        judge=_StubJudge.Config(fail=True),
    ).make()
    crashed = crashing_judge.verify(working_dir=work, artifact_dir=artifacts)
    assert crashed.reason is ScoreReason.VERIFIER_FAILED
    assert math.isnan(crashed.value)

    fenced_judge = RubricJudgeVerifier.Config(
        rubric="Explain cleanly.",
        judge=_StubJudge.Config(
            response='```json\n{"score": 0.85, "passed": true, "explanation": "ok"}\n```',
        ),
    ).make()
    fenced = fenced_judge.verify(working_dir=work, artifact_dir=artifacts)
    assert fenced.passed is True
    assert fenced.value == 0.85

    hybrid = CompositeVerifier.Config(
        verifiers={
            "tests": _FixedVerifier.Config(value=1.0, passed=True),
            "judge": RubricJudgeVerifier.Config(
                rubric="Explain cleanly.",
                judge=_StubJudge.Config(),
            ),
        },
    ).make()
    hybrid_score = hybrid.verify(working_dir=work, artifact_dir=artifacts)
    assert hybrid_score.passed is True
    assert hybrid_score.details["judge"] == {
        "value": 0.9,
        "passed": True,
        "reason": "passed",
        "details": {"explanation": "solid"},
    }

    bad_fence = RubricJudgeVerifier.Config(
        rubric="Explain cleanly.",
        judge=_StubJudge.Config(response="``````"),
    ).make()
    assert bad_fence.verify(working_dir=work, artifact_dir=artifacts).reason is (
        ScoreReason.VERIFIER_FAILED
    )

    assert parse_judge_verdict('{"score": 0.5}').passed is True
    assert parse_judge_verdict('{"score": 0.49}').passed is False


def test_command_judge_backend_and_render_judge_prompt(tmp_path: Path):
    with pytest.raises(ValueError, match="max_submission_chars"):
        render_judge_prompt(rubric="r", submission="s", max_submission_chars=0)
    rendered = render_judge_prompt(
        rubric="Check accuracy.",
        submission="abcdef",
        max_submission_chars=3,
    )
    assert "## Rubric\nCheck accuracy." in rendered
    assert "## Candidate Submission\nabc" in rendered
    assert "abcdef" not in rendered

    with pytest.raises(ValueError, match="non-empty command"):
        CommandJudgeBackend.Config().make()
    with pytest.raises(ValueError, match="timeout_seconds"):
        CommandJudgeBackend.Config(command=("echo",), timeout_seconds=0.0).make()
    with pytest.raises(ValueError, match="max_submission_chars"):
        CommandJudgeBackend.Config(command=("echo",), max_submission_chars=0).make()

    work = tmp_path / "work"
    artifacts = tmp_path / "artifacts"
    work.mkdir()
    artifacts.mkdir()
    (work / "response.md").write_text(
        "S3FIFO uses small, main, ghost.",
        encoding="utf-8",
    )

    # Stdin delivery mode (e.g. sagent --ephemeral --output-format text --tools none)
    stdin_script = (
        "import json, sys; text = sys.stdin.read(); "
        'assert "S3FIFO" in text and "Check S3FIFO." in text; '
        'print(json.dumps({"score": 0.9, "passed": True, "explanation": "verified"}))'
    )
    verifier = RubricJudgeVerifier.Config(
        rubric="Check S3FIFO.",
        judge=CommandJudgeBackend.Config(
            command=(sys.executable, "-c", stdin_script),
            env={"PYTHONUTF8": "1"},
        ),
    ).make()
    score = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert score.passed is True
    assert score.value == 0.9
    assert score.details["explanation"] == "verified"

    # Prompt-file delivery mode with pass_prompt_via_stdin=False.
    file_script = (
        "import json, pathlib, sys; text = pathlib.Path(sys.argv[1]).read_text(); "
        'assert "Check S3FIFO." in text; '
        'print(json.dumps({"score": 1.0, "passed": True, "explanation": "file ok"}))'
    )
    file_verifier = RubricJudgeVerifier.Config(
        rubric="Check S3FIFO.",
        judge=CommandJudgeBackend.Config(
            command=(sys.executable, "-c", file_script, "{prompt_file}"),
            pass_prompt_via_stdin=False,
        ),
    ).make()
    file_score = file_verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert file_score.passed is True
    assert file_score.value == 1.0

    # Non-zero CLI exit is isolated as VERIFIER_FAILED (NaN)
    failing_verifier = RubricJudgeVerifier.Config(
        rubric="Check S3FIFO.",
        judge=CommandJudgeBackend.Config(
            command=(sys.executable, "-c", "import sys; sys.exit(2)"),
        ),
    ).make()
    failed = failing_verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert failed.reason is ScoreReason.VERIFIER_FAILED
    assert math.isnan(failed.value)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
