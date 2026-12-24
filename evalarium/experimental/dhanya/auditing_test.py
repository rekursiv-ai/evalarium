from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import json
import math

from configgle import Fig

import pytest

from evalarium.experimental.dhanya.auditing import (
    CalibrationExample,
    RubricNode,
    RubricTreeVerifier,
    TrajectoryVerifier,
    WorkspaceDiffVerifier,
    calibrate_judge,
)
from evalarium.experimental.dhanya.models import Score, ScoreReason, sha256_text


if TYPE_CHECKING:
    from pathlib import Path


class _ConstVerifier:
    class Config(Fig["_ConstVerifier"]):
        value: float = 1.0
        passed: bool = True
        reason: str = "passed"
        note: str = ""

    def __init__(self, config: Config) -> None:
        self._score = Score(
            value=config.value,
            passed=config.passed,
            reason=ScoreReason(config.reason),
            details={"note": config.note} if config.note else {},
        )

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        del working_dir, artifact_dir
        return self._score


class _CountingVerifier:
    calls: ClassVar[int] = 0

    class Config(Fig["_CountingVerifier"]):
        value: float = 1.0

    def __init__(self, config: Config) -> None:
        self._value = config.value

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        del working_dir, artifact_dir
        _CountingVerifier.calls += 1
        return Score(value=self._value, passed=True, reason=ScoreReason.PASSED)


class _MapJudge:
    def __init__(self, responses: dict[str, str | Exception]) -> None:
        self._responses = responses
        self.seen_rubrics: list[str] = []

    def judge(self, *, rubric: str, submission: str) -> str:
        self.seen_rubrics.append(rubric)
        outcome = self._responses[submission]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_rubric_tree_verifier_weights_gates_and_infra_propagation(tmp_path: Path):
    with pytest.raises(ValueError, match="non-empty name"):
        RubricNode.Config(verifier=_ConstVerifier.Config()).make()
    with pytest.raises(ValueError, match="weight"):
        RubricNode.Config(
            name="bad_w",
            weight=0.0,
            verifier=_ConstVerifier.Config(),
        ).make()
    with pytest.raises(ValueError, match="pass_threshold"):
        RubricNode.Config(
            name="bad_t",
            pass_threshold=math.nan,
            verifier=_ConstVerifier.Config(),
        ).make()
    with pytest.raises(ValueError, match="exactly one"):
        RubricNode.Config(name="empty").make()
    with pytest.raises(ValueError, match="exactly one"):
        RubricNode.Config(
            name="both",
            verifier=_ConstVerifier.Config(),
            children=(
                RubricNode.Config(name="leaf", verifier=_ConstVerifier.Config()),
            ),
        ).make()
    with pytest.raises(ValueError, match="unique"):
        RubricNode.Config(
            name="dup",
            children=(
                RubricNode.Config(name="same", verifier=_ConstVerifier.Config()),
                RubricNode.Config(name="same", verifier=_ConstVerifier.Config()),
            ),
        ).make()
    with pytest.raises(ValueError, match="root"):
        RubricTreeVerifier.Config().make()
    with pytest.raises(ValueError, match="pass_threshold"):
        RubricTreeVerifier.Config(
            root=RubricNode.Config(name="r", verifier=_ConstVerifier.Config()),
            pass_threshold=math.inf,
        ).make()

    # Weighted tree with nested subtree and passing gate.
    tree = RubricTreeVerifier.Config(
        pass_threshold=0.7,
        root=RubricNode.Config(
            name="paper_rubric",
            children=(
                RubricNode.Config(
                    name="builds",
                    weight=1.0,
                    gate=True,
                    verifier=_ConstVerifier.Config(
                        value=1.0,
                        passed=True,
                        note="compiled",
                    ),
                ),
                RubricNode.Config(
                    name="quality",
                    weight=3.0,
                    pass_threshold=0.6,
                    children=(
                        RubricNode.Config(
                            name="accuracy",
                            weight=2.0,
                            verifier=_ConstVerifier.Config(value=0.9, passed=True),
                        ),
                        RubricNode.Config(
                            name="style",
                            weight=1.0,
                            verifier=_ConstVerifier.Config(
                                value=0.3,
                                passed=False,
                                reason="failed",
                            ),
                        ),
                    ),
                ),
            ),
        ),
    ).make()

    # Quality = (2*0.9 + 1*0.3) / 3 = 0.7; root = (1*1.0 + 3*0.7) / 4 = 0.775.
    res = tree.verify(working_dir=tmp_path, artifact_dir=tmp_path)
    assert res.passed is True
    assert res.reason is ScoreReason.PASSED
    assert math.isclose(res.value, 0.775)
    assert res.details["root"] == "paper_rubric"
    children_map = res.details["children"]
    assert isinstance(children_map, dict)
    builds_info = children_map["builds"]
    assert builds_info == {
        "weight": 1.0,
        "gate": True,
        "value": 1.0,
        "passed": True,
        "reason": "passed",
        "details": {"note": "compiled"},
    }
    quality_info = children_map["quality"]
    assert isinstance(quality_info, dict)
    assert quality_info["passed"] is True
    assert math.isclose(float(str(quality_info["value"])), 0.7)

    # Root threshold failure (0.775 < 0.85) returns FAILED.
    strict_tree = RubricTreeVerifier.Config(
        pass_threshold=0.85,
        root=RubricNode.Config(
            name="strict",
            children=(
                RubricNode.Config(
                    name="a",
                    weight=1.0,
                    verifier=_ConstVerifier.Config(value=0.5, passed=True),
                ),
            ),
        ),
    ).make()
    strict_res = strict_tree.verify(working_dir=tmp_path, artifact_dir=tmp_path)
    assert strict_res.passed is False
    assert strict_res.reason is ScoreReason.FAILED
    assert math.isclose(strict_res.value, 0.5)

    # Failing gate short-circuits subsequent children cleanly.
    _CountingVerifier.calls = 0
    gated = RubricTreeVerifier.Config(
        pass_threshold=0.0,
        root=RubricNode.Config(
            name="gated_root",
            children=(
                RubricNode.Config(
                    name="must_compile",
                    gate=True,
                    verifier=_ConstVerifier.Config(
                        value=0.0,
                        passed=False,
                        reason="failed",
                    ),
                ),
                RubricNode.Config(
                    name="never_called",
                    verifier=_CountingVerifier.Config(value=1.0),
                ),
            ),
        ),
    ).make()
    gated_res = gated.verify(working_dir=tmp_path, artifact_dir=tmp_path)
    assert gated_res.passed is False
    assert gated_res.value == 0.0
    assert gated_res.reason is ScoreReason.FAILED
    assert gated_res.details["gate_failed"] == "must_compile"
    assert _CountingVerifier.calls == 0

    # Gate infra failure short-circuits immediately as VERIFIER_FAILED.
    _CountingVerifier.calls = 0
    gate_infra = RubricTreeVerifier.Config(
        root=RubricNode.Config(
            name="gate_infra",
            children=(
                RubricNode.Config(
                    name="broken_gate",
                    gate=True,
                    verifier=_ConstVerifier.Config(
                        value=math.nan,
                        passed=False,
                        reason="verifier_failed",
                    ),
                ),
                RubricNode.Config(
                    name="after_broken_gate",
                    verifier=_CountingVerifier.Config(value=1.0),
                ),
            ),
        ),
    ).make()
    gate_infra_res = gate_infra.verify(working_dir=tmp_path, artifact_dir=tmp_path)
    assert gate_infra_res.reason is ScoreReason.VERIFIER_FAILED
    assert math.isnan(gate_infra_res.value)
    assert _CountingVerifier.calls == 0

    # Non-gate infra failure still evaluates siblings and returns VERIFIER_FAILED.
    _CountingVerifier.calls = 0
    non_gate_infra = RubricTreeVerifier.Config(
        root=RubricNode.Config(
            name="non_gate_infra",
            children=(
                RubricNode.Config(
                    name="broken_leaf",
                    verifier=_ConstVerifier.Config(
                        value=math.nan,
                        passed=False,
                        reason="verifier_failed",
                    ),
                ),
                RubricNode.Config(
                    name="healthy_sibling",
                    verifier=_CountingVerifier.Config(value=1.0),
                ),
            ),
        ),
    ).make()
    ng_res = non_gate_infra.verify(working_dir=tmp_path, artifact_dir=tmp_path)
    assert ng_res.reason is ScoreReason.VERIFIER_FAILED
    assert math.isnan(ng_res.value)
    assert _CountingVerifier.calls == 1
    ng_children = ng_res.details["children"]
    assert isinstance(ng_children, dict)
    broken_entry = ng_children["broken_leaf"]
    assert isinstance(broken_entry, dict)
    assert broken_entry["value"] is None
    assert "details" not in broken_entry


def test_workspace_diff_verifier_detects_scope_deletions_and_caps(tmp_path: Path):
    with pytest.raises(ValueError, match="baseline_dir"):
        WorkspaceDiffVerifier.Config().make()
    with pytest.raises(ValueError, match="max_changed_files"):
        WorkspaceDiffVerifier.Config(
            baseline_dir=tmp_path,
            max_changed_files=-1,
        ).make()

    missing_dir = tmp_path / "does_not_exist"
    missing_base = WorkspaceDiffVerifier.Config(
        baseline_dir=missing_dir,
    ).make()
    missing_score = missing_base.verify(working_dir=tmp_path, artifact_dir=tmp_path)
    assert missing_score.reason is ScoreReason.VERIFIER_FAILED
    assert missing_score.passed is False
    assert math.isnan(missing_score.value)
    assert missing_score.details == {"error": f"missing_baseline_dir:{missing_dir}"}

    base = tmp_path / "base"
    work = tmp_path / "work"
    (base / "src").mkdir(parents=True)
    (base / "tests").mkdir(parents=True)
    (base / "__pycache__").mkdir(parents=True)
    (base / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (base / "tests" / "test_app.py").write_text("assert True\n", encoding="utf-8")
    (base / "keep.txt").write_text("keep\n", encoding="utf-8")
    (base / "__pycache__" / "app.pyc").write_bytes(b"old")

    # Clean edit strictly inside src/* passes.
    (work / "src").mkdir(parents=True)
    (work / "tests").mkdir(parents=True)
    (work / "__pycache__").mkdir(parents=True)
    (work / "src" / "app.py").write_text("x = 2\n", encoding="utf-8")
    (work / "src" / "helper.py").write_text("y = 3\n", encoding="utf-8")
    (work / "tests" / "test_app.py").write_text("assert True\n", encoding="utf-8")
    (work / "keep.txt").write_text("keep\n", encoding="utf-8")
    (work / "__pycache__" / "app.pyc").write_bytes(b"new")

    strict_scope = WorkspaceDiffVerifier.Config(
        baseline_dir=base,
        allowed_globs=("src/*",),
        forbidden_globs=("tests/*",),
        allow_deletions=False,
        max_changed_files=2,
    ).make()
    ok = strict_scope.verify(working_dir=work, artifact_dir=tmp_path)
    assert ok.passed is True
    assert ok.value == 1.0
    assert ok.reason is ScoreReason.PASSED
    assert ok.details == {
        "added": ["src/helper.py"],
        "modified": ["src/app.py"],
        "deleted": [],
        "changed_count": 2,
        "violations": [],
    }

    # Tamper with tests/*, delete keep.txt, and exceed max_changed_files.
    (work / "tests" / "test_app.py").write_text("assert False\n", encoding="utf-8")
    (work / "keep.txt").unlink()
    bad = strict_scope.verify(working_dir=work, artifact_dir=tmp_path)
    assert bad.passed is False
    assert bad.value == 0.0
    assert bad.reason is ScoreReason.FAILED
    assert bad.details["deleted"] == ["keep.txt"]
    assert bad.details["changed_count"] == 4
    violations = bad.details["violations"]
    assert violations == [
        "deletion_forbidden:keep.txt",
        "outside_allowed_scope:keep.txt",
        "forbidden_path:tests/test_app.py",
        "outside_allowed_scope:tests/test_app.py",
        "too_many_changed_files:4>2",
    ]

    # Missing working_dir is treated as empty workspace (all baseline files deleted).
    permissive = WorkspaceDiffVerifier.Config(baseline_dir=base).make()
    empty_work = permissive.verify(
        working_dir=tmp_path / "absent_work",
        artifact_dir=tmp_path,
    )
    assert empty_work.passed is True
    assert empty_work.details["deleted"] == [
        "keep.txt",
        "src/app.py",
        "tests/test_app.py",
    ]


def test_trajectory_verifier_audits_tools_loops_patterns_and_errors(tmp_path: Path):
    with pytest.raises(ValueError, match="filename"):
        TrajectoryVerifier.Config(transcript_filename=" ").make()
    with pytest.raises(ValueError, match="max_tool_calls"):
        TrajectoryVerifier.Config(max_tool_calls=-1).make()
    with pytest.raises(ValueError, match="max_consecutive_same_tool"):
        TrajectoryVerifier.Config(max_consecutive_same_tool=0).make()

    work = tmp_path / "work"
    artifacts = tmp_path / "artifacts"
    work.mkdir()
    artifacts.mkdir()

    verifier = TrajectoryVerifier.Config(
        transcript_filename="session.jsonl",
        max_tool_calls=4,
        forbidden_tools=("rm_rf",),
        required_tools=("bash", "read_file"),
        max_consecutive_same_tool=2,
        required_text_patterns=(r"pytest.*passed",),
    ).make()

    missing = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert missing.reason is ScoreReason.INVALID_OUTPUT
    assert missing.passed is False

    # Corrupt JSONL triggers VERIFIER_FAILED.
    (artifacts / "session.jsonl").write_text("[1, 2, 3]\n", encoding="utf-8")
    corrupt = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert corrupt.reason is ScoreReason.VERIFIER_FAILED
    assert math.isnan(corrupt.value)
    (artifacts / "session.jsonl").unlink()

    # Valid transcript placed in working_dir fallback passes all policies.
    good_lines = [
        {"py/object": "UserMessage", "content": "Fix parser bug."},
        {"py/object": "ToolCall", "name": "read_file", "arguments": {"path": "a.py"}},
        {"py/object": "ToolCall", "name": "bash", "arguments": {"cmd": "pytest"}},
        {"py/object": "ToolMessage", "stdout": ["4 pytest tests passed\n"]},
        {"py/object": "ToolCall", "name": "bash", "arguments": {"cmd": "git diff"}},
    ]
    (work / "session.jsonl").write_text(
        "\n".join(json.dumps(line) for line in good_lines) + "\n",
        encoding="utf-8",
    )
    ok = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert ok.passed is True
    assert ok.value == 1.0
    assert ok.reason is ScoreReason.PASSED
    assert ok.details == {
        "event_count": 5,
        "tool_call_count": 3,
        "max_consecutive_same_tool": 2,
        "tool_counts": {"bash": 2, "read_file": 1},
        "violations": [],
    }

    # Stuck loop, forbidden tool, missing required tool, cap exceeded, missing pattern.
    bad_lines = [
        {"py/object": "UserMessage", "content": "Fix parser bug."},
        {"py/object": "ToolCall", "name": "bash", "arguments": {"cmd": "ls"}},
        {"py/object": "ToolCall", "name": "bash", "arguments": {"cmd": "ls"}},
        {"py/object": "ToolCall", "name": "bash", "arguments": {"cmd": "ls"}},
        {"py/object": "ToolCall", "name": "rm_rf", "arguments": {"cmd": "/"}},
        {"py/object": "ToolCall", "name": "bash", "arguments": {"cmd": "pwd"}},
    ]
    (artifacts / "session.jsonl").write_text(
        "\n".join(json.dumps(line) for line in bad_lines) + "\n",
        encoding="utf-8",
    )
    bad = verifier.verify(working_dir=work, artifact_dir=artifacts)
    assert bad.passed is False
    assert bad.value == 0.0
    assert bad.reason is ScoreReason.FAILED
    assert bad.details["max_consecutive_same_tool"] == 3
    assert bad.details["violations"] == [
        "too_many_tool_calls:5>4",
        "forbidden_tool:rm_rf",
        "missing_required_tool:read_file",
        "tool_loop_exceeded:3>2",
        "missing_pattern:pytest.*passed",
    ]


def test_calibrate_judge_metrics_kappa_errors_and_degenerate_cases():
    rubric = "Must cite root cause."
    ex1 = CalibrationExample(submission="s1", expected_passed=True, label="pos_1")
    ex2 = CalibrationExample(submission="s2", expected_passed=True, label="pos_2")
    ex3 = CalibrationExample(submission="s3", expected_passed=False, label="neg_1")
    ex4 = CalibrationExample(submission="s4", expected_passed=False)

    judge = _MapJudge(
        {
            "s1": '{"score": 0.9, "passed": true}',
            "s2": '{"score": 0.2, "passed": false}',
            "s3": '{"score": 0.8, "passed": true}',
            "s4": '{"score": 0.1, "passed": false}',
        },
    )

    with pytest.raises(ValueError, match="rubric"):
        calibrate_judge(judge=judge, rubric=" ", examples=[ex1])
    with pytest.raises(ValueError, match="CalibrationExample"):
        calibrate_judge(judge=judge, rubric=rubric, examples=[])
    with pytest.raises(ValueError, match="pass_threshold"):
        calibrate_judge(
            judge=judge,
            rubric=rubric,
            examples=[ex1],
            pass_threshold=math.nan,
        )

    # TP=1, FN=1, FP=1, TN=1 -> accuracy=0.5, precision=0.5, recall=0.5, F1=0.5, kappa=0.0.
    report = calibrate_judge(judge=judge, rubric=rubric, examples=[ex1, ex2, ex3, ex4])
    assert report.rubric_digest == sha256_text(rubric)
    assert report.total == 4
    assert report.evaluated == 4
    assert report.judge_errors == 0
    assert report.agreement == 0.5
    assert report.precision == 0.5
    assert report.recall == 0.5
    assert report.f1 == 0.5
    assert math.isclose(report.cohens_kappa or 0.0, 0.0, abs_tol=1e-12)
    assert report.mismatches == ("pos_2:false_negative", "neg_1:false_positive")
    serialized = report.as_dict()
    assert serialized["schema"] == "evalarium.dhanya.calibration_report.v1"
    assert serialized["total"] == 4
    assert serialized["agreement"] == 0.5
    assert serialized["mismatches"] == ["pos_2:false_negative", "neg_1:false_positive"]

    # Asymmetric case (TP=2, TN=1, FP=1, FN=0 -> po=0.75, pe=0.5, kappa=0.5)
    asym = calibrate_judge(
        judge=_MapJudge(
            {
                "s1": '{"score": 0.9, "passed": true}',
                "s2": '{"score": 0.8, "passed": true}',
                "s3": '{"score": 0.7, "passed": true}',
                "s4": '{"score": 0.1, "passed": false}',
            },
        ),
        rubric=rubric,
        examples=[ex1, ex2, ex3, ex4],
    )
    assert asym.agreement == 0.75
    assert math.isclose(asym.precision or 0.0, 2.0 / 3.0)
    assert asym.recall == 1.0
    assert math.isclose(asym.f1 or 0.0, 0.8)
    assert math.isclose(asym.cohens_kappa or 0.0, 0.5)

    # Perfect agreement on mixed set -> kappa = 1.0.
    perfect_judge = _MapJudge(
        {
            "s1": '{"score": 0.8}',
            "s4": '{"score": 0.2}',
        },
    )
    perfect = calibrate_judge(
        judge=perfect_judge,
        rubric=rubric,
        examples=[ex1, ex4],
        pass_threshold=0.6,
    )
    assert perfect.agreement == 1.0
    assert perfect.precision == 1.0
    assert perfect.recall == 1.0
    assert perfect.f1 == 1.0
    assert perfect.cohens_kappa == 1.0
    assert perfect.mismatches == ()

    # Degenerate all-negative agreement (pe = 1.0) -> kappa = 1.0, precision/recall/f1 = None.
    all_neg = calibrate_judge(
        judge=_MapJudge({"s4": '{"score": 0.1, "passed": false}'}),
        rubric=rubric,
        examples=[ex4],
    )
    assert all_neg.agreement == 1.0
    assert all_neg.precision is None
    assert all_neg.recall is None
    assert all_neg.f1 is None
    assert all_neg.cohens_kappa == 1.0

    # All-error judge -> evaluated=0 and all metrics None, fallback index tag used.
    broken = calibrate_judge(
        judge=_MapJudge({"s4": RuntimeError("boom")}),
        rubric=rubric,
        examples=[ex4],
    )
    assert broken.total == 1
    assert broken.evaluated == 0
    assert broken.judge_errors == 1
    assert broken.agreement is None
    assert broken.cohens_kappa is None
    assert broken.mismatches == ("example_0:judge_error",)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
