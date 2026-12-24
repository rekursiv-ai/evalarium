from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import math
import subprocess
import sys

from configgle import Fig, Makes

import pytest

from evalarium.experimental.community.campaign import Campaign
from evalarium.experimental.community.types import AgentConfig, AgentResources
from evalarium.experimental.dhanya.contracts import FileArtifactVerifier
from evalarium.experimental.dhanya.matrix import MatrixRunner, load_trial_receipts
from evalarium.experimental.dhanya.models import (
    Score,
    ScoreReason,
    TrialResult,
    TrialStatus,
    Validity,
    sha256_text,
)
from evalarium.experimental.dhanya.optimizer import (
    CandidateRecord,
    CommandProposalBackend,
    SkillOptimizer,
    compute_pareto_frontier,
    extract_failure_diagnostics,
    render_skill_proposal_prompt,
)
from evalarium.experimental.dhanya.trial import TaskSpec


class _SkillScoringAgent:
    class Config(Makes["_SkillScoringAgent"], AgentConfig):
        pass

    def __init__(self, config: Config) -> None:
        del config

    async def run(self, name: str, *, resources: AgentResources) -> None:
        del name
        skill_text = str(resources.skills.get("solver", ""))
        prompt_text = " ".join(str(p) for p in resources.prompts)
        work = Path(resources.environment.working_dir)
        if "TRAIN_HACK" in skill_text:
            score = 1.0 if "train" in prompt_text else 0.0
        elif "TIE_VAL" in skill_text:
            score = 0.8 if "train" in prompt_text else 0.5
        elif "GENERAL_FIX" in skill_text:
            score = 1.0
        elif "WEAK" in skill_text:
            score = 0.1
        else:
            score = 0.5 if "train" in prompt_text else 0.4
        (work / "reward.txt").write_text(str(score), encoding="utf-8")


class _SequenceProposer:
    seen_feedback: ClassVar[list[str]] = []
    seen_skills: ClassVar[list[str]] = []

    class Config(Fig["_SequenceProposer"]):
        proposals: tuple[str, ...] = ()
        fail_indices: tuple[int, ...] = ()

    def __init__(self, config: Config) -> None:
        self._proposals = list(config.proposals)
        self._fail_indices = set(config.fail_indices)
        self._idx = 0

    def propose(self, *, current_skill: str, feedback: str) -> str:
        _SequenceProposer.seen_skills.append(current_skill)
        _SequenceProposer.seen_feedback.append(feedback)
        idx = self._idx
        self._idx += 1
        if idx in self._fail_indices:
            raise RuntimeError("proposer timeout")
        return self._proposals[idx]


class _BrokenVerifier:
    class Config(Fig["_BrokenVerifier"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        del working_dir, artifact_dir
        return Score(value=math.nan, passed=False, reason=ScoreReason.VERIFIER_FAILED)


def test_prompt_command_proposer_diagnostics_and_pareto(
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(ValueError, match="max_feedback_chars"):
        render_skill_proposal_prompt(
            current_skill="base",
            feedback="err",
            max_feedback_chars=0,
        )
    rendered = render_skill_proposal_prompt(
        current_skill="  Check inputs.  ",
        feedback="123456",
        max_feedback_chars=3,
    )
    assert "## Current Skill\nCheck inputs." in rendered
    assert "## Failure Diagnostics & Prior Attempts\n123" in rendered
    assert "123456" not in rendered

    with pytest.raises(ValueError, match="non-empty command"):
        CommandProposalBackend.Config().make()
    with pytest.raises(ValueError, match="timeout_seconds"):
        CommandProposalBackend.Config(command=("echo",), timeout_seconds=0.0).make()
    with pytest.raises(ValueError, match="max_feedback_chars"):
        CommandProposalBackend.Config(command=("echo",), max_feedback_chars=0).make()

    stdin_proposer = CommandProposalBackend.Config(
        command=(
            sys.executable,
            "-c",
            (
                "import os, sys; txt = sys.stdin.read(); "
                'assert os.environ["PROPOSER_TAG"] == "ok"; '
                'assert "Check inputs." in txt and "boo" in txt and "boom" not in txt; '
                'print("```markdown\\nCheck inputs and edge cases.\\n```")'
            ),
        ),
        max_feedback_chars=3,
        env={"PROPOSER_TAG": "ok", "PYTHONUTF8": "1"},
    ).make()
    assert (
        stdin_proposer.propose(current_skill="Check inputs.", feedback="boom")
        == "Check inputs and edge cases."
    )

    # Prompt-file and {prompt} placeholder delivery with pass_prompt_via_stdin=False.
    file_proposer = CommandProposalBackend.Config(
        command=(
            sys.executable,
            "-c",
            (
                "import pathlib, sys; "
                "p = pathlib.Path(sys.argv[1]); "
                'assert p.name == "prompt.txt" and p.parent.name.startswith("optimizer-"); '
                "txt = p.read_text(encoding='utf-8'); "
                'assert txt == sys.argv[2] and "Check inputs." in txt; '
                'assert sys.stdin.read() == ""; '
                'print("Plain skill text")'
            ),
            "{prompt_file}",
            "{prompt}",
        ),
        pass_prompt_via_stdin=False,
    ).make()
    assert (
        file_proposer.propose(current_skill="Check inputs.", feedback="boom")
        == "Plain skill text"
    )

    # Single-line backtick string stays intact (len(lines) < 2 branch).
    one_line_fence = CommandProposalBackend.Config(
        command=(sys.executable, "-c", 'print("``````")'),
    ).make()
    assert one_line_fence.propose(current_skill="s", feedback="f") == "``````"

    # Non-zero exit truncates stderr cleanly to 200 chars.
    bad_cli = CommandProposalBackend.Config(
        command=(
            sys.executable,
            "-c",
            "import sys; sys.stderr.write('E' * 250); sys.exit(3)",
        ),
    ).make()
    with pytest.raises(RuntimeError) as exc_info:
        bad_cli.propose(current_skill="s", feedback="f")
    msg = str(exc_info.value)
    assert msg == f"Proposer command exited with code 3: {'E' * 200}"

    # Verify exact subprocess.run kwargs (timeout, check=False, env) via monkeypatch.
    seen_kwargs: dict[str, object] = {}

    def _fake_run(
        argv: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        seen_kwargs.update(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout="mocked", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    kw_proposer = CommandProposalBackend.Config(
        command=("fake_cli",),
        timeout_seconds=12.5,
        env={"K": "V"},
    ).make()
    assert kw_proposer.propose(current_skill="s", feedback="f") == "mocked"
    assert seen_kwargs["timeout"] == 12.5
    assert seen_kwargs["check"] is False
    assert seen_kwargs["env"] == {"K": "V"}

    with pytest.raises(ValueError, match=r"^max_examples must be >= 1\.$"):
        extract_failure_diagnostics([], max_examples=0)
    with pytest.raises(ValueError, match=r"^max_details_chars must be >= 1\.$"):
        extract_failure_diagnostics([], max_details_chars=0)

    passed_trial = TrialResult(
        task_name="t_ok",
        treatment_name="arm",
        attempt=0,
        status=TrialStatus.PASSED,
        validity=Validity.VALID,
        score=Score(value=1.0, passed=True, reason=ScoreReason.PASSED),
        duration_seconds=0.1,
    )
    assert (
        extract_failure_diagnostics([passed_trial])
        == "All training trials passed; tighten clarity and speed without regressing."
    )

    fail_trial = TrialResult(
        task_name="t_fail",
        treatment_name="arm",
        attempt=1,
        status=TrialStatus.FAILED,
        validity=Validity.VALID,
        score=Score(
            value=0.25,
            passed=False,
            reason=ScoreReason.FAILED,
            details={"z": 1, "a": "AssertionError: expected 5"},
        ),
        duration_seconds=0.2,
        failure_reason="tests_failed",
    )
    nan_trial = TrialResult(
        task_name="t_nan",
        treatment_name="arm",
        attempt=0,
        status=TrialStatus.INFRA_ERROR,
        validity=Validity.INFRA_ERROR,
        score=Score(value=math.nan, passed=False, reason=ScoreReason.VERIFIER_FAILED),
        duration_seconds=0.1,
    )
    diag = extract_failure_diagnostics([passed_trial, fail_trial, nan_trial])
    assert diag == (
        "- task=t_fail attempt=1 status=failed score=0.250 reason=tests_failed "
        'details={"a": "AssertionError: expected 5", "z": 1}\n'
        "- task=t_nan attempt=0 status=infra_error score=nan reason=verifier_failed"
    )
    assert (
        extract_failure_diagnostics(
            [fail_trial, nan_trial],
            max_examples=1,
            max_details_chars=1,
        )
        == "- task=t_fail attempt=1 status=failed score=0.250 reason=tests_failed details={"
    )
    six_fails = [fail_trial] * 6
    assert len(extract_failure_diagnostics(six_fails).splitlines()) == 5
    long_trial = TrialResult(
        task_name="t_long",
        treatment_name="arm",
        attempt=0,
        status=TrialStatus.FAILED,
        validity=Validity.VALID,
        score=Score(
            value=0.0,
            passed=False,
            reason=ScoreReason.FAILED,
            details={"log": "X" * 2500},
        ),
        duration_seconds=0.1,
    )
    long_diag = extract_failure_diagnostics([long_trial])
    assert len(long_diag.split("details=", 1)[1]) == 2400

    # Pareto frontier: higher val_mean_score and lower mean_duration_seconds dominate.
    cands = [
        CandidateRecord(
            candidate_id="c_dominated",
            parent_id=None,
            skill_digest="d1",
            skill_text="a",
            train_mean_score=0.5,
            train_pass_rate=0.5,
            val_mean_score=0.6,
            val_pass_rate=0.6,
            mean_duration_seconds=10.0,
            promoted=False,
        ),
        CandidateRecord(
            candidate_id="c_fast",
            parent_id="c_dominated",
            skill_digest="d2",
            skill_text="b",
            train_mean_score=0.7,
            train_pass_rate=0.7,
            val_mean_score=0.7,
            val_pass_rate=0.7,
            mean_duration_seconds=4.0,
            promoted=True,
        ),
        CandidateRecord(
            candidate_id="c_best_slow",
            parent_id="c_fast",
            skill_digest="d3",
            skill_text="c",
            train_mean_score=0.9,
            train_pass_rate=0.9,
            val_mean_score=0.9,
            val_pass_rate=0.9,
            mean_duration_seconds=12.0,
            promoted=True,
        ),
        CandidateRecord(
            candidate_id="c_unscored",
            parent_id="c_fast",
            skill_digest="d4",
            skill_text="d",
            train_mean_score=0.2,
            train_pass_rate=0.0,
            val_mean_score=None,
            val_pass_rate=None,
            mean_duration_seconds=1.0,
            promoted=False,
            rejection_reason="train_gate_failed",
        ),
    ]
    assert compute_pareto_frontier(cands) == ("c_best_slow", "c_fast")


def test_skill_optimizer_train_val_gates_dedup_errors_and_lineage(tmp_path: Path):
    with pytest.raises(ValueError, match="skill_key"):
        SkillOptimizer.Config(
            skill_key=" ",
            proposer=_SequenceProposer.Config(),
        ).make()
    with pytest.raises(ValueError, match="rounds"):
        SkillOptimizer.Config(rounds=0, proposer=_SequenceProposer.Config()).make()
    with pytest.raises(ValueError, match="min_train_gain"):
        SkillOptimizer.Config(
            min_train_gain=-0.1,
            proposer=_SequenceProposer.Config(),
        ).make()
    with pytest.raises(ValueError, match="min_val_gain"):
        SkillOptimizer.Config(
            min_val_gain=math.nan,
            proposer=_SequenceProposer.Config(),
        ).make()
    with pytest.raises(ValueError, match="max_rejected_history"):
        SkillOptimizer.Config(
            max_rejected_history=-1,
            proposer=_SequenceProposer.Config(),
        ).make()
    with pytest.raises(ValueError, match="proposer"):
        SkillOptimizer.Config().make()

    train_tasks = [
        TaskSpec.Config(
            name="train_1",
            prompt="train task 1",
            verifier=FileArtifactVerifier.Config(filename="reward.txt"),
        ).make(),
        TaskSpec.Config(
            name="train_2",
            prompt="train task 2",
            verifier=FileArtifactVerifier.Config(filename="reward.txt"),
        ).make(),
    ]
    val_tasks = [
        TaskSpec.Config(
            name="val_1",
            prompt="val task 1",
            verifier=FileArtifactVerifier.Config(filename="reward.txt"),
        ).make(),
        TaskSpec.Config(
            name="val_2",
            prompt="val task 2",
            verifier=FileArtifactVerifier.Config(filename="reward.txt"),
        ).make(),
    ]
    base_campaign = Campaign.Config()
    base_campaign.agents["coder"] = _SkillScoringAgent.Config()

    _SequenceProposer.seen_feedback = []
    _SequenceProposer.seen_skills = []
    optimizer = SkillOptimizer.Config(
        skill_key="solver",
        rounds=9,
        min_train_gain=0.1,
        min_val_gain=0.1,
        max_rejected_history=10,
        proposer=_SequenceProposer.Config(
            proposals=(
                "ignored_error",  # round_1: proposer_error.
                "   ",  # round_2: empty_proposal.
                "INITIAL_SKILL",  # round_3: duplicate baseline.
                "WEAK",  # round_4: train_gate_failed (0.1 < 0.5 + 0.1)
                "WEAK",  # round_5: duplicate prior non-baseline proposal.
                "TRAIN_HACK",  # round_6: train=1.0, val=0.0 -> val_gate_failed.
                "TIE_VAL",  # round_7: train=0.8, val=0.5 == 0.4+0.1 -> strict > rejects!
                "GENERAL_FIX",  # round_8: train=1.0, val=1.0 -> promoted!
                "WEAK",  # round_9: checks post-promotion feedback & current_skill.
            ),
            fail_indices=(0,),
        ),
        matrix_runner=MatrixRunner.Config(attempts=1, bootstrap_resamples=20),
    ).make()

    with pytest.raises(
        ValueError,
        match=r"^SkillOptimizer requires non-empty train and val splits\.$",
    ):
        optimizer.optimize(
            initial_skill="INITIAL_SKILL",
            train_tasks=[],
            val_tasks=val_tasks,
            base_campaign=base_campaign,
        )
    with pytest.raises(ValueError, match="disjoint"):
        optimizer.optimize(
            initial_skill="INITIAL_SKILL",
            train_tasks=train_tasks,
            val_tasks=train_tasks,
            base_campaign=base_campaign,
        )

    ckpt_dir = tmp_path / "opt_ckpts"
    report = optimizer.optimize(
        initial_skill="INITIAL_SKILL",
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        base_campaign=base_campaign,
        checkpoint_dir=ckpt_dir,
    )
    assert report.skill_key == "solver"
    assert report.baseline_id == "baseline"
    assert report.best_candidate_id == "round_8"
    assert report.best_skill_text == "GENERAL_FIX"
    assert report.best_skill_digest == sha256_text("GENERAL_FIX")
    assert len(report.candidates) == 10

    # Verify every field of baseline, error, empty, duplicate, train_gate, val_gate, promoted.
    base = report.candidates[0]
    base_val_rows = load_trial_receipts(ckpt_dir / "baseline__val.jsonl")
    assert len(base_val_rows) == 2
    assert len(load_trial_receipts(ckpt_dir / "baseline__train.jsonl")) == 2
    assert base.candidate_id == "baseline"
    assert base.parent_id is None
    assert base.skill_text == "INITIAL_SKILL"
    assert base.skill_digest == sha256_text("INITIAL_SKILL")
    assert base.train_mean_score == 0.5
    assert base.train_pass_rate == 0.0
    assert base.val_mean_score == 0.4
    assert base.val_pass_rate == 0.0
    assert math.isclose(
        base.mean_duration_seconds,
        sum(r.duration_seconds for r in base_val_rows) / len(base_val_rows),
    )
    assert base.promoted is True
    assert base.rejection_reason is None

    err_cand = report.candidates[1]
    assert err_cand == CandidateRecord(
        candidate_id="round_1",
        parent_id="baseline",
        skill_digest=sha256_text("INITIAL_SKILL"),
        skill_text="",
        train_mean_score=None,
        train_pass_rate=None,
        val_mean_score=None,
        val_pass_rate=None,
        mean_duration_seconds=0.0,
        promoted=False,
        rejection_reason="proposer_error",
    )

    empty_cand = report.candidates[2]
    assert empty_cand == CandidateRecord(
        candidate_id="round_2",
        parent_id="baseline",
        skill_digest=sha256_text(""),
        skill_text="",
        train_mean_score=None,
        train_pass_rate=None,
        val_mean_score=None,
        val_pass_rate=None,
        mean_duration_seconds=0.0,
        promoted=False,
        rejection_reason="empty_proposal",
    )

    dup_cand = report.candidates[3]
    assert dup_cand == CandidateRecord(
        candidate_id="round_3",
        parent_id="baseline",
        skill_digest=sha256_text("INITIAL_SKILL"),
        skill_text="INITIAL_SKILL",
        train_mean_score=None,
        train_pass_rate=None,
        val_mean_score=None,
        val_pass_rate=None,
        mean_duration_seconds=0.0,
        promoted=False,
        rejection_reason="duplicate_skill",
    )

    weak_cand = report.candidates[4]
    weak_train_rows = load_trial_receipts(ckpt_dir / "round_4__train.jsonl")
    assert len(weak_train_rows) == 2
    assert not (ckpt_dir / "round_4__val.jsonl").exists()
    assert weak_cand.candidate_id == "round_4"
    assert weak_cand.parent_id == "baseline"
    assert weak_cand.skill_digest == sha256_text("WEAK")
    assert weak_cand.skill_text == "WEAK"
    assert weak_cand.train_mean_score == 0.1
    assert weak_cand.train_pass_rate == 0.0
    assert weak_cand.val_mean_score is None
    assert weak_cand.val_pass_rate is None
    assert math.isclose(
        weak_cand.mean_duration_seconds,
        sum(r.duration_seconds for r in weak_train_rows) / len(weak_train_rows),
    )
    assert weak_cand.promoted is False
    assert weak_cand.rejection_reason == "train_gate_failed"

    # round_5 must be caught as duplicate_skill (proves seen_digests.add(digest) ran).
    assert report.candidates[5].rejection_reason == "duplicate_skill"
    assert report.candidates[5].skill_text == "WEAK"

    # round_6 overfits train (1.0) and fails val (0.0).
    hack_cand = report.candidates[6]
    assert hack_cand.parent_id == "baseline"
    assert hack_cand.train_mean_score == 1.0
    assert hack_cand.train_pass_rate == 1.0
    assert hack_cand.val_mean_score == 0.0
    assert hack_cand.val_pass_rate == 0.0
    assert hack_cand.promoted is False
    assert hack_cand.rejection_reason == "val_gate_failed"
    assert (ckpt_dir / "round_6__val.jsonl").is_file()

    # round_7 hits exact boundary val=0.5 == 0.4 + 0.1 -> strict '>' rejects it!
    tie_cand = report.candidates[7]
    assert tie_cand.val_mean_score == 0.5
    assert tie_cand.promoted is False
    assert tie_cand.rejection_reason == "val_gate_failed"

    # round_8 promotes with train=1.0, val=1.0.
    win_cand = report.candidates[8]
    assert win_cand.parent_id == "baseline"
    assert win_cand.train_mean_score == 1.0
    assert win_cand.train_pass_rate == 1.0
    assert win_cand.val_mean_score == 1.0
    assert win_cand.val_pass_rate == 1.0
    assert win_cand.promoted is True
    assert win_cand.rejection_reason is None
    assert (ckpt_dir / "round_8__val.jsonl").is_file()

    # round_9 sees promoted current_skill and updated best_train_results (all passed!).
    assert _SequenceProposer.seen_skills[0] == "INITIAL_SKILL"
    assert _SequenceProposer.seen_skills[-1] == "GENERAL_FIX"
    last_fb = _SequenceProposer.seen_feedback[-1]
    assert "All training trials passed" in last_fb
    assert "round_1: proposer_error (RuntimeError: proposer timeout)" in last_fb
    assert "round_2: empty_proposal" in last_fb
    assert f"round_3: duplicate_skill ({sha256_text('INITIAL_SKILL')[:8]})" in last_fb
    assert "round_4: train_gate_failed (train_score=0.1)" in last_fb
    assert "round_6: val_gate_failed (train=1.0, val=0.0)" in last_fb
    assert sorted(p.name for p in ckpt_dir.iterdir()) == [
        "baseline__train.jsonl",
        "baseline__val.jsonl",
        "round_4__train.jsonl",
        "round_6__train.jsonl",
        "round_6__val.jsonl",
        "round_7__train.jsonl",
        "round_7__val.jsonl",
        "round_8__train.jsonl",
        "round_8__val.jsonl",
    ]

    assert "round_8" in report.pareto_frontier
    serialized = report.as_dict()
    assert serialized["schema"] == "evalarium.dhanya.optimization_report.v1"
    assert serialized["best_candidate_id"] == "round_8"

    # Cover None train/val baseline and candidate gates cleanly when verifier fails.
    broken_train = [
        TaskSpec.Config(name="bt", verifier=_BrokenVerifier.Config()).make(),
    ]
    broken_val = [
        TaskSpec.Config(name="bv", verifier=_BrokenVerifier.Config()).make(),
    ]
    broken_opt = SkillOptimizer.Config(
        skill_key="solver",
        rounds=1,
        max_rejected_history=0,
        proposer=_SequenceProposer.Config(proposals=("NEW_SKILL",)),
        matrix_runner=MatrixRunner.Config(attempts=1, bootstrap_resamples=10),
    ).make()
    broken_report = broken_opt.optimize(
        initial_skill="BASE",
        train_tasks=broken_train,
        val_tasks=broken_val,
        base_campaign=base_campaign,
    )
    assert broken_report.candidates[1].rejection_reason == "train_gate_failed"
    assert broken_report.pareto_frontier == ()

    # Baseline None -> valid candidate promotes when baseline had infra error on train+val.
    class _ToggleVerifier:
        toggle_calls: ClassVar[int] = 0

        class Config(Fig["_ToggleVerifier"]):
            pass

        def __init__(self, config: Config) -> None:
            del config

        def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
            del working_dir, artifact_dir
            _ToggleVerifier.toggle_calls += 1
            if _ToggleVerifier.toggle_calls <= 2:
                return Score(
                    value=math.nan,
                    passed=False,
                    reason=ScoreReason.VERIFIER_FAILED,
                )
            return Score(value=0.9, passed=True, reason=ScoreReason.PASSED)

    _ToggleVerifier.toggle_calls = 0
    recovery_opt = SkillOptimizer.Config(
        skill_key="solver",
        rounds=1,
        proposer=_SequenceProposer.Config(proposals=("RECOVERED",)),
        matrix_runner=MatrixRunner.Config(attempts=1, bootstrap_resamples=10),
    ).make()
    rec_report = recovery_opt.optimize(
        initial_skill="BASE",
        train_tasks=[
            TaskSpec.Config(name="rt", verifier=_ToggleVerifier.Config()).make(),
        ],
        val_tasks=[
            TaskSpec.Config(name="rv", verifier=_ToggleVerifier.Config()).make(),
        ],
        base_campaign=base_campaign,
    )
    assert rec_report.best_candidate_id == "round_1"
    assert rec_report.candidates[1].promoted is True

    # Train succeeds while held-out val hits verifier infra error -> val_gate_failed.
    val_broken_opt = SkillOptimizer.Config(
        skill_key="solver",
        rounds=1,
        proposer=_SequenceProposer.Config(proposals=("GENERAL_FIX",)),
        matrix_runner=MatrixRunner.Config(attempts=1, bootstrap_resamples=10),
    ).make()
    val_broken = val_broken_opt.optimize(
        initial_skill="INITIAL_SKILL",
        train_tasks=train_tasks,
        val_tasks=broken_val,
        base_campaign=base_campaign,
    )
    assert val_broken.candidates[1].rejection_reason == "val_gate_failed"
    assert val_broken.best_candidate_id == "baseline"


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
