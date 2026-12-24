from __future__ import annotations

from pathlib import Path

import math

from configgle import Fig, Makes

import pytest

from evalarium.experimental.community.campaign import Campaign
from evalarium.experimental.community.types import AgentConfig, AgentResources
from evalarium.experimental.dhanya.contracts import FileArtifactVerifier
from evalarium.experimental.dhanya.matrix import (
    MatrixRunner,
    TreatmentSpec,
    format_matrix_markdown,
    load_trial_receipts,
)
from evalarium.experimental.dhanya.models import (
    MessageRecord,
    Score,
    ScoreReason,
    TrialResult,
    TrialStatus,
    Validity,
    append_trial_receipt,
)
from evalarium.experimental.dhanya.runtime import MessageBus
from evalarium.experimental.dhanya.trial import TaskSpec


class _SkillAwareAgent:
    class Config(Makes["_SkillAwareAgent"], AgentConfig):
        bonus: float = 0.0
        charge: float = 10.0

    def __init__(self, config: Config) -> None:
        self._bonus = config.bonus
        self._charge = config.charge

    async def run(self, name: str, *, resources: AgentResources) -> None:
        resources.budget.charge(self._charge, unit="tokens", agent=name)
        resources.switchboard.send_message("note", sender=name, recipient="peer")
        score = 1.0 if ("helper" in resources.skills or self._bonus > 0.5) else 0.0
        work = Path(resources.environment.working_dir)
        (work / "reward.txt").write_text(str(score), encoding="utf-8")


class _InfraVerifier:
    class Config(Fig["_InfraVerifier"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        del working_dir, artifact_dir
        return Score(value=math.nan, passed=False, reason=ScoreReason.VERIFIER_FAILED)


def test_treatment_spec_applies_overrides_skills_and_prompts():
    with pytest.raises(ValueError, match="name"):
        TreatmentSpec.Config().make()

    base = Campaign.Config()
    base.agents["coder"] = _SkillAwareAgent.Config(bonus=0.0)
    treatment = TreatmentSpec.Config(
        name="tuned",
        description="enable skill and override bonus",
        overrides=("study_name=tuned_study",),
        agent_overrides={"coder": ("bonus=0.9",)},
        skills={"helper": "read error logs first"},
        prompts={"extra": "be concise"},
    ).make()
    wired = treatment.apply_to(base)

    assert wired.study_name == "tuned_study"
    assert wired.skills["helper"] == "read error logs first"
    assert "helper" in wired.agents["coder"].skills
    assert wired.prompts["extra"] == "be concise"
    assert "extra" in wired.agents["coder"].prompts
    assert base.skills == {}

    bad_agent = TreatmentSpec.Config(
        name="bad",
        agent_overrides={"ghost": ("bonus=0.9",)},
    ).make()
    with pytest.raises(ValueError, match="unknown agent"):
        bad_agent.apply_to(base)


def test_matrix_runner_sweeps_resumes_and_computes_paired_deltas(tmp_path: Path):
    with pytest.raises(ValueError, match="attempts"):
        MatrixRunner.Config(attempts=0).make()
    with pytest.raises(ValueError, match="pass_k_values"):
        MatrixRunner.Config(pass_k_values=(0,)).make()

    tasks = [
        TaskSpec.Config(
            name="task_a",
            verifier=FileArtifactVerifier.Config(filename="reward.txt"),
        ).make(),
        TaskSpec.Config(
            name="task_b",
            verifier=FileArtifactVerifier.Config(filename="reward.txt"),
        ).make(),
    ]
    base_campaign = Campaign.Config()
    base_campaign.switchboard = MessageBus.Config(peers=("coder", "peer"))
    base_campaign.agents["coder"] = _SkillAwareAgent.Config()

    baseline = TreatmentSpec.Config(name="baseline", description="raw agent").make()
    with_skill = TreatmentSpec.Config(
        name="with_skill",
        description="agent with helper skill",
        skills={"helper": "verify invariant"},
    ).make()

    runner = MatrixRunner.Config(
        attempts=2,
        pass_k_values=(1, 2),
        bootstrap_resamples=100,
        bootstrap_seed=3,
    ).make()

    with pytest.raises(ValueError, match="at least one task"):
        runner.run_matrix([], [baseline], base_campaign)
    with pytest.raises(ValueError, match="unique"):
        runner.run_matrix(tasks, [baseline, baseline], base_campaign)

    checkpoint = tmp_path / "matrix_receipts.jsonl"
    report = runner.run_matrix(
        tasks,
        [baseline, with_skill],
        base_campaign,
        checkpoint_path=checkpoint,
    )
    assert len(report.results) == 8
    assert report.summaries["baseline"].pass_rate == 0.0
    assert report.summaries["baseline"].pass_pow_k == {"pass^1": 0.0, "pass^2": 0.0}
    assert report.summaries["with_skill"].pass_rate == 1.0
    assert report.summaries["with_skill"].pass_at_k == {"pass@1": 1.0, "pass@2": 1.0}
    assert report.summaries["with_skill"].pass_pow_k == {"pass^1": 1.0, "pass^2": 1.0}
    assert report.summaries["with_skill"].total_usage == {"tokens": 40.0}
    assert len(report.comparisons) == 1
    comp = report.comparisons[0]
    assert comp.baseline_name == "baseline"
    assert comp.treatment_name == "with_skill"
    assert comp.shared_tasks == 2
    assert comp.score_diff.resamples == 100
    assert comp.pass_rate_diff.resamples == 100
    assert math.isclose(comp.score_diff.mean, 1.0)
    assert math.isclose(comp.pass_rate_diff.mean, 1.0)
    assert report.as_dict()["schema"] == "evalarium.dhanya.matrix_report.v1"

    # Re-running with the same checkpoint must load all 8 cells without appending more lines.
    before_lines = len(checkpoint.read_text(encoding="utf-8").splitlines())
    resumed = runner.run_matrix(
        tasks,
        [baseline, with_skill],
        base_campaign,
        checkpoint_path=checkpoint,
    )
    after_lines = len(checkpoint.read_text(encoding="utf-8").splitlines())
    assert before_lines == after_lines == 8
    assert len(resumed.results) == 8


def test_matrix_runner_handles_infra_errors_single_arm_and_receipt_errors(
    tmp_path: Path,
):
    assert load_trial_receipts(tmp_path / "missing.jsonl") == []

    bad_line = tmp_path / "bad.jsonl"
    bad_line.write_text("\n[1, 2]\n", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        load_trial_receipts(bad_line)

    bad_score = tmp_path / "bad_score.jsonl"
    bad_score.write_text('{"score": 123}\n', encoding="utf-8")
    with pytest.raises(TypeError, match="score"):
        load_trial_receipts(bad_score)

    good = tmp_path / "good.jsonl"
    append_trial_receipt(
        good,
        TrialResult(
            task_name="t1",
            treatment_name="arm",
            attempt=0,
            status=TrialStatus.PASSED,
            validity=Validity.VALID,
            score=Score(value=1.0, passed=True, reason=ScoreReason.PASSED),
            duration_seconds=0.1,
            messages=(MessageRecord(sender="a", recipient="b", content="ok"),),
        ),
    )
    loaded = load_trial_receipts(good)
    assert len(loaded) == 1
    assert loaded[0].messages[0].content == "ok"

    infra_task = TaskSpec.Config(
        name="broken_ver",
        verifier=_InfraVerifier.Config(),
    ).make()
    base_campaign = Campaign.Config()
    base_campaign.agents["coder"] = _SkillAwareAgent.Config()
    t1 = TreatmentSpec.Config(name="a").make()
    t2 = TreatmentSpec.Config(name="b").make()

    single_report = (
        MatrixRunner.Config(attempts=1, bootstrap_resamples=20)
        .make()
        .run_matrix([infra_task], [t1], base_campaign)
    )
    assert single_report.summaries["a"].valid_trials == 0
    assert single_report.summaries["a"].infra_errors == 1
    assert single_report.comparisons == ()

    both_infra = (
        MatrixRunner.Config(attempts=1, bootstrap_resamples=20)
        .make()
        .run_matrix([infra_task], [t1, t2], base_campaign)
    )
    assert both_infra.comparisons == ()

    with pytest.raises(ValueError, match="Unknown baseline_treatment"):
        MatrixRunner.Config(
            attempts=1,
            baseline_treatment="ghost",
            bootstrap_resamples=20,
        ).make().run_matrix([infra_task], [t1, t2], base_campaign)

    # Disjoint valid tasks between baseline and middle treatment skips only that arm
    # while still computing comparisons for subsequent arms with mixed pass/fail rows.
    t3 = TreatmentSpec.Config(name="c").make()
    t1_task = TaskSpec.Config(
        name="ok_task_1",
        verifier=FileArtifactVerifier.Config(filename="reward.txt"),
    ).make()
    t2_task = TaskSpec.Config(
        name="ok_task_2",
        verifier=FileArtifactVerifier.Config(filename="reward.txt"),
    ).make()
    t3_task = TaskSpec.Config(
        name="ok_task_3",
        verifier=FileArtifactVerifier.Config(filename="reward.txt"),
    ).make()
    mixed_checkpoint = tmp_path / "disjoint.jsonl"
    seeded_rows = [
        ("ok_task_1", "a", 1.0, True, Validity.VALID),
        ("ok_task_2", "a", 0.0, False, Validity.VALID),
        ("ok_task_3", "a", 0.2, False, Validity.VALID),
        ("ok_task_1", "b", math.nan, False, Validity.INFRA_ERROR),
        ("ok_task_2", "b", math.nan, False, Validity.INFRA_ERROR),
        ("ok_task_3", "b", math.nan, False, Validity.INFRA_ERROR),
        ("ok_task_1", "c", 1.0, True, Validity.VALID),
        ("ok_task_2", "c", 1.0, True, Validity.VALID),
        ("ok_task_3", "c", 0.4, False, Validity.VALID),
    ]
    for task_name, arm, val, passed, validity in seeded_rows:
        append_trial_receipt(
            mixed_checkpoint,
            TrialResult(
                task_name=task_name,
                treatment_name=arm,
                attempt=0,
                status=(
                    TrialStatus.INFRA_ERROR
                    if validity is Validity.INFRA_ERROR
                    else (TrialStatus.PASSED if passed else TrialStatus.FAILED)
                ),
                validity=validity,
                score=Score(
                    value=val,
                    passed=passed,
                    reason=(
                        ScoreReason.VERIFIER_FAILED
                        if validity is Validity.INFRA_ERROR
                        else (ScoreReason.PASSED if passed else ScoreReason.FAILED)
                    ),
                ),
                duration_seconds=0.1,
            ),
        )
    disjoint = (
        MatrixRunner.Config(attempts=1, bootstrap_resamples=5, bootstrap_seed=7)
        .make()
        .run_matrix(
            [t1_task, t2_task, t3_task],
            [t1, t2, t3],
            base_campaign,
            checkpoint_path=mixed_checkpoint,
        )
    )
    assert len(disjoint.comparisons) == 1
    mixed_comp = disjoint.comparisons[0]
    assert mixed_comp.baseline_name == "a"
    assert mixed_comp.treatment_name == "c"
    assert mixed_comp.shared_tasks == 3
    assert math.isclose(mixed_comp.pass_rate_diff.mean, 1.0 / 3.0)
    assert math.isclose(mixed_comp.score_diff.mean, 0.4)
    assert mixed_comp.score_diff.resamples == 5
    assert mixed_comp.pass_rate_diff.resamples == 5
    disjoint_same_seed = (
        MatrixRunner.Config(attempts=1, bootstrap_resamples=5, bootstrap_seed=7)
        .make()
        .run_matrix(
            [t1_task, t2_task, t3_task],
            [t1, t2, t3],
            base_campaign,
            checkpoint_path=mixed_checkpoint,
        )
    )
    assert disjoint_same_seed.comparisons[0] == mixed_comp
    disjoint_other_seed = (
        MatrixRunner.Config(attempts=1, bootstrap_resamples=5, bootstrap_seed=0)
        .make()
        .run_matrix(
            [t1_task, t2_task, t3_task],
            [t1, t2, t3],
            base_campaign,
            checkpoint_path=mixed_checkpoint,
        )
    )
    assert disjoint_other_seed.comparisons[0].score_diff != mixed_comp.score_diff
    assert (
        disjoint_other_seed.comparisons[0].pass_rate_diff != mixed_comp.pass_rate_diff
    )


def test_matrix_runner_parallel_circuit_breaker_and_markdown(tmp_path: Path):
    with pytest.raises(ValueError, match="max_concurrency"):
        MatrixRunner.Config(max_concurrency=0).make()
    with pytest.raises(ValueError, match="max_consecutive_infra_errors"):
        MatrixRunner.Config(max_consecutive_infra_errors=0).make()

    tasks = [
        TaskSpec.Config(
            name=f"task_{idx}",
            verifier=FileArtifactVerifier.Config(filename="reward.txt"),
        ).make()
        for idx in range(3)
    ]
    base_campaign = Campaign.Config()
    base_campaign.switchboard = MessageBus.Config(peers=("coder", "peer"))
    base_campaign.agents["coder"] = _SkillAwareAgent.Config()

    baseline = TreatmentSpec.Config(name="baseline").make()
    with_skill = TreatmentSpec.Config(
        name="with_skill",
        skills={"helper": "verify invariant"},
    ).make()

    checkpoint = tmp_path / "parallel.jsonl"
    parallel_report = (
        MatrixRunner.Config(
            attempts=2,
            pass_k_values=(1, 2),
            max_concurrency=3,
            bootstrap_resamples=50,
            bootstrap_seed=5,
        )
        .make()
        .run_matrix(
            tasks,
            [baseline, with_skill],
            base_campaign,
            checkpoint_path=checkpoint,
        )
    )
    assert len(parallel_report.results) == 12
    assert len(load_trial_receipts(checkpoint)) == 12
    expected_keys = [
        (task.name, arm.name, attempt)
        for arm in (baseline, with_skill)
        for task in tasks
        for attempt in range(2)
    ]
    actual_keys = [
        (item.task_name, item.treatment_name, item.attempt)
        for item in parallel_report.results
    ]
    assert actual_keys == expected_keys
    assert parallel_report.summaries["baseline"].pass_pow_k == {
        "pass^1": 0.0,
        "pass^2": 0.0,
    }
    assert parallel_report.summaries["with_skill"].pass_pow_k == {
        "pass^1": 1.0,
        "pass^2": 1.0,
    }

    markdown = format_matrix_markdown(parallel_report)
    assert (
        "| Treatment | Valid / Total | Pass Rate | pass@k | pass^k | Mean Score (95% CI) |"
        in markdown
    )
    assert (
        "| baseline | 6/6 | 0.0% | pass@1=0.000, pass@2=0.000 | pass^1=0.000, pass^2=0.000 |"
        in markdown
    )
    assert (
        "| with_skill | 6/6 | 100.0% | pass@1=1.000, pass@2=1.000 | pass^1=1.000, pass^2=1.000 |"
        in markdown
    )
    assert "### Paired Comparisons" in markdown
    assert (
        "| with_skill vs baseline | 3 | +1.000 [+1.000, +1.000] | +100.0% [+100.0%, +100.0%] |"
        in markdown
    )

    # Sequential circuit breaker halts after 2 consecutive infra errors and resets on valid trials.
    infra_tasks = [
        TaskSpec.Config(name=f"infra_{idx}", verifier=_InfraVerifier.Config()).make()
        for idx in range(4)
    ]
    seq_halt = (
        MatrixRunner.Config(
            attempts=1,
            max_concurrency=1,
            max_consecutive_infra_errors=2,
            bootstrap_resamples=20,
        )
        .make()
        .run_matrix(infra_tasks, [baseline], base_campaign)
    )
    assert len(seq_halt.results) == 2
    assert seq_halt.summaries["baseline"].valid_trials == 0
    assert seq_halt.summaries["baseline"].infra_errors == 2
    assert seq_halt.summaries["baseline"].pass_pow_k == {}

    infra_markdown = format_matrix_markdown(seq_halt)
    assert "| baseline | 0/2 | n/a | n/a | n/a | n/a |" in infra_markdown
    assert "### Paired Comparisons" not in infra_markdown

    # Valid trial between infra errors resets the consecutive counter.
    mixed_tasks = [
        TaskSpec.Config(name="i1", verifier=_InfraVerifier.Config()).make(),
        TaskSpec.Config(
            name="ok",
            verifier=FileArtifactVerifier.Config(filename="reward.txt"),
        ).make(),
        TaskSpec.Config(name="i2", verifier=_InfraVerifier.Config()).make(),
    ]
    reset_report = (
        MatrixRunner.Config(
            attempts=1,
            max_concurrency=1,
            max_consecutive_infra_errors=2,
            bootstrap_resamples=20,
        )
        .make()
        .run_matrix(mixed_tasks, [with_skill], base_campaign)
    )
    assert len(reset_report.results) == 3
    assert reset_report.summaries["with_skill"].valid_trials == 1
    assert reset_report.summaries["with_skill"].infra_errors == 2

    # Parallel circuit breaker halts remaining queued cells without crashing.
    par_halt = (
        MatrixRunner.Config(
            attempts=1,
            max_concurrency=2,
            max_consecutive_infra_errors=1,
            bootstrap_resamples=20,
        )
        .make()
        .run_matrix(
            [
                TaskSpec.Config(
                    name=f"p_infra_{idx}",
                    verifier=_InfraVerifier.Config(),
                ).make()
                for idx in range(6)
            ],
            [baseline],
            base_campaign,
            checkpoint_path=tmp_path / "par_halt.jsonl",
        )
    )
    assert 1 <= len(par_halt.results) < 6
    assert len(load_trial_receipts(tmp_path / "par_halt.jsonl")) == len(
        par_halt.results,
    )

    # Parallel mode without checkpoint_path runs cleanly too.
    no_ckpt = (
        MatrixRunner.Config(attempts=1, max_concurrency=2, bootstrap_resamples=20)
        .make()
        .run_matrix(tasks[:2], [with_skill], base_campaign)
    )
    assert len(no_ckpt.results) == 2


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
