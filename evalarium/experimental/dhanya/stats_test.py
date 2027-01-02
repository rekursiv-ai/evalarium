from __future__ import annotations

from typing import TYPE_CHECKING

import math

from treekle import PlainTree, json_loads

import pytest

from evalarium.experimental.dhanya.stats import (
    cluster_bootstrap_ci,
    compare_receipts,
    main,
    paired_cluster_diff,
    pass_at_k,
    pass_pow_k,
)
from evalarium.experimental.gabriel.evals.core.evidence.receipts import RunReceipt
from evalarium.experimental.gabriel.shared.lib.files import write_json


if TYPE_CHECKING:
    from pathlib import Path


def _receipt(
    *,
    campaign_id: str = "camp",
    run_id: str,
    status: str = "complete",
    eval_id: str | None = "eval_a",
    metrics: dict[str, PlainTree] | None = None,
    artifacts: dict[str, PlainTree] | None = None,
) -> RunReceipt:
    return RunReceipt(
        campaign_id=campaign_id,
        run_id=run_id,
        status=status,
        eval_id=eval_id,
        metrics=metrics or {},
        artifacts=artifacts or {},
    )


def test_pass_at_k_and_pass_pow_k_exact_and_validation() -> None:
    assert pass_at_k(5, 0, 1) == 0.0
    assert pass_at_k(5, 5, 1) == 1.0
    assert pass_at_k(5, 3, 3) == 1.0
    assert math.isclose(pass_at_k(4, 2, 2), 5.0 / 6.0)

    assert pass_pow_k(5, 0, 1) == 0.0
    assert pass_pow_k(5, 5, 5) == 1.0
    assert math.isclose(pass_pow_k(4, 2, 1), 0.5)
    assert math.isclose(pass_pow_k(4, 2, 2), 0.25)
    assert math.isclose(pass_pow_k(4, 2, 3), 0.125)
    assert math.isclose(pass_pow_k(1, 1, 1), 1.0)

    for fn in (pass_at_k, pass_pow_k):
        with pytest.raises(ValueError, match="1 <= k <= n"):
            fn(0, 0, 1)
        with pytest.raises(ValueError, match="1 <= k <= n"):
            fn(2, 1, 0)
        with pytest.raises(ValueError, match="1 <= k <= n"):
            fn(2, 1, 3)
        with pytest.raises(ValueError, match="0 <= c <= n"):
            fn(2, -1, 1)
        with pytest.raises(ValueError, match="0 <= c <= n"):
            fn(2, 3, 1)


def test_cluster_bootstrap_ci_and_paired_diff() -> None:
    single = cluster_bootstrap_ci([("t1", 0.5), ("t1", 1.0)], resamples=50, seed=1)
    assert single.clusters == 1
    assert math.isclose(single.mean, 0.75)
    assert single.ci_low == single.ci_high == 0.75

    multi = cluster_bootstrap_ci(
        [("t1", 0.0), ("t2", 1.0), ("t3", 0.5)],
        resamples=200,
        seed=42,
    )
    assert multi.clusters == 3
    assert math.isclose(multi.mean, 0.5)
    assert multi.ci_low <= multi.mean <= multi.ci_high

    default_obs = [
        ("c1", 0.0),
        ("c2", 0.1),
        ("c3", 0.35),
        ("c4", 0.6),
        ("c5", 0.9),
        ("c6", 1.0),
    ]
    default_ci = cluster_bootstrap_ci(default_obs)
    assert default_ci.resamples == 1000
    assert default_ci == cluster_bootstrap_ci(default_obs, resamples=1000, seed=0)
    assert cluster_bootstrap_ci(
        default_obs,
        resamples=15,
        seed=0,
    ) != cluster_bootstrap_ci(default_obs, resamples=15, seed=1)

    diff = paired_cluster_diff(
        [("t1", 0.0), ("t2", 0.5), ("only_base", 1.0)],
        [("t1", 1.0), ("t2", 1.0), ("only_treat", 0.0)],
        resamples=200,
        seed=7,
    )
    assert diff.clusters == 2
    assert math.isclose(diff.mean, 0.75)
    assert diff.ci_low >= 0.5

    default_base = [(f"c{i}", 0.0) for i in range(6)]
    default_treat = [
        ("c0", 0.0),
        ("c1", 0.05),
        ("c2", 0.2),
        ("c3", 0.55),
        ("c4", 0.85),
        ("c5", 1.0),
    ]
    default_diff = paired_cluster_diff(default_base, default_treat)
    assert default_diff.resamples == 1000
    assert default_diff == paired_cluster_diff(
        default_base,
        default_treat,
        resamples=1000,
        seed=0,
    )
    assert paired_cluster_diff(
        default_base,
        default_treat,
        resamples=5,
        seed=0,
    ) != paired_cluster_diff(default_base, default_treat, resamples=5, seed=1)

    with pytest.raises(ValueError, match="Non-finite"):
        cluster_bootstrap_ci([("t1", math.nan)])
    with pytest.raises(ValueError, match="at least one cluster"):
        cluster_bootstrap_ci([])
    with pytest.raises(ValueError, match="resamples"):
        cluster_bootstrap_ci([("t1", 1.0)], resamples=0)
    with pytest.raises(ValueError, match="confidence"):
        cluster_bootstrap_ci([("t1", 1.0)], confidence=1.0)
    with pytest.raises(ValueError, match="No shared clusters"):
        paired_cluster_diff([("a", 0.0)], [("b", 1.0)])


def test_compare_receipts_eval_and_campaign_pairing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base_dir = tmp_path / "md"
    treat_dir = tmp_path / "trackinizer"

    for eid, score in (("e1", 0.2), ("e2", 0.4), ("e3", 0.6)):
        _receipt(
            campaign_id="mem",
            eval_id=eid,
            run_id=f"b-{eid}",
            metrics={"acc": score},
        ).write(base_dir / f"b-{eid}.json")
        _receipt(
            campaign_id="mem",
            eval_id=eid,
            run_id=f"t-{eid}",
            metrics={"acc": score + 0.3},
        ).write(treat_dir / f"t-{eid}.json")

    _receipt(
        campaign_id="mem",
        eval_id="e1",
        run_id="b-fail",
        status="failed",
        metrics={"acc": 0.99},
    ).write(base_dir / "b-fail.json")
    _receipt(
        campaign_id="mem",
        eval_id="e2",
        run_id="b-inc",
        status="incomplete",
        metrics={"acc": True},
    ).write(base_dir / "b-inc.json")

    report = compare_receipts(
        base_dir,
        treat_dir,
        metric="acc",
        baseline_name="md",
        treatment_name="trackinizer",
        pass_threshold=0.5,
        resamples=100,
    )
    assert report.cluster_mode == "eval"
    assert report.baseline.total_runs == 5
    assert report.baseline.complete_runs == 3
    assert report.baseline.failed_runs == 1
    assert report.baseline.incomplete_runs == 1
    assert math.isclose(report.baseline.completion_rate, 0.6)
    assert math.isclose(report.baseline.failure_rate, 0.2)
    assert report.baseline.interval is not None
    assert math.isclose(report.baseline.interval.mean, 0.4)
    assert report.treatment.interval is not None
    assert math.isclose(report.treatment.interval.mean, 0.7)
    assert report.paired_diff is not None
    assert report.paired_diff.clusters == 3
    assert math.isclose(report.paired_diff.mean, 0.3)
    assert report.as_dict()["schema"] == "rekursiv.receipt_stats.v1"
    rendered = report.format_text()
    assert "Paired diff (trackinizer - md): +0.3000" in rendered
    assert "pass@1=" in rendered

    camp_base = [
        _receipt(campaign_id="c1", eval_id=None, run_id="r1", metrics={"acc": 0.2}),
        _receipt(campaign_id="c2", eval_id=None, run_id="r2", metrics={"acc": 0.4}),
    ]
    camp_treat = [
        _receipt(campaign_id="c1", eval_id="t1", run_id="r3", metrics={"acc": 0.5}),
        _receipt(campaign_id="c2", eval_id="t2", run_id="r4", metrics={"acc": 0.8}),
    ]
    camp_report = compare_receipts(
        camp_base,
        camp_treat,
        metric="acc",
        resamples=50,
    )
    assert camp_report.cluster_mode == "campaign"
    assert camp_report.paired_diff is not None
    assert math.isclose(camp_report.paired_diff.mean, 0.35)

    cli_args = [
        str(base_dir),
        str(treat_dir),
        "--metric",
        "acc",
        "--resamples",
        "15",
        "--seed",
        "1",
    ]
    assert main(cli_args) == 0
    cli_1 = capsys.readouterr().out
    assert main(cli_args) == 0
    assert capsys.readouterr().out == cli_1


def test_compare_receipts_repetitions_cases_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    base_runs = [
        _receipt(eval_id="md_osc", run_id="b1", metrics={"score": 0.2}),
        _receipt(eval_id="md_osc", run_id="b2", metrics={"score": 0.4}),
        _receipt(eval_id="md_osc", run_id="b3", status="failed"),
    ]
    treat_runs = [
        _receipt(eval_id="trax_osc", run_id="t1", metrics={"score": 0.6}),
        _receipt(eval_id="trax_osc", run_id="t2", metrics={"score": 0.8}),
        _receipt(eval_id="trax_osc", run_id="t3", metrics={"score": 1.0}),
    ]
    rep_report = compare_receipts(
        base_runs,
        treat_runs,
        metric="score",
        k_values=(1, 3, 5),
        pass_threshold=0.5,
        resamples=50,
    )
    assert rep_report.cluster_mode == "run"
    assert rep_report.paired_diff is None
    assert rep_report.baseline.interval is not None
    assert rep_report.baseline.interval.clusters == 2
    assert math.isclose(rep_report.baseline.pass_at_k["1"], 0.0)
    assert math.isclose(rep_report.treatment.pass_at_k["3"], 1.0)
    assert "5" not in rep_report.treatment.pass_at_k
    assert "Paired diff: unavailable" in rep_report.format_text()

    case_report_b = write_json(
        tmp_path / "case_b.json",
        {
            "benchmark": "mem",
            "case_results": [
                {"panel": "core"},
                {
                    "panel": "core",
                    "case_id": "q1",
                    "status": "valid",
                    "metrics": {"score": 0.5},
                },
                {
                    "panel": "core",
                    "case_id": "q2",
                    "status": "failed",
                    "metrics": {"score": 1.0},
                },
                {
                    "panel": "core",
                    "case_id": "q3",
                    "status": "complete",
                    "validity": "invalid",
                    "metrics": {"score": 1.0},
                },
                {
                    "panel": "core",
                    "case_id": "q4",
                    "status": "complete",
                },
            ],
        },
    )
    case_report_b_plain = write_json(
        tmp_path / "case_b_plain.json",
        {
            "cases": [
                {
                    "panel": "p1",
                    "case_id": "q5",
                    "metrics": {"score": 0.1},
                },
            ],
        },
    )
    bad_report = tmp_path / "bad.json"
    bad_report.write_text("{broken", encoding="utf-8")
    nondict_report = write_json(tmp_path / "list.json", [1, 2, 3])
    nocases_report = write_json(tmp_path / "nocases.json", {"cases": "bad"})
    case_report_t = write_json(
        tmp_path / "case_t.json",
        {
            "benchmark": "mem",
            "cases": [
                {
                    "panel": "core",
                    "case_id": "q1",
                    "status": "complete",
                    "metrics": {"score": 0.9},
                },
                {
                    "panel": "other",
                    "case_id": "q1",
                    "status": "complete",
                    "metrics": {"score": 0.0},
                },
            ],
        },
    )
    case_report_t_other = write_json(
        tmp_path / "case_t_other.json",
        {
            "benchmark": "other",
            "cases": [
                {
                    "panel": "core",
                    "case_id": "q1",
                    "status": "complete",
                    "metrics": {"score": 0.0},
                },
                {
                    "case_id": "q5",
                    "metrics": {"score": 0.9},
                },
            ],
        },
    )
    b_dir = tmp_path / "b_dir"
    t_dir = tmp_path / "t_dir"
    _receipt(
        eval_id="md_eval",
        run_id="bc1",
        artifacts={
            "benchmark_report": str(bad_report),
            "benchmark_reports": {
                "missing": str(tmp_path / "missing.json"),
                "nondict": str(nondict_report),
                "nocases": str(nocases_report),
                "b": str(case_report_b),
                "dup": str(case_report_b),
                "plain": str(case_report_b_plain),
            },
        },
    ).write(b_dir / "bc1.json")
    _receipt(
        eval_id="trax_eval",
        run_id="tc1",
        artifacts={
            "benchmark_reports": {
                "a": str(case_report_t),
                "b": str(case_report_t_other),
            },
        },
    ).write(t_dir / "tc1.json")

    with pytest.raises(SystemExit) as help_exc:
        main(["--help"])
    assert help_exc.value.code == 0
    assert "Compare baseline and treatment RunReceipt directories." in (
        capsys.readouterr().out
    )

    out_json = tmp_path / "out" / "stats.json"
    exit_code = main(
        [
            str(b_dir),
            str(t_dir),
            "--metric",
            "score",
            "--baseline-name",
            "md",
            "--treatment-name",
            "trax",
            "--cluster-by",
            "case",
            "--k",
            "1",
            "--pass-threshold",
            "0.5",
            "--resamples",
            "5",
            "--confidence",
            "0.8",
            "--seed",
            "1",
            "--output-json",
            str(out_json),
        ],
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "cluster_by=case" in stdout
    assert "Paired diff (trax - md): +0.6000" in stdout
    assert "80% CI, clusters=2)" in stdout
    assert "pass@1=0.200/pass^1=0.200" in stdout
    assert "pass@1=0.500/pass^1=0.500" in stdout
    written = json_loads(out_json.read_bytes())
    assert isinstance(written, dict)
    assert written["cluster_mode"] == "case"
    assert written["paired_diff"] == {
        "ci_high": 0.8,
        "ci_low": 0.4,
        "clusters": 2,
        "confidence": 0.8,
        "mean": 0.6000000000000001,
        "resamples": 5,
    }
    run_args = [
        str(b_dir),
        str(t_dir),
        "--metric",
        "score",
        "--cluster-by",
        "run",
        "--resamples",
        "5",
        "--seed",
        "1",
    ]
    assert main(run_args) == 0
    run_out_1 = capsys.readouterr().out
    assert main(run_args) == 0
    run_out_2 = capsys.readouterr().out
    assert run_out_1 == run_out_2
    assert "cluster_by=run" in run_out_1
    assert "pass@1=" in run_out_1


def test_compare_receipts_component_and_parent_dedup(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    child_b1 = _receipt(
        campaign_id="wcxb",
        eval_id="wcxb",
        run_id="b1-bench-wcxb",
        metrics={"acc": 0.4},
    )
    child_b2 = _receipt(
        campaign_id="wcxb",
        eval_id="wcxb",
        run_id="b2-bench-wcxb",
        metrics={"acc": 0.6},
    )
    parent_b1 = _receipt(
        campaign_id="eval",
        eval_id="md_eval",
        run_id="b1",
        metrics={"wcxb.acc": 0.4},
        artifacts={
            "component_receipts": {"wcxb": child_b1.as_dict(), "bad": "ignored"},
        },
    )
    parent_b2 = _receipt(
        campaign_id="eval",
        eval_id="md_eval",
        run_id="b2",
        metrics={"wcxb.acc": 0.6},
        artifacts={"component_receipts": {"wcxb": child_b2.as_dict()}},
    )
    child_t1 = _receipt(
        campaign_id="wcxb",
        eval_id="wcxb",
        run_id="t1-bench-wcxb",
        metrics={"acc": 0.8},
    )
    parent_t1 = _receipt(
        campaign_id="eval",
        eval_id="trax_eval",
        run_id="t1",
        metrics={"wcxb.acc": 0.8},
        artifacts={"component_receipts": {"wcxb": child_t1.as_dict()}},
    )

    b_dir = tmp_path / "base"
    t_dir = tmp_path / "treat"
    child_b1.write(b_dir / "b1-bench-wcxb.json")
    parent_b1.write(b_dir / "b1.json")
    child_b2.write(b_dir / "b2-bench-wcxb.json")
    parent_b2.write(b_dir / "b2.json")
    child_t1.write(t_dir / "t1-bench-wcxb.json")
    parent_t1.write(t_dir / "t1.json")

    deduped = compare_receipts(b_dir, t_dir, metric="wcxb.acc", resamples=40)
    assert deduped.baseline.total_runs == 2
    assert deduped.treatment.total_runs == 1
    assert deduped.baseline.interval is not None
    assert math.isclose(deduped.baseline.interval.mean, 0.5)

    assert (
        main(
            [
                str(b_dir),
                str(t_dir),
                "--metric",
                "acc",
                "--component",
                "wcxb",
                "--k",
                "2",
                "--resamples",
                "40",
                "--seed",
                "7",
            ],
        )
        == 0
    )
    cli_out = capsys.readouterr().out
    assert "complete=2/2" in cli_out
    assert "complete=1/1" in cli_out
    assert "mean=0.8000" in cli_out
    assert "pass@2=1.000" in cli_out
    assert (
        main(
            [
                str(b_dir),
                str(t_dir),
                "--metric",
                "acc",
                "--component",
                "wcxb",
                "--k",
                "2",
                "--resamples",
                "40",
                "--seed",
                "7",
            ],
        )
        == 0
    )
    assert capsys.readouterr().out == cli_out

    comp = compare_receipts(
        b_dir,
        t_dir,
        metric="acc",
        component="wcxb",
        resamples=40,
    )
    assert comp.baseline.total_runs == 2
    assert comp.treatment.total_runs == 1
    assert comp.baseline.interval is not None
    assert math.isclose(comp.baseline.interval.mean, 0.5)
    assert comp.treatment.interval is not None
    assert math.isclose(comp.treatment.interval.mean, 0.8)


def test_compare_receipts_empty_metric_and_validation(tmp_path: Path) -> None:
    empty_metric = compare_receipts(
        [_receipt(run_id="b1", status="failed")],
        [_receipt(run_id="t1", metrics={"other": 1.0})],
        metric="missing",
        cluster_by="eval",
        resamples=20,
    )
    assert empty_metric.baseline.interval is None
    assert "mean=n/a" in empty_metric.format_text()

    with pytest.raises(ValueError, match="cluster_by"):
        compare_receipts([], [], metric="m", cluster_by="bad")
    with pytest.raises(ValueError, match="metric"):
        compare_receipts([], [], metric=" ")
    with pytest.raises(ValueError, match="k_values"):
        compare_receipts([], [], metric="m", k_values=(0,))
    with pytest.raises(ValueError, match="at least one receipt"):
        compare_receipts(tmp_path, [_receipt(run_id="t1")], metric="m")


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
