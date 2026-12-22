from __future__ import annotations

from typing import TYPE_CHECKING

import json

from configgle import InlineConfig
from treekle import PlainTree, json_loads

import pytest

from evalarium.experimental.gabriel.campaigns.core.config.runtime import (
    KnowOpRuntime,
    RuntimeBinding,
)
from evalarium.experimental.gabriel.campaigns.core.evidence.receipts import RunReceipt
from evalarium.experimental.gabriel.campaigns.core.runtime.launch import (
    main,
    run_factory,
)
from evalarium.experimental.gabriel.evals.core.config.evaluation import (
    EvalComponent,
    Evaluation,
)
from evalarium.experimental.gabriel.evals.core.config.treatments import TreatmentSpec


if TYPE_CHECKING:
    from pathlib import Path


_HERE = "evalarium.experimental.gabriel.campaigns.core.runtime.launch_test"


def evaluation() -> Evaluation.Config:
    """Return a runnable evaluation that executes nothing."""
    config = Evaluation.Config()
    config.name = "eval"
    config.objective = "Measure."
    component = EvalComponent.Config()
    component.kind = "benchmark"
    component.name = "c"
    config.components["c"] = component
    treatment = TreatmentSpec.Config()
    treatment.name = "arm"
    treatment.description = "The arm."
    config.treatment = treatment
    return config


def other_evaluation() -> Evaluation.Config:
    """Return ``evaluation`` with a different objective."""
    config = evaluation()
    config.objective = "Measure again."
    return config


def hosted_evaluation() -> Evaluation.Config:
    """Return ``evaluation`` whose KnowOp runtime already names a host."""
    config = evaluation()
    knowop = KnowOpRuntime.Config()
    knowop.host = "preset"
    runtime = RuntimeBinding.Config()
    runtime.knowop = knowop
    config.runtime = runtime
    return config


def unmanaged_runtime() -> Evaluation.Config:
    """Return an evaluation whose runtime is not a ``RuntimeBinding.Config``."""
    config = evaluation()
    config.runtime = InlineConfig(_binding)
    return config


def _binding() -> RuntimeBinding:
    return RuntimeBinding.Config().make()


def not_an_evaluation() -> KnowOpRuntime.Config:
    """Return a config of the wrong kind."""
    return KnowOpRuntime.Config()


def test_a_factory_runs_and_reports(tmp_path: Path) -> None:
    receipt = run_factory(
        f"{_HERE}.evaluation",
        overrides=("objective=Changed.",),
        output_dir=tmp_path,
        run_id="r",
    )

    assert (receipt.status, receipt.run_id, receipt.treatment) == (
        "dry_run",
        "r",
        "arm",
    )
    written = json_loads((tmp_path / "r.json").read_text(), dict[str, PlainTree])
    assert written["run_id"] == "r"
    report = json_loads((tmp_path / "report.json").read_text(), dict[str, PlainTree])
    assert report["evaluation"] == "eval"
    provenance = receipt.provenance["config"]
    assert isinstance(provenance, dict)
    assert provenance["objective"] == "Changed."


def test_a_run_without_an_output_writes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    receipt = run_factory(f"{_HERE}.evaluation", run_id="r")

    assert receipt.status == "dry_run"
    assert list(tmp_path.iterdir()) == []


def test_local_runtime_values_join_the_runtime(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(json.dumps({"KNOWOP_HOST": "h", "extra": "x"}), encoding="utf-8")

    assert (
        main([f"{_HERE}.evaluation", "--local-runtime", str(local), "--print-only"])
        == 0
    )

    printed = capsys.readouterr().out
    assert "host='h'" in printed
    assert "'extra': 'x'" in printed


def test_a_local_runtime_without_a_host_keeps_the_runtime_host(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(json.dumps({"extra": "x"}), encoding="utf-8")

    main([f"{_HERE}.hosted_evaluation", "--local-runtime", str(local), "--print-only"])

    printed = capsys.readouterr().out
    assert "'extra': 'x'" in printed
    assert "host='preset'" in printed


def test_local_runtime_values_skip_an_unmanaged_runtime(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(json.dumps({"KNOWOP_HOST": "h"}), encoding="utf-8")

    main([f"{_HERE}.unmanaged_runtime", "--local-runtime", str(local), "--print-only"])

    assert "'h'" not in capsys.readouterr().out


def test_the_cli_diffs_two_factories(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main([f"{_HERE}.evaluation", "--diff-with", f"{_HERE}.other_evaluation"]) == 0
    )

    assert capsys.readouterr().out.splitlines()[1].split() == [
        "objective",
        "│",
        "'Measure.'",
        "│",
        "'Measure",
        "again.'",
    ]


def test_the_cli_help_shows_the_module_doc_and_override_syntax(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--help"])

    assert exited.value.code == 0
    printed = capsys.readouterr().out
    assert "Examples:" in printed
    assert "--override PATH=VALUE" in printed


def test_a_factory_reads_its_local_runtime(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(json.dumps({"extra": "x"}), encoding="utf-8")

    receipt = run_factory(f"{_HERE}.evaluation", local_runtime=local, run_id="r")

    config = receipt.provenance["config"]
    assert isinstance(config, dict)
    runtime = config["runtime"]
    assert isinstance(runtime, dict)
    assert runtime["values"] == {"extra": "x"}


def test_the_report_merges_earlier_runs_with_the_fresh_one(tmp_path: Path) -> None:
    for name, run_id, score in (("a", "old", 2.0), ("z", "r", 10.0)):
        RunReceipt(
            campaign_id="eval",
            eval_id="eval",
            run_id=run_id,
            treatment="arm",
            status="complete",
            metrics={"primary_score": score},
        ).write(tmp_path / f"{name}.json")

    run_factory(f"{_HERE}.evaluation", output_dir=tmp_path, run_id="r")

    report = json_loads((tmp_path / "report.json").read_text(), dict[str, PlainTree])
    assert report["rows"] == [["arm", 2.0, 1]]


def test_the_cli_runs_a_factory(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    status = main(
        [
            f"{_HERE}.evaluation",
            "--output-dir",
            str(tmp_path),
            "--run-id",
            "r",
            "--override",
            "objective=Changed.",
        ],
    )

    assert status == 0
    assert capsys.readouterr().out == "dry_run: eval=eval treatment=arm run_id=r\n"
    written = json_loads((tmp_path / "r.json").read_text(), dict[str, PlainTree])
    provenance = written["provenance"]
    assert isinstance(provenance, dict)
    config = provenance["config"]
    assert isinstance(config, dict)
    assert config["objective"] == "Changed."


def test_a_factory_must_build_an_evaluation() -> None:
    with pytest.raises(
        TypeError,
        match=r"returned KnowOpRuntime\.Config, expected Evaluation\.Config",
    ):
        run_factory(f"{_HERE}.not_an_evaluation")


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
