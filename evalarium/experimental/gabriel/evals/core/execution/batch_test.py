from pathlib import Path

import json

from configgle import Fig

import pytest

from evalarium.experimental.gabriel.campaigns.core.campaign import Campaign
from evalarium.experimental.gabriel.evals.core.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.batch import EvaluationRunner
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    ComponentSettings,
    ExecutionResult,
    PreparedRun,
)


class _NoOpExecutor:
    launches_sagent = True

    class Config(Fig["_NoOpExecutor"]):
        status: str = "complete"

    def __init__(self, config: Config) -> None:
        self.status = config.status

    def execute(self, prepared_run: PreparedRun, *, run_id: str) -> ExecutionResult:
        del prepared_run
        if self.status == "boom":
            raise RuntimeError("native failure")
        return ExecutionResult(status=self.status, run_id=run_id)


def _evaluation(name: str, *, status: str = "complete") -> Evaluation.Config:
    config = Evaluation.Config()
    config.name = name
    config.campaigns["c"] = Campaign.Config(name="c")
    executor = _NoOpExecutor.Config()
    executor.status = status
    config.campaign_settings["c"] = ComponentSettings(session=executor)
    return config


def test_runner_sequences_complete_configs(tmp_path: Path) -> None:
    result = EvaluationRunner.run(
        (_evaluation("one"), _evaluation("two")),
        output_dir=tmp_path,
        repetitions=1,
    )

    assert result.status == "complete"
    assert tuple(item.evaluation for item in result.executions) == ("one", "two")
    assert (tmp_path / "evaluation.evaluation.json").is_file()
    assert (tmp_path / "evaluation-one-r1.json").is_file()


def test_runner_records_a_raised_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("runner boom")

    monkeypatch.setattr(
        "evalarium.experimental.gabriel.evals.core.execution.batch.run_evaluation",
        boom,
    )
    result = EvaluationRunner.run((_evaluation("bad"),), output_dir=tmp_path)

    assert result.status == "failed"
    assert result.executions[0].failure_reason == "runner boom"


def test_runner_records_a_failed_child(tmp_path: Path) -> None:
    result = EvaluationRunner.run(
        (_evaluation("bad", status="boom"),),
        output_dir=tmp_path,
    )

    assert result.status == "failed"
    assert result.executions[0].failure_reason == "RuntimeError: native failure"


def test_runner_applies_one_local_runtime_per_config(tmp_path: Path) -> None:
    local = tmp_path / "runtime.local.json"
    local.write_text(json.dumps({"knowop": {"host": "h"}}), encoding="utf-8")

    result = EvaluationRunner.run(
        (_evaluation("one"),),
        output_dir=tmp_path / "out",
        local_runtimes=(local,),
    )

    assert result.status == "complete"


def test_runner_rejects_invalid_batches() -> None:
    with pytest.raises(ValueError, match="repetitions must be positive"):
        EvaluationRunner.run((_evaluation("one"),), repetitions=0)
    with pytest.raises(ValueError, match="names must be unique"):
        EvaluationRunner.run((_evaluation("one"), _evaluation("one")))
    with pytest.raises(ValueError, match="local runtimes must match"):
        EvaluationRunner.run((_evaluation("one"),), local_runtimes=(None, None))


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
