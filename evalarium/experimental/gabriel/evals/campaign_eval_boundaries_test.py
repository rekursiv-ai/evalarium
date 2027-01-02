from pathlib import Path
from typing import Final

from evalarium.experimental.gabriel.campaigns.catalog.oscillator.campaign import (
    oscillator,
)
from evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments import (
    baseline,
)
from evalarium.experimental.gabriel.evals.core.execution.cli import stamp_run_identity
from evalarium.experimental.gabriel.shared.prompts import load_prompts


_CWD: Final[Path] = Path(__file__).resolve().parent

ROOT = _CWD.parent


def test_oscillator_campaign_and_wesearch_baseline_have_separate_boundaries() -> None:
    campaign = ROOT / "campaigns" / "catalog" / "oscillator"
    evaluation = ROOT / "evals" / "catalog" / "wesearch_example"
    assert (campaign / "campaign.py").is_file()
    assert (campaign / "prompts" / "campaign.md").is_file()
    assert (evaluation / "experiments.py").is_file()
    evaluation = baseline()
    stamp_run_identity(
        evaluation,
        "evalarium.experimental.gabriel.evals.catalog."
        "wesearch_example.experiments.baseline",
    )
    made = evaluation.make()
    assert made.name == "wesearch_example.baseline"
    assert set(made.campaigns) == {"oscillator"}
    assert set(made.benchmarks) == {"webmainbench", "wcxb"}


def test_oscillator_campaign_contains_the_native_task_in_its_prompt() -> None:
    campaign = oscillator().make()
    assert campaign.prompt is not None
    rendered, _ = load_prompts(campaign.prompt)
    assert "Oscillator" in rendered


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
