from pathlib import Path
from typing import Final

from evalarium.experimental.gabriel.campaigns.catalog.oscillator.campaign import (
    oscillator,
)
from evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments import (
    oscillator as oscillator_evaluation,
    protocol,
    webmainbench,
)
from evalarium.experimental.gabriel.evals.core.execution.launch import (
    stamp_run_identity,
)
from evalarium.experimental.gabriel.shared.prompts import render_prompts


_CWD: Final[Path] = Path(__file__).resolve().parent

ROOT = _CWD.parent


def test_oscillator_campaign_and_wesearch_eval_have_separate_boundaries() -> None:
    campaign = ROOT / "campaigns" / "catalog" / "oscillator"
    evaluation = ROOT / "evals" / "catalog" / "wesearch_example"
    assert (campaign / "campaign.py").is_file()
    assert (campaign / "prompts" / "campaign.md").is_file()
    assert (evaluation / "experiments.py").is_file()
    library_evaluation = webmainbench()
    campaign_evaluation = oscillator_evaluation()
    stamp_run_identity(
        library_evaluation,
        "evalarium.experimental.gabriel.evals.catalog."
        "wesearch_example.experiments.webmainbench",
    )
    stamp_run_identity(
        campaign_evaluation,
        "evalarium.experimental.gabriel.evals.catalog."
        "wesearch_example.experiments.oscillator",
    )
    assert library_evaluation.make().name == "wesearch_example.webmainbench"
    assert campaign_evaluation.make().name == "wesearch_example.oscillator"


def test_wesearch_protocol_declares_the_three_arms() -> None:
    stamped: list[str] = []
    for factory_name, config in zip(
        ("webmainbench", "wcxb", "oscillator"),
        protocol(),
        strict=True,
    ):
        stamp_run_identity(
            config,
            "evalarium.experimental.gabriel.evals.catalog."
            f"wesearch_example.experiments.{factory_name}",
        )
        stamped.append(config.name)
    assert tuple(stamped) == (
        "wesearch_example.webmainbench",
        "wesearch_example.wcxb",
        "wesearch_example.oscillator",
    )


def test_oscillator_campaign_contains_the_native_task_in_its_prompt() -> None:
    campaign = oscillator().make()
    assert campaign.prompt is not None
    rendered, _ = render_prompts(campaign.prompt)
    assert "Oscillator" in rendered


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
