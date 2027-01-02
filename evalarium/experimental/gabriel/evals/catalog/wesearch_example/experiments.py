"""WeSearch baseline with independent benchmarks and campaign execution."""

from __future__ import annotations

from pathlib import Path
from typing import Final

from evalarium.experimental.gabriel.benchmarks.catalog.wesearch.configs import (
    agentic_research,
    web_knowledge_access,
)
from evalarium.experimental.gabriel.campaigns.catalog.oscillator.campaign import (
    oscillator as oscillator_campaign,
)
from evalarium.experimental.gabriel.evals.core import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    BenchmarkSettings,
    ComponentSettings,
)
from evalarium.experimental.gabriel.evals.core.execution.executors.knowop import (
    KnowOpExecutor,
)
from evalarium.experimental.gabriel.shared.prompts import Prompt
from evalarium.experimental.gabriel.shared.runtime import TrackinizerGraph


_CWD: Final[Path] = Path(__file__).resolve().parent
_BLOCKS: Final[Path] = _CWD.parents[2] / "shared" / "prompts" / "blocks"
_QUESTIONS_PATH: Final[Path] = _CWD / "inputs" / "questions.json"


def baseline() -> Evaluation.Config:
    """Run the independent WeSearch benchmarks and Oscillator campaign."""
    evaluation = Evaluation.Config()
    evaluation.name = "wesearch_example.baseline"
    evaluation.campaigns = {"oscillator": oscillator_campaign()}
    evaluation.benchmarks = {
        "webmainbench": web_knowledge_access(),
        "wcxb": agentic_research(),
    }

    oscillator = evaluation.campaign_settings["oscillator"] = ComponentSettings()
    runtime = oscillator.runtime
    runtime.budget.max_duration_seconds = 480
    runtime.sagent.model_provider = "openai-sub"
    runtime.sagent.model = "luna-6.0"
    runtime.sagent.effort = "medium"
    trackinizer = runtime.trackinizer
    trackinizer.graph = TrackinizerGraph.Config(name="oscillator")
    trackinizer.final_export = True

    prompt = oscillator.prompt = Prompt.Config()
    prompt.blocks["topology"] = _BLOCKS / "topologies" / "recursive_swarm.md"
    prompt.blocks["policy"] = _BLOCKS / "policies" / "execution_coordination.md"
    prompt.blocks["deadline"] = _BLOCKS / "policies" / "deadline.md"
    prompt.blocks["evaluation"] = _CWD / "prompts" / "oscillator.md"
    oscillator.session_skills = (
        "trax",
        "trax-issue",
        "trax-experiment",
        "trax-belief",
        "trax-codechange",
        "trax-websearch",
        "trax-webresult",
        "trax-paper",
        "priml",
        "configgle",
        "knowop-run",
    )

    wcxb = evaluation.benchmark_settings["wcxb"] = BenchmarkSettings()
    wcxb.session = KnowOpExecutor.Config()
    runtime = wcxb.runtime
    runtime.budget.max_duration_seconds = 360
    runtime.sagent.model_provider = "openai-sub"
    runtime.sagent.model = "luna-6.0"
    runtime.sagent.effort = "low"
    runtime.knowop.session_environment["WESEARCH_QUESTIONS_PATH"] = str(_QUESTIONS_PATH)
    prompt = wcxb.prompt = Prompt.Config()
    prompt.blocks["wcxb"] = _CWD / "prompts" / "wcxb.md"
    wcxb.inputs = (_QUESTIONS_PATH,)
    wcxb.session_skills = ("knowop-run",)
    wcxb.session_paths["WESEARCH_RESULT_DIR"] = "wcxb-pages"
    return evaluation


__all__ = ["baseline"]
