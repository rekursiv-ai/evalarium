from __future__ import annotations

from dataclasses import field
from pathlib import Path
from subprocess import CompletedProcess
from typing import TYPE_CHECKING, Literal

import asyncio

from configgle import Fig, Makes
from httpx import Client, MockTransport, Response

import pytest

from evalarium.experimental.community.campaign import Campaign, DummySwitchboard
from evalarium.experimental.community.types import AgentConfig, AgentResources


if TYPE_CHECKING:
    from asyncio import Task
    from collections.abc import Mapping, Sequence

    from evalarium.experimental.community.types import Shell


class _Recorder:
    """What the fakes saw, in order."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.resources: dict[str, AgentResources] = {}


class _Shell:
    def run(self, args: Sequence[str]) -> CompletedProcess[str]:
        return CompletedProcess(args, returncode=0)


class _Environment:
    class Config(Fig["_Environment"]):
        recorder: _Recorder = field(default_factory=_Recorder)

    def __init__(self, config: Config) -> None:
        self._recorder = config.recorder
        self.base_dir: Path | str | None = None
        self.working_dir: Path | str = ""
        self.shell: Shell = _Shell()
        self.network = Client(
            transport=MockTransport(lambda _: Response(200)),
            trust_env=False,
        )

    async def aclose(self) -> None:
        self.network.close()
        self._recorder.events.append("closed")


class _Agent:
    class Config(Makes["_Agent"], AgentConfig):
        recorder: _Recorder = field(default_factory=_Recorder)
        then: Literal["finish", "fail", "wait"] = "finish"

    def __init__(self, config: Config) -> None:
        self._recorder = config.recorder
        self._then = config.then

    async def run(self, name: str, *, resources: AgentResources) -> None:
        self._recorder.events.append(f"{name} started")
        self._recorder.resources[name] = resources
        resources.budget.charge(1.0, unit="calls", agent=name)
        try:
            # One pass is too few: a campaign that stops waiting early would go unseen.
            for _ in range(5):
                await asyncio.sleep(0)
            if self._then == "wait":
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            self._recorder.events.append(f"{name} cancelled")
            raise
        if self._then == "fail":
            raise RuntimeError(name)
        self._recorder.events.append(f"{name} finished")

    async def send(self, message: str) -> str:
        return message


class _Calls:
    """A budget of calls."""

    class Config(Fig["_Calls"]):
        limit: float = 100.0

    def __init__(self, config: Config) -> None:
        self._left = config.limit
        self._used = asyncio.Event()

    def charge(self, amount: float, *, unit: str, agent: str) -> None:
        del unit, agent
        self._left -= amount
        if self._left <= 0:
            self._used.set()

    async def exhausted(self) -> None:
        await self._used.wait()


class _LeadFinished:
    """A goal met when the agent named ``lead`` finishes."""

    class Config(Fig["_LeadFinished"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    async def wait(self, agents: Mapping[str, Task[None]]) -> None:
        await asyncio.wait([agents["lead"]])


def _config(
    recorder: _Recorder,
    **agents: Literal["finish", "fail", "wait"],
) -> Campaign.Config:
    """Return a campaign of ``agents``, each doing as its value says, in one box."""
    cfg = Campaign.Config()
    cfg.budget = _Calls.Config()
    cfg.environments["box"] = _Environment.Config(recorder=recorder)
    for name, then in agents.items():
        cfg.agents[name] = _Agent.Config(
            recorder=recorder,
            then=then,
            environment="box",
        )
    return cfg


def test_agents_get_what_their_keys_name():
    recorder = _Recorder()
    cfg = _config(recorder, a="finish")
    cfg.skills = {"s": "text", "unused": "x"}
    cfg.prompts = {"p": Path("p.md"), "unused": "x"}
    cfg.agents["a"].skills = ("s",)
    cfg.agents["a"].prompts = ("p",)

    cfg.make().run()

    assert recorder.resources["a"].skills == {"s": "text"}
    assert recorder.resources["a"].prompts == (Path("p.md"),)


def test_agents_run_together_and_share_one_environment():
    recorder = _Recorder()
    cfg = _config(recorder, a="finish", b="finish")
    cfg.base_dir = "/base"
    cfg.working_dir = "/work"

    cfg.make().run()

    assert recorder.events == [
        "a started",
        "b started",
        "a finished",
        "b finished",
        "closed",
    ]
    environment = recorder.resources["a"].environment
    assert environment is recorder.resources["b"].environment
    assert (environment.base_dir, environment.working_dir) == ("/base", "/work")


def test_spent_budget_cancels_the_agents():
    recorder = _Recorder()
    cfg = _config(recorder, a="wait", b="wait")
    cfg.budget = _Calls.Config(limit=2.0)

    cfg.make().run()

    assert recorder.events[2:] == ["a cancelled", "b cancelled", "closed"]


def test_each_run_starts_with_a_fresh_budget():
    recorder = _Recorder()
    campaign = _config(recorder, a="finish").make()

    campaign.run()
    first = recorder.resources["a"].budget
    campaign.run()

    assert recorder.resources["a"].budget is not first
    assert recorder.events == ["a started", "a finished", "closed"] * 2


def test_met_goal_cancels_the_other_agents():
    recorder = _Recorder()
    cfg = _config(recorder, lead="finish", b="wait")
    cfg.exit_when = [_LeadFinished.Config()]

    cfg.make().run()

    assert recorder.events[2:] == ["lead finished", "b cancelled", "closed"]


def test_failed_agent_cancels_the_rest_and_raises():
    recorder = _Recorder()
    campaign = _config(recorder, a="fail", b="wait").make()

    with pytest.RaisesGroup(pytest.RaisesExc(RuntimeError, match="a")):
        campaign.run()

    assert recorder.events[2:] == ["b cancelled", "closed"]


def test_campaign_without_agents_is_refused():
    cfg = _config(_Recorder())

    with pytest.raises(ValueError, match="no agents"):
        cfg.make()


def test_campaign_without_a_budget_is_refused():
    cfg = _config(_Recorder(), a="finish")
    cfg.budget = None

    with pytest.raises(ValueError, match="no budget"):
        cfg.make()


def test_default_switchboard_connects_nobody():
    recorder = _Recorder()
    _config(recorder, a="finish").make().run()
    switchboard = recorder.resources["a"].switchboard
    agent = _Agent.Config().make()

    assert isinstance(switchboard, DummySwitchboard)
    assert switchboard.list_peers(agent) == []
    assert not switchboard.send_message(agent)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
