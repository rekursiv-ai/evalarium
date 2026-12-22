"""Run a campaign: agents that share environments, a switchboard, and a budget."""

from __future__ import annotations

from contextlib import AsyncExitStack, aclosing
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, override

import asyncio

from configgle import Fig, Makeable, Makes

from evalarium.experimental.community.types import (
    AgentConfig,
    AgentResources,
    Budget,
    Environment,
    ExitCriterion,
    Experiment,
    ExperimentConfig,
    Switchboard,
)


if TYPE_CHECKING:
    from asyncio import Task
    from collections.abc import Mapping

    from evalarium.experimental.community.types import Agent


__all__ = ["Campaign", "DummySwitchboard"]


class DummySwitchboard:
    """A switchboard that connects nobody."""

    class Config(Fig["DummySwitchboard"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def list_peers(self, agent: Agent) -> list[Agent]:
        """Return no agents."""
        del agent
        return []

    def send_message(self, agent: Agent) -> bool:
        """Deliver nothing; return False."""
        del agent
        return False


class Campaign(Experiment):
    """An experiment run by a swarm of agents."""

    class Config(Makes["Campaign"], ExperimentConfig):
        skills: dict[str, Path | str] = field(default_factory=dict[str, Path | str])
        """Skills by the key an agent's config lists."""

        prompts: dict[str, Path | str] = field(default_factory=dict[str, Path | str])
        """Prompts by the key an agent's config lists."""

        environments: dict[str, Makeable[Environment]] = field(
            default_factory=dict[str, Makeable[Environment]],
        )
        """Environments by the key an agent's config gives."""

        switchboard: Makeable[Switchboard] = field(
            default_factory=DummySwitchboard.Config,
        )
        """What carries messages between the agents."""

        agents: dict[str, AgentConfig] = field(default_factory=dict[str, AgentConfig])
        """Agents by name."""

        budget: Makeable[Budget] | None = None
        """What the campaign may use before its agents are cancelled; required."""

        exit_when: list[Makeable[ExitCriterion]] = field(
            default_factory=list[Makeable[ExitCriterion]],
        )
        """Goals; the first to be met ends the campaign early."""

    def __init__(self, config: Config) -> None:
        if not config.agents:
            raise ValueError("Campaign has no agents.")
        if config.budget is None:
            raise ValueError("Campaign has no budget.")
        self.config = config
        self._budget = config.budget
        self._switchboard = config.switchboard.make()
        self._exit_when = [c.make() for c in config.exit_when]

    @override
    def run(self, *args: str) -> None:
        """Run every agent at once, until all finish, a goal is met, or budget ends."""
        del args
        asyncio.run(self._run())

    async def _run(self) -> None:
        """Build the environments, run the agents, then close the environments."""
        async with AsyncExitStack() as stack:
            environments: dict[str, Environment] = {}
            for name, c in self.config.environments.items():
                e = await stack.enter_async_context(aclosing(c.make()))
                e.base_dir = self.config.base_dir
                e.working_dir = self.config.working_dir
                environments[name] = e
            await self._run_agents(environments)

    async def _run_agents(self, environments: Mapping[str, Environment]) -> None:
        """Run the agents until the campaign ends; one failure cancels the rest."""
        budget = self._budget.make()
        async with asyncio.TaskGroup() as group:
            agents: dict[str, Task[None]] = {}
            for name, c in self.config.agents.items():
                resources = AgentResources(
                    skills={s: self.config.skills[s] for s in c.skills},
                    prompts=tuple(self.config.prompts[p] for p in c.prompts),
                    environment=environments[c.environment],
                    switchboard=self._switchboard,
                    budget=budget,
                )
                agents[name] = group.create_task(
                    c.make().run(name, resources=resources),
                )
            exits = [
                group.create_task(budget.exhausted()),
                *(group.create_task(e.wait(agents)) for e in self._exit_when),
            ]
            finished = asyncio.ensure_future(asyncio.wait(agents.values()))
            try:
                await asyncio.wait(
                    [finished, *exits],
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                finished.cancel()
            for task in (*agents.values(), *exits):
                task.cancel()
