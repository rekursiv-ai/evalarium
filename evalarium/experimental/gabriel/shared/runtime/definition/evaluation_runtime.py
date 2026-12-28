"""Evaluation launch settings shared by evaluation launchers."""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING

import os

from configgle import Fig

from evalarium.experimental.gabriel.shared.runtime.definition.execution_budget import (
    ExecutionBudget,
)
from evalarium.experimental.gabriel.shared.runtime.definition.knowop_session import (
    KnowOpSession,
)
from evalarium.experimental.gabriel.shared.runtime.definition.sagent_model import (
    SagentModel,
)
from evalarium.experimental.gabriel.shared.runtime.definition.trackinizer import (
    Trackinizer,
)
from evalarium.lib.userdirs import base_dir_variables


if TYPE_CHECKING:
    from pathlib import Path


class EvaluationRuntime:
    """Launch settings bound into one evaluation."""

    class Config(Fig["EvaluationRuntime"]):
        knowop: KnowOpSession.Config = field(default_factory=KnowOpSession.Config)
        """KnowOp placement and session settings."""

        sagent: SagentModel.Config = field(default_factory=SagentModel.Config)
        """Default Sagent provider, model, and effort settings."""

        budget: ExecutionBudget.Config = field(default_factory=ExecutionBudget.Config)
        """Session duration, launcher wait, and Sagent spend cap."""

        trackinizer: Trackinizer.Config = field(default_factory=Trackinizer.Config)
        """Trackinizer graph, restore, export, and local deployment settings."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.knowop = config.knowop.make()
        self.sagent = config.sagent.make()
        self.budget = config.budget.make()
        self.trackinizer = config.trackinizer.make()
        self.repositories: dict[str, Path] = {}
        self.launcher_environment: dict[str, str] = {}
        self.launcher_environment_inherit: tuple[str, ...] = (
            "PATH",
            "USER",
            "LANG",
            "LC_ALL",
        )
        self.launcher_environment_required: tuple[str, ...] = ("HOME", "PATH")

    def local_launcher_environment(self) -> dict[str, str]:
        """Build the explicit environment passed to local launcher processes.

        Returns:
          environment: The inherited and base directory variables as set now,
            overlaid with the explicit launcher variables.

        Raises:
          ValueError: If a required variable is missing or empty.

        """
        env = {
            name: os.environ[name]
            for name in self.launcher_environment_inherit
            if name in os.environ
        }
        env.update(base_dir_variables())
        env.update(self.launcher_environment)
        missing = [
            name
            for name in self.launcher_environment_required
            if name not in env or not env[name]
        ]
        if missing:
            raise ValueError(
                "missing required launcher environment variables: "
                + ", ".join(missing),
            )
        return env


__all__ = ["EvaluationRuntime"]
