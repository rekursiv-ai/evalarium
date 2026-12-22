"""Evaluation-owned treatment and native integration contracts."""

from __future__ import annotations

from collections.abc import MutableMapping, MutableSequence
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from configgle import Fig, Makeable
from treekle import PlainTree

from evalarium.campaigns.core.config.campaign import PromptProfile
from evalarium.campaigns.core.config.runtime import SagentSettings


if TYPE_CHECKING:
    from collections.abc import Mapping

    from evalarium.evals.core.config.evaluation import ExecutionPlan


class SessionEnvBuilder(Protocol):
    """Returns the session variables an integration adds for a run."""

    def __call__(self, plan: ExecutionPlan, /) -> Mapping[str, str]:
        """Return the variables to add.

        Args:
          plan: The run's plan.

        Returns:
          environment: Each variable's value, by name.

        """
        ...


class PreflightCheck(Protocol):
    """Checks an integration's invariants before a run."""

    def __call__(self, plan: ExecutionPlan, /) -> None:
        """Raise when the run must not start.

        Args:
          plan: The run's plan.

        """
        ...


class IntegrationBinding:
    """Optional native integration attached to one evaluation treatment."""

    class Config(Fig["IntegrationBinding"]):
        name: str = ""
        """Integration identifier (e.g. ``trackinizer.systemone``)."""

        settings: MutableMapping[str, PlainTree] = field(
            default_factory=dict[str, PlainTree],
        )
        """Integration configuration mapping."""

        secret_names: tuple[str, ...] = ()
        """Names of environment secrets required by this integration."""

        session_env_builder: SessionEnvBuilder | None = None
        """Optional callable returning session env vars for an ExecutionPlan."""

        preflight_check: PreflightCheck | None = None
        """Optional callable validating integration invariants before execution."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip():
            raise ValueError(
                "integration name must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.name = config.name
        self.settings = dict(config.settings)
        self.secret_names = config.secret_names
        self.session_env_builder = config.session_env_builder
        self.preflight_check = config.preflight_check


class TreatmentFactor:
    """One domain-owned factor varied by a treatment arm."""

    class Config(Fig["TreatmentFactor"]):
        name: str = ""
        """Stable factor name, such as ``memory_backend`` or ``policy``."""

        value: PlainTree = None
        """Factor value interpreted by the owning campaign or benchmark."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip():
            raise ValueError(
                "treatment factor name must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.name = config.name
        self.value = config.value


class TreatmentSpec:
    """One system variant compared inside an evaluation protocol."""

    class Config(Fig["TreatmentSpec"]):
        name: str = ""
        """Treatment arm identifier (e.g. ``baseline`` or ``systemone``)."""

        description: str = ""
        """Short description of what this treatment changes."""

        target_name: str | None = None
        """Logical target key selected from RuntimeBinding.targets."""

        sagent: Makeable[SagentSettings] | None = None
        """Optional treatment-specific Sagent model/provider binding."""

        prompt: Path | None = None
        """Optional treatment-specific prompt file."""

        prompt_profile: Makeable[PromptProfile] | None = None
        """Optional treatment-specific Configgle PromptProfile."""

        changes: MutableMapping[str, PlainTree] = field(
            default_factory=dict[str, PlainTree],
        )
        """Structured summary of the controlled change."""

        overrides: tuple[str, ...] = ()
        """Typed Configgle ``PATH=VALUE`` overlays applied to the eval config."""

        factors: MutableSequence[Makeable[TreatmentFactor]] = field(
            default_factory=list[Makeable[TreatmentFactor]],
        )
        """Domain-owned factors varied by this treatment arm."""

        integrations: MutableSequence[Makeable[IntegrationBinding]] = field(
            default_factory=list[Makeable[IntegrationBinding]],
        )
        """Integrations enabled for this treatment arm."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip() or not config.description.strip():
            raise ValueError(
                "treatment name and description must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.config = config
        self.name = config.name
        self.description = config.description
        self.target_name = config.target_name
        self.sagent = config.sagent.make() if config.sagent is not None else None
        self.prompt = config.prompt
        self.prompt_profile = (
            config.prompt_profile.make() if config.prompt_profile is not None else None
        )
        self.changes = dict(config.changes)
        self.overrides = config.overrides
        self.factors = tuple(item.make() for item in config.factors)
        factor_names = [factor.name for factor in self.factors]
        if len(factor_names) != len(set(factor_names)):
            raise ValueError(
                "treatment factor names must be unique",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.integrations = tuple(item.make() for item in config.integrations)

    def factor(self, name: str, default: PlainTree = None) -> PlainTree:
        """Return a declared factor value without exposing the config mapping.

        Args:
          name: The factor.
          default: What to return when the treatment does not declare it.

        Returns:
          value: The factor's value, or ``default``.

        """
        return self.factor_values().get(name, default)

    def factor_values(self) -> dict[str, PlainTree]:
        """Return the declared factors as a stable candidate-context mapping.

        Returns:
          factors: Each factor's value, by name, in declaration order.

        """
        return {factor.name: factor.value for factor in self.factors}


__all__ = [
    "IntegrationBinding",
    "PreflightCheck",
    "SessionEnvBuilder",
    "TreatmentFactor",
    "TreatmentSpec",
]
