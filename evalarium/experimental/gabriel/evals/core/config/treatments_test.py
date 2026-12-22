from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from evalarium.experimental.gabriel.campaigns.core.config.campaign import (
    PromptBlock,
    PromptProfile,
)
from evalarium.experimental.gabriel.campaigns.core.config.runtime import SagentSettings
from evalarium.experimental.gabriel.evals.core.config.treatments import (
    IntegrationBinding,
    TreatmentFactor,
    TreatmentSpec,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from evalarium.experimental.gabriel.evals.core.config.plan import ExecutionPlan


def _environment(plan: ExecutionPlan) -> Mapping[str, str]:
    return {"RUN": plan.run_id}


def _check(plan: ExecutionPlan) -> None:
    del plan


def test_an_integration_needs_a_name() -> None:
    with pytest.raises(ValueError, match="integration name must not be empty"):
        IntegrationBinding.Config().make()


def test_an_integration_keeps_its_hooks() -> None:
    config = IntegrationBinding.Config()
    config.name = "trackinizer"
    config.settings["k"] = 1
    config.secret_names = ("TOKEN",)
    config.session_env_builder = _environment
    config.preflight_check = _check

    integration = config.make()

    assert (integration.name, integration.settings, integration.secret_names) == (
        "trackinizer",
        {"k": 1},
        ("TOKEN",),
    )
    assert integration.session_env_builder is _environment
    assert integration.preflight_check is _check


def test_a_factor_needs_a_name() -> None:
    with pytest.raises(ValueError, match="factor name must not be empty"):
        TreatmentFactor.Config().make()


def _factor(name: str, value: str) -> TreatmentFactor.Config:
    config = TreatmentFactor.Config()
    config.name = name
    config.value = value
    return config


def _treatment() -> TreatmentSpec.Config:
    config = TreatmentSpec.Config()
    config.name = "candidate"
    config.description = "Candidate backend."
    return config


@pytest.mark.parametrize("field", ["name", "description"])
def test_a_treatment_needs_a_name_and_description(field: str) -> None:
    config = _treatment()
    setattr(config, field, " ")

    with pytest.raises(ValueError, match="name and description must not be empty"):
        config.make()


def test_factor_names_are_unique() -> None:
    config = _treatment()
    config.factors.extend([_factor("a", "1"), _factor("a", "2")])

    with pytest.raises(ValueError, match="factor names must be unique"):
        config.make()


def test_a_treatment_makes_its_parts() -> None:
    config = _treatment()
    config.factors.extend([_factor("backend", "candidate"), _factor("b", "2")])
    config.sagent = SagentSettings.Config()
    config.sagent.model = "m"
    profile = PromptProfile.Config()
    block = PromptBlock.Config()
    block.id = "b"
    block.path = Path("b.md")
    profile.blocks.append(block)
    config.prompt_profile = profile
    config.prompt = Path("p.md")
    config.target_name = "t"
    config.changes["x"] = 1
    config.overrides = ("a=1",)
    integration = IntegrationBinding.Config()
    integration.name = "i"
    config.integrations.append(integration)

    treatment = config.make()

    assert (treatment.name, treatment.description) == (
        "candidate",
        "Candidate backend.",
    )
    assert treatment.config.prompt == Path("p.md")
    assert treatment.factor("backend") == "candidate"
    assert treatment.factor("missing", "default") == "default"
    assert treatment.factor_values() == {"backend": "candidate", "b": "2"}
    assert treatment.sagent is not None
    assert treatment.sagent.model == "m"
    assert treatment.prompt_profile is not None
    assert treatment.prompt_profile.sources == (Path("b.md"),)
    assert (treatment.prompt, treatment.target_name) == (Path("p.md"), "t")
    assert (treatment.changes, treatment.overrides) == ({"x": 1}, ("a=1",))
    assert [item.name for item in treatment.integrations] == ["i"]


def test_a_bare_treatment_has_no_optional_parts() -> None:
    treatment = _treatment().make()

    assert (treatment.sagent, treatment.prompt_profile) == (None, None)
    assert treatment.factor_values() == {}


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
