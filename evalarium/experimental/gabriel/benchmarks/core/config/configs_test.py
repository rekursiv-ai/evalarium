from __future__ import annotations

from pathlib import Path

import pytest

from evalarium.experimental.gabriel.benchmarks.core.config.configs import (
    CategorySpec,
    PanelSpec,
    RepoSpec,
    SuiteSpec,
    TopicSpec,
    standard_suites,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.providers import (
    ManifestCaseProvider,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.unavailable import (
    UnavailablePanelEvaluator,
    UnavailablePanelExecutor,
)


def _panel(name: str = "p") -> PanelSpec.Config:
    config = PanelSpec.Config()
    config.name = name
    config.objective = "po"
    return config


def _category(name: str = "c", *panels: PanelSpec.Config) -> CategorySpec.Config:
    config = CategorySpec.Config()
    config.name = name
    config.objective = "co"
    config.panels.extend(panels)
    return config


def _topic(name: str = "t", repo: str = "r") -> TopicSpec.Config:
    config = TopicSpec.Config()
    config.name = name
    config.repo = repo
    config.objective = "to"
    return config


@pytest.mark.parametrize(("name", "tier"), [(" ", "smoke"), ("s", " ")])
def test_a_suite_needs_a_name_and_tier(name: str, tier: str) -> None:
    config = SuiteSpec.Config()
    config.name = name
    config.tier = tier

    with pytest.raises(ValueError, match="suite name and tier must not be empty"):
        config.make()


def test_a_suite_keeps_its_fields() -> None:
    config = SuiteSpec.Config()
    config.name = "s"
    config.tier = "smoke"
    config.panels = ("c/p",)
    config.protected = True

    suite = config.make()

    assert (suite.name, suite.tier, suite.panels, suite.protected) == (
        "s",
        "smoke",
        ("c/p",),
        True,
    )


@pytest.mark.parametrize(("name", "objective"), [(" ", "o"), ("p", " ")])
def test_a_panel_needs_a_name_and_objective(name: str, objective: str) -> None:
    config = _panel(name)
    config.objective = objective

    with pytest.raises(ValueError, match="panel name and objective must not be empty"):
        config.make()


def test_a_panel_makes_its_adapters() -> None:
    config = _panel()
    config.manifest = Path("panel.json")
    config.executor = UnavailablePanelExecutor.Config()
    config.evaluator = UnavailablePanelEvaluator.Config()
    config.case_provider = ManifestCaseProvider.Config()
    config.enabled = False

    panel = config.make()

    assert isinstance(panel.executor, UnavailablePanelExecutor)
    assert isinstance(panel.evaluator, UnavailablePanelEvaluator)
    assert isinstance(panel.case_provider, ManifestCaseProvider)
    assert (panel.name, panel.manifest, panel.objective, panel.enabled) == (
        "p",
        Path("panel.json"),
        "po",
        False,
    )


def test_a_panel_without_adapters_has_none() -> None:
    panel = _panel().make()

    assert (panel.executor, panel.evaluator, panel.case_provider) == (None, None, None)
    assert panel.enabled


@pytest.mark.parametrize(("name", "objective"), [(" ", "o"), ("c", " ")])
def test_a_category_needs_a_name_and_objective(name: str, objective: str) -> None:
    config = _category(name)
    config.objective = objective

    with pytest.raises(ValueError, match="category name and objective"):
        config.make()


def test_category_panel_names_are_unique() -> None:
    with pytest.raises(ValueError, match="category panel names must be unique"):
        _category("c", _panel(), _panel()).make()


def test_a_category_makes_its_panels() -> None:
    config = _category("c", _panel("a"), _panel("b"))
    config.manifest = Path("category.json")

    category = config.make()

    assert [panel.name for panel in category.panels] == ["a", "b"]
    assert (category.name, category.objective, category.manifest) == (
        "c",
        "co",
        Path("category.json"),
    )


@pytest.mark.parametrize("field", ["name", "repo", "objective"])
def test_a_topic_needs_a_name_repo_and_objective(field: str) -> None:
    config = _topic()
    setattr(config, field, " ")

    with pytest.raises(ValueError, match="topic name, repo, and objective"):
        config.make()


def test_topic_category_names_are_unique() -> None:
    config = _topic()
    config.categories.extend([_category(), _category()])

    with pytest.raises(ValueError, match="topic category names must be unique"):
        config.make()


def test_a_topic_makes_its_parts() -> None:
    config = _topic()
    config.acquisition = Path("acq.json")
    config.provenance_manifest = Path("prov.json")
    config.categories.append(_category())
    config.suites.extend(standard_suites())

    topic = config.make()

    assert (topic.name, topic.repo, topic.objective) == ("t", "r", "to")
    assert (topic.version, topic.status) == ("0.1", "experimental")
    assert (topic.acquisition, topic.provenance_manifest) == (
        Path("acq.json"),
        Path("prov.json"),
    )
    assert [category.name for category in topic.categories] == ["c"]
    assert [suite.name for suite in topic.suites] == [
        "smoke",
        "development",
        "validation",
        "holdout",
    ]


def test_standard_suites_protect_validation_and_holdout() -> None:
    suites = [config.make() for config in standard_suites()]

    assert [(suite.tier, suite.protected) for suite in suites] == [
        ("smoke", False),
        ("development", False),
        ("validation", True),
        ("holdout", True),
    ]


def test_a_repo_needs_a_name() -> None:
    config = RepoSpec.Config()
    config.name = " "

    with pytest.raises(ValueError, match="repo name must not be empty"):
        config.make()


@pytest.mark.parametrize(
    ("topics", "message"),
    [
        (("t", "t"), "repo topic names must be unique"),
        (("t",), "repo topics must identify their owning repo"),
    ],
)
def test_a_repo_owns_distinct_topics(topics: tuple[str, ...], message: str) -> None:
    config = RepoSpec.Config()
    config.name = "other" if len(topics) == 1 else "r"
    config.topics.extend(_topic(name) for name in topics)

    with pytest.raises(ValueError, match=message):
        config.make()


def test_a_repo_makes_its_topics() -> None:
    config = RepoSpec.Config()
    config.name = "r"
    config.topics.extend([_topic("a"), _topic("b")])

    repo = config.make()

    assert repo.name == "r"
    assert [topic.name for topic in repo.topics] == ["a", "b"]


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
