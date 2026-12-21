"""Configgle composition contracts for reusable benchmark programs.

Configgle owns the parts of a benchmark that may be composed or varied between
runs: repo/topic/category/panel ownership, suite selection, and injectable
execution components. The panel's factual material (cases, splits, provenance,
and source locks) remains plain data and is loaded separately with Treekle's
safe typed readers.
"""

from __future__ import annotations

from collections.abc import MutableSequence
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from configgle import Fig, Makeable

from evalarium.benchmarks.core.execution.contracts import (
    BenchmarkBatchEvaluator,
    BenchmarkBatchExecutor,
    BenchmarkCaseProvider,
)


if TYPE_CHECKING:
    from evalarium.benchmarks.core.definitions.benchmark import (
        BenchmarkCase,
        PanelDefinition,
    )
    from evalarium.benchmarks.core.execution.contracts import (
        BenchmarkExecutionResult,
        CaseEvaluationResult,
    )


@runtime_checkable
class PanelExecutorProtocol(Protocol):
    """Execute one declared panel case for a candidate system."""

    def execute(
        self,
        *,
        panel: PanelDefinition,
        case: BenchmarkCase,
        candidate: dict[str, object],
        runtime: dict[str, object],
    ) -> BenchmarkExecutionResult:
        """Execute one declared panel case."""
        ...

    def execute_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        candidate: dict[str, object],
        runtime: dict[str, object],
    ) -> BenchmarkExecutionResult:
        """Optionally execute a stateful native panel as one batch."""
        ...


@runtime_checkable
class PanelEvaluatorProtocol(Protocol):
    """Evaluate one raw panel execution result."""

    def evaluate(
        self,
        *,
        panel: PanelDefinition,
        case: BenchmarkCase,
        execution: BenchmarkExecutionResult,
    ) -> CaseEvaluationResult:
        """Evaluate one raw panel execution result."""
        ...

    def evaluate_panel(
        self,
        *,
        panel: PanelDefinition,
        cases: tuple[BenchmarkCase, ...],
        execution: BenchmarkExecutionResult,
    ) -> MutableSequence[CaseEvaluationResult]:
        """Optionally score a stateful native panel as one batch."""
        ...


PanelExecutorBinding = PanelExecutorProtocol | BenchmarkBatchExecutor
PanelEvaluatorBinding = PanelEvaluatorProtocol | BenchmarkBatchEvaluator


class SuiteSpec:
    """One named suite tier used to select benchmark work."""

    class Config(Fig["SuiteSpec"]):
        name: str = ""
        """Unique suite name, such as smoke or holdout."""

        tier: str = ""
        """Split or resource tier selected by this suite."""

        panels: tuple[str, ...] = ()
        """Qualified panel identities included by this suite; empty means all."""

        protected: bool = False
        """Whether this suite is protected from tuning."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip() or not config.tier.strip():
            raise ValueError("suite name and tier must not be empty")
        self.name = config.name
        self.tier = config.tier
        self.panels = config.panels
        self.protected = config.protected


class PanelSpec:
    """Configurable execution binding for one research-substrate panel."""

    class Config(Fig["PanelSpec"]):
        name: str = ""
        """Stable panel identifier within its category."""

        manifest: Path | None = None
        """Plain panel manifest containing factual substrate metadata."""

        objective: str = ""
        """Capability question measured by this panel."""

        executor: Makeable[PanelExecutorBinding] | None = None
        """Injected case-level or native batch executor."""

        evaluator: Makeable[PanelEvaluatorBinding] | None = None
        """Injected case-level or native batch evaluator."""

        case_provider: Makeable[BenchmarkCaseProvider] | None = None
        """Lazy source-backed case materializer for this panel."""

        enabled: bool = True
        """Whether this panel participates in the composed benchmark."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip() or not config.objective.strip():
            raise ValueError("panel name and objective must not be empty")
        self.name = config.name
        self.manifest = config.manifest
        self.objective = config.objective
        self.executor = config.executor.make() if config.executor is not None else None
        self.evaluator = (
            config.evaluator.make() if config.evaluator is not None else None
        )
        self.case_provider = (
            config.case_provider.make() if config.case_provider is not None else None
        )
        self.enabled = config.enabled


class CategorySpec:
    """Capability category composed from reusable panel configurations."""

    class Config(Fig["CategorySpec"]):
        name: str = ""
        """Stable category identifier within its topic."""

        objective: str = ""
        """Capability question shared by this category's panels."""

        manifest: Path | None = None
        """Plain category manifest containing panel facts and provenance refs."""

        panels: MutableSequence[Makeable[PanelSpec]] = field(default_factory=list)
        """Panel configurations owned by this category."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip() or not config.objective.strip():
            raise ValueError("category name and objective must not be empty")
        self.name = config.name
        self.objective = config.objective
        self.manifest = config.manifest
        self.panels = tuple(item.make() for item in config.panels)
        panel_names = [panel.name for panel in self.panels]
        if len(panel_names) != len(set(panel_names)):
            raise ValueError("category panel names must be unique")


class TopicSpec:
    """Holistic measurement topic owned by one Rekursiv repository."""

    class Config(Fig["TopicSpec"]):
        name: str = ""
        """Stable topic identifier within the owning repo."""

        repo: str = ""
        """Owning Rekursiv repository identifier."""

        objective: str = ""
        """Holistic capability question measured by this topic."""

        version: str = "0.1"
        """Version of the topic composition contract."""

        status: str = "experimental"
        """Lifecycle status of the topic."""

        acquisition: Path | None = None
        """Plain acquisition manifest for the topic's external inputs."""

        provenance_manifest: Path | None = None
        """Plain provenance manifest for the topic's source lineage."""

        categories: MutableSequence[Makeable[CategorySpec]] = field(
            default_factory=list,
        )
        """Capability categories composed by this topic."""

        suites: MutableSequence[Makeable[SuiteSpec]] = field(default_factory=list)
        """Suite tiers selecting work across this topic's panels."""

    def __init__(self, config: Config) -> None:
        if (
            not config.name.strip()
            or not config.repo.strip()
            or not config.objective.strip()
        ):
            raise ValueError("topic name, repo, and objective must not be empty")
        self.config = config
        self.name = config.name
        self.repo = config.repo
        self.objective = config.objective
        self.version = config.version
        self.status = config.status
        self.acquisition = config.acquisition
        self.provenance_manifest = config.provenance_manifest
        self.categories = tuple(item.make() for item in config.categories)
        category_names = [category.name for category in self.categories]
        if len(category_names) != len(set(category_names)):
            raise ValueError("topic category names must be unique")
        self.suites = tuple(item.make() for item in config.suites)


class RepoSpec:
    """Top-level owner composed from one or more benchmark topics."""

    class Config(Fig["RepoSpec"]):
        name: str = ""
        """Stable Rekursiv repository identifier."""

        topics: MutableSequence[Makeable[TopicSpec]] = field(default_factory=list)
        """Holistic measurement topics owned by this repository."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip():
            raise ValueError("repo name must not be empty")
        self.name = config.name
        self.topics = tuple(item.make() for item in config.topics)
        topic_names = [topic.name for topic in self.topics]
        if len(topic_names) != len(set(topic_names)):
            raise ValueError("repo topic names must be unique")
        if any(topic.repo != self.name for topic in self.topics):
            raise ValueError("repo topics must identify their owning repo")


# TopicSpec is the benchmark-level composition object. This alias keeps the
# public factory name concise while RepoSpec models the ownership level above it.
BenchmarkSpec = TopicSpec


def standard_suites() -> list[Makeable[SuiteSpec]]:
    """Return the standard smoke/development/validation/holdout tiers."""
    suites: list[Makeable[SuiteSpec]] = []
    for name, protected in (
        ("smoke", False),
        ("development", False),
        ("validation", True),
        ("holdout", True),
    ):
        suite = SuiteSpec.Config()
        suite.name = name
        suite.tier = name
        suite.protected = protected
        suites.append(suite)
    return suites


__all__ = [
    "BenchmarkSpec",
    "CategorySpec",
    "PanelEvaluatorProtocol",
    "PanelExecutorProtocol",
    "PanelSpec",
    "RepoSpec",
    "SuiteSpec",
    "TopicSpec",
    "standard_suites",
]
