"""Configgle definition for one complete evaluation."""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING

import hashlib

from configgle import Fig
from treekle import json_dumps

from evalarium.experimental.gabriel.benchmarks.core.benchmark import Benchmark
from evalarium.experimental.gabriel.campaigns.core.campaign import Campaign
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    BenchmarkSettings,
    ComponentContext,
    ComponentSettings,
)
from evalarium.experimental.gabriel.evals.core.execution.executors.knowop import (
    KnowOpExecutor,
)


if TYPE_CHECKING:
    from pathlib import Path


class Evaluation:
    """Made evaluation definition composed from campaigns and benchmarks."""

    class Config(Fig["Evaluation"]):
        name: str = ""
        """Receipt id. Launch fills it from the factory path when empty."""

        doc: str = ""
        """Factory docstring. Launch fills it when empty."""

        campaigns: dict[str, Campaign.Config] = field(
            default_factory=dict[str, Campaign.Config],
        )
        """Named campaign configs."""

        benchmarks: dict[str, Benchmark.Config] = field(
            default_factory=dict[str, Benchmark.Config],
        )
        """Named independent benchmark configs."""

        campaign_settings: dict[str, ComponentSettings] = field(
            default_factory=dict[str, ComponentSettings],
        )
        """Run settings indexed by campaign key."""

        benchmark_settings: dict[str, BenchmarkSettings] = field(
            default_factory=dict[str, BenchmarkSettings],
        )
        """Run settings indexed by benchmark key."""

    def __init__(
        self,
        config: Config,
        *,
        base_config_sha256: str | None = None,
        output_dir: Path | None = None,
    ) -> None:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        if not config.name.strip():
            raise ValueError("eval name must not be empty")
        # pragma: no mutate end
        if not isinstance(config.benchmarks, dict):  # pyright: ignore[reportUnnecessaryIsInstance] -- Runtime validation for Python factories.
            raise TypeError(
                "benchmarks must be a named mapping",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        for kind, unknown in (
            ("campaign", config.campaign_settings.keys() - config.campaigns.keys()),
            ("benchmark", config.benchmark_settings.keys() - config.benchmarks.keys()),
        ):
            if unknown:
                raise ValueError(
                    f"unknown {kind} settings keys: {', '.join(sorted(unknown))}",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                )
        if not config.campaigns and not config.benchmarks:
            raise ValueError(
                "eval must compose at least one campaign or benchmark",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )

        self.base_config_sha256 = base_config_sha256 or _config_digest(config)
        self.config = config
        self.resolved_config_sha256 = _config_digest(config)
        self.name = config.name
        self.doc = config.doc
        self.output_dir = output_dir
        self.campaigns = {
            key: campaign.make() for key, campaign in config.campaigns.items()
        }
        self.benchmarks = {
            key: benchmark.make() for key, benchmark in config.benchmarks.items()
        }
        self.component_contexts: dict[tuple[str, str], ComponentContext] = {}
        duplicate_names = self.campaigns.keys() & self.benchmarks.keys()
        for name, campaign in self.campaigns.items():
            key = f"campaign:{name}" if name in duplicate_names else name
            settings = config.campaign_settings.get(name) or ComponentSettings()
            self.component_contexts["campaign", name] = self._component_context(
                key,
                campaign,
                settings,
            )
        for name, benchmark in self.benchmarks.items():
            key = f"benchmark:{name}" if name in duplicate_names else name
            benchmark_settings = (
                config.benchmark_settings.get(name) or BenchmarkSettings()
            )
            self.component_contexts["benchmark", name] = self._component_context(
                key,
                benchmark,
                benchmark_settings,
            )

    def _component_context(
        self,
        name: str,
        component: Campaign | Benchmark,
        settings: ComponentSettings,
    ) -> ComponentContext:
        """Build the runtime for one definition and its evaluation settings."""
        session = settings.session
        if session is None and isinstance(component, Campaign):
            session = KnowOpExecutor.Config()
        benchmark_executor = (
            settings.executor if isinstance(settings, BenchmarkSettings) else None
        )
        return ComponentContext(
            name=f"{self.name}.{name}",
            campaigns={name: component} if isinstance(component, Campaign) else {},
            benchmarks=(component,) if isinstance(component, Benchmark) else (),
            runtime=settings.runtime.make(),
            executor=session.make() if session is not None else None,
            benchmark_executor=benchmark_executor.make()
            if benchmark_executor is not None
            else None,
            collector=settings.collector.make()
            if settings.collector is not None
            else None,
            prompt=settings.prompt.make() if settings.prompt is not None else None,
            inputs=settings.inputs,
            skills=settings.session_skills,
            session_paths=dict(settings.session_paths),
            output_dir=self.output_dir,
            base_config_sha256=self.base_config_sha256,
            resolved_config_sha256=self.resolved_config_sha256,
        )

    @property
    def launches_sagent(self) -> bool:
        """Return whether this evaluation starts a Sagent session."""
        return any(child.launches_sagent for child in self.component_contexts.values())


__all__ = ["Evaluation"]


def _config_digest(config: Evaluation.Config) -> str:
    """Return the deterministic digest of an evaluation definition."""
    encoded = json_dumps(
        config,
        target=Evaluation.Config,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode()).hexdigest()
