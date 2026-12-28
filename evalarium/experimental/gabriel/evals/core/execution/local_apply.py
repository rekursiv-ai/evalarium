"""Apply one evaluation's local runtime onto its config and made runtime."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from evalarium.experimental.gabriel.campaigns.core.execution.executor import (
    KnowOpExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.benchmark import (
    BenchmarkRunExecutor,
)
from evalarium.experimental.gabriel.shared.runtime import (
    EvaluationRuntime,
    TrackinizerGraph,
)


if TYPE_CHECKING:
    from evalarium.experimental.gabriel.evals.core.definition.evaluation import (
        Evaluation,
    )
    from evalarium.experimental.gabriel.shared.runtime import LocalRuntimeData


def apply_local_runtime(config: Evaluation.Config, local: LocalRuntimeData) -> None:
    """Apply portable local pins onto the evaluation Config tree.

    Args:
      config: The evaluation Config to overlay.
      local: The loaded local runtime values.

    """
    runtime = config.runtime
    knowop = runtime.knowop
    if local.knowop.profile and not knowop.profile:
        knowop.profile = local.knowop.profile

    graph = runtime.trackinizer.graph
    if isinstance(graph, TrackinizerGraph.Config):
        local_target = local.trackinizer.get(graph.name)
        if local_target is not None and local_target.revision:
            graph.revision = local_target.revision
    _apply_local_values(config, local)
    if (
        local.knowop.executable
        and isinstance(config.executor, KnowOpExecutor.Config)
        and config.executor.knowop is None
    ):
        config.executor.knowop = Path(local.knowop.executable).expanduser().resolve()


def apply_local_machine_paths(evaluation: Evaluation, local: LocalRuntimeData) -> None:
    """Fill machine paths onto a made evaluation runtime.

    Args:
      evaluation: The made evaluation whose runtime receives machine paths.
      local: The loaded local runtime values.

    """
    runtime = evaluation.runtime
    if local.knowop.host and not runtime.knowop.host:
        runtime.knowop.host = local.knowop.host
    if local.knowop.profile and not runtime.knowop.profile:
        runtime.knowop.profile = local.knowop.profile

    _remember_repository(runtime, "knowop", local.knowop.repository)
    _remember_repository(runtime, "sagent", local.sagent.repository)
    _remember_repository(runtime, "priml", local.priml.repository)
    _remember_repository(runtime, "wesearch", local.wesearch.repository)

    graph = runtime.trackinizer.graph
    if graph is not None:
        local_target = local.trackinizer.get(graph.name)
        if local_target is not None:
            if local_target.repository:
                graph.repository = Path(local_target.repository).expanduser().resolve()
                _remember_repository(runtime, "trackinizer", local_target.repository)
            if local_target.executable:
                executable = str(Path(local_target.executable).expanduser().resolve())
                graph.command = (executable,)
                graph.trax_command = (executable,)
            if local_target.home:
                graph.home = Path(local_target.home).expanduser().resolve()
            if local_target.service_key_dir:
                graph.service_key_dir = (
                    Path(local_target.service_key_dir).expanduser().resolve()
                )
            if local_target.url and not graph.url:
                graph.url = local_target.url
                deployment = runtime.trackinizer.deployment
                if not deployment.url:
                    deployment.url = local_target.url
    values = {key.lower(): value for key, value in local.values.items()}
    trax = values.get("trax")
    if trax is not None and trax and graph is not None:
        graph.trax_command = (trax,)
    service_key_dir = values.get("service_key_dir")
    if (
        service_key_dir is not None
        and service_key_dir
        and graph is not None
        and graph.service_key_dir is None
    ):
        graph.service_key_dir = Path(service_key_dir).expanduser().resolve()


def _remember_repository(
    runtime: EvaluationRuntime,
    owner: str,
    repository: str,
) -> None:
    """Record one local checkout on the made runtime."""
    if repository:
        runtime.repositories[owner] = Path(repository).expanduser().resolve()


def _apply_local_values(config: Evaluation.Config, local: LocalRuntimeData) -> None:
    """Move remaining local scalar keys onto their typed owners."""
    values = {key.lower(): value for key, value in local.values.items()}
    runtime = config.runtime
    if "time_limit" in values and runtime.budget.time_limit is None:
        runtime.budget.time_limit = values["time_limit"]
    if "timeout_seconds" in values and runtime.budget.timeout_seconds is None:
        runtime.budget.timeout_seconds = values["timeout_seconds"]
    executor = config.executor
    if isinstance(executor, KnowOpExecutor.Config):
        knowop = values.get("knowop")
        if knowop is not None and knowop and executor.knowop is None:
            executor.knowop = Path(knowop).expanduser()
        cwd = values.get("launcher_cwd") or values.get("cwd")
        if cwd is not None and cwd and executor.cwd is None:
            executor.cwd = Path(cwd).expanduser()
        result_path = values.get("result_path")
        if result_path is not None and result_path and executor.result_path is None:
            executor.result_path = Path(result_path).expanduser()
        submit_only = values.get("submit_only")
        if submit_only is not None and submit_only.strip().lower() in {
            "1",
            "true",
            "yes",
        }:
            executor.submit_only = True
    if isinstance(executor, BenchmarkRunExecutor.Config):
        mode = values.get("mode")
        if mode is not None and mode and "mode" not in executor.runtime:
            executor.runtime["mode"] = mode


__all__ = ["apply_local_machine_paths", "apply_local_runtime"]
