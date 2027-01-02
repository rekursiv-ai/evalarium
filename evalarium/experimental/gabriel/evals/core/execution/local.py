"""Apply one evaluation's local runtime onto its made runtime objects."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from evalarium.experimental.gabriel.evals.core.execution.executors.knowop import (
    KnowOpExecutor,
)


if TYPE_CHECKING:
    from evalarium.experimental.gabriel.evals.core.evaluation import (
        Evaluation,
    )
    from evalarium.experimental.gabriel.shared.runtime import (
        EvaluationRuntime,
        LocalRuntimeData,
    )


def apply_local_runtime(
    evaluation: Evaluation,
    local: LocalRuntimeData,
) -> None:
    """Fill machine-local settings on each component."""
    for component in evaluation.component_contexts.values():
        _apply_local_runtime(component.runtime, component.executor, local)


# Runs after ``config.make()`` so ``Evaluation.Config`` and its digest stay portable
# across machines.
def _apply_local_runtime(
    runtime: EvaluationRuntime,
    executor: object | None,
    local: LocalRuntimeData,
) -> None:
    """Fill machine-specific paths and pins onto a made evaluation."""
    if local.knowop.host and not runtime.knowop.host:
        runtime.knowop.host = local.knowop.host
    if local.knowop.profile and not runtime.knowop.profile:
        runtime.knowop.profile = local.knowop.profile

    _remember_repository(runtime, "knowop", local.knowop.repository)
    _remember_repository(runtime, "sagent", local.sagent.repository)
    _remember_repository(runtime, "priml", local.priml.repository)
    _remember_repository(runtime, "wesearch", local.wesearch.repository)

    if isinstance(executor, KnowOpExecutor):
        if local.knowop.executable and executor.knowop is None:
            executor.knowop = Path(local.knowop.executable).expanduser().resolve()
        if local.knowop.cwd and executor.cwd is None:
            executor.cwd = Path(local.knowop.cwd).expanduser().resolve()

    graph = runtime.trackinizer.graph
    if graph is None:
        return
    local_target = local.trackinizer.get(graph.name)
    if local_target is None:
        return
    if local_target.revision:
        graph.revision = local_target.revision
    if local_target.repository:
        graph.repository = Path(local_target.repository).expanduser().resolve()
        _remember_repository(runtime, "trackinizer", local_target.repository)
    if local_target.executable:
        executable = str(Path(local_target.executable).expanduser().resolve())
        graph.command = (executable,)
        if not local_target.trax_executable:
            graph.trax_command = (executable,)
    if local_target.trax_executable:
        trax = str(Path(local_target.trax_executable).expanduser().resolve())
        graph.trax_command = (trax,)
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


def _remember_repository(
    runtime: EvaluationRuntime,
    owner: str,
    repository: str,
) -> None:
    """Record one local checkout on the made runtime."""
    if repository:
        runtime.repositories[owner] = Path(repository).expanduser().resolve()


__all__ = ["apply_local_runtime"]
