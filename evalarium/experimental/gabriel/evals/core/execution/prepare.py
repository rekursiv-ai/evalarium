"""Build the PreparedRun handoff from Evaluation to executors."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import hashlib
import os

from evalarium.experimental.gabriel.campaigns.core.adapters.trackinizer.environment import (
    build_trackinizer_adapter,
)
from evalarium.experimental.gabriel.evals.core.execution.contracts import PreparedRun
from evalarium.experimental.gabriel.shared.lib.files import sha256
from evalarium.experimental.gabriel.shared.prompts import load_prompts


if TYPE_CHECKING:
    from collections.abc import Mapping

    from evalarium.experimental.gabriel.campaigns.core.campaign import (
        Campaign,
    )
    from evalarium.experimental.gabriel.evals.core.execution.contracts import (
        ComponentContext,
    )
    from evalarium.experimental.gabriel.shared.prompts import Prompt


def render_evaluation_prompt(
    prompt: Prompt | None,
    campaigns: Mapping[str, Campaign] | None = None,
) -> tuple[str, tuple[str, ...], str | None]:
    """Compose the ordered prompt sources and hash them.

    Campaign prompt blocks render first, then the evaluation prompt. A missing
    file is skipped.

    Args:
      prompt: The evaluation prompt, if one is declared.
      campaigns: Made campaigns whose prompt blocks precede the evaluation.

    Returns:
      rendered: The composed prompt.
      sources: The files it came from.
      digest: Its SHA-256 digest, or ``None`` when empty.

    """
    rendered, sources = load_prompts(
        *(campaign.prompt for campaign in (campaigns or {}).values()),
        prompt,
    )
    if not rendered:
        return "", (), None
    return (
        rendered,
        tuple(str(path) for path in sources),
        hashlib.sha256(rendered.encode()).hexdigest(),
    )


def declared_skill_paths(campaigns: Mapping[str, Campaign]) -> tuple[Path, ...]:
    """Return campaign skill files, deduplicated.

    Args:
      campaigns: Made campaigns whose skills are declared.

    Returns:
      paths: The skill files, in declaration order.

    """
    paths: list[Path] = []
    for campaign in campaigns.values():
        paths.extend(campaign.skills)
    return tuple(dict.fromkeys(paths))


def skill_digests(campaigns: Mapping[str, Campaign]) -> dict[str, str]:
    """Hash the declared skills that exist, without loading them into the prompt.

    Args:
      campaigns: Made campaigns whose skills are declared.

    Returns:
      digests: Each skill's SHA-256 digest, by path.

    """
    return {
        str(path): sha256(path)
        for path in declared_skill_paths(campaigns)
        if path.is_file()
    }


def input_digests(
    inputs: tuple[Path, ...],
    campaigns: Mapping[str, Campaign],
) -> dict[str, str]:
    """Hash readable evaluation provenance files.

    Args:
      inputs: Eval-owned provenance files.
      campaigns: Made campaigns for this run (unused; retained for callers).

    Returns:
      digests: Each readable input's SHA-256 digest, by file name.

    Missing or unreadable paths are omitted. Required-resource enforcement
    belongs to the native runtime that owns that resource, not to this path
    collector.

    """
    del campaigns
    digests: dict[str, str] = {}
    for path in dict.fromkeys(inputs):
        if not path.is_file():
            continue
        try:
            digests[path.name] = sha256(path)
        except OSError:
            continue
    return digests


def prepare_run(
    evaluation: ComponentContext,
    *,
    run_id: str,
    native_revisions: Mapping[str, str] | None = None,
    output_dir: Path | None = None,
) -> PreparedRun:
    """Build the prepared run shared by the Trackinizer lifecycle and the executor.

    Args:
      evaluation: The made evaluation to prepare.
      run_id: The run.
      native_revisions: The resolved local checkouts' revisions.
      output_dir: Directory for this run's outputs.

    Returns:
      prepared_run: The rendered prompt, digests, environments, and limits.

    """
    bind_trackinizer_adapter(evaluation)
    runtime = evaluation.runtime
    rendered_prompt, prompt_sources, prompt_sha256 = render_evaluation_prompt(
        evaluation.prompt,
        evaluation.campaigns,
    )
    try:
        launcher_env = runtime.local_launcher_environment()
    except ValueError:
        launcher_env = dict(runtime.launcher_environment)
    pythonpath = checkout_pythonpath(runtime.repositories)
    if pythonpath:
        existing = launcher_env.get("PYTHONPATH", "")
        launcher_env["PYTHONPATH"] = (
            pythonpath + os.pathsep + existing if existing else pythonpath
        )
    run_output_dir = (
        (output_dir or evaluation.output_dir or Path(".runs"))
        / evaluation.name
        / run_id
    )
    digests = input_digests(evaluation.inputs, evaluation.campaigns)
    prepared_run = PreparedRun(
        campaigns=evaluation.campaigns,
        run_id=run_id,
        output_dir=run_output_dir,
        rendered_prompt=rendered_prompt,
        prompt_sources=prompt_sources,
        prompt_sha256=prompt_sha256,
        skill_sources=tuple(
            str(path) for path in declared_skill_paths(evaluation.campaigns)
        ),
        skill_digests=skill_digests(evaluation.campaigns),
        launcher_env=launcher_env,
        session_env=dict(runtime.knowop.session_environment),
        timeout_seconds=evaluation.budget.session_limit(),
        native_revisions=dict(native_revisions or {}),
        native_repositories=dict(runtime.repositories),
        selected_target=evaluation.target,
        input_digests=digests,
        base_config_sha256=evaluation.base_config_sha256,
        resolved_config_sha256=evaluation.resolved_config_sha256,
        knowop=runtime.knowop,
        budget=evaluation.budget,
        sagent=evaluation.sagent,
        skills=evaluation.skills,
        benchmarks=tuple(evaluation.benchmarks),
    )
    session_env = dict(prepared_run.session_env)
    session_env.update(_session_path_env(run_output_dir, evaluation.session_paths))
    session_env.update(runtime_session_env(prepared_run))
    return replace(prepared_run, session_env=session_env)


def runtime_session_env(prepared_run: PreparedRun) -> dict[str, str]:
    """Return generic session values resolved from the evaluation runtime.

    Args:
      prepared_run: Prepared run whose target is already filled.

    Returns:
      environment: Trax session values.

    """
    env: dict[str, str] = {}
    if prepared_run.selected_target is not None:
        env["TRAX_EXECUTABLE"] = prepared_run.selected_target.trax_invocation()
    priml = prepared_run.native_repositories.get("priml")
    if priml is not None:
        env["PRIML_REPO"] = str(priml)
    wesearch = prepared_run.native_repositories.get("wesearch")
    if wesearch is not None:
        env["WESEARCH_REPO"] = str(wesearch)
    return env


def checkout_pythonpath(repositories: Mapping[str, Path]) -> str:
    """Return the import path for the named Sagent and WeSearch checkouts.

    Args:
      repositories: Local checkouts recorded on the evaluation runtime.

    Returns:
      pythonpath: Repository roots, then those checkouts' virtualenv packages.

    """
    roots: list[str] = []
    packages: list[str] = []
    for owner in ("sagent", "wesearch"):
        repository = repositories.get(owner)
        if repository is None:
            continue
        resolved = repository.expanduser().resolve()
        roots.append(str(resolved))
        packages.extend(_venv_site_packages(resolved))
    return os.pathsep.join([*roots, *packages])


def bind_trackinizer_adapter(evaluation: ComponentContext) -> object | None:
    """Build the Trackinizer adapter for a Sagent evaluation.

    Args:
      evaluation: The made evaluation whose adapter is bound.

    Returns:
      adapter: The bound adapter, or ``None`` when this run starts no Sagent
        session or names no Trackinizer graph.

    """
    if not evaluation.launches_sagent:
        evaluation.trackinizer_adapter = None
        return None
    factory = evaluation.runtime.trackinizer.adapter_factory
    if factory is not None:
        evaluation.trackinizer_adapter = factory.make()
        return evaluation.trackinizer_adapter
    if evaluation.target is None:
        evaluation.trackinizer_adapter = None
        return None
    evaluation.trackinizer_adapter = build_trackinizer_adapter(
        evaluation.runtime.trackinizer,
        evaluation.target,
    )
    return evaluation.trackinizer_adapter


__all__ = [
    "bind_trackinizer_adapter",
    "checkout_pythonpath",
    "declared_skill_paths",
    "input_digests",
    "prepare_run",
    "render_evaluation_prompt",
    "runtime_session_env",
    "skill_digests",
]


def _session_path_env(
    output_dir: Path,
    session_paths: Mapping[str, str],
) -> dict[str, str]:
    """Create declared run directories and return their session values."""
    environment: dict[str, str] = {}
    for name, relative in session_paths.items():
        path = (output_dir / relative).resolve()
        path.mkdir(parents=True, exist_ok=True)
        environment[name] = str(path)
    return environment


def _venv_site_packages(repository: Path) -> list[str]:
    """Return ``repository``'s virtualenv package folders, if it has them."""
    lib = repository / ".venv" / "lib"
    if not lib.is_dir():
        return []
    return [str(site) for site in sorted(lib.glob("python*/site-packages"))]
