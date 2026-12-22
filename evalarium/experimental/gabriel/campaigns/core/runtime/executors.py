"""Configgle-native executor wrappers over the real PriML, KnowOp, and Trackinizer adapters.

These classes contain zero reimplemented native logic: they translate a
prepared ``ExecutionPlan`` (built once by ``Evaluation``) directly into the
existing native adapter calls (``campaigns.core.adapters.{priml,knowop,trackinizer}``,
``campaigns.core.runtime.execution``, and ``campaigns.core.runtime.preflight``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import sys

from configgle import Fig
from treekle import PlainTree, json_loads

from evalarium.experimental.gabriel.campaigns.core.adapters.knowop import (
    KnowOpHostConnection,
    KnowOpRunSpec,
    run_knowop,
)
from evalarium.experimental.gabriel.campaigns.core.adapters.priml import (
    NativeExperimentRef,
    NativeRunArtifacts,
    validate_native_factory,
)
from evalarium.experimental.gabriel.campaigns.core.adapters.trackinizer import (
    TrackinizerLifecycleAdapter,
)
from evalarium.experimental.gabriel.campaigns.core.evidence.references import (
    FactoryReference,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.execution import (
    NativeRunOptions,
    run_native,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.native_runtime import (
    require_capabilities,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.preflight import (
    validate_knowop_topology,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.results import (
    ExecutionResult,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from evalarium.experimental.gabriel.campaigns.core.config.campaign import Campaign
    from evalarium.experimental.gabriel.campaigns.core.config.runtime import (
        TrackinizerTarget,
    )
    from evalarium.experimental.gabriel.evals.core import Evaluation, ExecutionPlan


def build_trackinizer_lifecycle(
    target: TrackinizerTarget,
) -> TrackinizerLifecycleAdapter:
    """Build the native TrackinizerLifecycleAdapter from a Configgle target."""
    return TrackinizerLifecycleAdapter(
        target=target,
        initial_export=target.config.initial_export,
        final_export=target.config.final_export,
    )


class PriMLNativeExecutor:
    """Execute an Evaluation's PriML substrate factory via PriML's CLI."""

    class Config(Fig["PriMLNativeExecutor"]):
        python: Path | None = None
        """Python interpreter running PriML (None = current sys.executable)."""

        priml_source: Path | None = None
        """Optional local PriML source checkout."""

        overrides: tuple[str, ...] = ()
        """Native PriML Configgle overrides forwarded as --override KEY=VALUE."""

        timeout_seconds: float | None = None
        """Optional per-run timeout bounded by eval_run.budget (default 300s)."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.python = config.python or Path(sys.executable)
        self.priml_source = config.priml_source
        self.overrides = config.overrides
        self.timeout_seconds = config.timeout_seconds

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        """Run the campaign's PriML factory through PriML's launcher.

        Args:
          eval_run: The evaluation; its campaign names the factory.
          run_id: The run.
          plan: The prepared plan; prepared here when not given.

        Returns:
          result: The run's artifacts and metrics, or why it failed.

        Raises:
          ValueError: If the evaluation has no campaign.

        """
        if eval_run.campaign is None:
            # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
            raise ValueError("PriML execution requires an eval campaign")
            # pragma: no mutate end
        resolved_plan = plan or eval_run.prepare_plan(run_id=run_id)
        output_dir = resolved_plan.output_dir
        raw_source = self.priml_source or eval_run.runtime.values.get("priml_source")
        priml_source = Path(raw_source) if raw_source is not None else None
        experiment = NativeExperimentRef(
            factory=FactoryReference(
                owner=eval_run.campaign.substrate_owner,
                name=eval_run.campaign.substrate_factory,
            ),
            overrides=self.overrides,
        )
        try:
            validate_native_factory(self.python, experiment, source=priml_source)
            timeout = eval_run.budget.bounded_duration(self.timeout_seconds)
            if timeout is None:
                timeout = 300.0
            environment = {**resolved_plan.launcher_env, **eval_run.runtime.values}
            artifacts = run_native(
                NativeRunOptions(
                    experiment=experiment,
                    python=self.python,
                    output_dir=output_dir,
                    timeout_seconds=timeout,
                    environment=environment,
                    priml_source=priml_source,
                ),
            )
        except Exception as error:  # noqa: BLE001 -- Any native failure becomes a failed result.
            return ExecutionResult(
                status="failed",
                failure_reason=f"{type(error).__name__}: {error}",
                artifacts={"log": str(output_dir / "priml.log")},
                run_id=run_id,
            )

        return ExecutionResult(
            status="complete",
            artifacts=_artifacts_to_dict(artifacts),
            metrics=_read_metrics(artifacts.metrics),
            native_revisions=dict(resolved_plan.native_revisions),
            run_id=run_id,
        )


class KnowOpNativeExecutor:
    """Submit an Evaluation to KnowOp using Configgle-native runtime settings."""

    class Config(Fig["KnowOpNativeExecutor"]):
        dry_run: bool = True
        """Build the plan without submitting native work unless disabled."""

        knowop: Path | None = None
        """Path to the KnowOp CLI executable (None = runtime value 'knowop' or 'knowop')."""

        submit_only: bool = False
        """If True, return immediately after session submission."""

        connection_check: bool | None = None
        """Verify approved KnowOp host connectivity (None = inherit from KnowOpRuntime)."""

        initial_prompt: str = ""
        """Optional first user task delivered through KnowOp's session relay."""

        sagent_args: tuple[str, ...] = ()
        """Additional opaque Sagent CLI args appended after runtime.sagent settings."""

        cwd: Path | None = None
        """Optional local working directory for KnowOp launcher."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.dry_run = config.dry_run
        self.knowop = config.knowop
        self.submit_only = config.submit_only
        self.connection_check = config.connection_check
        self.initial_prompt = config.initial_prompt
        self.sagent_args = tuple(config.sagent_args)
        self.cwd = config.cwd

    def execute(
        self,
        eval_run: Evaluation,
        *,
        run_id: str,
        plan: ExecutionPlan | None = None,
    ) -> ExecutionResult:
        """Submit the evaluation to KnowOp as a Sagent session.

        Args:
          eval_run: The evaluation.
          run_id: The run.
          plan: The prepared plan; prepared here when not given.

        Returns:
          result: The session and its artifacts; a ``dry_run`` result unless
            submission is enabled; or why it failed.

        Raises:
          DeploymentPreflightError: If the placement cannot run this campaign.

        """
        if self.dry_run:
            return ExecutionResult(
                status="dry_run",
                diagnostics={
                    "note": (
                        "KnowOp submission disabled; set executor.dry_run=false to execute native work."  # pragma: no mutate[diagnostic-text] -- The note is for people.
                    ),
                    "treatment": eval_run.treatment.name,
                },
                run_id=run_id,
            )
        resolved_plan = plan or eval_run.prepare_plan(run_id=run_id)
        knowop_cfg = eval_run.runtime.knowop.config
        values = eval_run.runtime.values
        knowop_exec = self.knowop or Path(values.get("knowop", "knowop"))
        profile = knowop_cfg.profile or values.get("knowop_profile") or ""
        host = knowop_cfg.host or values.get("knowop_host") or ""
        remote_cwd = knowop_cfg.remote_cwd or values.get("knowop_remote_cwd") or ""
        result_path = values.get("result_path") or ""
        check_connection = (
            knowop_cfg.connection_check
            if self.connection_check is None
            else self.connection_check
        )

        target = resolved_plan.selected_target
        session_environment = dict(resolved_plan.session_env)
        if target is not None:
            session_environment.update(target.execution_environment())
            if target.graph:
                session_environment.setdefault("TRACKINIZER_GRAPH", target.graph)

        placement = {
            "knowop_host": host,
            "knowop_remote_cwd": remote_cwd,
            "knowop_network_scope": knowop_cfg.network_scope,
            "knowop_filesystem_scope": knowop_cfg.filesystem_scope,
        }
        preflight_values = {
            **values,
            **{name: value for name, value in placement.items() if value},
        }
        remote = validate_knowop_topology(
            values=preflight_values,
            session_environment=session_environment,
            endpoint_url="" if target is None else target.endpoint_url(),
        )

        host_connection: KnowOpHostConnection | None = None
        try:
            environment = dict(resolved_plan.launcher_env)
            if knowop_cfg.manage_host:
                if not host or not profile:
                    raise ValueError(  # noqa: TRY301 -- The handler below makes it a failed result.
                        "managed KnowOp host requires knowop_host and knowop_profile",
                    )
                host_environment = dict(environment)
                if target is not None:
                    host_environment.update(target.secret_execution_environment())
                    host_environment.update(target.execution_environment())
                host_connection = KnowOpHostConnection.start(
                    knowop=knowop_exec,
                    profile=profile,
                    host=host,
                    environment=host_environment,
                    log_path=resolved_plan.output_dir / "knowop-host.log",
                    timeout_seconds=300.0,
                )

            if knowop_cfg.session_environment_mode == "native":
                knowop_runtime = eval_run.runtime.native_runtimes.get("knowop")
                if knowop_runtime is None:
                    raise RuntimeError(  # noqa: TRY301 -- The handler below makes it a failed result.
                        "native session environment requires a pinned KnowOp runtime",
                    )
                require_capabilities(
                    knowop_runtime.config.capabilities,
                    ("knowop.process_environment.v1",),
                    owner="KnowOp",
                )

            native_time_limit = resolved_plan.timeout_seconds
            wait_timeout = eval_run.budget.bounded_duration(
                values.get("timeout_seconds"),
            )
            if wait_timeout is None and native_time_limit is not None:
                wait_timeout = native_time_limit + knowop_cfg.shutdown_grace_seconds

            target_values = target.execution_context() if target is not None else {}
            system_prompt = _compose_knowop_system_prompt(
                resolved_plan,
                knowop_executable=knowop_exec,
                knowop_profile=profile,
                knowop_host=host if remote else "",
                result_path=result_path,
                native_time_limit=native_time_limit,
                target_values=target_values,
                session_environment=session_environment,
                session_environment_mode=knowop_cfg.session_environment_mode,
            )

            sagent_args = eval_run.sagent.as_cli_args() + self.sagent_args
            trax = values.get("trax") or ""
            launcher_cwd = values.get("launcher_cwd") or ""
            local_cwd = "" if remote else values.get("cwd") or ""
            cwd = self.cwd or (
                Path(launcher_cwd)
                if launcher_cwd
                else (Path(local_cwd) if local_cwd else None)
            )
            resolved_remote_cwd = remote_cwd or local_cwd
            submit_only = values.get("submit_only")
            wait = not self.submit_only and (
                submit_only is None
                or submit_only.strip().lower() not in {"1", "true", "yes"}
            )

            result = run_knowop(
                KnowOpRunSpec(
                    knowop=knowop_exec,
                    sagent_args=sagent_args,
                    cwd=cwd,
                    profile=profile,
                    host=host if remote else "",
                    check_connection=check_connection,
                    remote_cwd=resolved_remote_cwd,
                    environment=environment,
                    session_environment=session_environment,
                    session_environment_mode=knowop_cfg.session_environment_mode,
                    system_prompt=system_prompt,
                    initial_prompt=self.initial_prompt,
                    session_name=(
                        f"{eval_run.campaign.name if eval_run.campaign is not None else eval_run.name}"
                        f"-{eval_run.treatment.name}-{run_id[:8]}"
                    ),
                    trax=Path(trax) if trax else None,
                    time_limit=_time_limit(native_time_limit),
                    timeout_seconds=wait_timeout,
                    wait=wait,
                    log_path=resolved_plan.output_dir / "knowop.log",
                ),
            )
        except Exception as error:  # noqa: BLE001 -- Any native failure becomes a failed result.
            return ExecutionResult(
                status="failed",
                failure_reason=f"{type(error).__name__}: {error}",
                run_id=run_id,
            )
        finally:
            if host_connection is not None:
                host_connection.stop()

        if result.session_id is None:
            return ExecutionResult(
                status="failed",
                failure_reason="KnowOp completed without returning a session id",
                artifacts={"log": str(result.log_path)},
                run_id=run_id,
            )

        artifacts: dict[str, PlainTree] = {"log": str(result.log_path)}
        if resolved_plan.prompt_sha256 is not None:
            artifacts["prompt_sha256"] = resolved_plan.prompt_sha256
        if resolved_plan.prompt_sources:
            artifacts["prompt_sources"] = list(resolved_plan.prompt_sources)
        if resolved_plan.skill_sources:
            artifacts["skill_sources"] = list(resolved_plan.skill_sources)
        if result_path:
            artifacts["campaign_result"] = result_path

        return ExecutionResult(
            status=("complete" if result.waited else "submitted"),
            native_ids={"knowop_session": result.session_id},
            artifacts=artifacts,
            diagnostics={"returncode": result.returncode, "waited": result.waited},
            native_revisions=dict(resolved_plan.native_revisions),
            run_id=run_id,
        )


__all__ = ["KnowOpNativeExecutor", "PriMLNativeExecutor", "build_trackinizer_lifecycle"]


def _read_metrics(path: Path | None) -> dict[str, PlainTree]:
    """Preserve a native metrics object without defining its schema here."""
    if path is None:
        return {}
    try:
        value = json_loads(path.read_bytes())
    except (OSError, ValueError):
        return {}
    return dict(value) if isinstance(value, dict) else {"native": value}


class _Input(TypedDict, total=False):
    """One input of a campaign's input manifest."""

    acquisition: str


class _InputManifest(TypedDict, total=False):
    """A campaign's input manifest: its inputs as a list or keyed by name."""

    inputs: list[_Input] | dict[str, _Input]


def _artifacts_to_dict(artifacts: NativeRunArtifacts) -> dict[str, str]:
    """Convert NativeRunArtifacts paths into a JSON-safe string mapping."""
    entries = {
        "run_dir": artifacts.run_dir,
        "log": artifacts.log,
        "config": artifacts.config,
        "metrics": artifacts.metrics,
        "results": artifacts.results,
        "checkpoints": artifacts.checkpoints,
    }
    return {name: str(path) for name, path in entries.items() if path is not None}


def _time_limit(seconds: float | None) -> str:
    """Render a normalized budget duration for KnowOp's native CLI."""
    if seconds is None:
        return ""
    whole = int(seconds)
    if seconds != whole:
        raise ValueError("KnowOp time limits must be whole seconds")
    return str(whole)


def _declared_input_contract(campaign: Campaign | None) -> str:
    """Return the campaign's declarative input files for the remote coordinator."""
    if campaign is None:
        return ""
    manifest = campaign.config.input_manifest
    if manifest is None or not manifest.is_file():
        return ""
    paths = [manifest]
    inputs: list[_Input] | dict[str, _Input]
    try:
        inputs = json_loads(manifest.read_bytes(), _InputManifest).get("inputs", [])
    except (OSError, ValueError):
        inputs = []
    for entry in inputs.values() if isinstance(inputs, dict) else inputs:
        if "acquisition" in entry:
            candidate = (manifest.parent / entry["acquisition"]).resolve()
            if candidate.is_file():
                paths.append(candidate)
    chunks: list[str] = []
    for path in dict.fromkeys(paths):
        try:
            chunks.append(f"# {path}\n{path.read_bytes().decode().strip()}")
        except OSError:
            continue
    return "\n\n".join(chunks)


def _compose_knowop_system_prompt(
    plan: ExecutionPlan,
    *,
    knowop_executable: Path,
    knowop_profile: str,
    knowop_host: str,
    result_path: str,
    native_time_limit: float | None,
    target_values: Mapping[str, str],
    session_environment: Mapping[str, str],
    session_environment_mode: str,
) -> str:
    """Assemble the authoritative system prompt passed to KnowOp."""
    if native_time_limit is not None:
        drain_seconds = (
            native_time_limit * 0.2
            if native_time_limit < 120
            else max(120, min(300, native_time_limit * 0.2))
        )
        child_deadline = native_time_limit - drain_seconds
        deadline_lines = (
            f"- Parent session limit: {int(native_time_limit)} seconds\n"
            f"- Reserve at least {int(drain_seconds)} seconds for result drain\n"
            f"- Child-work deadline: stop submitting work by {int(child_deadline)} seconds\n"
        )
    else:
        deadline_lines = (
            "- Parent session limit: provider-defined; reserve drain time explicitly\n"
        )
    target_lines = "".join(
        f"- {name}: {value}\n" for name, value in sorted(target_values.items())
    )
    target_instructions = (
        f"Resolved native target context (authoritative):\n{target_lines}"
        if target_lines
        else ""
    )
    trax_invocation = target_values.get("Trax executable")
    tool_instructions = (
        "When invoking the target's native tools, use the exact command "
        f"provided above: {trax_invocation}. Do not use a saved default "
        "or an unqualified executable.\n"
        if trax_invocation is not None
        else ""
    )
    input_contract = _declared_input_contract(plan.campaign)
    base_prompt = plan.rendered_prompt
    for key, value in plan.session_env.items():
        base_prompt = base_prompt.replace(f"{{{{{key}}}}}", value)
    session_env_section = ""
    if session_environment_mode == "prompt" and session_environment:
        env_lines = "".join(
            f"- {name}={value}\n" for name, value in sorted(session_environment.items())
        )
        session_env_section = (
            f"Authoritative session environment (use these exact values):\n{env_lines}"
        )
    parts = [
        base_prompt,
        (
            "\n\nResolved native execution target for this run (authoritative):\n"
            f"- KnowOp executable: {knowop_executable}\n"
            f"- KnowOp profile: {knowop_profile or '<unspecified>'}\n"
            f"- KnowOp host: {knowop_host or '<unspecified>'}\n"
            f"- Campaign result JSON: {result_path or '<declare result_path>'}\n"
            f"{deadline_lines}"
            f"{target_instructions}"
            f"{session_env_section}"
            "When invoking native tools, use the authoritative values above; do "
            "not use saved defaults or another campaign.\n"
            f"{tool_instructions}"
        ),
    ]
    if input_contract:
        parts.append(
            "For native inputs, follow the input contract below exactly. Do not "
            "retype revisions from memory or invent a second acquisition recipe; "
            "record any acquisition failure before retrying.\n\n"
            "Authoritative campaign input contract:\n"
            f"{input_contract}\n",
        )
    return "".join(parts)
