"""Configgle-native executor wrappers over KnowOp and Trackinizer adapters.

These classes contain zero reimplemented native logic: they translate a
prepared ``PreparedRun`` (built once by ``prepare_run()``) directly into the
existing native adapter calls (``campaigns.core.execution.adapters.{knowop,trackinizer}``).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from configgle import Fig

from evalarium.experimental.gabriel.campaigns.core.execution.adapters.knowop.run import (
    run_knowop,
)
from evalarium.experimental.gabriel.campaigns.core.execution.adapters.knowop.session import (
    KnowOpHostConnection,
    KnowOpRunSpec,
)
from evalarium.experimental.gabriel.campaigns.core.execution.inputs import (
    read_campaign_input_recipe,
)
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    ExecutionResult,
)
from evalarium.experimental.gabriel.skills import provide_session_skills


if TYPE_CHECKING:
    from collections.abc import Mapping

    from treekle import PlainTree

    from evalarium.experimental.gabriel.evals.core.execution.contracts import (
        PreparedRun,
    )
    from evalarium.experimental.gabriel.shared.runtime import KnowOpSession


class KnowOpExecutor:
    """Submit an Evaluation to KnowOp using Configgle-native runtime settings."""

    class Config(Fig["KnowOpExecutor"]):
        knowop: Path | None = None
        """Path to the KnowOp CLI executable (None = 'knowop')."""

        submit_only: bool = False
        """If True, return immediately after session submission."""

        connection_check: bool | None = None
        """Verify approved KnowOp host connectivity (None = inherit from KnowOpSession)."""

        initial_prompt: str = "Follow the evaluation instructions in the system prompt."
        """First user task delivered through KnowOp's session relay."""

        sagent_args: tuple[str, ...] = ()
        """Additional opaque Sagent CLI args appended after runtime.sagent settings."""

        cwd: Path | None = None
        """Optional local working directory for KnowOp launcher."""

        result_path: Path | None = None
        """Optional campaign result JSON path; None uses the run output directory."""

        session_name: str = ""
        """Optional KnowOp Chat tab name. Empty launches an unnamed session."""

    launches_sagent = True

    def __init__(self, config: Config) -> None:
        self.config = config
        self.knowop = config.knowop
        self.submit_only = config.submit_only
        self.connection_check = config.connection_check
        self.initial_prompt = config.initial_prompt
        self.sagent_args = tuple(config.sagent_args)
        self.cwd = config.cwd
        self.result_path = config.result_path
        self.session_name = config.session_name

    def execute(self, prepared_run: PreparedRun, *, run_id: str) -> ExecutionResult:
        """Submit the evaluation to KnowOp as a Sagent session.

        Args:
          prepared_run: The prepared run.
          run_id: The run.

        Returns:
          result: The session and its artifacts, or why it failed.

        Raises:
          ValueError: If a remote session lacks a host name or host-side cwd.

        """
        knowop = prepared_run.knowop
        knowop_exec = self.knowop or Path("knowop")
        profile = knowop.profile
        host = knowop.host
        remote_cwd = knowop.remote_cwd
        result_path = str(
            (
                self.result_path or (prepared_run.output_dir / "campaign-result.json")
            ).resolve(),
        )
        check_connection = (
            knowop.connection_check
            if self.connection_check is None
            else self.connection_check
        )

        target = prepared_run.selected_target
        session_environment = dict(prepared_run.session_env)
        if target is not None:
            session_environment.update(target.execution_environment())

        remote = _remote_knowop_session(knowop)

        host_connection: KnowOpHostConnection | None = None
        try:
            environment = dict(prepared_run.launcher_env)
            if knowop.manage_host:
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
                    log_path=prepared_run.output_dir / "knowop-host.log",
                    timeout_seconds=300.0,
                )

            native_time_limit = prepared_run.timeout_seconds
            wait_timeout = prepared_run.budget.wait_limit()
            if wait_timeout is None and native_time_limit is not None:
                wait_timeout = native_time_limit + knowop.shutdown_grace_seconds

            target_values = target.execution_context() if target is not None else {}
            system_prompt = _compose_knowop_system_prompt(
                prepared_run,
                knowop_executable=knowop_exec,
                knowop_profile=profile,
                knowop_host=host if remote else "",
                result_path=result_path,
                native_time_limit=native_time_limit,
                target_values=target_values,
                session_environment=session_environment,
                session_environment_mode=knowop.session_environment_mode,
            )

            sagent_args = (
                prepared_run.sagent.as_cli_args()
                + prepared_run.budget.sagent_cli_args()
                + self.sagent_args
            )
            provided = provide_session_skills(
                output_dir=prepared_run.output_dir,
                native_skills=prepared_run.skills,
                campaign_skill_paths=tuple(
                    Path(path) for path in prepared_run.skill_sources
                ),
                remote_cwd=remote_cwd if remote else "",
                repositories=prepared_run.native_repositories,
            )
            environment["KNOWOP_SKILL_DIRS"] = str(provided.skills_dir)
            session_environment["KNOWOP_SKILL_DIRS"] = str(provided.skills_dir)
            cwd = self.cwd
            if cwd is None and not remote:
                cwd = prepared_run.output_dir
            resolved_remote_cwd = remote_cwd
            wait = not self.submit_only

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
                    session_environment_mode=knowop.session_environment_mode,
                    system_prompt=system_prompt,
                    initial_prompt=self.initial_prompt,
                    session_name=self.session_name,
                    trax=(
                        Path(target.trax_command[0])
                        if target is not None and target.trax_command
                        else None
                    ),
                    time_limit=_format_time_limit(native_time_limit),
                    timeout_seconds=wait_timeout,
                    wait=wait,
                    log_path=prepared_run.output_dir / "knowop.log",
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
        if prepared_run.prompt_sha256 is not None:
            artifacts["prompt_sha256"] = prepared_run.prompt_sha256
        if prepared_run.prompt_sources:
            artifacts["prompt_sources"] = list(prepared_run.prompt_sources)
        if provided.sources:
            artifacts["skill_sources"] = list(provided.sources)
        if provided.digests:
            artifacts["skill_digests"] = dict(provided.digests)
        if result_path:
            artifacts["campaign_result"] = result_path

        return ExecutionResult(
            status=("complete" if result.waited else "submitted"),
            native_ids={"knowop_session": result.session_id},
            artifacts=artifacts,
            diagnostics={"returncode": result.returncode, "waited": result.waited},
            native_revisions=dict(prepared_run.native_revisions),
            run_id=run_id,
        )


__all__ = ["KnowOpExecutor"]


def _format_time_limit(seconds: float | None) -> str:
    """Format the session time limit as a seconds string for KnowOp's run spec."""
    if seconds is None:
        return ""
    whole = int(seconds)
    if seconds != whole:
        raise ValueError("KnowOp time limits must be whole seconds")
    return str(whole)


def _compose_knowop_system_prompt(
    prepared_run: PreparedRun,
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
    campaign = prepared_run.primary_campaign
    input_contract = read_campaign_input_recipe(
        None if campaign is None else campaign.input_manifest,
    )
    base_prompt = prepared_run.rendered_prompt
    for key, value in prepared_run.session_env.items():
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


def _remote_knowop_session(knowop: KnowOpSession) -> bool:
    """Return whether this session runs on a KnowOp host."""
    host = knowop.host
    placement = knowop.placement or ("host" if host else "current")
    if placement not in {"current", "host"}:
        raise ValueError("KnowOp placement must be 'current' or 'host'")
    if placement == "current":
        return False
    if not host:
        raise ValueError("KnowOp host placement requires an explicit host name")
    if not knowop.remote_cwd:
        raise ValueError("remote KnowOp execution requires an explicit host-side cwd")
    return True
