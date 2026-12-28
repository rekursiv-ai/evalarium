"""Thin bindings to Trackinizer's native administrative commands.

This module does not model Trackinizer configuration, graphs, or processes.
It passes opaque database arguments to the pinned native Trackinizer command,
parses its JSON responses, and preserves those responses as campaign evidence.
Process placement and long-lived server lifecycle remain deployment concerns.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib.request import urlopen

import os
import subprocess

from treekle import PlainTree, from_plain, json_loads

from evalarium.experimental.gabriel.campaigns.core.execution.adapters.trackinizer.deployment import (
    LocalTrackinizerDeployment,
)
from evalarium.experimental.gabriel.evals.core.execution.native_runtime import (
    git_output,
    require_capabilities,
)
from evalarium.experimental.gabriel.shared.lib.files import write_json


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from http.client import HTTPResponse

    from evalarium.experimental.gabriel.shared.runtime import (
        Trackinizer,
        TrackinizerGraph,
    )


type Status = dict[str, PlainTree]
"""A JSON object a native command or route returned."""


class TrackinizerAdapter:
    """Adapter over Trackinizer's native admin commands.

    This class owns Trackinizer mechanics only. An evaluation decides whether
    to request each phase and supplies the optional starting export.
    """

    def __init__(self, settings: Trackinizer) -> None:
        self.settings = settings
        self.trax_environment_unset = settings.trax_environment_unset
        self.readiness_kind = settings.readiness_kind
        self.readiness_min_rows = settings.readiness_min_rows
        self.initial_export = settings.initial_export
        self.final_export = settings.final_export
        self.deployment = LocalTrackinizerDeployment(settings.deployment)
        self.target: TrackinizerGraph | None = None
        self.environment: Mapping[str, str] | None = None
        self.probe_timeout = 5.0
        self.probe: Callable[[str, float], Status] = probe_trackinizer_server
        self._active_database_args: tuple[str, ...] = ()

    def bind(
        self,
        target: TrackinizerGraph,
        *,
        environment: Mapping[str, str] | None = None,
        probe: Callable[[str, float], Status] | None = None,
        probe_timeout: float = 5.0,
    ) -> None:
        """Attach the graph destination and copy resolved client settings onto it.

        Args:
          target: The graph destination to bind.
          environment: Client environment for later native commands.
          probe: Reads the server's version, raising ``RuntimeError`` when down.
          probe_timeout: Seconds each probe waits.

        """
        self.target = target
        self.environment = environment
        self.probe_timeout = probe_timeout
        if probe is not None:
            self.probe = probe
        target.trax_environment_unset = self.trax_environment_unset
        target.readiness_kind = self.readiness_kind
        target.readiness_min_rows = self.readiness_min_rows
        self.deployment.bind(
            target,
            environment=environment,
            probe=self.probe,
            probe_timeout=probe_timeout,
        )

    def _require_target(self) -> TrackinizerGraph:
        if self.target is None:
            raise RuntimeError(
                "Trackinizer adapter requires a bound graph target",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        return self.target

    def identity(self) -> tuple[object, ...]:
        """Return the target identity required by the Trackinizer adapter.

        Returns:
          identity: The target's identity.

        """
        return self._require_target().identity()

    def endpoint_url(self) -> str:
        """Expose the Trackinizer endpoint through the Trackinizer adapter.

        Returns:
          url: The server's URL; empty when unset.

        """
        return self._require_target().endpoint_url()

    def execution_context(self) -> Mapping[str, str]:
        """Expose safe target facts to the generic campaign runtime.

        Returns:
          context: The target's labelled facts.

        """
        return self._require_target().execution_context()

    def execution_environment(self) -> Mapping[str, str]:
        """Expose non-secret variables for the native worker process.

        Returns:
          environment: The target's client variables.

        """
        return self._require_target().execution_environment()

    def secret_execution_environment(self) -> Mapping[str, str]:
        """Expose the service token only to the process that needs it.

        Returns:
          environment: The token variable, if the target has a service key.

        """
        return self._require_target().secret_execution_environment()

    def preflight(self, *, evidence_dir: Path | None = None) -> Status:
        """Check the pinned target and native capabilities before launch.

        Args:
          evidence_dir: Unused; the Trackinizer lifecycle passes it to every step.

        Returns:
          evidence: The target's identity, and its server's version or that
            starting it is deferred.

        Raises:
          RuntimeError: If the target lacks a required capability, or its server
            is unreachable and this adapter does not start it.

        """
        del evidence_dir
        target = self._require_target()
        validate_trackinizer_target(target)
        required = ["trackinizer.environment_lifecycle.v1"]
        if self.initial_export is not None:
            required.append("trackinizer.logical_restore.v1")
        require_capabilities(target.capabilities, required, owner="Trackinizer")
        result: Status = {
            "target_identity": from_plain(self.identity(), list[PlainTree]),
        }
        url = self.deployment.url or target.url
        if url:
            try:
                result["server"] = self.probe(url, self.probe_timeout)
            except RuntimeError:
                if not self.deployment.start_server:
                    raise
                result["server"] = {"status": "deferred", "url": url}
        return result

    def prepare(self, *, evidence_dir: Path | None = None) -> Status:
        """Initialize the native environment and optionally start its server.

        Args:
          evidence_dir: Where the run's evidence and isolated database go.

        Returns:
          status: The native initialization status.

        Raises:
          ValueError: If no evidence directory is given.
          RuntimeError: If the environment does not initialize.

        """
        if evidence_dir is None:
            raise ValueError(
                "Trackinizer preparation requires an evidence directory",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        target = self._require_target()
        self._active_database_args = self.deployment.database_args_for_run(evidence_dir)
        status = initialize_trackinizer_environment(
            target.command,
            database_args=self._active_database_args,
            evidence_dir=evidence_dir,
            environment=self._command_environment(),
        )
        if status.get("ready") is not True:
            raise RuntimeError(
                "Trackinizer environment did not initialize",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        # A PGlite restore opens the database natively. Do not start a second
        # server process against the same datadir before restore completes: the
        # server can retain an older in-process database view and make a
        # successful restore appear empty to authenticated clients.
        if self.initial_export is None:
            self._start_server(evidence_dir)
        return status

    def restore(self, *, evidence_dir: Path | None = None) -> Status:
        """Restore the selected export through Trackinizer's native command.

        Args:
          evidence_dir: Where the restore report goes.

        Returns:
          report: The native restore report.

        Raises:
          ValueError: If there is no initial export or evidence directory.

        """
        if self.initial_export is None:
            raise ValueError(
                "Trackinizer restoration requires an initial export",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if evidence_dir is None:
            raise ValueError(
                "Trackinizer restoration requires an evidence directory",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        target = self._require_target()
        report = restore_trackinizer_export(
            target.command,
            self.initial_export,
            database_args=self._active_database_args or target.database_args,
            evidence_dir=evidence_dir,
            environment=self._command_environment(),
        )
        self._start_server(evidence_dir)
        return report

    def inspect(self, *, evidence_dir: Path | None = None) -> Status:
        """Inspect the target and record Trackinizer-specific readiness evidence.

        Args:
          evidence_dir: Where the inspection record goes.

        Returns:
          identity: The target's profile, URL, graph, status, and readiness.

        Raises:
          ValueError: If no evidence directory is given.

        """
        if evidence_dir is None:
            raise ValueError(
                "Trackinizer inspection requires an evidence directory",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        return inspect_trackinizer_target(
            self._require_target(),
            evidence_dir=evidence_dir,
            environment=self._command_environment(),
            probe=self.probe,
        )

    def collect_artifacts(self, *, evidence_dir: Path | None = None) -> Status:
        """Collect native exports and campaign evidence, then clean up locally.

        Args:
          evidence_dir: The run's evidence; nothing is collected without one.

        Returns:
          artifacts: The final export, whether the server was stopped, and every
            evidence file, each by name.

        """
        if evidence_dir is None:
            return {}
        artifacts: Status = {}
        if self.final_export:
            destination = evidence_dir / "final-graph.jsonl"
            export_trackinizer_graph(
                self._require_target(),
                destination,
                environment=self._command_environment(),
            )
            artifacts["final_export"] = str(destination)
        if self.deployment.stop():
            artifacts["server_stopped"] = True
        artifacts.update(
            {
                path.name: str(path)
                for path in sorted(evidence_dir.iterdir())
                if path.is_file()
            },
        )
        return artifacts

    def _start_server(self, evidence_dir: Path) -> None:
        """Reuse or start the server on the run's database, then point trax at it."""
        target = self._require_target()
        self.deployment.ensure_server(
            evidence_dir=evidence_dir,
            database_args=self._active_database_args or target.database_args,
        )
        self.deployment.configure_profile()

    def _command_environment(self) -> dict[str, str]:
        """Apply the target's client isolation to every native admin command."""
        return _client_environment(self._require_target(), self.environment)


def inspect_trackinizer_target(
    target: TrackinizerGraph,
    *,
    evidence_dir: Path,
    environment: Mapping[str, str] | None = None,
    probe: Callable[[str, float], Status] | None = None,
) -> Status:
    """Inspect one target and save its identity and readiness evidence.

    A live target reports readiness through its HTTP API; one without a URL
    through ``environment status``.

    Args:
      target: The target.
      evidence_dir: Where ``trackinizer-target.json`` goes.
      environment: The base environment for native commands.
      probe: Reads the server's version; ``probe_trackinizer_server`` by default.

    Returns:
      identity: The target's profile, URL, graph, status, and readiness probe.

    Raises:
      RuntimeError: If the target is not initialized, or the readiness probe
        finds too few rows.
      subprocess.CalledProcessError: If the readiness probe fails.

    """
    validate_trackinizer_target(target)
    if target.url:
        status: Status = {
            "ready": True,
            "server": (probe or probe_trackinizer_server)(target.url, 5.0),
        }
    else:
        status = inspect_trackinizer_environment(
            target.command,
            database_args=target.database_args,
            evidence_dir=evidence_dir,
            environment=environment,
        )
        if status.get("ready") is not True:
            raise RuntimeError(
                "Trackinizer target is not initialized",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
    identity: Status = {
        "profile": target.profile,
        "url": target.url,
        "graph": target.graph,
        "environment": status,
    }
    if target.readiness_kind:
        result = subprocess.run(  # noqa: S603 -- The argv is the pinned trax CLI's own.
            [
                *(target.trax_command or target.command),
                target.readiness_kind.lower(),
                "--format",
                "ids",
                "--limit",
                str(max(target.readiness_min_rows, 1)),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=_client_environment(target, environment),
        )
        rows = [line for line in result.stdout.splitlines() if line.strip()]
        if len(rows) < target.readiness_min_rows:
            raise RuntimeError(
                "Trackinizer authenticated readiness probe found "  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                f"{len(rows)} {target.readiness_kind} rows; expected at least "
                f"{target.readiness_min_rows}",
            )
        identity["readiness_probe"] = {"kind": target.readiness_kind, "rows": len(rows)}
    write_json(evidence_dir / "trackinizer-target.json", identity)
    return identity


def probe_trackinizer_server(url: str, timeout: float = 5.0) -> Status:
    """Confirm that the configured native Trackinizer HTTP server is reachable.

    The probe uses Trackinizer's public version route rather than duplicating
    its client or graph models. A database can be initialized while the server
    is stopped; treating those as equivalent would let a campaign submit work
    to the wrong or missing graph.

    Args:
      url: The server's base URL.
      timeout: Seconds to wait for the response.

    Returns:
      version: The route's JSON object.

    Raises:
      RuntimeError: If the route is unreachable or does not return an object.

    """
    endpoint = url.rstrip("/") + "/api/version"
    try:
        with cast(
            "HTTPResponse",
            urlopen(endpoint, timeout=timeout),  # noqa: S310 -- The URL is the operator's configured target.
        ) as response:
            body = response.read()
        return json_loads(body, dict[str, PlainTree])
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Trackinizer server is not reachable at {endpoint}: {error}",
        ) from error


def validate_trackinizer_target(target: TrackinizerGraph) -> None:
    """Validate the selected executable and pinned checkout before launch.

    The campaign must prove which native revision it used; Trackinizer owns
    the executable's behavior.

    Args:
      target: The target.

    Raises:
      FileNotFoundError: If the executable or pinned checkout is missing.
      RuntimeError: If git cannot inspect the checkout, it is at another
        revision, or it has changes the target does not allow.

    """
    executable = Path(target.command[0])
    if not executable.is_file():
        raise FileNotFoundError(f"Trackinizer executable does not exist: {executable}")
    if target.repository is None or target.revision is None:
        return
    if not target.repository.is_dir():
        raise FileNotFoundError(
            f"Trackinizer repository does not exist: {target.repository}",
        )
    try:
        head = git_output(target.repository, "rev-parse", "HEAD").decode().strip()
        dirty = git_output(target.repository, "status", "--porcelain").strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"could not inspect Trackinizer repository: {error}",
        ) from error
    if head != target.revision:
        raise RuntimeError(
            f"Trackinizer revision mismatch: {head} != {target.revision}",
        )
    if dirty and not target.allow_dirty:
        raise RuntimeError(
            "Trackinizer repository has unapproved changes",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )


def initialize_trackinizer_environment(
    command: Sequence[str],
    *,
    database_args: Sequence[str] = (),
    evidence_dir: Path,
    environment: Mapping[str, str] | None = None,
) -> Status:
    """Run ``environment init`` and save its status.

    Args:
      command: The Trackinizer command.
      database_args: The database flags.
      evidence_dir: Where ``trackinizer-environment-init.json`` goes.
      environment: The command's environment; this process's by default.

    Returns:
      status: The native status.

    """
    status = _run_json(
        command,
        "environment",
        "init",
        *database_args,
        environment=environment,
    )
    write_json(evidence_dir / "trackinizer-environment-init.json", status)
    return status


def inspect_trackinizer_environment(
    command: Sequence[str],
    *,
    database_args: Sequence[str] = (),
    evidence_dir: Path,
    environment: Mapping[str, str] | None = None,
) -> Status:
    """Run ``environment status`` and save its status.

    Args:
      command: The Trackinizer command.
      database_args: The database flags.
      evidence_dir: Where ``trackinizer-environment-status.json`` goes.
      environment: The command's environment; this process's by default.

    Returns:
      status: The native status.

    """
    status = _run_json(
        command,
        "environment",
        "status",
        *database_args,
        environment=environment,
    )
    write_json(evidence_dir / "trackinizer-environment-status.json", status)
    return status


def restore_trackinizer_export(
    command: Sequence[str],
    export_path: Path,
    *,
    database_args: Sequence[str] = (),
    evidence_dir: Path,
    environment: Mapping[str, str] | None = None,
) -> Status:
    """Restore an export through Trackinizer's native restore boundary.

    Args:
      command: The Trackinizer command.
      export_path: The graph export to restore.
      database_args: The database flags.
      evidence_dir: Where ``trackinizer-restore.json`` goes.
      environment: The command's environment; this process's by default.

    Returns:
      report: The native restore report.

    Raises:
      FileNotFoundError: If the export does not exist.

    """
    export = export_path.expanduser().resolve()
    if not export.is_file():
        raise FileNotFoundError(export)
    report = _run_json(
        command,
        "restore",
        str(export),
        *database_args,
        environment=environment,
    )
    write_json(evidence_dir / "trackinizer-restore.json", report)
    return report


def export_trackinizer_graph(
    target: TrackinizerGraph,
    destination: Path,
    *,
    environment: Mapping[str, str] | None = None,
) -> Status:
    """Export the complete graph through Trackinizer's native ``trax`` CLI.

    Args:
      target: The target; its trax command exports.
      destination: Where the export goes; its parent is created.
      environment: The command's environment; this process's by default.

    Returns:
      export: Where the export was written.

    Raises:
      ValueError: If the target has no trax command.
      RuntimeError: If the export fails.

    """
    command = target.trax_command
    if not command:
        raise ValueError(
            "Trackinizer graph export requires a trax command",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    destination = destination.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = _run([*command, "export"], environment=environment)
    if result.returncode:
        raise RuntimeError(
            f"Trackinizer export failed: {command!r}; stderr={result.stderr.strip()}",
        )
    destination.write_bytes(result.stdout.encode())
    return {"final_export": str(destination)}


def _run(
    argv: list[str],
    *,
    environment: Mapping[str, str] | None,
) -> subprocess.CompletedProcess[str]:
    """Run one native command, capturing its output."""
    return subprocess.run(  # noqa: S603 -- The argv is the pinned Trackinizer CLI's own.
        argv,
        check=False,
        capture_output=True,
        text=True,
        env=None if environment is None else dict(environment),
    )


def _run_json(
    command: Sequence[str],
    *arguments: str,
    environment: Mapping[str, str] | None,
) -> Status:
    """Run a native command and read its JSON object response."""
    if not command:
        raise ValueError(
            "Trackinizer command must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    argv = [*command, *arguments]
    result = _run(argv, environment=environment)
    if result.returncode:
        details = "".join(
            f"; {name}={text.strip()}"
            for name, text in (("stderr", result.stderr), ("stdout", result.stdout))
            if text.strip()
        )
        raise RuntimeError(
            f"Trackinizer command failed with exit code {result.returncode}: "
            f"{argv}{details}",
        )
    try:
        return json_loads(result.stdout, dict[str, PlainTree])
    except ValueError as error:
        raise RuntimeError(
            f"Trackinizer command did not return a JSON object: {error}",
        ) from error


def build_trackinizer_adapter(
    settings: Trackinizer,
    target: TrackinizerGraph,
) -> TrackinizerAdapter:
    """Build the Trackinizer adapter for one evaluation graph.

    Args:
      settings: The evaluation's Trackinizer runtime settings.
      target: The graph destination the adapter should operate on.

    Returns:
      adapter: The adapter bound to ``target``.

    """
    adapter = TrackinizerAdapter(settings)
    adapter.bind(target)
    return adapter


__all__ = [
    "Status",
    "TrackinizerAdapter",
    "build_trackinizer_adapter",
    "export_trackinizer_graph",
    "initialize_trackinizer_environment",
    "inspect_trackinizer_environment",
    "inspect_trackinizer_target",
    "probe_trackinizer_server",
    "restore_trackinizer_export",
    "validate_trackinizer_target",
]


# The target's unset variables are cleared and its URL, profile, and token file set, so
# no native command falls back to a stale saved profile.
def _client_environment(
    target: TrackinizerGraph,
    environment: Mapping[str, str] | None,
) -> dict[str, str]:
    """Return ``environment`` (this process's by default) set up for the target."""
    base = os.environ if environment is None else environment
    isolated = {
        name: value
        for name, value in base.items()
        if name not in target.trax_environment_unset
    }
    return isolated | target.execution_environment()
