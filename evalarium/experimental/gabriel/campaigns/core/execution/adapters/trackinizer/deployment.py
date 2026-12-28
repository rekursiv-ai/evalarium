"""Local deployment mechanics for a native Trackinizer target.

This module is deliberately separate from the Trackinizer adapter.
The adapter invokes Trackinizer's native commands; this component
owns the optional local process used to make that target reachable. KnowOp or
another deployment runner can replace it without changing campaign code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import os
import subprocess
import time

from evalarium.lib.userdirs import relocated_base_dir_variables


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from treekle import PlainTree

    from evalarium.experimental.gabriel.shared.runtime import (
        TrackinizerDeployment,
        TrackinizerGraph,
    )


class LocalTrackinizerDeployment:
    """Start, configure, and stop a local Trackinizer process when requested.

    The native Trackinizer branch owns database and server behavior, but its
    native contract leaves process placement and lifecycle to the caller; this
    small layer provides campaign-local isolation.
    """

    def __init__(self, settings: TrackinizerDeployment) -> None:
        """Store declared deployment settings.

        Args:
          settings: Bind URL, start-vs-attach, and datadir isolation.

        """
        self.settings = settings
        self.target: TrackinizerGraph | None = None
        self.environment: Mapping[str, str] | None = None
        self._probe: Callable[[str, float], dict[str, PlainTree]] | None = None
        self.probe_timeout = 5.0
        self._sleep: Callable[[float], None] = time.sleep
        self._server_process: subprocess.Popen[bytes] | None = None

    @property
    def url(self) -> str:
        """HTTP endpoint URL this deployment binds or attaches to."""
        return self.settings.url

    @url.setter
    def url(self, value: str) -> None:
        self.settings.url = value

    @property
    def start_server(self) -> bool:
        """Whether this deployment owns server startup and shutdown."""
        return self.settings.start_server

    @start_server.setter
    def start_server(self, value: bool) -> None:
        self.settings.start_server = value

    @property
    def isolate_datadir_per_run(self) -> bool:
        """Whether each run receives a dedicated database directory."""
        return self.settings.isolate_datadir_per_run

    @isolate_datadir_per_run.setter
    def isolate_datadir_per_run(self, value: bool) -> None:
        self.settings.isolate_datadir_per_run = value

    def bind(
        self,
        target: TrackinizerGraph,
        *,
        environment: Mapping[str, str] | None,
        probe: Callable[[str, float], dict[str, PlainTree]],
        probe_timeout: float,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Attach the graph destination and native readiness probe.

        Args:
          target: The graph destination to deploy.
          environment: The server's environment; this process's, set up for
            the target, by default.
          probe: Reads the server's version, raising ``RuntimeError`` when down.
          probe_timeout: Seconds each probe waits.
          sleep: Waits between readiness probes of a starting server.

        """
        self.target = target
        self.environment = environment
        self._probe = probe
        self.probe_timeout = probe_timeout
        self._sleep = sleep
        if self.url:
            target.url = self.url

    def database_args_for_run(self, evidence_dir: Path) -> tuple[str, ...]:
        """Give an isolated campaign run its own database directory.

        Args:
          evidence_dir: The run's evidence; its ``trackinizer-data`` is the
            database when the target isolates each run.

        Returns:
          args: The target's database flags, ``--datadir`` repointed if isolated.

        Raises:
          RuntimeError: If an isolated target has no ``--datadir`` value.

        """
        target = self._require_target()
        args = list(target.database_args)
        if not self.isolate_datadir_per_run:
            return tuple(args)
        datadir = str((evidence_dir / "trackinizer-data").resolve())
        if "--datadir" not in args:
            return (*args, "--datadir", datadir)
        index = args.index("--datadir") + 1
        if index >= len(args):
            raise RuntimeError(
                "per-run Trackinizer isolation requires --datadir in database_args",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        args[index] = datadir
        return tuple(args)

    def ensure_server(
        self,
        *,
        evidence_dir: Path,
        database_args: tuple[str, ...],
    ) -> None:
        """Reuse or start the selected native server and wait until reachable.

        Args:
          evidence_dir: Where a started server logs.
          database_args: The database flags a started server uses.

        Raises:
          RuntimeError: If the server is down and this target does not start
            it; an isolated run finds a server already up; or a started server
            exits or never becomes ready.

        """
        target = self._require_target()
        url = self.url or target.url
        if not url:
            return
        probe = self._require_probe()
        try:
            probe(url, self.probe_timeout)
        except RuntimeError:
            if not self.start_server:
                raise
        else:
            if self.isolate_datadir_per_run:
                raise RuntimeError(
                    f"Trackinizer endpoint already in use for isolated run: {url}",
                )
            return
        log = evidence_dir / "trackinizer-server.log"
        with log.open("wb") as handle:
            self._server_process = subprocess.Popen(  # noqa: S603 -- The argv is the pinned server CLI's own.
                [*target.command, *database_args, *self._server_flags(url)],
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=self._server_environment(),
            )
        for _ in range(60):
            try:
                probe(url, self.probe_timeout)
            except RuntimeError:
                if self._server_process.poll() is not None:
                    raise RuntimeError(
                        f"Trackinizer server exited; see {log}",
                    ) from None
                self._sleep(0.5)
            else:
                return
        self.stop()
        raise RuntimeError(f"Trackinizer server did not become ready at {url}")

    def configure_profile(self) -> None:
        """Point native ``trax`` at this campaign's authenticated server.

        Raises:
          RuntimeError: If an authenticated target lacks a profile, URL, or
            service key.
          subprocess.CalledProcessError: If ``trax profile`` fails.

        """
        target = self._require_target()
        if target.auth_mode != "authenticated":
            return
        url = self.url or target.url
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        if not target.profile or not url:
            raise RuntimeError(
                "authenticated Trackinizer target requires profile and URL",
            )
        if not target.service_key_name or not target.service_key_dir:
            raise RuntimeError(
                "authenticated Trackinizer target requires a service key",
            )
        # pragma: no mutate end
        key_path = target.service_key_dir / target.service_key_name
        if not key_path.is_file():
            raise RuntimeError(f"Trackinizer service key was not created: {key_path}")
        trax = (target.trax_command or target.command)[0]
        for name, value in (
            ("url", url),
            ("token", key_path.read_bytes().decode().strip()),
        ):
            subprocess.run(  # noqa: S603 -- The argv is the pinned trax CLI's own.
                [trax, "profile", target.profile, name, "to", value],
                check=True,
                capture_output=True,
                text=True,
                env=self._command_environment(),
            )

    def stop(self, *, grace_seconds: float = 10.0) -> bool:
        """Stop only the server process started by this deployment.

        Args:
          grace_seconds: How long to wait after terminating before killing.

        Returns:
          stopped: Whether this deployment had a server to stop.

        """
        if self._server_process is None:
            return False
        self._server_process.terminate()
        try:
            self._server_process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            self._server_process.kill()
            self._server_process.wait()
        self._server_process = None
        return True

    def _server_flags(self, url: str) -> list[str]:
        """Return the host, port, and auth flags a started server needs."""
        target = self._require_target()
        parsed = urlsplit(url)
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        if parsed.hostname is None or parsed.port is None:
            raise RuntimeError(
                "started Trackinizer target requires a URL with host and port",
            )
        authenticated = target.auth_mode == "authenticated"
        if authenticated and (
            not target.service_key_name or not target.service_key_dir
        ):
            raise RuntimeError(
                "authenticated started Trackinizer target requires "
                "service_key_name and service_key_dir",
            )
        # pragma: no mutate end
        return [
            "--host",
            parsed.hostname,
            "--port",
            str(parsed.port),
            "--auth" if authenticated else "--no-auth",
            "--log-level",
            "INFO",
        ]

    def _server_environment(self) -> dict[str, str]:
        """Return the server's environment, granting the service key when set."""
        target = self._require_target()
        environment = self._command_environment()
        if target.service_key_name and target.service_key_dir:
            environment["TRACKINIZER_SERVICE_KEYS"] = (
                f"{target.service_key_name}:writer"
            )
            environment["TRACKINIZER_SERVICE_KEY_DIR"] = str(target.service_key_dir)
            target.service_key_dir.mkdir(parents=True, exist_ok=True)
        return environment

    def _command_environment(self) -> dict[str, str]:
        """Build the isolated environment used to run the native server."""
        target = self._require_target()
        if self.environment is not None:
            return dict(self.environment)
        environment = {
            name: value
            for name, value in os.environ.items()
            if name not in target.trax_environment_unset
        }
        if target.home is not None:
            environment.update(
                relocated_base_dir_variables(target.home, bases=("config",)),
            )
        return environment

    def _require_target(self) -> TrackinizerGraph:
        """Return the bound graph destination."""
        if self.target is None:
            raise RuntimeError(
                "Trackinizer deployment requires a bound graph target",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        return self.target

    def _require_probe(self) -> Callable[[str, float], dict[str, PlainTree]]:
        """Return the bound readiness probe."""
        if self._probe is None:
            raise RuntimeError(
                "Trackinizer deployment requires a bound readiness probe",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        return self._probe


__all__ = ["LocalTrackinizerDeployment"]
