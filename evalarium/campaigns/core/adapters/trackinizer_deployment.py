"""Local deployment mechanics for a native Trackinizer target.

This module is deliberately separate from the Trackinizer lifecycle adapter.
The lifecycle adapter invokes Trackinizer's native commands; this component
owns the optional local process used to make that target reachable. KnowOp or
another deployment runner can replace it without changing campaign code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import os
import subprocess
import time


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from evalarium.campaigns.core.adapters.trackinizer import TrackinizerTarget


class LocalTrackinizerDeployment:
    """Start, configure, and stop a local Trackinizer process when requested.

    The native Trackinizer branch owns database and server behavior, but its
    native contract leaves process placement and lifecycle to the caller.
    Rekursiv needs this small deployment layer for campaign-local isolation.
    """

    def __init__(
        self,
        target: TrackinizerTarget,
        *,
        environment: Mapping[str, str] | None,
        probe: Callable[..., dict],
        probe_timeout: float,
    ) -> None:
        """Store the target and the native readiness probe."""
        self.target = target
        self.environment = environment
        self._probe = probe
        self.probe_timeout = probe_timeout
        self._server_process: subprocess.Popen[bytes] | None = None

    def database_args_for_run(self, evidence_dir: Path) -> tuple[str, ...]:
        """Give an isolated campaign run its own database directory."""
        args = tuple(self.target.database_args)
        if not self.target.isolate_datadir_per_run:
            return args
        try:
            index = args.index("--datadir")
            args[index + 1]
        except (ValueError, IndexError) as error:
            raise RuntimeError(
                "per-run Trackinizer isolation requires --datadir in database_args",
            ) from error
        updated = list(args)
        updated[index + 1] = str((evidence_dir / "trackinizer-data").resolve())
        return tuple(updated)

    def ensure_server(
        self,
        *,
        evidence_dir: Path,
        database_args: tuple[str, ...],
    ) -> None:
        """Reuse or start the selected native server and wait until reachable."""
        if not self.target.url:
            return
        try:
            self._probe(self.target.url, timeout=self.probe_timeout)
            if self.target.isolate_datadir_per_run:
                raise RuntimeError(  # noqa: TRY301 -- explicit readiness failure in polling loop
                    f"Trackinizer endpoint already in use for isolated run: {self.target.url}",
                )
            return
        except RuntimeError:
            if not self.target.start_server:
                raise
        parsed = urlsplit(self.target.url)
        if parsed.hostname is None or parsed.port is None:
            raise RuntimeError(
                "started Trackinizer target requires a URL with host and port",
            )
        if self.target.auth_mode == "authenticated" and (
            not self.target.service_key_name or not self.target.service_key_dir
        ):
            raise RuntimeError(
                "authenticated started Trackinizer target requires service_key_name and service_key_dir",
            )
        environment = dict(self._command_environment())
        if self.target.service_key_name and self.target.service_key_dir:
            environment["TRACKINIZER_SERVICE_KEYS"] = (
                f"{self.target.service_key_name}:writer"
            )
            environment["TRACKINIZER_SERVICE_KEY_DIR"] = str(
                self.target.service_key_dir,
            )
            self.target.service_key_dir.mkdir(parents=True, exist_ok=True)
        log = evidence_dir / "trackinizer-server.log"
        command = [
            *self.target.command,
            *database_args,
            "--host",
            parsed.hostname,
            "--port",
            str(parsed.port),
            "--auth" if self.target.auth_mode == "authenticated" else "--no-auth",
            "--log-level",
            "INFO",
        ]
        with log.open("w", encoding="utf-8") as handle:
            self._server_process = subprocess.Popen(  # noqa: S603 -- validated Trackinizer server CLI
                command,
                stdout=handle,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        for _ in range(60):
            try:
                self._probe(self.target.url, timeout=self.probe_timeout)
                return
            except RuntimeError:
                if self._server_process.poll() is not None:
                    raise RuntimeError(
                        f"Trackinizer server exited; see {log}",
                    ) from None
                time.sleep(0.5)
        self.stop()
        raise RuntimeError(
            f"Trackinizer server did not become ready at {self.target.url}",
        )

    def configure_profile(self) -> None:
        """Point native ``trax`` at this campaign's authenticated server."""
        if self.target.auth_mode != "authenticated":
            return
        if not self.target.profile or not self.target.url:
            raise RuntimeError(
                "authenticated Trackinizer target requires profile and URL",
            )
        if not self.target.service_key_name or not self.target.service_key_dir:
            raise RuntimeError(
                "authenticated Trackinizer target requires a service key",
            )
        key_path = self.target.service_key_dir / self.target.service_key_name
        if not key_path.is_file():
            raise RuntimeError(f"Trackinizer service key was not created: {key_path}")
        trax = (
            self.target.trax_command[0]
            if self.target.trax_command
            else self.target.command[0]
        )
        environment = self._command_environment()
        for field, value in (
            ("url", self.target.url),
            ("token", key_path.read_text(encoding="utf-8").strip()),
        ):
            subprocess.run(  # noqa: S603 -- validated Trackinizer server CLI
                [trax, "profile", self.target.profile, field, "to", value],
                check=True,
                capture_output=True,
                text=True,
                env=environment,
            )

    def stop(self) -> bool:
        """Stop only the server process started by this deployment."""
        if self._server_process is None:
            return False
        self._server_process.terminate()
        try:
            self._server_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._server_process.kill()
            self._server_process.wait()
        self._server_process = None
        return True

    def _command_environment(self) -> dict[str, str]:
        """Build the isolated environment used to start the native server."""
        if self.environment is not None:
            return dict(self.environment)
        environment = dict(os.environ)
        for name in self.target.trax_environment_unset:
            environment.pop(name, None)
        if self.target.config_home is not None:
            environment["XDG_CONFIG_HOME"] = str(self.target.config_home)
        return environment
