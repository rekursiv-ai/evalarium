"""Configgle runtime, budget, and native target specifications."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import field
from pathlib import Path
from typing import Self, TypedDict, cast, override

import os
import re
import shlex

from configgle import Fig, Makeable
from treekle import from_plain

from evalarium.lib.userdirs import base_dir_variables, relocated_base_dir_variables


def normalize_duration(value: float | str | None, name: str) -> float | None:
    """Parse a duration into seconds.

    Args:
      value: Seconds; ``M:S`` or ``H:M:S``; or an amount with an ``s``, ``m``,
        or ``h`` unit (``8m``, ``1.5h``).
      name: The setting's name, for errors.

    Returns:
      seconds: The duration, or ``None`` when ``value`` is.

    Raises:
      TypeError: If ``value`` is a bool.
      ValueError: If ``value`` is malformed or negative.

    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, str) and ":" in value:
        parts = [float(part) for part in value.split(":")]
        if len(parts) not in {2, 3}:
            raise ValueError(f"{name} must be seconds, H:M:S, or a unit duration")
        result = cast(
            float,
            sum(part * 60**power for power, part in enumerate(reversed(parts))),
        )
    elif isinstance(value, str) and (
        match := re.fullmatch(
            r"(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>[smh])",
            value.strip().lower(),
        )
    ):
        result = float(match["amount"]) * {"s": 1, "m": 60, "h": 3600}[match["unit"]]
    else:
        result = float(value)
    if result < 0:
        raise ValueError(f"{name} must not be negative")
    return result


class _ResourceBudget(TypedDict, total=False):
    """The ``resource_budget`` section of an eval's controls."""

    max_duration_seconds: float | str | None
    max_cost_usd: float | None


class ExecutionBudget:
    """Normalized execution bounds for one eval run."""

    class Config(Fig["ExecutionBudget"]):
        max_duration_seconds: float | str | None = None
        """Maximum wall-clock duration in seconds (also accepts '8m', '1:30')."""

        max_cost_usd: float | None = None
        """Maximum monetary spend in USD; None means unbounded."""

        @override
        def finalize(self) -> Self:
            if isinstance(self.max_duration_seconds, str):
                self.max_duration_seconds = normalize_duration(
                    self.max_duration_seconds,
                    "max_duration_seconds",
                )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        if config.max_cost_usd is not None and config.max_cost_usd < 0:
            raise ValueError(
                "max_cost_usd must not be negative",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.max_duration_seconds = normalize_duration(
            config.max_duration_seconds,
            "max_duration_seconds",
        )
        self.max_cost_usd = config.max_cost_usd

    @classmethod
    def from_controls(
        cls,
        controls: Mapping[str, object],
        *,
        budget_usd: float | None = None,
    ) -> ExecutionBudget:
        """Build a budget from an eval's controls mapping.

        Args:
          controls: The controls; their ``resource_budget`` sets the bounds.
          budget_usd: A spend cap; the lower of it and the controls' cap wins.

        Returns:
          budget: The bounds.

        Raises:
          ValueError: If ``budget_usd`` is negative.

        """
        raw = from_plain(
            controls.get("resource_budget"),
            _ResourceBudget,
            default=_ResourceBudget(),
        )
        cost = raw.get("max_cost_usd")
        if budget_usd is not None:
            if budget_usd < 0:
                raise ValueError(
                    "eval budget_usd must not be negative",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                )
            cost = budget_usd if cost is None else min(cost, budget_usd)
        config = cls.Config()
        config.max_duration_seconds = normalize_duration(
            raw.get("max_duration_seconds"),
            "max_duration_seconds",
        )
        config.max_cost_usd = cost
        return config.make()

    def bounded_duration(self, requested: float | str | None) -> float | None:
        """Return a requested duration, checked against this budget.

        Args:
          requested: The duration asked for, in any form ``normalize_duration``
            reads; ``None`` asks for the budget's own bound.

        Returns:
          seconds: The requested duration, or the budget's bound.

        Raises:
          ValueError: If the request exceeds the budget.

        """
        value = normalize_duration(requested, "time_limit")
        if value is None:
            return self.max_duration_seconds
        if self.max_duration_seconds is not None and value > self.max_duration_seconds:
            raise ValueError(
                "requested execution time exceeds eval max_duration_seconds: "  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                f"{value} > {self.max_duration_seconds}",
            )
        return value


class SagentSettings:
    """Sagent model configuration for campaign runs."""

    class Config(Fig["SagentSettings"]):
        model_provider: str = ""
        """Model provider identifier used by Sagent (empty = use Sagent default)."""

        model: str = ""
        """Model name used by Sagent (empty = use Sagent default)."""

        effort: str = ""
        """Reasoning effort level passed to Sagent (empty = use Sagent default)."""

        extra_args: tuple[str, ...] = ()
        """Additional opaque CLI arguments forwarded to Sagent via KnowOp."""

    def __init__(self, config: Config) -> None:
        if config.model_provider and not config.model_provider.strip():
            raise ValueError(
                "Sagent model_provider must not be empty when set",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if config.model and not config.model.strip():
            raise ValueError(
                "Sagent model must not be empty when set",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.model_provider = config.model_provider
        self.model = config.model
        self.effort = config.effort
        self.extra_args = config.extra_args

    def as_cli_args(self) -> tuple[str, ...]:
        """Render non-empty Sagent settings as opaque CLI flags.

        Returns:
          args: ``--provider``, ``--model``, and ``--effort`` for each set value,
            then the extra arguments.

        """
        args: list[str] = []
        for flag, value in (
            ("--provider", self.model_provider),
            ("--model", self.model),
            ("--effort", self.effort),
        ):
            if value:
                args.extend((flag, value))
        return (*args, *self.extra_args)


class NativeRuntimeTarget:
    """One pinned native repository checkout used by a campaign or eval."""

    class Config(Fig["NativeRuntimeTarget"]):
        owner: str = ""
        """Owning Rekursiv repository name (e.g. 'priml', 'sagent')."""

        repository: Path | None = None
        """Absolute path to the native repository checkout."""

        revision: str = ""
        """Pinned git commit SHA or revision string."""

        python: Path | None = None
        """Optional Python interpreter path for this native runtime."""

        executable: Path | None = None
        """Optional CLI executable path for this native runtime."""

        source_paths: tuple[Path, ...] = ()
        """Source directories verified against the pinned revision."""

        imports: tuple[str, ...] = ()
        """Module import paths required during preflight."""

        capabilities: tuple[str, ...] = ()
        """Declared native capability tags."""

        source_branch: str | None = None
        """Optional expected git branch name."""

        allow_dirty: bool = False
        """Whether uncommitted tracked changes are allowed."""

        approved_dirty_patch_sha256: str = ""
        """Optional SHA-256 digest of an approved dirty patch."""

        allowed_untracked_prefixes: tuple[str, ...] = ()
        """Untracked path prefixes permitted during preflight."""

    def __init__(self, config: Config) -> None:
        if not config.owner.strip() or not config.revision.strip():
            raise ValueError(
                "native runtime owner and revision must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        repository = config.repository
        if repository is None or not repository.is_absolute():
            raise ValueError(
                "native runtime repository must be an absolute path",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if config.python is None and config.executable is None:
            raise ValueError(
                "native runtime needs a python or executable entrypoint",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if config.approved_dirty_patch_sha256:
            if not re.fullmatch(r"[0-9a-fA-F]{64}", config.approved_dirty_patch_sha256):
                raise ValueError(
                    "approved_dirty_patch_sha256 must be a SHA-256 hex digest",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                )
            if not config.allow_dirty:
                raise ValueError(
                    "approved_dirty_patch_sha256 requires allow_dirty=True",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
                )
        self.config = config
        self.owner = config.owner
        self.repository = repository
        self.revision = config.revision
        self.python = config.python
        self.executable = config.executable
        self.source_paths = config.source_paths
        self.imports = config.imports
        self.capabilities = config.capabilities
        self.source_branch = config.source_branch
        self.allow_dirty = config.allow_dirty
        self.approved_dirty_patch_sha256 = config.approved_dirty_patch_sha256
        self.allowed_untracked_prefixes = config.allowed_untracked_prefixes


class TrackinizerTarget:
    """Configuration for one isolated Trackinizer server/graph target."""

    class Config(Fig["TrackinizerTarget"]):
        name: str = ""
        """Logical target identifier (e.g. 'baseline', 'systemone')."""

        command: tuple[str, ...] = ()
        """Command tuple invoking the Trackinizer server binary."""

        trax_command: tuple[str, ...] = ()
        """Command tuple invoking the trax CLI binary."""

        trax_environment_unset: tuple[str, ...] = ()
        """Environment variable names cleared before running trax."""

        database_args: tuple[str, ...] = ()
        """Extra database flags passed to Trackinizer (e.g. pglite datadir)."""

        profile: str = ""
        """Named trax profile selected for authenticated calls."""

        url: str = ""
        """HTTP endpoint URL for the Trackinizer server."""

        graph: str = ""
        """Durable graph identifier isolating runs across treatments."""

        auth_mode: str = ""
        """Authentication mode expected by the target server ('' = unset)."""

        repository: Path | None = None
        """Path to the Trackinizer repository checkout."""

        revision: str | None = None
        """Pinned Trackinizer git revision."""

        source_branch: str | None = None
        """Optional expected Trackinizer git branch name."""

        capabilities: tuple[str, ...] = ()
        """Declared native Trackinizer lifecycle capabilities."""

        home: Path | None = None
        """Folder whose config directory holds this target's isolated trax profiles."""

        service_key_name: str = ""
        """Optional service key name for authenticated targets."""

        service_key_dir: Path | None = None
        """Optional directory holding service keys for authenticated targets."""

        start_server: bool = False
        """Whether the lifecycle adapter owns server startup and shutdown."""

        allow_dirty: bool = False
        """Whether a dirty Trackinizer checkout is permitted."""

        isolate_datadir_per_run: bool = False
        """Whether each run receives a dedicated database directory."""

        readiness_kind: str = ""
        """Optional entity kind checked by the readiness gate."""

        readiness_min_rows: int = 0
        """Minimum row count required for the readiness gate to pass."""

        initial_export: Path | None = None
        """Optional immutable graph export restored before server start."""

        final_export: bool = False
        """Whether to export the final graph after execution completes."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip():
            raise ValueError(
                "Trackinizer target name must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if config.readiness_min_rows < 0:
            raise ValueError(
                "readiness_min_rows must not be negative",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        for field_name, path in (
            ("repository", config.repository),
            ("home", config.home),
            ("service_key_dir", config.service_key_dir),
        ):
            if path is not None and not path.is_absolute():
                raise ValueError(f"Trackinizer {field_name} path must be absolute")
        if config.revision is not None and not config.revision.strip():
            raise ValueError(
                "Trackinizer revision must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if config.auth_mode not in {"", "authenticated", "no-auth"}:
            raise ValueError(
                "Trackinizer auth_mode must be 'authenticated' or 'no-auth'",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if any(not item for item in config.trax_command):
            raise ValueError(
                "Trackinizer trax command must not contain empty arguments",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if any(not item or "=" in item for item in config.trax_environment_unset):
            raise ValueError(
                "Trackinizer trax environment names must be non-empty names",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if config.readiness_kind and not config.readiness_kind.strip():
            raise ValueError(
                "Trackinizer readiness_kind must not be empty",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.config = config
        self.name = config.name
        self.command = config.command
        self.trax_command = config.trax_command
        self.trax_environment_unset = config.trax_environment_unset
        self.database_args = config.database_args
        self.profile = config.profile
        self.url = config.url
        self.graph = config.graph
        self.auth_mode = config.auth_mode
        self.repository = config.repository
        self.revision = config.revision
        self.source_branch = config.source_branch
        self.capabilities = config.capabilities
        self.home = config.home
        self.service_key_name = config.service_key_name
        self.service_key_dir = config.service_key_dir
        self.start_server = config.start_server
        self.allow_dirty = config.allow_dirty
        self.isolate_datadir_per_run = config.isolate_datadir_per_run
        self.readiness_kind = config.readiness_kind
        self.readiness_min_rows = config.readiness_min_rows
        self.initial_export = config.initial_export
        self.final_export = config.final_export

    def trax_invocation(self) -> str:
        """Return a shell-safe command for the selected native ``trax`` client.

        Returns:
          command: ``env`` clearing the unset variables and setting
            ``execution_environment``, then the trax command.

        """
        command = self.trax_command or self.command or ("trax",)
        unset = [arg for name in self.trax_environment_unset for arg in ("-u", name)]
        assignments = [
            f"{name}={value}" for name, value in self.execution_environment().items()
        ]
        return shlex.join(["env", *unset, *assignments, *command])

    def identity(self) -> tuple[object, ...]:
        """Return the durable identity used to distinguish graph targets.

        Returns:
          identity: The database arguments, profile, URL, graph, and auth mode.

        """
        return (self.database_args, self.profile, self.url, self.graph, self.auth_mode)

    def endpoint_url(self) -> str:
        """Expose the target endpoint URL.

        Returns:
          url: The server's URL; empty when unset.

        """
        return self.url

    def execution_context(self) -> dict[str, str]:
        """Return target values for instructions and receipts.

        Returns:
          context: Each set target value under a human-readable label, and the
            trax invocation.

        """
        values: dict[str, str] = {}
        if self.repository is not None:
            values["Trackinizer source"] = str(self.repository)
        if self.profile:
            values["active graph profile"] = self.profile
        if self.url:
            values["Trackinizer URL"] = self.url
        if self.graph:
            values["graph target"] = self.graph
        if self.auth_mode:
            values["Trackinizer auth mode"] = self.auth_mode
        if self.home is not None:
            values["Trackinizer home"] = str(self.home)
        if self.readiness_kind:
            values["Trackinizer readiness probe"] = (
                f"{self.readiness_kind} >= {self.readiness_min_rows} rows"
            )
        values["Trax executable"] = self.trax_invocation()
        return values

    def execution_environment(self) -> dict[str, str]:
        """Return the selected target's non-secret client environment.

        Returns:
          environment: The config directory under ``home``, and the URL,
            profile, and service key file, each when set.

        """
        values = (
            {}
            if self.home is None
            else relocated_base_dir_variables(self.home, bases=("config",))
        )
        if self.url:
            values["TRACKINIZER_URL"] = self.url
        if self.profile:
            values["TRACKINIZER_PROFILE"] = self.profile
        if self.service_key_dir is not None and self.service_key_name:
            values["TRACKINIZER_TOKEN_FILE"] = str(
                self.service_key_dir / self.service_key_name,
            )
        return values

    def secret_execution_environment(self) -> dict[str, str]:
        """Return secrets needed to connect a native worker, without logging them.

        Returns:
          environment: ``TRACKINIZER_TOKEN`` from the service key, if one is set.

        Raises:
          RuntimeError: If the set service key is missing or empty.

        """
        if self.service_key_dir is None or not self.service_key_name:
            return {}
        path = self.service_key_dir / self.service_key_name
        if not path.is_file():
            raise RuntimeError(f"Trackinizer service key was not created: {path}")
        token = path.read_bytes().decode().strip()
        if not token:
            raise RuntimeError(f"Trackinizer service key is empty: {path}")
        return {"TRACKINIZER_TOKEN": token}


class KnowOpRuntime:
    """KnowOp session placement and lifecycle policy."""

    class Config(Fig["KnowOpRuntime"]):
        profile: str = ""
        """KnowOp profile name (e.g. 'alpha.knowop.ai')."""

        host: str = ""
        """Target KnowOp host identifier."""

        remote_cwd: str = ""
        """Remote working directory for submitted sessions."""

        filesystem_scope: str = ""
        """Filesystem isolation scope declared for the session."""

        network_scope: str = ""
        """Network isolation scope declared for the session."""

        session_environment_mode: str = "prompt"
        """How session environment values are delivered ('prompt' or 'native')."""

        session_environment: MutableMapping[str, str] = field(
            default_factory=dict[str, str],
        )
        """Explicit non-secret variables passed to the remote session."""

        shutdown_grace_seconds: float = 0.0
        """Seconds to wait during graceful session shutdown."""

        connection_check: bool = False
        """Whether to verify the approved KnowOp host before submission."""

        manage_host: bool = False
        """Whether host management is explicitly opted in."""

    def __init__(self, config: Config) -> None:
        if config.session_environment_mode not in {"prompt", "native"}:
            raise ValueError(
                "KnowOp session_environment_mode must be 'prompt' or 'native'",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        if config.shutdown_grace_seconds < 0:
            raise ValueError(
                "shutdown_grace_seconds must not be negative",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
            )
        self.config = config
        self.profile = config.profile
        self.host = config.host


class RuntimeBinding:
    """Operator-supplied runtime topology bound into an eval."""

    class Config(Fig["RuntimeBinding"]):
        knowop: Makeable[KnowOpRuntime] = field(default_factory=KnowOpRuntime.Config)
        """KnowOp placement and session settings."""

        sagent: Makeable[SagentSettings] = field(default_factory=SagentSettings.Config)
        """Default Sagent provider, model, and effort settings."""

        targets: MutableMapping[str, Makeable[TrackinizerTarget]] = field(
            default_factory=dict[str, Makeable[TrackinizerTarget]],
        )
        """Named Trackinizer targets keyed by logical target name."""

        native_runtimes: MutableMapping[str, Makeable[NativeRuntimeTarget]] = field(
            default_factory=dict[str, Makeable[NativeRuntimeTarget]],
        )
        """Pinned native repository checkouts keyed by owner."""

        require_native_runtimes: bool = False
        """Whether missing or mismatched native checkouts fail preflight."""

        values: MutableMapping[str, str] = field(default_factory=dict[str, str])
        """Additional operator-supplied scalar bindings."""

        launcher_environment: MutableMapping[str, str] = field(
            default_factory=dict[str, str],
        )
        """Explicit non-secret environment variables for the local launcher."""

        launcher_environment_inherit: tuple[str, ...] = (
            "PATH",
            "USER",
            "LANG",
            "LC_ALL",
        )
        """Shell variables the launcher inherits, beside the base directory ones."""

        launcher_environment_required: tuple[str, ...] = ("HOME", "PATH")
        """Shell environment variable names required for launch."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.knowop = config.knowop.make()
        self.sagent = config.sagent.make()
        self.targets = {name: cfg.make() for name, cfg in config.targets.items()}
        self.native_runtimes = {
            name: cfg.make() for name, cfg in config.native_runtimes.items()
        }
        self.require_native_runtimes = config.require_native_runtimes
        self.values = dict(config.values)

    def local_launcher_environment(self) -> dict[str, str]:
        """Build the explicit environment passed to local launcher processes.

        Returns:
          environment: The inherited and base directory variables as set now,
            overlaid with the explicit launcher variables.

        Raises:
          ValueError: If a required variable is missing or empty.

        """
        env = {
            name: os.environ[name]
            for name in self.config.launcher_environment_inherit
            if name in os.environ
        }
        env.update(base_dir_variables())
        env.update(self.config.launcher_environment)
        missing = [
            name
            for name in self.config.launcher_environment_required
            if name not in env or not env[name]
        ]
        if missing:
            raise ValueError(
                "missing required launcher environment variables: "
                + ", ".join(missing),
            )
        return env


__all__ = [
    "ExecutionBudget",
    "KnowOpRuntime",
    "NativeRuntimeTarget",
    "RuntimeBinding",
    "SagentSettings",
    "TrackinizerTarget",
    "normalize_duration",
]
