"""Configgle runtime, budget, and native target specifications."""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import field
from pathlib import Path
from typing import Any, Self, override

import os
import re
import shlex

from configgle import Fig, Makeable


_DURATION_SUFFIX = re.compile(r"^(?P<amount>\d+(?:\.\d+)?)\s*(?P<unit>[smh])$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def normalize_duration(value: float | str | None, name: str) -> float | None:
    """Parse seconds, H:M:S, or compact unit durations ('8m', '1.5h') into seconds."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a number")
    if isinstance(value, str) and ":" in value:
        parts = [float(part) for part in value.split(":")]
        if len(parts) == 2:
            result = parts[0] * 60 + parts[1]
        elif len(parts) == 3:
            result = parts[0] * 3600 + parts[1] * 60 + parts[2]
        else:
            raise ValueError(f"{name} must be seconds, H:M:S, or a unit duration")
    elif isinstance(value, str):
        match = _DURATION_SUFFIX.fullmatch(value.strip().lower())
        if match:
            amount = float(match.group("amount"))
            result = amount * {"s": 1, "m": 60, "h": 3600}[match.group("unit")]
        else:
            result = float(value)
    else:
        result = float(value)
    if result < 0:
        raise ValueError(f"{name} must not be negative")
    return result


class ExecutionBudget:
    """Normalized execution bounds for one eval run."""

    class Config(Fig["ExecutionBudget"]):
        max_duration_seconds: float | int | str | None = None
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
        duration = normalize_duration(
            config.max_duration_seconds,
            "max_duration_seconds",
        )
        cost = config.max_cost_usd
        if cost is not None and cost < 0:
            raise ValueError("max_cost_usd must not be negative")
        self.max_duration_seconds: float | None = duration
        self.max_cost_usd: float | None = cost

    @classmethod
    def from_controls(
        cls,
        controls: Mapping[str, object],
        *,
        budget_usd: float | None = None,
    ) -> ExecutionBudget:
        """Build an ExecutionBudget from a legacy controls mapping."""
        raw = controls.get("resource_budget", {})
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise TypeError("eval controls.resource_budget must be a mapping")
        cfg = cls.Config()
        cfg.max_duration_seconds = normalize_duration(
            raw.get("max_duration_seconds"),
            "max_duration_seconds",  # type: ignore[arg-type]
        )
        cost = normalize_duration(raw.get("max_cost_usd"), "max_cost_usd")  # type: ignore[arg-type]
        if budget_usd is not None:
            if budget_usd < 0:
                raise ValueError("eval budget_usd must not be negative")
            cost = budget_usd if cost is None else min(cost, budget_usd)
        cfg.max_cost_usd = cost
        return cfg.make()

    def bounded_duration(self, requested: object | None) -> float | None:
        """Return a requested duration, bounded by this budget when present."""
        value = normalize_duration(requested, "time_limit")  # type: ignore[arg-type]
        if value is None:
            return self.max_duration_seconds
        if self.max_duration_seconds is not None and value > self.max_duration_seconds:
            raise ValueError(
                "requested execution time exceeds eval max_duration_seconds: "
                f"{value} > {self.max_duration_seconds}",
            )
        return value


class SagentSettings:
    """Sagent model configuration for campaign runs."""

    class Config(Fig["SagentSettings"]):
        model_provider: str | None = None
        """Model provider identifier used by Sagent (None = use Sagent default)."""

        model: str | None = None
        """Model name used by Sagent (None = use Sagent default)."""

        effort: str | None = None
        """Reasoning effort level passed to Sagent (None = use Sagent default)."""

        extra_args: tuple[str, ...] = ()
        """Additional opaque CLI arguments forwarded to Sagent via KnowOp."""

    def __init__(self, config: Config) -> None:
        if config.model_provider is not None and not config.model_provider.strip():
            raise ValueError("Sagent model_provider must not be empty when set")
        if config.model is not None and not config.model.strip():
            raise ValueError("Sagent model must not be empty when set")
        self.model_provider = config.model_provider
        self.model = config.model
        self.effort = config.effort
        self.extra_args = tuple(config.extra_args)

    def as_cli_args(self) -> tuple[str, ...]:
        """Render non-empty Sagent settings as opaque CLI flags."""
        args: list[str] = []
        if self.model_provider:
            args.extend(("--provider", self.model_provider))
        if self.model:
            args.extend(("--model", self.model))
        if self.effort:
            args.extend(("--effort", self.effort))
        args.extend(self.extra_args)
        return tuple(args)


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

        approved_dirty_patch_sha256: str | None = None
        """Optional SHA-256 digest of an approved dirty patch."""

        allowed_untracked_prefixes: tuple[str, ...] = ()
        """Untracked path prefixes permitted during preflight."""

    def __init__(self, config: Config) -> None:
        if not config.owner.strip() or not config.revision.strip():
            raise ValueError("native runtime owner and revision must not be empty")
        if config.repository is None or not config.repository.is_absolute():
            raise ValueError("native runtime repository must be an absolute path")
        if config.python is None and config.executable is None:
            raise ValueError("native runtime needs a python or executable entrypoint")
        if config.approved_dirty_patch_sha256 is not None:
            if not _SHA256_RE.fullmatch(config.approved_dirty_patch_sha256):
                raise ValueError(
                    "approved_dirty_patch_sha256 must be a SHA-256 hex digest",
                )
            if not config.allow_dirty:
                raise ValueError(
                    "approved_dirty_patch_sha256 requires allow_dirty=True",
                )
        self.config = config
        self.owner = config.owner
        self.repository = config.repository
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

        profile: str | None = None
        """Named trax profile selected for authenticated calls."""

        url: str | None = None
        """HTTP endpoint URL for the Trackinizer server."""

        graph: str | None = None
        """Durable graph identifier isolating runs across treatments."""

        auth_mode: str | None = None
        """Authentication mode expected by the target server."""

        repository: Path | None = None
        """Path to the Trackinizer repository checkout."""

        revision: str | None = None
        """Pinned Trackinizer git revision."""

        source_branch: str | None = None
        """Optional expected Trackinizer git branch name."""

        capabilities: tuple[str, ...] = ()
        """Declared native Trackinizer lifecycle capabilities."""

        config_home: Path | None = None
        """Optional XDG/config home directory for isolated trax profiles."""

        service_key_name: str | None = None
        """Optional service key name for authenticated targets."""

        service_key_dir: Path | None = None
        """Optional directory holding service keys for authenticated targets."""

        deployment: Callable[..., Any] | None = None
        """Optional callable deployment factory (round-tripped by treekle)."""

        start_server: bool = False
        """Whether the lifecycle adapter owns server startup and shutdown."""

        allow_dirty: bool = False
        """Whether a dirty Trackinizer checkout is permitted."""

        isolate_datadir_per_run: bool = False
        """Whether each run receives a dedicated database directory."""

        readiness_kind: str | None = None
        """Optional entity kind checked by the readiness gate."""

        readiness_min_rows: int = 0
        """Minimum row count required for the readiness gate to pass."""

        initial_export: Path | None = None
        """Optional immutable graph export restored before server start."""

        final_export: bool = False
        """Whether to export the final graph after execution completes."""

    def __init__(self, config: Config) -> None:
        if not config.name.strip():
            raise ValueError("Trackinizer target name must not be empty")
        if config.readiness_min_rows < 0:
            raise ValueError("readiness_min_rows must not be negative")
        if config.repository is not None and not config.repository.is_absolute():
            raise ValueError("Trackinizer repository path must be absolute")
        for field_name, path in (
            ("config_home", config.config_home),
            ("service_key_dir", config.service_key_dir),
        ):
            if path is not None and not path.is_absolute():
                raise ValueError(f"Trackinizer {field_name} path must be absolute")
        if config.revision is not None and not config.revision.strip():
            raise ValueError("Trackinizer revision must not be empty")
        if config.auth_mode is not None and config.auth_mode not in {
            "authenticated",
            "no-auth",
        }:
            raise ValueError(
                "Trackinizer auth_mode must be 'authenticated' or 'no-auth'",
            )
        if any(not item for item in config.trax_command):
            raise ValueError(
                "Trackinizer trax command must not contain empty arguments",
            )
        if any(not item or "=" in item for item in config.trax_environment_unset):
            raise ValueError(
                "Trackinizer trax environment names must be non-empty names",
            )
        if config.readiness_kind is not None and not config.readiness_kind.strip():
            raise ValueError("Trackinizer readiness_kind must not be empty")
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
        self.config_home = config.config_home
        self.service_key_name = config.service_key_name
        self.service_key_dir = config.service_key_dir
        self.deployment = config.deployment
        self.start_server = config.start_server
        self.allow_dirty = config.allow_dirty
        self.isolate_datadir_per_run = config.isolate_datadir_per_run
        self.readiness_kind = config.readiness_kind
        self.readiness_min_rows = config.readiness_min_rows
        self.initial_export = config.initial_export
        self.final_export = config.final_export

    def trax_invocation(self) -> str:
        """Return a shell-safe command for the selected native ``trax`` client."""
        command = self.trax_command or self.command or ("trax",)
        prefix = ["env"]
        for name in self.trax_environment_unset:
            prefix.extend(("-u", name))
        if self.config_home is not None:
            prefix.append(f"XDG_CONFIG_HOME={self.config_home}")
        if self.url:
            prefix.append(f"TRACKINIZER_URL={self.url}")
        if self.profile:
            prefix.append(f"TRACKINIZER_PROFILE={self.profile}")
        if self.service_key_dir is not None and self.service_key_name:
            prefix.append(
                f"TRACKINIZER_TOKEN_FILE={self.service_key_dir / self.service_key_name}",
            )
        return shlex.join([*prefix, *command])

    def identity(self) -> tuple[object, ...]:
        """Return the durable identity used to distinguish graph targets."""
        return (self.database_args, self.profile, self.url, self.graph, self.auth_mode)

    def endpoint_url(self) -> str | None:
        """Expose the target endpoint URL."""
        return self.url

    def execution_context(self) -> dict[str, str]:
        """Return target values for instructions and receipts."""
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
        if self.config_home:
            values["Trackinizer config home"] = str(self.config_home)
        if self.readiness_kind:
            values["Trackinizer readiness probe"] = (
                f"{self.readiness_kind} >= {self.readiness_min_rows} rows"
            )
        values["Trax executable"] = self.trax_invocation()
        return values

    def execution_environment(self) -> dict[str, str]:
        """Return the selected target's non-secret client environment."""
        values: dict[str, str] = {}
        if self.config_home is not None:
            values["XDG_CONFIG_HOME"] = str(self.config_home)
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
        """Return secrets needed to connect a native worker, without logging them."""
        if self.service_key_dir is None or not self.service_key_name:
            return {}
        path = self.service_key_dir / self.service_key_name
        if not path.is_file():
            raise RuntimeError(f"Trackinizer service key was not created: {path}")
        token = path.read_text(encoding="utf-8").strip()
        if not token:
            raise RuntimeError(f"Trackinizer service key is empty: {path}")
        return {"TRACKINIZER_TOKEN": token}


class KnowOpRuntime:
    """KnowOp session placement and lifecycle policy."""

    class Config(Fig["KnowOpRuntime"]):
        profile: str | None = None
        """KnowOp profile name (e.g. 'alpha.knowop.ai')."""

        host: str | None = None
        """Target KnowOp host identifier."""

        remote_cwd: str | None = None
        """Remote working directory for submitted sessions."""

        filesystem_scope: str | None = None
        """Filesystem isolation scope declared for the session."""

        network_scope: str | None = None
        """Network isolation scope declared for the session."""

        session_environment_mode: str = "prompt"
        """How session environment values are delivered ('prompt' or 'native')."""

        session_environment: MutableMapping[str, str] = field(default_factory=dict)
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
                "KnowOp session_environment_mode must be 'prompt' or 'native'",
            )
        if config.shutdown_grace_seconds < 0:
            raise ValueError("shutdown_grace_seconds must not be negative")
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
            default_factory=dict,
        )
        """Named Trackinizer targets keyed by logical target name."""

        native_runtimes: MutableMapping[str, Makeable[NativeRuntimeTarget]] = field(
            default_factory=dict,
        )
        """Pinned native repository checkouts keyed by owner."""

        require_native_runtimes: bool = False
        """Whether missing or mismatched native checkouts fail preflight."""

        values: MutableMapping[str, str] = field(default_factory=dict)
        """Additional operator-supplied scalar bindings."""

        launcher_environment: MutableMapping[str, str] = field(default_factory=dict)
        """Explicit non-secret environment variables for the local launcher."""

        launcher_environment_inherit: tuple[str, ...] = (
            "HOME",
            "PATH",
            "XDG_CONFIG_HOME",
            "XDG_STATE_HOME",
            "USER",
            "LANG",
            "LC_ALL",
        )
        """Shell environment variable names inherited by the launcher."""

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

    def local_launcher_environment(
        self,
        base_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Build the explicit environment passed to local launcher processes."""
        source = os.environ if base_env is None else base_env
        env: dict[str, str] = {}
        for name in self.config.launcher_environment_inherit:
            if name in source:
                env[name] = source[name]
        env.update(self.config.launcher_environment)
        missing = [
            name
            for name in self.config.launcher_environment_required
            if not env.get(name)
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
