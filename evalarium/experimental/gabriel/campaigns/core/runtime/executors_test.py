from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import json
import os
import sys

import pytest

from evalarium.experimental.gabriel.campaigns.core.adapters.knowop import (
    KnowOpRunResult,
    KnowOpRunSpec,
)
from evalarium.experimental.gabriel.campaigns.core.adapters.priml import (
    NativeExperimentRef,
    NativeRunArtifacts,
)
from evalarium.experimental.gabriel.campaigns.core.config.campaign import Campaign
from evalarium.experimental.gabriel.campaigns.core.config.runtime import (
    KnowOpRuntime,
    NativeRuntimeTarget,
    RuntimeBinding,
    TrackinizerTarget,
)
from evalarium.experimental.gabriel.campaigns.core.runtime import executors
from evalarium.experimental.gabriel.campaigns.core.runtime.execution import (
    NativeRunOptions,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.executors import (
    KnowOpNativeExecutor,
    PriMLNativeExecutor,
    build_trackinizer_lifecycle,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.preflight import (
    DeploymentPreflightError,
)
from evalarium.experimental.gabriel.evals.core.config.evaluation import (
    EvalComponent,
    Evaluation,
)
from evalarium.experimental.gabriel.evals.core.config.treatments import TreatmentSpec


def _evaluation(
    tmp_path: Path,
    *,
    campaign: Campaign.Config | None = None,
    runtime: RuntimeBinding.Config | None = None,
    target_name: str | None = None,
) -> Evaluation:
    config = Evaluation.Config()
    config.name = "eval"
    config.objective = "Measure."
    component = EvalComponent.Config()
    component.kind = "benchmark"
    component.name = "c"
    config.components["c"] = component
    treatment = TreatmentSpec.Config()
    treatment.name = "arm"
    treatment.description = "The arm."
    treatment.target_name = target_name
    config.treatment = treatment
    config.campaign = campaign
    if runtime is not None:
        config.runtime = runtime
    config.output_dir = tmp_path / "out"
    return config.make()


def _campaign() -> Campaign.Config:
    config = Campaign.Config()
    config.name = "camp"
    config.description = "d"
    config.substrate_owner = "o"
    config.substrate_factory = "m:f"
    return config


@dataclass(kw_only=True, slots=True)
class _Priml:
    """Fake PriML launcher: records its calls, returns or raises as told."""

    artifacts: NativeRunArtifacts | None = None
    validated: list[tuple[Path, NativeExperimentRef, Path | None]] = field(
        default_factory=list[tuple[Path, "NativeExperimentRef", Path | None]],
    )
    runs: list[NativeRunOptions] = field(default_factory=list["NativeRunOptions"])

    def validate(
        self,
        python: Path,
        experiment: NativeExperimentRef,
        *,
        source: Path | None = None,
    ) -> None:
        self.validated.append((python, experiment, source))

    def run(self, options: NativeRunOptions) -> NativeRunArtifacts:
        self.runs.append(options)
        if self.artifacts is None:
            raise RuntimeError("launcher died")
        return self.artifacts


def _install_priml(monkeypatch: pytest.MonkeyPatch, fake: _Priml) -> None:
    monkeypatch.setattr(executors, "validate_native_factory", fake.validate)
    monkeypatch.setattr(executors, "run_native", fake.run)


def test_priml_execution_requires_a_campaign(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires an eval campaign"):
        PriMLNativeExecutor.Config().make().execute(_evaluation(tmp_path), run_id="r")


def test_priml_execution_runs_the_campaign_factory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"acc": 1.0}), encoding="utf-8")
    fake = _Priml(
        artifacts=NativeRunArtifacts(
            run_dir=tmp_path,
            log=tmp_path / "log",
            config=tmp_path / "config",
            metrics=metrics,
            results=tmp_path / "results",
            checkpoints=tmp_path / "ckpt",
        ),
    )
    _install_priml(monkeypatch, fake)
    runtime = RuntimeBinding.Config()
    runtime.values["priml_source"] = str(tmp_path / "src")
    runtime.launcher_environment["L"] = "1"
    evaluation = _evaluation(tmp_path, campaign=_campaign(), runtime=runtime)
    config = PriMLNativeExecutor.Config()
    config.overrides = ("a=1",)
    executor = config.make()
    plan = evaluation.prepare_plan(run_id="r", native_revisions={"priml": "abc"})

    result = executor.execute(evaluation, run_id="r", plan=plan)

    assert executor.config == config
    assert (result.status, result.run_id) == ("complete", "r")
    assert result.native_revisions == {"priml": "abc"}
    assert result.metrics == {"acc": 1.0}
    assert result.artifacts == {
        "run_dir": str(tmp_path),
        "log": str(tmp_path / "log"),
        "config": str(tmp_path / "config"),
        "metrics": str(metrics),
        "results": str(tmp_path / "results"),
        "checkpoints": str(tmp_path / "ckpt"),
    }
    python, experiment, source = fake.validated[0]
    assert (python, source) == (Path(sys.executable), tmp_path / "src")
    assert (experiment.factory.owner, experiment.factory.name) == ("o", "m:f")
    assert experiment.overrides == ("a=1",)
    options = fake.runs[0]
    assert options.experiment is experiment
    assert (options.python, options.priml_source) == (
        Path(sys.executable),
        tmp_path / "src",
    )
    assert options.timeout_seconds == 300.0
    assert options.output_dir == tmp_path / "out/eval/arm/r"
    assert options.environment is not None
    assert options.environment["L"] == "1"
    assert options.environment["priml_source"] == str(tmp_path / "src")


@pytest.mark.parametrize(
    ("text", "expected"),
    [(None, {}), ("[1, 2]", {"native": [1, 2]}), ("{bad", {})],
)
def test_priml_metrics_are_kept_without_a_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str | None,
    expected: dict[str, object],
) -> None:
    metrics = None
    if text is not None:
        metrics = tmp_path / "metrics.json"
        metrics.write_text(text, encoding="utf-8")
    _install_priml(
        monkeypatch,
        _Priml(artifacts=NativeRunArtifacts(run_dir=tmp_path, metrics=metrics)),
    )
    evaluation = _evaluation(tmp_path, campaign=_campaign())

    result = PriMLNativeExecutor.Config().make().execute(evaluation, run_id="r")

    assert result.metrics == expected


def test_a_missing_metrics_file_reads_as_no_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_priml(
        monkeypatch,
        _Priml(
            artifacts=NativeRunArtifacts(
                run_dir=tmp_path,
                metrics=tmp_path / "absent.json",
            ),
        ),
    )
    evaluation = _evaluation(tmp_path, campaign=_campaign())

    result = PriMLNativeExecutor.Config().make().execute(evaluation, run_id="r")

    assert result.metrics == {}


def test_a_priml_failure_is_a_failed_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _Priml()
    _install_priml(monkeypatch, fake)
    evaluation = _evaluation(tmp_path, campaign=_campaign())
    config = PriMLNativeExecutor.Config()
    config.timeout_seconds = 5.0
    config.priml_source = tmp_path
    config.python = Path("py")

    result = config.make().execute(evaluation, run_id="r")

    assert (result.status, result.run_id) == ("failed", "r")
    assert result.failure_reason == "RuntimeError: launcher died"
    assert result.artifacts == {"log": str(tmp_path / "out/eval/arm/r/priml.log")}
    assert fake.runs[0].timeout_seconds == 5.0
    assert fake.validated[0][0] == Path("py")
    assert fake.validated[0][2] == tmp_path


@dataclass(kw_only=True, slots=True)
class _Connection:
    """A started KnowOp host connection that records being stopped."""

    stopped: list[bool] = field(default_factory=list[bool])

    def stop(self) -> None:
        self.stopped.append(True)


@dataclass(kw_only=True, slots=True)
class _KnowOp:
    """Fake KnowOp: records the run spec and host starts."""

    session_id: str | None = "s-1"
    specs: list[KnowOpRunSpec] = field(default_factory=list["KnowOpRunSpec"])
    hosts: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    connection: _Connection = field(default_factory=_Connection)

    def run(self, spec: KnowOpRunSpec) -> KnowOpRunResult:
        self.specs.append(spec)
        return KnowOpRunResult(
            session_id=self.session_id,
            command=("knowop",),
            returncode=0,
            log_path=spec.log_path or Path("log"),
            waited=spec.wait,
        )

    def start(self, **fields: object) -> _Connection:
        self.hosts.append(fields)
        return self.connection


@dataclass(kw_only=True, slots=True)
class _HostConnection:
    """Stands in for ``KnowOpHostConnection``; ``start`` goes to the fake."""

    fake: _KnowOp

    def start(self, **fields: object) -> _Connection:
        return self.fake.start(**fields)


def _install_knowop(monkeypatch: pytest.MonkeyPatch) -> _KnowOp:
    fake = _KnowOp()
    monkeypatch.setattr(executors, "run_knowop", fake.run)
    monkeypatch.setattr(executors, "KnowOpHostConnection", _HostConnection(fake=fake))
    return fake


def _executor(**fields: object) -> KnowOpNativeExecutor:
    config = KnowOpNativeExecutor.Config()
    config.dry_run = False
    for name, value in fields.items():
        setattr(config, name, value)
    return config.make()


def test_knowop_submission_is_off_by_default(tmp_path: Path) -> None:
    config = KnowOpNativeExecutor.Config()
    executor = config.make()

    result = executor.execute(_evaluation(tmp_path), run_id="r")

    assert executor.config == config
    assert (result.status, result.run_id) == ("dry_run", "r")
    assert set(result.diagnostics) == {"note", "treatment"}
    assert result.diagnostics["treatment"] == "arm"


def _target(tmp_path: Path) -> TrackinizerTarget.Config:
    target = TrackinizerTarget.Config()
    target.name = "t"
    target.url = "https://trackinizer.example"
    target.graph = "g"
    target.service_key_dir = tmp_path
    target.service_key_name = "key"
    (tmp_path / "key").write_text("secret\n", encoding="utf-8")
    return target


def _native_knowop(
    tmp_path: Path,
    *,
    capabilities: tuple[str, ...],
) -> NativeRuntimeTarget.Config:
    native = NativeRuntimeTarget.Config()
    native.owner = "knowop"
    native.revision = "r"
    native.repository = tmp_path
    native.python = Path(sys.executable)
    native.capabilities = capabilities
    return native


def test_a_managed_remote_session_runs_against_its_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_knowop(monkeypatch)
    runtime = RuntimeBinding.Config()
    runtime.targets["t"] = _target(tmp_path)
    knowop = KnowOpRuntime.Config()
    knowop.profile = "p"
    knowop.host = "h"
    knowop.remote_cwd = "/srv/run"
    knowop.network_scope = "routable"
    knowop.filesystem_scope = "shared"
    knowop.manage_host = True
    knowop.session_environment_mode = "native"
    knowop.shutdown_grace_seconds = 5.0
    knowop.session_environment["S"] = "1"
    runtime.knowop = knowop
    runtime.native_runtimes["knowop"] = _native_knowop(
        tmp_path,
        capabilities=("knowop.process_environment.v1",),
    )
    runtime.launcher_environment["L"] = "1"
    runtime.values.update(
        {"time_limit": "60", "trax": "trax", "result_path": "/srv/run/result.json"},
    )
    campaign = _campaign()
    campaign.prompt = tmp_path / "p.md"
    campaign.prompt.write_text("P", encoding="utf-8")
    campaign.skills = (tmp_path / "s.md",)
    evaluation = _evaluation(
        tmp_path,
        runtime=runtime,
        campaign=campaign,
        target_name="t",
    )
    executor = _executor(initial_prompt="go", sagent_args=("--x",))
    run_id = "run-12345678"
    plan = evaluation.prepare_plan(run_id=run_id, native_revisions={"knowop": "r"})

    result = executor.execute(evaluation, run_id=run_id, plan=plan)

    run_dir = tmp_path / "out/eval/arm" / run_id
    assert (result.status, result.run_id) == ("complete", run_id)
    assert result.native_revisions == {"knowop": "r"}
    assert result.native_ids == {"knowop_session": "s-1"}
    assert result.artifacts["log"] == str(run_dir / "knowop.log")
    assert result.artifacts["campaign_result"] == "/srv/run/result.json"
    assert result.artifacts["prompt_sources"] == [str(tmp_path / "p.md")]
    assert result.artifacts["skill_sources"] == [str(tmp_path / "s.md")]
    assert isinstance(result.artifacts["prompt_sha256"], str)
    assert fake.connection.stopped == [True]
    host = fake.hosts[0]
    assert set(host) == {
        "knowop",
        "profile",
        "host",
        "environment",
        "log_path",
        "timeout_seconds",
    }
    assert (host["knowop"], host["profile"], host["host"]) == (Path("knowop"), "p", "h")
    assert (host["log_path"], host["timeout_seconds"]) == (
        run_dir / "knowop-host.log",
        300.0,
    )
    assert isinstance(host["environment"], dict)
    token = (tmp_path / "key").read_text(encoding="utf-8").strip()
    assert host["environment"]["TRACKINIZER_TOKEN"] == token
    spec = fake.specs[0]
    assert (spec.host, spec.remote_cwd, spec.cwd) == ("h", "/srv/run", None)
    assert (spec.profile, spec.session_environment_mode) == ("p", "native")
    assert spec.environment is not None
    assert spec.environment["L"] == "1"
    assert spec.session_environment == {
        "S": "1",
        "TRACKINIZER_URL": "https://trackinizer.example",
        "TRACKINIZER_TOKEN_FILE": str(tmp_path / "key"),
        "TRACKINIZER_GRAPH": "g",
    }
    assert (spec.time_limit, spec.timeout_seconds) == ("60", 65.0)
    assert spec.sagent_args == ("--x",)
    assert spec.trax == Path("trax")
    assert spec.session_name == "camp-arm-run-1234"
    assert spec.initial_prompt == "go"
    assert "- KnowOp host: h" in spec.system_prompt
    assert "Authoritative session environment" not in spec.system_prompt


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({"launcher_cwd": "/l"}, (Path("/l"), "")),
        ({"cwd": "/c"}, (Path("/c"), "/c")),
        ({}, (None, "")),
    ],
)
def test_a_local_session_runs_in_the_declared_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    values: dict[str, str],
    expected: tuple[Path | None, str],
) -> None:
    fake = _install_knowop(monkeypatch)
    runtime = RuntimeBinding.Config()
    runtime.values.update(values)
    evaluation = _evaluation(tmp_path, runtime=runtime)
    executor = _executor()

    executor.execute(evaluation, run_id="r")

    spec = fake.specs[0]
    assert (spec.cwd, spec.remote_cwd) == expected
    assert spec.host == ""
    assert spec.wait


def test_an_executor_directory_overrides_the_runtime_ones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_knowop(monkeypatch)
    runtime = RuntimeBinding.Config()
    runtime.values["launcher_cwd"] = "/l"
    evaluation = _evaluation(tmp_path, runtime=runtime)
    executor = _executor(cwd=tmp_path, knowop=Path("ko"))

    executor.execute(evaluation, run_id="r")

    assert (fake.specs[0].cwd, fake.specs[0].knowop) == (tmp_path, Path("ko"))


@pytest.mark.parametrize(
    ("fields", "submit_only"),
    [({"submit_only": True}, ""), ({}, " Yes "), ({}, "1"), ({}, "True")],
)
def test_a_submitted_session_is_not_awaited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fields: dict[str, object],
    submit_only: str,
) -> None:
    _install_knowop(monkeypatch)
    runtime = RuntimeBinding.Config()
    runtime.values["submit_only"] = submit_only
    evaluation = _evaluation(tmp_path, runtime=runtime)
    executor = _executor(**fields)

    result = executor.execute(evaluation, run_id="r")

    assert result.status == "submitted"
    assert result.diagnostics == {"returncode": 0, "waited": False}


def test_a_session_without_an_id_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_knowop(monkeypatch)
    fake.session_id = None
    evaluation = _evaluation(tmp_path)
    executor = _executor()

    result = executor.execute(evaluation, run_id="r")

    assert (result.status, result.run_id) == ("failed", "r")
    assert result.failure_reason == "KnowOp completed without returning a session id"
    assert result.artifacts == {"log": str(tmp_path / "out/eval/arm/r/knowop.log")}


def _knowop_runtime(**fields: object) -> RuntimeBinding.Config:
    runtime = RuntimeBinding.Config()
    knowop = KnowOpRuntime.Config()
    for name, value in fields.items():
        setattr(knowop, name, value)
    runtime.knowop = knowop
    return runtime


@pytest.mark.parametrize(
    ("runtime", "message"),
    [
        (
            _knowop_runtime(manage_host=True, profile="p"),
            "ValueError: managed KnowOp host requires knowop_host and knowop_profile",
        ),
        (
            _knowop_runtime(session_environment_mode="native"),
            "RuntimeError: native session environment requires a pinned KnowOp runtime",
        ),
    ],
)
def test_an_unusable_session_setup_is_a_failed_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtime: RuntimeBinding.Config,
    message: str,
) -> None:
    fake = _install_knowop(monkeypatch)
    evaluation = _evaluation(tmp_path, runtime=runtime)
    executor = _executor()

    result = executor.execute(evaluation, run_id="r")

    assert (result.status, result.failure_reason) == ("failed", message)
    assert result.run_id == "r"
    assert fake.specs == []


def test_a_native_session_environment_needs_the_runtime_capability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_knowop(monkeypatch)
    runtime = _knowop_runtime(session_environment_mode="native")
    runtime.native_runtimes["knowop"] = _native_knowop(tmp_path, capabilities=())
    evaluation = _evaluation(tmp_path, runtime=runtime)

    result = _executor().execute(evaluation, run_id="r")

    assert result.failure_reason == (
        "RuntimeError: KnowOp runtime is missing required capabilities: "
        "knowop.process_environment.v1"
    )
    assert fake.specs == []


def test_runtime_values_place_the_session_when_knowop_config_is_silent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_knowop(monkeypatch)
    runtime = _knowop_runtime(connection_check=True)
    runtime.values.update(
        {
            "knowop_profile": "vp",
            "knowop_host": "vh",
            "knowop_remote_cwd": "/srv/v",
            "cwd": "/c",
        },
    )
    evaluation = _evaluation(tmp_path, runtime=runtime)

    _executor().execute(evaluation, run_id="r")

    spec = fake.specs[0]
    assert (spec.profile, spec.host, spec.remote_cwd) == ("vp", "vh", "/srv/v")
    assert spec.cwd is None
    assert spec.check_connection


def _loopback_runtime(network_scope: str) -> RuntimeBinding.Config:
    runtime = _knowop_runtime(host="h", remote_cwd="/srv", network_scope=network_scope)
    target = TrackinizerTarget.Config()
    target.name = "t"
    target.url = "http://127.0.0.1:1"
    runtime.targets["t"] = target
    return runtime


def test_a_remote_session_cannot_reach_an_undeclared_loopback_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_knowop(monkeypatch)
    evaluation = _evaluation(tmp_path, runtime=_loopback_runtime(""), target_name="t")

    with pytest.raises(DeploymentPreflightError):
        _executor().execute(evaluation, run_id="r")

    assert fake.specs == []


def test_a_declared_loopback_scope_lets_a_remote_session_reach_its_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_knowop(monkeypatch)
    evaluation = _evaluation(
        tmp_path,
        runtime=_loopback_runtime("loopback"),
        target_name="t",
    )

    _executor().execute(evaluation, run_id="r")

    assert fake.specs[0].host == "h"


def test_a_fractional_time_limit_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_knowop(monkeypatch)
    runtime = RuntimeBinding.Config()
    runtime.values["time_limit"] = "1.5"
    evaluation = _evaluation(tmp_path, runtime=runtime)
    executor = _executor()

    result = executor.execute(evaluation, run_id="r")

    assert result.failure_reason == (
        "ValueError: KnowOp time limits must be whole seconds"
    )


def test_a_budgeted_wait_bounds_the_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_knowop(monkeypatch)
    runtime = RuntimeBinding.Config()
    runtime.values["timeout_seconds"] = "30"
    evaluation = _evaluation(tmp_path, runtime=runtime)
    executor = _executor(connection_check=True)

    executor.execute(evaluation, run_id="r")

    assert fake.specs[0].timeout_seconds == 30.0
    assert fake.specs[0].check_connection


def _prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    runtime: RuntimeBinding.Config | None = None,
    campaign: Campaign.Config | None = None,
    target_name: str | None = None,
) -> str:
    fake = _install_knowop(monkeypatch)
    evaluation = _evaluation(
        tmp_path,
        runtime=runtime,
        campaign=campaign,
        target_name=target_name,
    )
    executor = _executor()
    executor.execute(evaluation, run_id="r")
    return fake.specs[0].system_prompt


@pytest.mark.parametrize(
    ("limit", "lines"),
    [
        (
            "100",
            (
                "- Parent session limit: 100 seconds\n"
                "- Reserve at least 20 seconds for result drain\n"
                "- Child-work deadline: stop submitting work by 80 seconds\n"
            ),
        ),
        (
            "1000",
            (
                "- Parent session limit: 1000 seconds\n"
                "- Reserve at least 200 seconds for result drain\n"
            ),
        ),
        ("3000", "- Reserve at least 300 seconds for result drain\n"),
        ("200", "- Reserve at least 120 seconds for result drain\n"),
        (
            None,
            "- Parent session limit: provider-defined; reserve drain time explicitly\n",
        ),
    ],
)
def test_the_system_prompt_reserves_drain_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: str | None,
    lines: str,
) -> None:
    runtime = RuntimeBinding.Config()
    if limit is not None:
        runtime.values["time_limit"] = limit

    prompt = _prompt(tmp_path, monkeypatch, runtime=runtime)

    assert lines in prompt
    assert "- KnowOp profile: <unspecified>" in prompt
    assert "- Campaign result JSON: <declare result_path>" in prompt
    assert "Resolved native target context" not in prompt
    assert "use the exact command" not in prompt


def test_a_bare_system_prompt_states_the_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_knowop(monkeypatch)

    _executor().execute(_evaluation(tmp_path), run_id="r")

    spec = fake.specs[0]
    assert (spec.knowop, spec.trax, spec.time_limit) == (Path("knowop"), None, "")
    assert spec.system_prompt == (
        "\n\nResolved native execution target for this run (authoritative):\n"
        "- KnowOp executable: knowop\n"
        "- KnowOp profile: <unspecified>\n"
        "- KnowOp host: <unspecified>\n"
        "- Campaign result JSON: <declare result_path>\n"
        "- Parent session limit: provider-defined; reserve drain time explicitly\n"
        "When invoking native tools, use the authoritative values above; do "
        "not use saved defaults or another campaign.\n"
    )


def test_the_system_prompt_states_every_authoritative_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_knowop(monkeypatch)
    runtime = _knowop_runtime(profile="p", host="h")
    assert isinstance(runtime.knowop, KnowOpRuntime.Config)
    runtime.knowop.session_environment["RUN"] = "x"
    url = "https://trackinizer.example"
    target = TrackinizerTarget.Config()
    target.name = "t"
    target.url = url
    target.graph = "g"
    runtime.targets["t"] = target
    runtime.values.update(
        {
            "knowop": "/opt/ko",
            "knowop_placement": "current",
            "result_path": "/r.json",
            "time_limit": "120",
        },
    )
    campaign = _manifest(tmp_path, {"a": {"acquisition": "fetch.md"}})
    campaign.prompt = tmp_path / "p.md"
    campaign.prompt.write_text("P {{RUN}} {{OTHER}}", encoding="utf-8")
    manifest = tmp_path / "inputs.json"
    evaluation = _evaluation(
        tmp_path,
        runtime=runtime,
        campaign=campaign,
        target_name="t",
    )

    _executor().execute(evaluation, run_id="r")

    spec = fake.specs[0]
    assert (spec.knowop, spec.profile, spec.host) == (Path("/opt/ko"), "p", "")
    trax = f"env TRACKINIZER_URL={url} trax"
    assert spec.system_prompt == (
        "P x {{OTHER}}"
        "\n\nResolved native execution target for this run (authoritative):\n"
        "- KnowOp executable: /opt/ko\n"
        "- KnowOp profile: p\n"
        "- KnowOp host: <unspecified>\n"
        "- Campaign result JSON: /r.json\n"
        "- Parent session limit: 120 seconds\n"
        "- Reserve at least 120 seconds for result drain\n"
        "- Child-work deadline: stop submitting work by 0 seconds\n"
        "Resolved native target context (authoritative):\n"
        f"- Trackinizer URL: {url}\n"
        f"- Trax executable: {trax}\n"
        "- graph target: g\n"
        "Authoritative session environment (use these exact values):\n"
        "- RUN=x\n"
        "- TRACKINIZER_GRAPH=g\n"
        f"- TRACKINIZER_URL={url}\n"
        "When invoking native tools, use the authoritative values above; do "
        "not use saved defaults or another campaign.\n"
        "When invoking the target's native tools, use the exact command "
        f"provided above: {trax}. Do not use a saved default "
        "or an unqualified executable.\n"
        "For native inputs, follow the input contract below exactly. Do not "
        "retype revisions from memory or invent a second acquisition recipe; "
        "record any acquisition failure before retrying.\n\n"
        "Authoritative campaign input contract:\n"
        f"# {manifest}\n{manifest.read_text(encoding='utf-8')}\n\n"
        f"# {tmp_path / 'fetch.md'}\nfetch it\n"
    )


def _manifest(tmp_path: Path, inputs: object) -> Campaign.Config:
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"inputs": inputs}), encoding="utf-8")
    (tmp_path / "fetch.md").write_text("fetch it\n", encoding="utf-8")
    campaign = _campaign()
    campaign.input_manifest = manifest
    return campaign


@pytest.mark.parametrize(
    "inputs",
    [
        [{"acquisition": "fetch.md"}, {"acquisition": "absent.md"}, {}],
        {"a": {"acquisition": "fetch.md"}},
    ],
)
def test_the_system_prompt_carries_the_input_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inputs: object,
) -> None:
    prompt = _prompt(tmp_path, monkeypatch, campaign=_manifest(tmp_path, inputs))

    assert "Authoritative campaign input contract:\n" in prompt
    assert f"# {tmp_path / 'inputs.json'}\n" in prompt
    assert f"# {tmp_path / 'fetch.md'}\nfetch it" in prompt
    assert f"# {tmp_path / 'absent.md'}" not in prompt


@pytest.mark.parametrize("document", ["{}", '{"inputs": 5}'])
def test_a_manifest_without_usable_inputs_is_the_whole_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    document: str,
) -> None:
    manifest = tmp_path / "inputs.json"
    manifest.write_text(document, encoding="utf-8")
    campaign = _campaign()
    campaign.input_manifest = manifest

    prompt = _prompt(tmp_path, monkeypatch, campaign=campaign)

    assert prompt.endswith(
        f"Authoritative campaign input contract:\n# {manifest}\n{document}\n",
    )


def test_an_unreadable_input_file_is_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    campaign = _manifest(
        tmp_path,
        [{"acquisition": "locked.md"}, {"acquisition": "fetch.md"}],
    )
    locked = tmp_path / "locked.md"
    locked.write_text("locked\n", encoding="utf-8")
    locked.chmod(0)
    if os.access(locked, os.R_OK):
        pytest.skip("running as a user who can read any file")

    prompt = _prompt(tmp_path, monkeypatch, campaign=campaign)

    assert f"# {locked}" not in prompt
    assert prompt.endswith(f"\n\n# {tmp_path / 'fetch.md'}\nfetch it\n")


def test_an_unreadable_input_contract_is_left_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    campaign = _manifest(tmp_path, [])
    assert campaign.input_manifest is not None
    campaign.input_manifest.chmod(0)
    if os.access(campaign.input_manifest, os.R_OK):
        pytest.skip("running as a user who can read any file")

    prompt = _prompt(tmp_path, monkeypatch, campaign=campaign)

    assert "input contract" not in prompt


@pytest.mark.parametrize("manifest", [None, Path("absent.json")])
def test_a_campaign_without_an_input_manifest_has_no_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    manifest: Path | None,
) -> None:
    campaign = _campaign()
    campaign.input_manifest = None if manifest is None else tmp_path / manifest

    prompt = _prompt(tmp_path, monkeypatch, campaign=campaign)

    assert "input contract" not in prompt


def test_a_trackinizer_lifecycle_takes_the_target_exports(tmp_path: Path) -> None:
    config = TrackinizerTarget.Config()
    config.name = "t"
    config.initial_export = tmp_path / "seed.jsonl"
    config.final_export = True
    target = config.make()

    adapter = build_trackinizer_lifecycle(target)

    assert adapter.target is target
    assert (adapter.initial_export, adapter.final_export) == (
        tmp_path / "seed.jsonl",
        True,
    )


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
