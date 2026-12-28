from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self, cast

import subprocess

from treekle import PlainTree, json_loads

import pytest

from evalarium.experimental.gabriel.campaigns.core.execution.adapters.trackinizer import (
    environment,
)
from evalarium.experimental.gabriel.campaigns.core.execution.adapters.trackinizer.environment import (
    TrackinizerAdapter,
    build_trackinizer_adapter,
    export_trackinizer_graph,
    initialize_trackinizer_environment,
    inspect_trackinizer_environment,
    inspect_trackinizer_target,
    probe_trackinizer_server,
    restore_trackinizer_export,
    validate_trackinizer_target,
)
from evalarium.experimental.gabriel.evals.core.execution.native_runtime import (
    git_output,
)
from evalarium.experimental.gabriel.shared.runtime import Trackinizer, TrackinizerGraph


if TYPE_CHECKING:
    from pathlib import Path

    import io


_ADAPTER_FIELDS: dict[int, dict[str, object]] = {}


@dataclass(slots=True, kw_only=True)
class _Native:
    """A scripted ``subprocess.run`` answering by the command's last word."""

    stdout: dict[str, str] = field(default_factory=dict[str, str])
    returncode: int = 0
    stderr: str = ""
    calls: list[tuple[list[str], dict[str, str] | None]] = field(
        default_factory=list[tuple[list[str], dict[str, str] | None]],
    )
    options: list[dict[str, object]] = field(default_factory=list[dict[str, object]])

    def __call__(
        self,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        **options: object,
    ) -> subprocess.CompletedProcess[str]:
        self.calls.append((command, env))
        self.options.append(options)
        stdout = next(
            (text for word, text in self.stdout.items() if word in command),
            '{"ready": true}\n',
        )
        return subprocess.CompletedProcess(
            command,
            self.returncode,
            stdout,
            self.stderr,
        )


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> _Native:
    runner = _Native()
    monkeypatch.setattr(subprocess, "run", runner)
    return runner


@dataclass(slots=True, kw_only=True)
class _Server:
    """A scripted ``subprocess.Popen`` for a server that starts and stops."""

    launches: list[tuple[list[str], dict[str, str]]] = field(
        default_factory=list[tuple[list[str], dict[str, str]]],
    )
    terminated: bool = False

    def __call__(self, argv: list[str], *, env: dict[str, str], **_: object) -> Self:
        self.launches.append((argv, env))
        return self

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float) -> int:
        del timeout
        return 0


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> _Server:
    popen = _Server()
    monkeypatch.setattr(subprocess, "Popen", popen)
    return popen


@dataclass(slots=True, kw_only=True)
class _Probe:
    up: bool = True
    down_once: bool = False
    calls: list[tuple[str, float]] = field(default_factory=list[tuple[str, float]])

    def __call__(self, url: str, timeout: float) -> dict[str, PlainTree]:
        self.calls.append((url, timeout))
        if not self.up or (self.down_once and len(self.calls) == 1):
            raise RuntimeError(f"down: {url}")
        return {"version": "v", "timeout": timeout}


@pytest.fixture
def executable(tmp_path: Path) -> Path:
    path = tmp_path / "trackinizer"
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def _target(command: Path | str = "trackinizer", **fields: object) -> TrackinizerGraph:
    config = TrackinizerGraph.Config()
    config.name = "t"
    instance_fields: dict[str, object] = {"command": (str(command),)}
    adapter_fields: dict[str, object] = {}
    for name, value in fields.items():
        if name in {
            "start_server",
            "isolate_datadir_per_run",
            "trax_environment_unset",
            "readiness_kind",
            "readiness_min_rows",
        }:
            adapter_fields[name] = value
            if name in {
                "trax_environment_unset",
                "readiness_kind",
                "readiness_min_rows",
            }:
                instance_fields[name] = value
        elif hasattr(config, name):
            setattr(config, name, value)
        else:
            instance_fields[name] = value
    target = config.make()
    for name, value in instance_fields.items():
        setattr(target, name, value)
    _ADAPTER_FIELDS[id(target)] = adapter_fields
    return target


def test_initialize_runs_the_native_command_and_records_it(
    tmp_path: Path,
    native: _Native,
) -> None:
    status = initialize_trackinizer_environment(
        ("trackinizer",),
        database_args=("--engine", "pglite"),
        evidence_dir=tmp_path,
        environment={"KEEP": "yes"},
    )

    assert status == {"ready": True}
    assert native.calls == [
        (["trackinizer", "environment", "init", "--engine", "pglite"], {"KEEP": "yes"}),
    ]
    assert native.options == [{"check": False, "capture_output": True, "text": True}]
    assert (
        json_loads(
            (tmp_path / "trackinizer-environment-init.json").read_text(),
            dict[str, PlainTree],
        )
        == status
    )


def test_inspecting_the_environment_records_its_status(
    tmp_path: Path,
    native: _Native,
) -> None:
    native.stdout = {"status": '{"ready": false}'}

    status = inspect_trackinizer_environment(
        ("trackinizer",),
        evidence_dir=tmp_path,
        environment={"KEEP": "yes"},
    )

    assert status == {"ready": False}
    assert native.calls[0] == (
        ["trackinizer", "environment", "status"],
        {"KEEP": "yes"},
    )
    assert (
        json_loads(
            (tmp_path / "trackinizer-environment-status.json").read_text(),
            dict[str, PlainTree],
        )
        == status
    )


def test_restore_runs_the_native_restore(tmp_path: Path, native: _Native) -> None:
    export = tmp_path / "graph.jsonl"
    export.write_text("export\n")
    native.stdout = {"restore": '{"rows": 1}'}

    report = restore_trackinizer_export(
        ("trackinizer",),
        export,
        evidence_dir=tmp_path,
        environment={"KEEP": "yes"},
    )

    assert report == {"rows": 1}
    assert native.calls[0] == (
        ["trackinizer", "restore", str(export.resolve())],
        {"KEEP": "yes"},
    )
    assert (
        json_loads(
            (tmp_path / "trackinizer-restore.json").read_text(),
            dict[str, PlainTree],
        )
        == report
    )


def test_a_missing_export_is_not_restored(tmp_path: Path, native: _Native) -> None:
    with pytest.raises(FileNotFoundError) as caught:
        restore_trackinizer_export(("t",), tmp_path / "absent", evidence_dir=tmp_path)
    assert caught.value.args == ((tmp_path / "absent").resolve(),)
    assert native.calls == []


@pytest.mark.parametrize(
    ("stdout", "returncode", "stderr", "message"),
    [
        ("[]", 0, "", "did not return a JSON object"),
        ("not json", 0, "", "did not return a JSON object"),
        ("partial", 3, "bad flag", r"exit code 3: .*; stderr=bad flag; stdout=partial"),
        ("", 4, "", r"exit code 4: \['trackinizer', 'environment', 'status'\]$"),
    ],
)
def test_native_failures_are_reported(
    tmp_path: Path,
    native: _Native,
    *,
    stdout: str,
    returncode: int,
    stderr: str,
    message: str,
) -> None:
    native.stdout = {"status": stdout}
    native.returncode = returncode
    native.stderr = stderr

    with pytest.raises(RuntimeError, match=message):
        inspect_trackinizer_environment(("trackinizer",), evidence_dir=tmp_path)


def test_a_native_command_must_be_named(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="command must not be empty"):
        inspect_trackinizer_environment((), evidence_dir=tmp_path)


def test_the_graph_export_goes_through_trax(tmp_path: Path, native: _Native) -> None:
    native.stdout = {"export": "rows\n"}
    target = _target(trax_command=("trax",))
    destination = tmp_path / "run" / "out" / "g.jsonl"

    result = export_trackinizer_graph(target, destination, environment={"A": "1"})
    export_trackinizer_graph(target, destination.with_name("h.jsonl"))

    assert result == {"final_export": str(destination)}
    assert destination.read_text() == "rows\n"
    assert destination.with_name("h.jsonl").read_text() == "rows\n"
    assert native.calls == [
        (["trax", "export"], {"A": "1"}),
        (["trax", "export"], None),
    ]


def test_the_graph_export_needs_trax_and_success(
    tmp_path: Path,
    native: _Native,
) -> None:
    with pytest.raises(ValueError, match="requires a trax command"):
        export_trackinizer_graph(_target(), tmp_path / "g")
    native.returncode = 1
    native.stderr = " boom "
    with pytest.raises(RuntimeError, match=r"export failed: .*stderr=boom"):
        export_trackinizer_graph(_target(trax_command=("trax",)), tmp_path / "g")


@dataclass(slots=True, kw_only=True)
class _Response:
    body: bytes

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def test_the_server_probe_reads_the_version_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, float]] = []

    def urlopen(url: str, *, timeout: float) -> _Response:
        seen.append((url, timeout))
        return _Response(body=b'{"version": "1"}')

    monkeypatch.setattr(environment, "urlopen", urlopen)

    assert probe_trackinizer_server("http://h/TRAX/") == {"version": "1"}
    assert probe_trackinizer_server("http://h:1", 2.0) == {"version": "1"}
    assert seen == [("http://h/TRAX/api/version", 5.0), ("http://h:1/api/version", 2.0)]


@pytest.mark.parametrize("body", [b"[]", b"nope"])
def test_a_bad_version_route_is_unreachable(
    monkeypatch: pytest.MonkeyPatch,
    body: bytes,
) -> None:
    def urlopen(url: str, *, timeout: float) -> _Response:
        del url, timeout
        return _Response(body=body)

    monkeypatch.setattr(environment, "urlopen", urlopen)

    with pytest.raises(RuntimeError, match="not reachable at http://h/api/version"):
        probe_trackinizer_server("http://h")


def test_an_unreachable_server_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(url: str, *, timeout: float) -> io.BytesIO:
        del timeout
        raise OSError(url)

    monkeypatch.setattr(environment, "urlopen", urlopen)

    with pytest.raises(RuntimeError, match="not reachable"):
        probe_trackinizer_server("http://h")


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a").write_text("a")
    identity = ("-c", "user.name=t", "-c", "user.email=t@t")
    git_output(root, "init", "-q")
    git_output(root, "add", "-A")
    git_output(root, *identity, "commit", "-q", "-m", "init")
    return root


def _head(root: Path) -> str:
    return git_output(root, "rev-parse", "HEAD").decode().strip()


def test_a_pinned_checkout_validates(
    tmp_path: Path,
    executable: Path,
    checkout: Path,
) -> None:
    validate_trackinizer_target(_target(executable))
    validate_trackinizer_target(_target(executable, repository=tmp_path / "absent"))
    validate_trackinizer_target(
        _target(executable, repository=checkout, revision=_head(checkout)),
    )
    (checkout / "a").write_text("changed")
    validate_trackinizer_target(
        _target(
            executable,
            repository=checkout,
            revision=_head(checkout),
            allow_dirty=True,
        ),
    )


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ("executable", FileNotFoundError, "executable does not exist"),
        ("repository", FileNotFoundError, "repository does not exist"),
        ("not_git", RuntimeError, "could not inspect Trackinizer repository"),
        ("revision", RuntimeError, "revision mismatch"),
        ("dirty", RuntimeError, "unapproved changes"),
    ],
)
def test_a_wrong_checkout_is_refused(
    tmp_path: Path,
    executable: Path,
    checkout: Path,
    *,
    change: str,
    error: type[Exception],
    message: str,
) -> None:
    command = tmp_path / "absent" if change == "executable" else executable
    repository = {"repository": tmp_path / "absent", "not_git": tmp_path}.get(
        change,
        checkout,
    )
    revision = "0" * 40 if change == "revision" else _head(checkout)
    if change == "dirty":
        (checkout / "a").write_text("changed")

    with pytest.raises(error, match=message):
        validate_trackinizer_target(
            _target(command, repository=repository, revision=revision),
        )


def test_a_live_target_is_inspected_through_its_server(
    tmp_path: Path,
    executable: Path,
    native: _Native,
) -> None:
    native.stdout = {"belief": "1\n2\n\n"}
    probe = _Probe()
    target = _target(
        executable,
        trax_command=("trax", "--profile", "graph"),
        trax_environment_unset=("PYTHONPATH",),
        profile="graph",
        url="http://127.0.0.1:8891",
        graph="g",
        service_key_name="campaign",
        service_key_dir=tmp_path / "keys",
        readiness_kind="Belief",
        readiness_min_rows=2,
    )

    identity = inspect_trackinizer_target(
        target,
        evidence_dir=tmp_path / "ev",
        environment={"PYTHONPATH": "wrong", "KEEP": "1"},
        probe=probe,
    )

    assert identity == {
        "profile": "graph",
        "url": "http://127.0.0.1:8891",
        "graph": "g",
        "environment": {"ready": True, "server": {"version": "v", "timeout": 5.0}},
        "readiness_probe": {"kind": "Belief", "rows": 2},
    }
    command, env = native.calls[0]
    assert command == [
        "trax",
        "--profile",
        "graph",
        "belief",
        "--format",
        "ids",
        "--limit",
        "2",
    ]
    assert native.options == [{"check": True, "capture_output": True, "text": True}]
    assert env is not None
    assert "PYTHONPATH" not in env
    assert env["KEEP"] == "1"
    assert env["TRACKINIZER_TOKEN_FILE"] == str(tmp_path / "keys" / "campaign")
    assert (
        json_loads(
            (tmp_path / "ev" / "trackinizer-target.json").read_text(),
            dict[str, PlainTree],
        )
        == identity
    )


def test_a_readiness_probe_without_a_minimum_asks_for_one_row(
    tmp_path: Path,
    executable: Path,
    native: _Native,
) -> None:
    native.stdout = {"issue": ""}
    target = _target(executable, url="http://h:1", readiness_kind="Issue")

    identity = inspect_trackinizer_target(target, evidence_dir=tmp_path, probe=_Probe())

    assert identity["readiness_probe"] == {"kind": "Issue", "rows": 0}
    assert native.calls[0][0][-2:] == ["--limit", "1"]


def test_too_few_readiness_rows_fail(
    tmp_path: Path,
    executable: Path,
    native: _Native,
) -> None:
    native.stdout = {"issue": "1\n"}
    target = _target(
        executable,
        url="http://h:1",
        readiness_kind="Issue",
        readiness_min_rows=2,
    )

    with pytest.raises(RuntimeError, match="found 1 Issue rows; expected at least 2"):
        inspect_trackinizer_target(target, evidence_dir=tmp_path, probe=_Probe())


def test_an_offline_target_is_inspected_through_its_command(
    tmp_path: Path,
    executable: Path,
    native: _Native,
) -> None:
    target = _target(executable, database_args=("--engine", "pglite"))

    identity = inspect_trackinizer_target(
        target,
        evidence_dir=tmp_path,
        environment={"KEEP": "1"},
    )

    assert identity["environment"] == {"ready": True}
    assert native.calls[0][0][-3:] == ["status", "--engine", "pglite"]
    assert native.calls[0][1] == {"KEEP": "1"}
    native.stdout = {"status": '{"ready": false}'}
    with pytest.raises(RuntimeError, match="not initialized"):
        inspect_trackinizer_target(target, evidence_dir=tmp_path)


def test_a_live_target_defaults_to_the_http_probe(
    tmp_path: Path,
    executable: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def urlopen(url: str, *, timeout: float) -> _Response:
        del url, timeout
        return _Response(body=b'{"version": "2"}')

    monkeypatch.setattr(environment, "urlopen", urlopen)

    identity = inspect_trackinizer_target(
        _target(executable, url="http://h:1"),
        evidence_dir=tmp_path,
    )

    assert identity["environment"] == {"ready": True, "server": {"version": "2"}}


def _adapter(
    target: TrackinizerGraph,
    probe: _Probe,
    *,
    initial_export: Path | None = None,
    final_export: bool = False,
) -> TrackinizerAdapter:
    flags = _ADAPTER_FIELDS.get(id(target), {})
    config = Trackinizer.Config()
    config.initial_export = initial_export
    config.final_export = final_export
    unset = flags.get("trax_environment_unset")
    if isinstance(unset, tuple):
        names: list[str] = []
        for item in cast(tuple[object, ...], unset):
            if not isinstance(item, str):
                names = []
                break
            names.append(item)
        else:
            config.trax_environment_unset = tuple(names)
    if "readiness_kind" in flags:
        config.readiness_kind = str(flags["readiness_kind"])
    min_rows = flags.get("readiness_min_rows")
    if isinstance(min_rows, int) and not isinstance(min_rows, bool):
        config.readiness_min_rows = min_rows
    deployment = config.deployment
    deployment.url = target.url
    deployment.start_server = bool(flags.get("start_server"))
    deployment.isolate_datadir_per_run = bool(flags.get("isolate_datadir_per_run"))
    adapter = TrackinizerAdapter(config.make())
    adapter.bind(target, probe=probe, environment={"PATH": "/bin"})
    return adapter


_CAPABILITIES = (
    "trackinizer.environment_lifecycle.v1",
    "trackinizer.logical_restore.v1",
)


def test_the_adapter_exposes_its_target(tmp_path: Path) -> None:
    target = _target(
        url="http://h:1",
        profile="p",
        service_key_dir=tmp_path,
        service_key_name="k",
    )
    (tmp_path / "k").write_text("tok")
    adapter = _adapter(target, _Probe())

    assert adapter.identity() == target.identity()
    assert adapter.endpoint_url() == "http://h:1"
    assert adapter.execution_context() == target.execution_context()
    assert adapter.execution_environment() == target.execution_environment()
    assert adapter.secret_execution_environment() == {"TRACKINIZER_TOKEN": "tok"}


def test_preflight_checks_capabilities_and_the_server(
    tmp_path: Path,
    executable: Path,
) -> None:
    target = _target(
        executable,
        url="http://h:1",
        capabilities=_CAPABILITIES,
        database_args=("--engine", "pglite"),
    )
    probe = _Probe()

    evidence = _adapter(target, probe).preflight(evidence_dir=None)
    restoring = _adapter(target, probe, initial_export=tmp_path / "e").preflight()

    assert evidence == {
        "target_identity": [["--engine", "pglite"], "t", "t", "no-auth"],
        "server": {"version": "v", "timeout": 5.0},
    }
    assert restoring == evidence
    assert probe.calls == [("http://h:1", 5.0), ("http://h:1", 5.0)]


def test_preflight_defers_a_server_the_adapter_starts(executable: Path) -> None:
    target = _target(
        executable,
        url="http://h:1",
        capabilities=_CAPABILITIES[:1],
        start_server=True,
    )

    evidence = _adapter(target, _Probe(up=False)).preflight()

    assert evidence["server"] == {"status": "deferred", "url": "http://h:1"}
    with pytest.raises(RuntimeError, match="down"):
        _adapter(
            _target(executable, url="http://h:1", capabilities=_CAPABILITIES),
            _Probe(up=False),
        ).preflight()


def test_preflight_needs_restore_for_an_initial_export(
    tmp_path: Path,
    executable: Path,
) -> None:
    target = _target(executable, capabilities=_CAPABILITIES[:1])

    assert _adapter(target, _Probe()).preflight() == {
        "target_identity": [[], "t", "t", "no-auth"],
    }
    with pytest.raises(RuntimeError, match=r"^Trackinizer .*logical_restore"):
        _adapter(target, _Probe(), initial_export=tmp_path / "e").preflight()


def test_the_adapter_runs_every_phase(
    tmp_path: Path,
    executable: Path,
    native: _Native,
) -> None:
    export = tmp_path / "initial.jsonl"
    export.write_text("export\n")
    native.stdout = {"restore": '{"restored": true}', "export": "graph\n"}
    target = _target(
        executable,
        trax_command=("trax",),
        database_args=("--datadir", "shared"),
        isolate_datadir_per_run=True,
        capabilities=_CAPABILITIES,
    )
    adapter = _adapter(target, _Probe(), initial_export=export, final_export=True)
    evidence = tmp_path / "ev"

    assert adapter.prepare(evidence_dir=evidence) == {"ready": True}
    assert adapter.restore(evidence_dir=evidence) == {"restored": True}
    assert adapter.inspect(evidence_dir=evidence)["environment"] == {"ready": True}
    artifacts = adapter.collect_artifacts(evidence_dir=evidence)

    datadir = str((evidence / "trackinizer-data").resolve())
    assert native.calls[0][0][-2:] == ["--datadir", datadir]
    assert native.calls[1][0][-2:] == ["--datadir", datadir]
    assert native.calls[3][0] == ["trax", "export"]
    assert [env for _, env in native.calls] == [
        {"PATH": "/bin", "TRACKINIZER_PROFILE": "t", "TRACKINIZER_GRAPH": "t"},
    ] * 4
    assert artifacts == {
        "final_export": str(evidence / "final-graph.jsonl"),
        **{
            name: str(evidence / name)
            for name in (
                "final-graph.jsonl",
                "trackinizer-environment-init.json",
                "trackinizer-environment-status.json",
                "trackinizer-restore.json",
                "trackinizer-target.json",
            )
        },
    }
    assert adapter.collect_artifacts(evidence_dir=None) == {}


def test_the_adapter_inspects_a_live_target_with_its_probe(
    tmp_path: Path,
    executable: Path,
) -> None:
    probe = _Probe()
    adapter = _adapter(_target(executable, url="http://h:1"), probe)

    identity = adapter.inspect(evidence_dir=tmp_path)

    assert identity["environment"] == {
        "ready": True,
        "server": {"version": "v", "timeout": 5.0},
    }
    assert probe.calls == [("http://h:1", 5.0)]


def test_prepare_starts_the_server_without_an_initial_export(
    tmp_path: Path,
    native: _Native,
) -> None:
    probe = _Probe()
    adapter = _adapter(_target(url="http://h:1"), probe)

    adapter.prepare(evidence_dir=tmp_path)

    assert probe.calls == [("http://h:1", 5.0)]
    assert native.calls[0][0][1:3] == ["environment", "init"]


_SERVER_FLAGS = [
    "--host",
    "127.0.0.1",
    "--port",
    "1",
    "--no-auth",
    "--log-level",
    "INFO",
]


def test_a_started_server_is_stopped_when_collecting(
    tmp_path: Path,
    native: _Native,
    server: _Server,
) -> None:
    target = _target(url="http://127.0.0.1:1", start_server=True)
    adapter = _adapter(target, _Probe(down_once=True))

    adapter.prepare(evidence_dir=tmp_path)
    artifacts = adapter.collect_artifacts(evidence_dir=tmp_path)

    assert artifacts["server_stopped"] is True
    assert server.terminated
    assert server.launches == [(["trackinizer", *_SERVER_FLAGS], {"PATH": "/bin"})]
    assert native.calls[0][0][1:3] == ["environment", "init"]


def test_prepare_requires_initialization(tmp_path: Path, native: _Native) -> None:
    native.stdout = {"init": '{"ready": false}'}

    with pytest.raises(RuntimeError, match="did not initialize"):
        _adapter(_target(), _Probe()).prepare(evidence_dir=tmp_path)


@pytest.mark.parametrize(
    ("phase", "export", "message"),
    [
        ("prepare", True, "preparation requires an evidence directory"),
        ("restore", False, "restoration requires an initial export"),
        ("restore", True, "restoration requires an evidence directory"),
        ("inspect", True, "inspection requires an evidence directory"),
    ],
)
def test_phases_need_their_inputs(
    tmp_path: Path,
    phase: str,
    export: bool,
    message: str,
) -> None:
    adapter = _adapter(
        _target(),
        _Probe(),
        initial_export=tmp_path / "e" if export else None,
    )

    with pytest.raises(ValueError, match=message):
        getattr(adapter, phase)(evidence_dir=None)


def test_a_restore_without_prepare_serves_the_target_database(
    tmp_path: Path,
    native: _Native,
    server: _Server,
) -> None:
    export = tmp_path / "e.jsonl"
    export.write_text("x")
    native.stdout = {"restore": '{"restored": true}'}
    target = _target(
        url="http://127.0.0.1:1",
        start_server=True,
        database_args=("--engine", "pglite"),
    )
    adapter = _adapter(target, _Probe(down_once=True), initial_export=export)

    adapter.restore(evidence_dir=tmp_path)

    assert native.calls[0][0][-2:] == ["--engine", "pglite"]
    assert server.launches[0][0] == [
        "trackinizer",
        "--engine",
        "pglite",
        *_SERVER_FLAGS,
    ]
    assert (tmp_path / "trackinizer-server.log").is_file()


def test_an_unbound_adapter_requires_a_target() -> None:
    adapter = TrackinizerAdapter(Trackinizer.Config().make())
    with pytest.raises(RuntimeError, match="bound graph target"):
        adapter.identity()


def test_build_trackinizer_adapter_binds_the_target() -> None:
    target = TrackinizerGraph.Config()
    target.name = "g"
    adapter = build_trackinizer_adapter(Trackinizer.Config().make(), target.make())
    assert adapter.target is not None
    assert adapter.target.name == "g"


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
