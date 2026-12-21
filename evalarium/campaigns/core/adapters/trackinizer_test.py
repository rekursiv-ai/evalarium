from __future__ import annotations

from typing import TYPE_CHECKING, Self

import json

import pytest

from evalarium.campaigns.core.adapters import trackinizer


if TYPE_CHECKING:
    from pathlib import Path


def test_initialize_uses_native_environment_command_and_records_json(
    tmp_path,
    monkeypatch,
):
    calls = []

    def fake_run(command, *, check, capture_output, text, env):
        calls.append((command, env))
        return type("Result", (), {"stdout": '{"engine": "pglite", "ready": true}\n'})()

    monkeypatch.setattr(trackinizer.subprocess, "run", fake_run)
    status = trackinizer.initialize_trackinizer_environment(
        ("trackinizer",),
        database_args=("--engine", "pglite", "--datadir", str(tmp_path / "db")),
        evidence_dir=tmp_path / "evidence",
        environment={"KEEP": "yes"},
    )

    assert status["ready"] is True
    assert calls == [
        (
            [
                "trackinizer",
                "environment",
                "init",
                "--engine",
                "pglite",
                "--datadir",
                str(tmp_path / "db"),
            ],
            {"KEEP": "yes"},
        ),
    ]
    assert (
        json.loads(
            (tmp_path / "evidence" / "trackinizer-environment-init.json").read_text(),
        )
        == status
    )


def test_restore_uses_native_restore_command(tmp_path, monkeypatch):
    export = tmp_path / "graph.jsonl"
    export.write_text("export\n", encoding="utf-8")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return type("Result", (), {"stdout": '{"rows": {"inquiries": 1}}\n'})()

    monkeypatch.setattr(trackinizer.subprocess, "run", fake_run)
    report = trackinizer.restore_trackinizer_export(
        ("trackinizer",),
        export,
        evidence_dir=tmp_path / "evidence",
    )

    assert report["rows"]["inquiries"] == 1
    assert calls == [["trackinizer", "restore", str(export.resolve())]]


def test_native_command_must_return_object_json(tmp_path, monkeypatch):
    def fake_run(command, **kwargs):
        return type("Result", (), {"stdout": "[]\n"})()

    monkeypatch.setattr(trackinizer.subprocess, "run", fake_run)
    with pytest.raises(TypeError, match="non-object"):
        trackinizer.inspect_trackinizer_environment(
            ("trackinizer",),
            evidence_dir=tmp_path / "evidence",
        )


def test_target_preflight_requires_ready_native_environment(tmp_path, monkeypatch):
    executable = tmp_path / "trackinizer"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)

    def fake_run(command, **kwargs):
        assert command[-4:] == ["--engine", "pglite", "--datadir", str(tmp_path / "db")]
        return type("Result", (), {"stdout": '{"ready": true, "build": "abc"}\n'})()

    monkeypatch.setattr(trackinizer.subprocess, "run", fake_run)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"version": "test"}'

    monkeypatch.setattr(trackinizer, "urlopen", lambda *_args, **_kwargs: Response())
    identity = trackinizer.inspect_trackinizer_target(
        _make_target(
            command=(str(executable),),
            database_args=("--engine", "pglite", "--datadir", str(tmp_path / "db")),
            profile="campaign",
            url="http://127.0.0.1:8765",
            graph="systemone-aircopbench",
        ),
        evidence_dir=tmp_path / "evidence",
    )
    assert identity["graph"] == "systemone-aircopbench"
    assert (tmp_path / "evidence" / "trackinizer-target.json").is_file()


def _make_target(**kwargs: object) -> trackinizer.TrackinizerTarget:
    cfg = trackinizer.TrackinizerTarget.Config(name="test", **kwargs)  # type: ignore[arg-type]
    return cfg.make()


def test_target_trax_invocation_isolates_target_from_launcher_pythonpath() -> None:
    target = _make_target(
        command=("trackinizer",),
        trax_command=("/opt/trackinizer/.venv/bin/trax",),
        trax_environment_unset=("PYTHONPATH",),
        database_args=("--engine", "pglite"),
    )

    assert target.trax_invocation() == (
        "env -u PYTHONPATH /opt/trackinizer/.venv/bin/trax"
    )


def test_target_trax_invocation_pins_url_and_profile() -> None:
    target = _make_target(
        command=("trackinizer",),
        trax_command=("/opt/trackinizer/.venv/bin/trax",),
        database_args=("--engine", "pglite"),
        profile="local-systemone",
        url="http://127.0.0.1:8765",
    )

    assert target.trax_invocation() == (
        "env TRACKINIZER_URL=http://127.0.0.1:8765 "
        "TRACKINIZER_PROFILE=local-systemone /opt/trackinizer/.venv/bin/trax"
    )


def test_target_trax_invocation_pins_token_file_without_exposing_token(
    tmp_path: Path,
) -> None:
    target = _make_target(
        command=("trackinizer",),
        trax_command=("/opt/trackinizer/.venv/bin/trax",),
        database_args=("--engine", "pglite"),
        profile="baseline",
        url="http://127.0.0.1:8765",
        service_key_name="campaign",
        service_key_dir=tmp_path / "keys",
    )

    invocation = target.trax_invocation()
    assert f"TRACKINIZER_TOKEN_FILE={tmp_path / 'keys' / 'campaign'}" in invocation
    assert "api_key" not in invocation


def test_target_readiness_probe_uses_the_declared_native_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executable = tmp_path / "trackinizer"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    calls = []

    def fake_run(command: list[str], **kwargs: object) -> object:
        calls.append((command, kwargs["env"]))
        return type("Result", (), {"stdout": "4\n"})()

    monkeypatch.setattr(trackinizer.subprocess, "run", fake_run)

    class Response:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

        def read(self) -> bytes:
            return b'{"version": "test"}'

    monkeypatch.setattr(trackinizer, "urlopen", lambda *_args, **_kwargs: Response())
    result = trackinizer.inspect_trackinizer_target(
        _make_target(
            command=(str(executable),),
            trax_command=("trax", "--profile", "graph"),
            trax_environment_unset=("PYTHONPATH",),
            database_args=("--engine", "pglite"),
            profile="graph",
            url="http://127.0.0.1:8891",
            service_key_name="campaign",
            service_key_dir=tmp_path / "keys",
            readiness_kind="Belief",
            readiness_min_rows=1,
        ),
        evidence_dir=tmp_path / "evidence",
        environment={"PYTHONPATH": "wrong"},
    )
    assert result["readiness_probe"] == {"kind": "Belief", "rows": 1}
    assert calls[0][0] == [
        "trax",
        "--profile",
        "graph",
        "belief",
        "--format",
        "ids",
        "--limit",
        "1",
    ]
    assert "PYTHONPATH" not in calls[0][1]
    assert calls[0][1]["TRACKINIZER_TOKEN_FILE"] == str(tmp_path / "keys" / "campaign")


def test_isolated_datadir_is_unique_to_each_evidence_directory(tmp_path: Path) -> None:
    target = _make_target(
        command=("/opt/trackinizer",),
        database_args=("--engine", "pglite", "--datadir", "/opt/shared"),
        isolate_datadir_per_run=True,
    )
    adapter = trackinizer.TrackinizerLifecycleAdapter(target)

    first = adapter._deployment.database_args_for_run(tmp_path / "run-a")
    second = adapter._deployment.database_args_for_run(tmp_path / "run-b")

    assert first[-1] == str((tmp_path / "run-a" / "trackinizer-data").resolve())
    assert second[-1] == str((tmp_path / "run-b" / "trackinizer-data").resolve())
    assert first[-1] != second[-1]


def test_lifecycle_adapter_delegates_native_phases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _make_target(
        command=("trackinizer",),
        database_args=("--engine", "pglite"),
        url="http://127.0.0.1:8765",
        capabilities=(
            "trackinizer.environment_lifecycle.v1",
            "trackinizer.logical_restore.v1",
        ),
    )
    export = tmp_path / "initial.jsonl"
    export.write_text("export\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        trackinizer,
        "validate_trackinizer_target",
        lambda _value: calls.append("validate"),
    )
    monkeypatch.setattr(
        trackinizer,
        "probe_trackinizer_server",
        lambda *_args, **_kwargs: {"ok": True},
    )
    monkeypatch.setattr(
        trackinizer,
        "initialize_trackinizer_environment",
        lambda *_args, **_kwargs: calls.append("prepare") or {"ready": True},
    )
    monkeypatch.setattr(
        trackinizer,
        "restore_trackinizer_export",
        lambda *_args, **_kwargs: calls.append("restore") or {"restored": True},
    )
    monkeypatch.setattr(
        trackinizer,
        "inspect_trackinizer_target",
        lambda *_args, **_kwargs: calls.append("inspect") or {"ready": True},
    )
    adapter = trackinizer.TrackinizerLifecycleAdapter(target, initial_export=export)
    assert adapter.preflight()["server"] == {"ok": True}
    assert adapter.prepare(evidence_dir=tmp_path / "evidence")["ready"] is True
    assert adapter.restore(evidence_dir=tmp_path / "evidence")["restored"] is True
    assert adapter.inspect(evidence_dir=tmp_path / "evidence")["ready"] is True
    assert calls == ["validate", "prepare", "restore", "inspect"]


def test_restore_starts_server_only_after_native_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = _make_target(
        command=("trackinizer",),
        database_args=("--engine", "pglite"),
        url="http://127.0.0.1:8765",
        start_server=True,
    )
    export = tmp_path / "initial.jsonl"
    export.write_text("export\n", encoding="utf-8")
    calls = []
    adapter = trackinizer.TrackinizerLifecycleAdapter(target, initial_export=export)
    adapter._active_database_args = target.database_args
    monkeypatch.setattr(
        trackinizer,
        "restore_trackinizer_export",
        lambda *_args, **_kwargs: calls.append("restore") or {"restored": True},
    )
    monkeypatch.setattr(
        adapter._deployment,
        "ensure_server",
        lambda **_kwargs: calls.append("server"),
    )

    adapter.restore(evidence_dir=tmp_path / "evidence")

    assert calls == ["restore", "server"]
