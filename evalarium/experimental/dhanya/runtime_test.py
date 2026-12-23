from __future__ import annotations

from pathlib import Path

import asyncio
import math
import subprocess

import pytest

from evalarium.experimental.community.types import AgentResources
from evalarium.experimental.dhanya.runtime import (
    _ACTIVE_BUDGET_SINK,
    _ACTIVE_BUS_SINK,
    CommandAgent,
    LocalEnvironment,
    MessageBus,
    ResourceBudget,
    SubprocessShell,
    render_agent_prompt,
)


def test_subprocess_shell_resolves_cwd_and_validates_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    recorded: list[tuple[list[str], Path, dict[str, str] | None, float]] = []

    def fake_run(
        args: list[str],
        *,
        cwd: Path,
        env: dict[str, str] | None,
        text: bool,
        capture_output: bool,
        timeout: float,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        recorded.append((args, cwd, env, timeout))
        del text, capture_output, check
        return subprocess.CompletedProcess(args, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    fixed_shell = SubprocessShell(tmp_path / "fixed", env={"K": "V"})
    with pytest.raises(ValueError, match="at least one argument"):
        fixed_shell.run(())

    proc = fixed_shell.run(["echo", "hi"])
    assert proc.returncode == 0
    assert recorded[-1] == (["echo", "hi"], tmp_path / "fixed", {"K": "V"}, 30.0)

    default_shell = SubprocessShell()
    default_shell.run(["pwd"])
    assert recorded[-1][1] == Path.cwd()


def test_local_environment_is_offline_and_follows_working_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(ValueError, match="positive"):
        LocalEnvironment.Config(command_timeout_seconds=0.0).make()

    env = LocalEnvironment.Config(command_timeout_seconds=5.0, env={"A": "1"}).make()
    work = tmp_path / "sandbox"
    env.working_dir = work

    seen_cwd: list[Path] = []

    def fake_run(
        args: list[str],
        *,
        cwd: Path,
        env: dict[str, str] | None,
        text: bool,
        capture_output: bool,
        timeout: float,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        del env, text, capture_output, timeout, check
        seen_cwd.append(cwd)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    env.shell.run(["ls"])
    assert seen_cwd == [work]
    assert work.is_dir()

    response = env.network.get("https://example.invalid/data")
    assert response.status_code == 503
    assert response.json() == {
        "error": "offline_local_environment",
        "url": "https://example.invalid/data",
    }

    asyncio.run(env.aclose())


def test_resource_budget_enforces_limits_and_timeout():
    with pytest.raises(ValueError, match="timeout_seconds"):
        ResourceBudget.Config(timeout_seconds=0.0).make()
    with pytest.raises(ValueError, match="Invalid positive budget limit"):
        ResourceBudget.Config(limits={"tokens": -1.0}).make()

    budget = ResourceBudget.Config(timeout_seconds=5.0, limits={"tokens": 10.0}).make()
    with pytest.raises(ValueError, match="empty"):
        budget.charge(1.0, unit="", agent="a")
    with pytest.raises(ValueError, match="non-negative"):
        budget.charge(math.nan, unit="tokens", agent="a")

    budget.charge(4.0, unit="tokens", agent="ada")
    assert budget.exhausted_reason is None
    budget.charge(6.0, unit="tokens", agent="bob")
    assert budget.exhausted_reason == "limit_exceeded:tokens"
    assert budget.usage_by_agent == {"ada": {"tokens": 4.0}, "bob": {"tokens": 6.0}}
    assert budget.total_usage == {"tokens": 10.0}
    asyncio.run(budget.exhausted())

    timed = ResourceBudget.Config(timeout_seconds=0.01).make()
    asyncio.run(timed.exhausted())
    assert timed.exhausted_reason == "wall_clock_timeout"


def test_message_bus_lists_peers_and_records_delivered_messages():
    budgets: list[ResourceBudget] = []
    buses: list[MessageBus] = []
    b_tok = _ACTIVE_BUDGET_SINK.set(budgets)
    m_tok = _ACTIVE_BUS_SINK.set(buses)
    try:
        tracked_budget = ResourceBudget.Config(timeout_seconds=1.0).make()
        bus = MessageBus.Config(peers=("ada", "bob", "ada")).make()
    finally:
        _ACTIVE_BUDGET_SINK.reset(b_tok)
        _ACTIVE_BUS_SINK.reset(m_tok)
    assert budgets == [tracked_budget]
    assert buses == [bus]
    assert bus.list_peers("ada") == ["bob"]
    assert bus.list_peers("unknown") == []
    assert bus.send_message("hi", sender="ada", recipient="bob") is True
    assert bus.send_message("self", sender="ada", recipient="ada") is False
    assert bus.send_message("ghost", sender="ada", recipient="ghost") is False
    assert len(bus.messages) == 1
    assert bus.messages[0].content == "hi"


def test_command_agent_renders_skills_logs_artifacts_and_handles_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    with pytest.raises(ValueError, match="non-empty command"):
        CommandAgent.Config().make()

    skill_file = tmp_path / "SKILL.md"
    skill_file.write_text("check logs first", encoding="utf-8")
    env = LocalEnvironment.Config().make()
    env.base_dir = tmp_path / "run_root"
    env.working_dir = tmp_path / "run_root" / "work"
    budget = ResourceBudget.Config(timeout_seconds=10.0).make()
    bus = MessageBus.Config(peers=("coder",)).make()

    resources = AgentResources(
        skills={"debug": skill_file, "empty": "   "},
        prompts=("Fix bug #1.",),
        environment=env,
        switchboard=bus,
        budget=budget,
    )
    rendered = render_agent_prompt(resources)
    assert "Fix bug #1." in rendered
    assert "## Skill: debug" in rendered
    assert "check logs first" in rendered

    seen_argv: list[list[str]] = []

    def fake_ok(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        del kwargs
        seen_argv.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="done", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_ok)
    agent = CommandAgent.Config(
        command=("sagent", "--prompt", "{prompt}", "--file", "{prompt_file}"),
    ).make()
    asyncio.run(agent.run("coder", resources=resources))

    assert seen_argv[-1][0] == "sagent"
    assert "Fix bug #1." in seen_argv[-1][2]
    assert budget.total_usage["command_runs"] == 1.0
    assert (tmp_path / "run_root" / "artifacts" / "coder_stdout.log").read_text(
        encoding="utf-8",
    ) == "done"

    def fake_fail(
        args: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        del kwargs
        return subprocess.CompletedProcess(args, 2, stdout="", stderr="boom")

    monkeypatch.setattr(subprocess, "run", fake_fail)
    with pytest.raises(RuntimeError, match="exited with code 2"):
        asyncio.run(agent.run("coder", resources=resources))

    env_no_base = LocalEnvironment.Config().make()
    env_no_base.working_dir = tmp_path / "plain_work"
    lenient = CommandAgent.Config(
        command=("cli", "{working_dir}", "{agent_name}"),
        fail_on_nonzero=False,
    ).make()
    asyncio.run(
        lenient.run(
            "coder",
            resources=AgentResources(
                skills={},
                prompts=("hi",),
                environment=env_no_base,
                switchboard=bus,
                budget=budget,
            ),
        ),
    )
    assert (tmp_path / "plain_work" / "coder_stderr.log").read_text(
        encoding="utf-8",
    ) == "boom"

    def fake_timeout(
        args: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        del kwargs
        raise subprocess.TimeoutExpired(
            args,
            1.0,
            output=b"partial bytes",
            stderr="partial err",
        )

    monkeypatch.setattr(subprocess, "run", fake_timeout)
    asyncio.run(agent.run("coder", resources=resources))
    assert (tmp_path / "run_root" / "artifacts" / "coder_stdout.log").read_text(
        encoding="utf-8",
    ) == "partial bytes"
    assert (tmp_path / "run_root" / "artifacts" / "coder_stderr.log").read_text(
        encoding="utf-8",
    ) == "partial err"

    def fake_timeout_none(
        args: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        del kwargs
        raise subprocess.TimeoutExpired(args, 1.0)

    monkeypatch.setattr(subprocess, "run", fake_timeout_none)
    strict_timeout = CommandAgent.Config(
        command=("sagent",),
        fail_on_timeout=True,
    ).make()
    with pytest.raises(TimeoutError, match="timed out"):
        asyncio.run(strict_timeout.run("coder", resources=resources))


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
