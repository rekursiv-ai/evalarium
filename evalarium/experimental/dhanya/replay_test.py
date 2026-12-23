from __future__ import annotations

from typing import TYPE_CHECKING

import json
import math

from configgle import Fig

import pytest

from evalarium.experimental.dhanya.contracts import FileArtifactVerifier
from evalarium.experimental.dhanya.models import (
    MessageRecord,
    Score,
    ScoreReason,
    TrialResult,
    TrialStatus,
    Validity,
)
from evalarium.experimental.dhanya.replay import (
    SessionEvent,
    load_sagent_jsonl,
    load_session,
    load_trackinizer_json,
    regrade_trial_result,
    regrade_workspace,
    session_to_task_spec,
)


if TYPE_CHECKING:
    from pathlib import Path


class _BoomVerifier:
    class Config(Fig["_BoomVerifier"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def verify(self, *, working_dir: Path, artifact_dir: Path) -> Score:
        del working_dir, artifact_dir
        raise RuntimeError("regrade boom")


def test_load_sagent_jsonl_extracts_messages_and_tools(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Session JSONL not found"):
        load_sagent_jsonl(tmp_path / "missing.jsonl")

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("\n[1, 2]\n", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        load_sagent_jsonl(bad_json)

    empty_events = tmp_path / "empty.jsonl"
    empty_events.write_text(
        '{"py/object": "TokenUsage", "info": {}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="No prompt"):
        load_sagent_jsonl(empty_events)

    journal = tmp_path / "session_42.jsonl"
    lines = [
        json.dumps({"py/object": "AssistantMessage", "content": "Booting."}),
        json.dumps({"py/object": "UserMessage", "content": "Fix normalization drift."}),
        json.dumps({"py/object": "AssistantMessage", "content": "Inspecting norm.py"}),
        json.dumps(
            {"py/object": "ToolCall", "name": "Read", "arguments": {"path": "norm.py"}},
        ),
        json.dumps({"py/object": "ToolCall", "arguments": "ls"}),
        json.dumps({"py/object": "ToolMessage", "stdout": ["ok:", 7, "done"]}),
        json.dumps({"py/object": "ToolMessage", "shown": "pending output"}),
        json.dumps({"role": "assistant", "content": "Patched float32 cast."}),
        json.dumps({"py/object": "TokenUsage", "info": {}}),
    ]
    journal.write_text("\n".join(lines) + "\n", encoding="utf-8")

    transcript = load_session(journal)
    assert transcript.session_id == "session_42"
    assert transcript.source_format == "sagent_jsonl"
    assert transcript.prompt == "Fix normalization drift."
    assert transcript.metadata == {"source_path": str(journal)}
    assert transcript.events == (
        SessionEvent(kind="assistant", role="assistant", content="Booting."),
        SessionEvent(kind="user", role="user", content="Fix normalization drift."),
        SessionEvent(kind="assistant", role="assistant", content="Inspecting norm.py"),
        SessionEvent(
            kind="tool_call",
            role="assistant",
            content="{'path': 'norm.py'}",
            tool_name="Read",
        ),
        SessionEvent(
            kind="tool_call",
            role="assistant",
            content="ls",
            tool_name="tool",
        ),
        SessionEvent(kind="tool_result", role="tool", content="ok:done"),
        SessionEvent(kind="tool_result", role="tool", content="pending output"),
        SessionEvent(
            kind="assistant",
            role="assistant",
            content="Patched float32 cast.",
        ),
    )
    assert transcript.as_dict()["schema"] == "evalarium.dhanya.session_transcript.v1"

    fallback_journal = tmp_path / "fallback.jsonl"
    fallback_journal.write_text(
        "\n".join(
            [
                json.dumps({"py/object": "AssistantMessage", "content": "First line."}),
                json.dumps({"py/object": "AssistantMessage", "content": "Second."}),
            ],
        )
        + "\n",
        encoding="utf-8",
    )
    assert load_sagent_jsonl(fallback_journal).prompt == "First line."


def test_load_trackinizer_json_and_session_to_task_spec(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="Trackinizer JSON not found"):
        load_trackinizer_json(tmp_path / "missing.json")

    bad_shape = tmp_path / "bad.json"
    bad_shape.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        load_trackinizer_json(bad_shape)

    blank = tmp_path / "blank.json"
    blank.write_text('{"self": {"seq": 5}}', encoding="utf-8")
    with pytest.raises(ValueError, match="No title"):
        load_trackinizer_json(blank)

    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported session file extension"):
        load_session(unsupported)

    export = tmp_path / "issue22.json"
    export.write_text(
        json.dumps(
            {
                "self": {
                    "seq": 22,
                    "title": "Verify 8L scaling gate",
                    "description": "Test d=0 at L=128, W=72.",
                    "validation": "near_acc >= 0.95 confirms R-L.",
                },
            },
        ),
        encoding="utf-8",
    )
    transcript = load_session(export)
    assert transcript.session_id == "issue_22"
    assert transcript.source_format == "trackinizer_json"
    assert transcript.prompt == (
        "Verify 8L scaling gate\n\n"
        "Test d=0 at L=128, W=72.\n\n"
        "near_acc >= 0.95 confirms R-L."
    )
    assert transcript.metadata == {
        "source_path": str(export),
        "title": "Verify 8L scaling gate",
    }
    assert transcript.events == (
        SessionEvent(kind="issue", role="user", content="Verify 8L scaling gate"),
        SessionEvent(
            kind="description",
            role="user",
            content="Test d=0 at L=128, W=72.",
        ),
        SessionEvent(
            kind="validation",
            role="system",
            content="near_acc >= 0.95 confirms R-L.",
        ),
    )

    cli_export = tmp_path / "issue23.json"
    cli_export.write_text(
        json.dumps(
            {
                "record": {
                    "seq": 23,
                    "title": "Trackinizer CLI export",
                    "description": "Wrapped under record.",
                },
            },
        ),
        encoding="utf-8",
    )
    cli_transcript = load_session(cli_export)
    assert cli_transcript.session_id == "issue_23"
    assert cli_transcript.prompt == "Trackinizer CLI export\n\nWrapped under record."

    flat_export = tmp_path / "flat_issue.json"
    flat_export.write_text(
        json.dumps({"validation": "Check convergence."}),
        encoding="utf-8",
    )
    flat_transcript = load_session(flat_export)
    assert flat_transcript.session_id == "flat_issue"
    assert flat_transcript.prompt == "Check convergence."
    assert flat_transcript.events == (
        SessionEvent(kind="validation", role="system", content="Check convergence."),
    )

    task = session_to_task_spec(
        transcript,
        verifier=FileArtifactVerifier.Config(filename="reward.txt"),
        skills={"audit": "check negative controls"},
        extra_instructions="Keep budget under $2.",
    )
    assert task.name == "issue_22"
    assert "Keep budget under $2." in str(task.prompt)
    assert "audit" in task.skills

    plain_task = session_to_task_spec(
        transcript,
        name="custom_name",
        verifier=FileArtifactVerifier.Config(filename="reward.txt"),
    )
    assert plain_task.name == "custom_name"


def test_regrade_workspace_and_trial_result_without_rerunning_agent(tmp_path: Path):
    work = tmp_path / "work"
    artifacts = tmp_path / "artifacts"
    work.mkdir()
    artifacts.mkdir()
    (work / "reward.txt").write_text("0.75", encoding="utf-8")
    (artifacts / "trace.txt").write_text("saved", encoding="utf-8")

    original = TrialResult(
        task_name="t1",
        treatment_name="skill_v1",
        attempt=2,
        status=TrialStatus.FAILED,
        validity=Validity.VALID,
        score=Score(value=0.75, passed=False, reason=ScoreReason.FAILED),
        duration_seconds=3.0,
        usage_by_agent={"coder": {"tokens": 99.0}},
        total_usage={"tokens": 99.0},
        messages=(MessageRecord(sender="a", recipient="b", content="hi"),),
        skill_digests={"s": "abc"},
        prompt_digest="def",
    )
    receipt = tmp_path / "regraded.jsonl"

    looser = FileArtifactVerifier.Config(
        filename="reward.txt",
        pass_threshold=0.7,
    ).make()
    passed = regrade_trial_result(
        original,
        working_dir=work,
        artifact_dir=artifacts,
        verifier=looser,
        receipt_path=receipt,
    )
    assert passed.status is TrialStatus.PASSED
    assert passed.validity is Validity.VALID
    assert passed.failure_reason is None
    assert passed.attempt == 2
    assert 0.0 <= passed.duration_seconds < 10.0
    assert passed.usage_by_agent == {"coder": {"tokens": 99.0}}
    assert passed.total_usage == {"tokens": 99.0}
    assert passed.messages == (MessageRecord(sender="a", recipient="b", content="hi"),)
    assert passed.skill_digests == {"s": "abc"}
    assert passed.prompt_digest == "def"
    assert passed.artifacts == {"trace.txt": str(artifacts / "trace.txt")}
    assert len(receipt.read_text(encoding="utf-8").splitlines()) == 1

    stricter = FileArtifactVerifier.Config(
        filename="reward.txt",
        pass_threshold=0.9,
    ).make()
    failed = regrade_workspace(
        task_name="t1",
        treatment_name="skill_v1",
        working_dir=work,
        artifact_dir=tmp_path / "missing_artifacts",
        verifier=stricter,
    )
    assert failed.attempt == 0
    assert failed.status is TrialStatus.FAILED
    assert failed.validity is Validity.VALID
    assert failed.failure_reason == "failed"
    assert failed.usage_by_agent == {}
    assert failed.messages == ()
    assert failed.prompt_digest is None
    assert failed.artifacts == {}

    broken = regrade_workspace(
        task_name="t1",
        treatment_name="skill_v1",
        working_dir=work,
        artifact_dir=artifacts,
        verifier=_BoomVerifier.Config().make(),
    )
    assert broken.status is TrialStatus.INFRA_ERROR
    assert broken.validity is Validity.INFRA_ERROR
    assert broken.failure_reason == "verifier_failed"
    assert broken.score.passed is False
    assert broken.score.details == {"error": "RuntimeError: regrade boom"}
    assert math.isnan(broken.score.value)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
