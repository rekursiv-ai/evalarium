"""Thin binding to Trackinizer's native session-input command.

KnowOp delivers the first user line through ``trax send``. This module builds
and runs that documented command. Trackinizer owns the relay and the session
journal; this adapter does not interpret the reply.
"""
# pyright: reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

from typing import TYPE_CHECKING

import os
import subprocess


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


def send_agent_prompt(
    *,
    trax: Path,
    profile: str,
    session_id: str,
    prompt: str,
    cwd: Path | None = None,
    environment: Mapping[str, str] | None = None,
    timeout_seconds: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Deliver one prompt to a live KnowOp session through ``trax send``.

    Args:
      trax: The native ``trax`` executable.
      profile: The KnowOp profile; required for session input delivery.
      session_id: The KnowOp session UUID.
      prompt: The first user task.
      cwd: Working folder for the local ``trax`` process.
      environment: Launcher environment; ``None`` inherits this process's.
      timeout_seconds: Optional process timeout.

    Returns:
      completed: The native command result.

    Raises:
      ValueError: If ``profile`` is empty.

    """
    if not profile:
        raise ValueError(
            "KnowOp profile is required for initial prompt delivery",  # pragma: no mutate[diagnostic-text] -- Error wording is for people.
        )
    command = [str(trax), "--profile", profile, "send", f"Agent#{session_id}", prompt]
    return subprocess.run(  # noqa: S603 -- The argv is the pinned trax CLI's own.
        command,
        cwd=cwd,
        env=dict(os.environ if environment is None else environment),
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )


__all__ = ["send_agent_prompt"]
