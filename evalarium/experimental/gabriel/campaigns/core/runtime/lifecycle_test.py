from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from evalarium.experimental.gabriel.campaigns.core.runtime.lifecycle import (
    run_target_phases,
)


if TYPE_CHECKING:
    from pathlib import Path

    from treekle import PlainTree


class Target:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path | None]] = []

    def preflight(self, *, evidence_dir: Path | None = None) -> dict[str, PlainTree]:
        self.calls.append(("preflight", evidence_dir))
        return {"ok": True}

    def prepare(self, *, evidence_dir: Path | None = None) -> None:
        self.calls.append(("prepare", evidence_dir))

    def inspect(self, *, evidence_dir: Path | None = None) -> str:
        del evidence_dir
        return "not a mapping"

    restore = "not callable"


def test_requested_phases_run_in_order(tmp_path: Path) -> None:
    target = Target()
    evidence_dir = tmp_path / "run" / "ev"

    evidence = run_target_phases(
        target,
        ("prepare", "preflight"),
        evidence_dir=evidence_dir,
    )
    again = run_target_phases(target, ("preflight",), evidence_dir=evidence_dir)

    assert evidence == {"preflight": {"ok": True}}
    assert again == evidence
    assert target.calls == [
        ("prepare", evidence_dir),
        ("preflight", evidence_dir),
        ("preflight", evidence_dir),
    ]
    assert evidence_dir.is_dir()


def test_no_phases_need_no_target() -> None:
    assert run_target_phases(None, ()) == {}


def test_phases_run_without_an_evidence_dir() -> None:
    target = Target()

    assert run_target_phases(target, ("preflight",)) == {"preflight": {"ok": True}}
    assert target.calls == [("preflight", None)]


@pytest.mark.parametrize(
    ("target", "phases", "error", "message"),
    [
        (Target(), ("teardown", "x"), ValueError, "phases: teardown, x"),
        (None, ("prepare",), ValueError, "require a runtime target"),
        (Target(), ("collect_artifacts",), TypeError, "'collect_artifacts'"),
        (Target(), ("restore",), TypeError, "'restore'"),
        (Target(), ("inspect",), TypeError, "not a mapping|expected"),
    ],
)
def test_bad_phases_are_refused(
    target: Target | None,
    phases: tuple[str, ...],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        run_target_phases(target, phases)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
