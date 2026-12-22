from __future__ import annotations

from evalarium.campaigns.core.runtime.capabilities import (
    LIFECYCLE_PHASES,
    TargetArtifactCollection,
    TargetInspection,
    TargetPreflight,
    TargetPreparation,
    TargetRestoration,
)


def test_lifecycle_phases_run_in_order() -> None:
    assert LIFECYCLE_PHASES == (
        "preflight",
        "prepare",
        "restore",
        "inspect",
        "collect_artifacts",
    )


def test_each_lifecycle_phase_names_its_protocol_method() -> None:
    protocols = (
        TargetPreflight,
        TargetPreparation,
        TargetRestoration,
        TargetInspection,
        TargetArtifactCollection,
    )

    assert [
        name
        for protocol in protocols
        for name in vars(protocol)
        if callable(vars(protocol)[name]) and not name.startswith("_")
    ] == list(LIFECYCLE_PHASES)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
