from pathlib import Path

import pytest

from evalarium.experimental.gabriel.shared.runtime.definition.trackinizer import (
    Trackinizer,
)
from evalarium.experimental.gabriel.shared.runtime.definition.trackinizer_graph import (
    TrackinizerGraph,
)


def test_trackinizer_keeps_declared_settings(tmp_path: Path) -> None:
    config = Trackinizer.Config()
    config.trax_environment_unset = ("PYTHONPATH",)
    config.readiness_kind = "Belief"
    config.readiness_min_rows = 1
    config.initial_export = tmp_path / "seed.jsonl"
    config.final_export = True
    config.deployment.start_server = True
    config.deployment.isolate_datadir_per_run = True
    config.deployment.url = "http://127.0.0.1:8892"

    trackinizer = config.make()

    assert trackinizer.trax_environment_unset == ("PYTHONPATH",)
    assert trackinizer.readiness_kind == "Belief"
    assert trackinizer.readiness_min_rows == 1
    assert trackinizer.initial_export == tmp_path / "seed.jsonl"
    assert trackinizer.final_export
    assert trackinizer.graph is None
    assert trackinizer.deployment.start_server
    assert trackinizer.deployment.isolate_datadir_per_run
    assert trackinizer.deployment.url == "http://127.0.0.1:8892"


def test_restore_adds_the_logical_restore_capability(tmp_path: Path) -> None:
    graph = TrackinizerGraph.Config()
    graph.name = "baseline"
    config = Trackinizer.Config()
    config.graph = graph
    config.initial_export = tmp_path / "seed.jsonl"

    trackinizer = config.make()

    assert trackinizer.graph is not None
    assert trackinizer.graph.capabilities == (
        "trackinizer.environment_lifecycle.v1",
        "trackinizer.logical_restore.v1",
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"readiness_min_rows": -1}, "readiness_min_rows"),
        ({"trax_environment_unset": ("",)}, "environment names"),
        ({"trax_environment_unset": ("A=B",)}, "environment names"),
        ({"readiness_kind": " "}, "readiness_kind"),
    ],
)
def test_trackinizer_is_checked(change: dict[str, object], message: str) -> None:
    config = Trackinizer.Config()
    for name, value in change.items():
        setattr(config, name, value)

    with pytest.raises(ValueError, match=message):
        config.make()


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
