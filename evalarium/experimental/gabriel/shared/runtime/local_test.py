from __future__ import annotations

from typing import TYPE_CHECKING

import json

import pytest

from evalarium.experimental.gabriel.shared.runtime.local import load_local_runtime


if TYPE_CHECKING:
    from pathlib import Path


def test_grouped_runtime_manifest_loads_nested_targets(tmp_path: Path) -> None:
    path = tmp_path / "runtime.local.json"
    path.write_text(
        json.dumps(
            {
                "scratch_dir": "/s",
                "knowop": {
                    "host": "gpu-host",
                    "python": "/knowop/python",
                    "profile": "127.0.0.1-8790",
                },
                "priml": {"repository": "/priml", "revision": "abc123"},
                "wesearch": {"repository": "/wesearch"},
                "trackinizer": {"baseline": {"repository": "/trackinizer-baseline"}},
                "values": {"Custom": "3"},
            },
        ),
    )

    data = load_local_runtime(path)

    assert data.scratch_dir == "/s"
    assert data.knowop.host == "gpu-host"
    assert data.knowop.python == "/knowop/python"
    assert data.knowop.profile == "127.0.0.1-8790"
    assert data.priml.repository == "/priml"
    assert data.priml.revision == "abc123"
    assert data.wesearch.repository == "/wesearch"
    assert data.trackinizer["baseline"].repository == "/trackinizer-baseline"
    assert data.values == {"Custom": "3"}


def test_the_root_must_be_a_mapping(tmp_path: Path) -> None:
    path = tmp_path / "runtime.local.json"
    path.write_text("[]")

    with pytest.raises(TypeError, match="must be a mapping"):
        load_local_runtime(path)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
