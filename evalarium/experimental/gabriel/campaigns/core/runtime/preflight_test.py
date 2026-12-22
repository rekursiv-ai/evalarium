from __future__ import annotations

from pathlib import Path

import re
import tempfile

import pytest

from evalarium.experimental.gabriel.campaigns.core.runtime.preflight import (
    DeploymentPreflightError,
    validate_knowop_topology,
)


_REMOTE = {"knowop_host": "remote", "knowop_remote_cwd": "/workspace/campaign"}


def _validate(
    values: dict[str, str],
    *,
    environment: dict[str, str] | None = None,
    url: str = "",
) -> bool:
    return validate_knowop_topology(
        values=values,
        session_environment=environment or {},
        endpoint_url=url,
    )


def test_current_placement_allows_local_paths_and_loopback() -> None:
    assert not _validate(
        {"cwd": "/does/not/exist"},
        environment={"X": "/home/u/x"},
        url="http://127.0.0.1:1",
    )


def test_an_unknown_placement_is_refused() -> None:
    with pytest.raises(DeploymentPreflightError, match="'current' or 'host'"):
        _validate({"knowop_placement": "cloud"})


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"knowop_placement": "host"}, "requires an explicit host name"),
        ({"knowop_host": "remote"}, "host-side cwd"),
    ],
)
def test_a_remote_session_needs_a_host_and_checkout(
    values: dict[str, str],
    message: str,
) -> None:
    with pytest.raises(DeploymentPreflightError, match=message):
        _validate(values)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_a_remote_session_cannot_reach_loopback(host: str) -> None:
    with pytest.raises(DeploymentPreflightError, match="loopback URL"):
        _validate(_REMOTE, url=f"http://{host}:8765")


@pytest.mark.parametrize(
    "path",
    ["/home/u/c.md", "/mnt/d", str(Path(tempfile.gettempdir()) / "x")],
)
def test_a_remote_session_cannot_use_local_paths(path: str) -> None:
    with pytest.raises(
        DeploymentPreflightError,
        match=f"local-only paths: X={re.escape(path)}",
    ):
        _validate(_REMOTE, environment={"X": path})


def test_declared_scopes_allow_loopback_and_shared_paths() -> None:
    values = {
        **_REMOTE,
        "knowop_filesystem_scope": "shared",
        "knowop_network_scope": "loopback",
    }

    assert _validate(values, environment={"X": "/home/u"}, url="http://127.0.0.1:1")


def test_a_routable_remote_session_passes() -> None:
    assert _validate(_REMOTE, environment={"X": "/srv/x"}, url="http://h.example:1")
    assert _validate(_REMOTE)


if __name__ == "__main__":
    from evalarium.lib.testing.runner import test_main

    test_main(__file__)
