"""Deployment preflight checks shared by native campaign executors.

The campaign layer does not provision KnowOp or Trackinizer.  It does, however,
own the contract that must be true before a native session is created.  In
particular, a remote KnowOp host cannot see the operator's local checkout or a
loopback Trackinizer URL unless the deployment explicitly arranged that.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import tempfile


if TYPE_CHECKING:
    from collections.abc import Mapping


class DeploymentPreflightError(RuntimeError):
    """The selected native deployment cannot run this campaign safely."""


def validate_knowop_topology(
    *,
    values: Mapping[str, str],
    session_environment: Mapping[str, str],
    endpoint_url: str,
) -> bool:
    """Reject remote launches that still point at local-only resources.

    KnowOp owns host placement and file transfer.  Rekursiv therefore does not
    copy a repository or invent a transport here; it fails before a model call
    when the operator has selected a remote host without declaring a host-side
    checkout, or when Sagent would be unable to reach the selected Trackinizer.

    Args:
      values: The runtime bindings: ``knowop_placement``, ``knowop_host``,
        ``knowop_remote_cwd``, ``knowop_network_scope``, and
        ``knowop_filesystem_scope``.
      session_environment: The variables the remote session receives.
      endpoint_url: The Trackinizer URL the session must reach; empty if none.

    Returns:
      remote: Whether the session runs on a KnowOp host rather than here.

    Raises:
      DeploymentPreflightError: If the placement is unknown, or a remote
        session lacks a host or host-side checkout, or relies on a loopback URL
        or local paths its declared scopes do not allow.

    """
    host = values.get("knowop_host") or ""
    remote_cwd = values.get("knowop_remote_cwd") or ""
    placement = values.get("knowop_placement", "host" if host else "current")
    if placement not in {"current", "host"}:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        raise DeploymentPreflightError("KnowOp placement must be 'current' or 'host'")
        # pragma: no mutate end
    if placement == "current":
        return False
    if not host:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        raise DeploymentPreflightError(
            "KnowOp host placement requires an explicit host name",
        )
        # pragma: no mutate end
    if not remote_cwd:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        raise DeploymentPreflightError(
            "remote KnowOp execution requires an explicit host-side cwd; "
            "stage the campaign on the host and set knowop_remote_cwd",
        )
        # pragma: no mutate end
    if (
        endpoint_url
        and urlsplit(endpoint_url).hostname in {"localhost", "127.0.0.1", "::1"}
        and values.get("knowop_network_scope") != "loopback"
    ):
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        raise DeploymentPreflightError(
            "remote KnowOp execution cannot reach the Trackinizer loopback URL "
            f"{endpoint_url!r}; declare network_scope=loopback for a co-located "
            "target or provide a routable URL",
        )
        # pragma: no mutate end
    local_roots = ("/home/", "/mnt/", str(Path(tempfile.gettempdir())) + "/")
    local_paths = [
        f"{name}={value}"
        for name, value in session_environment.items()
        if value.startswith(local_roots)
    ]
    if local_paths and values.get("knowop_filesystem_scope") != "shared":
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        raise DeploymentPreflightError(
            "remote KnowOp session contains local-only paths: "
            + ", ".join(local_paths)
            + "; declare filesystem_scope=shared only when the selected host "
            "really shares this filesystem",
        )
        # pragma: no mutate end
    return True


__all__ = ["DeploymentPreflightError", "validate_knowop_topology"]
