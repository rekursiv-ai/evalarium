"""Preflight for pinned native runtime selections.

The native repositories own their behavior. Rekursiv only verifies that the
declared checkout, entrypoint, and required import capabilities are present
before a campaign can launch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import hashlib
import os
import subprocess

from evalarium.experimental.gabriel.campaigns.core.evidence.revisions import git_output


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from evalarium.experimental.gabriel.campaigns.core.config.runtime import (
        NativeRuntimeTarget,
    )


def validate_native_runtime(target: NativeRuntimeTarget) -> None:
    """Fail early when a manifest selects the wrong or incomplete checkout.

    Args:
      target: The pinned checkout and its entrypoints.

    Raises:
      FileNotFoundError: If the checkout or an entrypoint is missing.
      RuntimeError: If git cannot inspect the checkout; it is at another
        revision; it has untracked files outside the allowed prefixes, or
        changes not approved by digest; or a required import fails.
      ValueError: If imports are required without a python entrypoint.

    """
    if not target.repository.is_dir():
        raise FileNotFoundError(
            f"native runtime repository does not exist: {target.repository}",
        )
    try:
        head = git_output(target.repository, "rev-parse", "HEAD").decode().strip()
        untracked = git_output(
            target.repository,
            "ls-files",
            "--others",
            "--exclude-standard",
        ).decode()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"could not inspect {target.owner} runtime: {error}",
        ) from error
    if head != target.revision:
        raise RuntimeError(
            f"{target.owner} revision mismatch: {head} != {target.revision}",
        )
    _check_dirty(target, untracked.splitlines())
    for kind, path in (("executable", target.executable), ("python", target.python)):
        if path is not None and not path.is_file():
            raise FileNotFoundError(f"{target.owner} {kind} does not exist: {path}")
    if target.imports:
        _check_imports(target)


def validate_native_runtimes(targets: Mapping[str, NativeRuntimeTarget]) -> None:
    """Validate every declared native runtime checkout.

    Args:
      targets: Each checkout, by name.

    Raises:
      RuntimeError: Naming the first checkout that fails validation.

    """
    for name, target in targets.items():
        try:
            validate_native_runtime(target)
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(
                f"native runtime {name!r} is invalid: {error}",
            ) from error


def require_capabilities(
    provided: Iterable[str],
    required: Iterable[str],
    *,
    owner: str,
) -> None:
    """Fail when an adapter's declared native requirements are unavailable.

    Capability names are versioned contracts owned by the native repository.
    The exact checkout revision remains the authoritative implementation
    identity; branch names are only explanatory metadata.

    Args:
      provided: The capabilities the runtime declares.
      required: The capabilities the adapter needs.
      owner: The runtime's owner, for the error.

    Raises:
      RuntimeError: Naming each required capability not provided.

    """
    missing = sorted(set(required) - set(provided))
    if missing:
        raise RuntimeError(
            f"{owner} runtime is missing required capabilities: {', '.join(missing)}",
        )


__all__ = [
    "require_capabilities",
    "validate_native_runtime",
    "validate_native_runtimes",
]


def _check_dirty(target: NativeRuntimeTarget, untracked: list[str]) -> None:
    """Allow only untracked files under the allowed prefixes, and approved changes."""
    unexpected = [
        path
        for path in untracked
        if path
        and not any(
            path == prefix.rstrip("/") or path.startswith(prefix)
            for prefix in target.allowed_untracked_prefixes
        )
    ]
    if unexpected:
        # pragma: no mutate[diagnostic-text] start -- Error wording is for people.
        raise RuntimeError(
            f"{target.owner} dirty runtime has untracked files: {', '.join(unexpected)}",
        )
        # pragma: no mutate end
    patch = git_output(target.repository, "diff", "--binary", "HEAD")
    if not patch:
        return
    if not target.allow_dirty:
        raise RuntimeError(f"{target.owner} runtime repository has unapproved changes")
    if not target.approved_dirty_patch_sha256:
        raise RuntimeError(
            f"{target.owner} dirty runtime needs approved_dirty_patch_sha256",
        )
    observed = hashlib.sha256(patch).hexdigest()
    if observed != target.approved_dirty_patch_sha256:
        raise RuntimeError(
            f"{target.owner} dirty patch mismatch: {observed} != "
            f"{target.approved_dirty_patch_sha256}",
        )


def _check_imports(target: NativeRuntimeTarget) -> None:
    """Import the required modules with the runtime's own interpreter."""
    if target.python is None:
        raise ValueError(f"{target.owner} imports require a python entrypoint")
    environment = dict(os.environ)
    source = os.pathsep.join(str(path) for path in target.source_paths)
    if source:
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, (source, environment.get("PYTHONPATH"))),
        )
    try:
        completed = subprocess.run(  # noqa: S603 -- The interpreter is the pinned runtime's own.
            [str(target.python), "-c", "import " + ", ".join(target.imports)],
            # From the checkout, so the caller's folder cannot shadow the
            # declared source paths through ``sys.path[0]``.
            cwd=str(target.repository),
            env=environment,
            check=False,  # pragma: no mutate[truthiness] -- Only falsity matters.
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise RuntimeError(
            f"{target.owner} runtime capability check failed: {error}",
        ) from error
    if completed.returncode:
        raise RuntimeError(
            f"{target.owner} runtime capability check failed: "
            f"{completed.stderr.strip()}",
        )
