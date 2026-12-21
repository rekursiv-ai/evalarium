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


if TYPE_CHECKING:
    from evalarium.campaigns.core.config.runtime import NativeRuntimeTarget


def validate_native_runtime(target: NativeRuntimeTarget) -> None:
    """Fail early when a manifest selects the wrong or incomplete checkout."""
    if not target.repository.is_dir():
        raise FileNotFoundError(
            f"native runtime repository does not exist: {target.repository}",
        )
    try:
        head = subprocess.check_output(  # noqa: S603 -- fixed git argv
            ["git", "-C", str(target.repository), "rev-parse", "HEAD"],  # noqa: S607 -- standard git on PATH text=True
        ).strip()
        dirty = subprocess.check_output(  # noqa: S603 -- fixed git argv
            ["git", "-C", str(target.repository), "status", "--porcelain"],  # noqa: S607 -- standard git on PATH text=True
        ).strip()
        untracked = subprocess.check_output(  # noqa: S603 -- fixed git argv
            [  # noqa: S607 -- standard git on PATH
                "git",
                "-C",
                str(target.repository),
                "ls-files",
                "--others",
                "--exclude-standard",
            ],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"could not inspect {target.owner} runtime: {error}",
        ) from error
    if head != target.revision:
        raise RuntimeError(
            f"{target.owner} revision mismatch: {head} != {target.revision}",
        )
    if dirty:
        untracked_paths = tuple(path for path in untracked.splitlines() if path)
        unexpected = tuple(
            path
            for path in untracked_paths
            if not any(
                path == prefix.rstrip("/") or path.startswith(prefix)
                for prefix in target.allowed_untracked_prefixes
            )
        )
        if unexpected:
            raise RuntimeError(
                f"{target.owner} dirty runtime has untracked files: {', '.join(unexpected)}",
            )
        patch = subprocess.check_output(  # noqa: S603 -- fixed git argv
            ["git", "-C", str(target.repository), "diff", "--binary", "HEAD"],  # noqa: S607 -- standard git on PATH
        )
        if patch and not target.allow_dirty:
            raise RuntimeError(
                f"{target.owner} runtime repository has unapproved changes",
            )
        if patch:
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
    if target.executable is not None and not target.executable.is_file():
        raise FileNotFoundError(
            f"{target.owner} executable does not exist: {target.executable}",
        )
    if target.python is not None and not target.python.is_file():
        raise FileNotFoundError(
            f"{target.owner} python does not exist: {target.python}",
        )
    if not target.imports:
        return
    if target.python is None:
        raise ValueError(f"{target.owner} imports require a python entrypoint")
    code = "import " + ", ".join(target.imports)
    environment = dict(os.environ)
    source = os.pathsep.join(str(path) for path in target.source_paths)
    if source:
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, (source, environment.get("PYTHONPATH", ""))),
        )
    try:
        subprocess.run(  # noqa: S603 -- validated native interpreter
            [str(target.python), "-c", code],
            # Do not let the caller's current checkout win over the manifest's
            # declared source paths via Python's implicit ``sys.path[0]``.
            # Otherwise a campaign launched from another Trackinizer
            # worktree can silently validate the wrong native package.
            cwd=str(target.repository),
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        detail = (
            error.stderr.strip()
            if isinstance(error, subprocess.CalledProcessError)
            else str(error)
        )
        raise RuntimeError(
            f"{target.owner} runtime capability check failed: {detail}",
        ) from error


def validate_native_runtimes(targets: dict[str, NativeRuntimeTarget]) -> None:
    """Validate every declared native runtime checkout."""
    for name, target in targets.items():
        try:
            validate_native_runtime(target)
        except Exception as error:
            raise RuntimeError(
                f"native runtime {name!r} is invalid: {error}",
            ) from error


def require_capabilities(
    provided: tuple[str, ...] | list[str] | set[str],
    required: tuple[str, ...] | list[str] | set[str],
    *,
    owner: str,
) -> None:
    """Fail when an adapter's declared native requirements are unavailable.

    Capability names are versioned contracts owned by the native repository.
    The exact checkout revision remains the authoritative implementation
    identity; branch names are only explanatory metadata.
    """
    missing = sorted(set(required) - set(provided))
    """Verify that ``declared`` includes every capability in ``required``."""
    if missing:
        raise RuntimeError(
            f"{owner} runtime is missing required capabilities: {', '.join(missing)}",
        )


__all__ = [
    "require_capabilities",
    "validate_native_runtime",
    "validate_native_runtimes",
]
