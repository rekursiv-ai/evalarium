"""Campaign execution helpers."""

from evalarium.campaigns.core.runtime.capabilities import (
    TargetArtifactCollection,
    TargetEndpoint,
    TargetExecutionContext,
    TargetIdentity,
    TargetInspection,
    TargetPreflight,
    TargetPreparation,
    TargetRestoration,
)
from evalarium.campaigns.core.runtime.execution import NativeRunOptions, run_native
from evalarium.campaigns.core.runtime.lifecycle import run_target_phases
from evalarium.campaigns.core.runtime.results import (
    ExecutionResult,
    normalize_execution_result,
)


__all__ = [
    "ExecutionResult",
    "NativeRunOptions",
    "TargetArtifactCollection",
    "TargetEndpoint",
    "TargetExecutionContext",
    "TargetIdentity",
    "TargetInspection",
    "TargetPreflight",
    "TargetPreparation",
    "TargetRestoration",
    "normalize_execution_result",
    "run_native",
    "run_target_phases",
]
