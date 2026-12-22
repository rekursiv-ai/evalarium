"""Campaign execution helpers."""

from evalarium.experimental.gabriel.campaigns.core.runtime.capabilities import (
    TargetArtifactCollection,
    TargetEndpoint,
    TargetExecutionContext,
    TargetIdentity,
    TargetInspection,
    TargetPreflight,
    TargetPreparation,
    TargetRestoration,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.execution import (
    NativeRunOptions,
    run_native,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.lifecycle import (
    run_target_phases,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.results import (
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
