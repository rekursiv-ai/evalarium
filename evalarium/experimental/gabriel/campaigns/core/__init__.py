"""Reusable mechanics for bounded Rekursiv research campaigns."""

from evalarium.experimental.gabriel.campaigns.core.adapters.knowop import (
    KnowOpRunResult,
    KnowOpRunSpec,
    run_knowop,
    validate_knowop_connection,
)
from evalarium.experimental.gabriel.campaigns.core.adapters.priml import (
    NativeExperimentRef,
    NativeRunArtifacts,
    build_native_command,
    validate_native_factory,
)
from evalarium.experimental.gabriel.campaigns.core.adapters.sagent import tool_args
from evalarium.experimental.gabriel.campaigns.core.adapters.trackinizer import (
    TrackinizerLifecycleAdapter,
    inspect_trackinizer_target,
    probe_trackinizer_server,
)
from evalarium.experimental.gabriel.campaigns.core.config import (
    Campaign,
    ExecutionBudget,
    KnowOpRuntime,
    LocalRuntimeData,
    NativeRuntimeTarget,
    PromptBlock,
    PromptProfile,
    RuntimeBinding,
    SagentSettings,
    TrackinizerTarget,
    load_local_runtime,
)
from evalarium.experimental.gabriel.campaigns.core.evidence import (
    InputRef,
    InputResolver,
    RunReceipt,
    git_revision,
    git_state,
    load_receipts,
    merge_receipts,
    resolve_input,
    verify_input,
    verify_inputs,
    write_manifest,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.execution import (
    NativeRunOptions,
    run_native,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.executors import (
    KnowOpNativeExecutor,
    PriMLNativeExecutor,
    build_trackinizer_lifecycle,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.native_runtime import (
    validate_native_runtime,
    validate_native_runtimes,
)
from evalarium.experimental.gabriel.campaigns.core.runtime.results import (
    ExecutionResult,
    normalize_execution_result,
)


__all__ = [
    "Campaign",
    "ExecutionBudget",
    "ExecutionResult",
    "InputRef",
    "InputResolver",
    "KnowOpNativeExecutor",
    "KnowOpRunResult",
    "KnowOpRunSpec",
    "KnowOpRuntime",
    "LocalRuntimeData",
    "NativeExperimentRef",
    "NativeRunArtifacts",
    "NativeRunOptions",
    "NativeRuntimeTarget",
    "PriMLNativeExecutor",
    "PromptBlock",
    "PromptProfile",
    "RunReceipt",
    "RuntimeBinding",
    "SagentSettings",
    "TrackinizerLifecycleAdapter",
    "TrackinizerTarget",
    "build_native_command",
    "build_trackinizer_lifecycle",
    "git_revision",
    "git_state",
    "inspect_trackinizer_target",
    "load_local_runtime",
    "load_receipts",
    "merge_receipts",
    "normalize_execution_result",
    "probe_trackinizer_server",
    "resolve_input",
    "run_knowop",
    "run_native",
    "tool_args",
    "validate_knowop_connection",
    "validate_native_factory",
    "validate_native_runtime",
    "validate_native_runtimes",
    "verify_input",
    "verify_inputs",
    "write_manifest",
]
