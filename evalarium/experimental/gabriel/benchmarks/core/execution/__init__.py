"""Generic benchmark execution contracts and orchestration."""

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import (
    BenchmarkBatchEvaluator,
    BenchmarkBatchExecutor,
    BenchmarkCaseProvider,
    BenchmarkEvaluator,
    BenchmarkExecutionResult,
    BenchmarkExecutor,
    CaseEvaluationResult,
    PanelEvaluator,
    PanelExecutor,
    ProvenanceRecord,
    Record,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.predictions import (
    RawPredictionRecord,
    load_raw_predictions,
    rescore_predictions,
    write_raw_predictions,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.providers import (
    ManifestCaseProvider,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.resources import (
    RESOURCE_PHASE_NAMES,
    PhaseCost,
    ResourcePhases,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.runner import (
    BenchmarkRun,
    run_benchmark,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.stateful import (
    EvaluatorGold,
    IsolatedCasePair,
    StatefulMemoryBackend,
    StatefulQueryResponse,
    TreatmentInput,
    assert_no_forbidden_keys,
)
from evalarium.experimental.gabriel.benchmarks.core.execution.unavailable import (
    UnavailablePanelEvaluator,
    UnavailablePanelExecutor,
)
from evalarium.experimental.gabriel.benchmarks.core.reporting.reports import (
    BenchmarkReport,
    PanelReport,
    build_benchmark_report,
)


__all__ = [
    "RESOURCE_PHASE_NAMES",
    "BenchmarkBatchEvaluator",
    "BenchmarkBatchExecutor",
    "BenchmarkCaseProvider",
    "BenchmarkEvaluator",
    "BenchmarkExecutionResult",
    "BenchmarkExecutor",
    "BenchmarkReport",
    "BenchmarkRun",
    "CaseEvaluationResult",
    "EvaluatorGold",
    "IsolatedCasePair",
    "ManifestCaseProvider",
    "PanelEvaluator",
    "PanelExecutor",
    "PanelReport",
    "PhaseCost",
    "ProvenanceRecord",
    "RawPredictionRecord",
    "Record",
    "ResourcePhases",
    "StatefulMemoryBackend",
    "StatefulQueryResponse",
    "TreatmentInput",
    "UnavailablePanelEvaluator",
    "UnavailablePanelExecutor",
    "assert_no_forbidden_keys",
    "build_benchmark_report",
    "load_raw_predictions",
    "rescore_predictions",
    "run_benchmark",
    "write_raw_predictions",
]
