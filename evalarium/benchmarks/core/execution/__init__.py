"""Generic benchmark execution contracts and orchestration."""

from evalarium.benchmarks.core.execution.contracts import (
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
from evalarium.benchmarks.core.execution.predictions import (
    RawPredictionRecord,
    load_raw_predictions,
    rescore_predictions,
    write_raw_predictions,
)
from evalarium.benchmarks.core.execution.providers import ManifestCaseProvider
from evalarium.benchmarks.core.execution.resources import (
    RESOURCE_PHASE_NAMES,
    PhaseCost,
    ResourcePhases,
)
from evalarium.benchmarks.core.execution.runner import BenchmarkRun, run_benchmark
from evalarium.benchmarks.core.execution.stateful import (
    EvaluatorGold,
    IsolatedCasePair,
    StatefulMemoryBackend,
    StatefulQueryResponse,
    TreatmentInput,
    assert_no_forbidden_keys,
)
from evalarium.benchmarks.core.execution.unavailable import (
    UnavailablePanelEvaluator,
    UnavailablePanelExecutor,
)
from evalarium.benchmarks.core.reporting.reports import (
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
