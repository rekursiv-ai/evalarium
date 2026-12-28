"""Domain-neutral evaluation composition and execution contracts."""

from evalarium.experimental.gabriel.evals.core.definition import Evaluation
from evalarium.experimental.gabriel.evals.core.evidence import (
    CandidateManifest,
    EvaluationExecution,
    EvaluationRun,
    aggregate_status,
)
from evalarium.experimental.gabriel.evals.core.execution.benchmark import (
    BenchmarkRunExecutor,
)
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    Collector,
    Executor,
    PreparedRun,
)
from evalarium.experimental.gabriel.evals.core.reporting import (
    EvaluationComparison,
    build_comparison,
)


__all__ = [
    "BenchmarkRunExecutor",
    "CandidateManifest",
    "Collector",
    "Evaluation",
    "EvaluationComparison",
    "EvaluationExecution",
    "EvaluationRun",
    "Executor",
    "PreparedRun",
    "aggregate_status",
    "build_comparison",
]
