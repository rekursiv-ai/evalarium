"""Domain-neutral evaluation composition and execution contracts."""

from evalarium.evals.core.config import (
    BenchmarkRunExecutor,
    CampaignBenchmarkPipelineExecutor,
    CollectorProtocol,
    EvalComponent,
    Evaluation,
    EvaluationProtocolRunner,
    ExecutionPlan,
    ExecutorProtocol,
    IntegrationBinding,
    NoOpExecutor,
    PassthroughCollector,
    TreatmentFactor,
    TreatmentSpec,
)
from evalarium.evals.core.evidence import CandidateManifest
from evalarium.evals.core.reporting import EvaluationComparison, build_comparison


__all__ = [
    "BenchmarkRunExecutor",
    "CampaignBenchmarkPipelineExecutor",
    "CandidateManifest",
    "CollectorProtocol",
    "EvalComponent",
    "Evaluation",
    "EvaluationComparison",
    "EvaluationProtocolRunner",
    "ExecutionPlan",
    "ExecutorProtocol",
    "IntegrationBinding",
    "NoOpExecutor",
    "PassthroughCollector",
    "TreatmentFactor",
    "TreatmentSpec",
    "build_comparison",
]
