"""Configgle definitions for evaluations."""

from evalarium.experimental.gabriel.evals.core.definition.evaluation import Evaluation
from evalarium.experimental.gabriel.evals.core.execution.contracts import (
    Collector,
    Executor,
)


__all__ = ["Collector", "Evaluation", "Executor"]
