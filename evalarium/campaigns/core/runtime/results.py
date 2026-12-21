"""Generic native execution results and receipt finalization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from evalarium.campaigns.core.evidence.receipts import RunReceipt


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Native outcome before the shared pipeline adds execution provenance.

    This object has no scientific meaning. Metrics are opaque values supplied
    by the owning eval or native adapter.
    """

    status: str
    artifacts: Mapping[str, Any] = field(default_factory=dict)
    native_ids: Mapping[str, str] = field(default_factory=dict)
    metrics: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    failure_reason: str | None = None
    native_revisions: Mapping[str, str] = field(default_factory=dict)
    input_digests: Mapping[str, str] = field(default_factory=dict)
    run_id: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_receipt(cls, receipt: RunReceipt) -> ExecutionResult:
        """Build an ExecutionResult from an existing RunReceipt."""
        return cls(
            status=receipt.status,
            artifacts=receipt.artifacts,
            native_ids=receipt.native_ids,
            metrics=receipt.metrics,
            diagnostics=receipt.provenance.get("diagnostics", {}),
            failure_reason=receipt.failure_reason,
            native_revisions=receipt.native_revisions,
            input_digests=receipt.input_digests,
            run_id=receipt.run_id,
            provenance=receipt.provenance,
        )

    def to_receipt(
        self,
        *,
        campaign_id: str,
        evaluation_id: str,
        treatment: str,
        run_id: str,
    ) -> RunReceipt:
        """Finalize this execution outcome into a standard RunReceipt."""
        provenance = dict(self.provenance)
        if self.diagnostics:
            provenance["diagnostics"] = self.diagnostics
        return RunReceipt(
            campaign_id=campaign_id,
            run_id=run_id,
            status=self.status,
            treatment=treatment,
            eval_id=evaluation_id,
            native_revisions=self.native_revisions,
            input_digests=self.input_digests,
            native_ids=self.native_ids,
            artifacts=self.artifacts,
            metrics=self.metrics,
            failure_reason=self.failure_reason,
            provenance=provenance,
        )


def normalize_execution_result(value: ExecutionResult | RunReceipt) -> ExecutionResult:
    """Accept the current receipt API and the new result API."""
    if isinstance(value, ExecutionResult):
        return value
    if isinstance(value, RunReceipt):
        return ExecutionResult.from_receipt(value)
    raise TypeError("native executor must return ExecutionResult or RunReceipt")


__all__ = ["ExecutionResult", "normalize_execution_result"]
