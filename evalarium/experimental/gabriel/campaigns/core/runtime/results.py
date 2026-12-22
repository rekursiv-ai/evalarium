"""Generic native execution results and receipt finalization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from treekle import PlainTree, from_plain

from evalarium.experimental.gabriel.benchmarks.core.execution.contracts import Record
from evalarium.experimental.gabriel.campaigns.core.evidence.receipts import RunReceipt


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionResult:
    """Native outcome before the shared pipeline adds execution provenance.

    This object has no scientific meaning. Metrics are opaque values supplied
    by the owning eval or native adapter.
    """

    status: str
    artifacts: Record = field(default_factory=dict[str, PlainTree])
    native_ids: Mapping[str, str] = field(default_factory=dict[str, str])
    metrics: Record = field(default_factory=dict[str, PlainTree])
    diagnostics: Record = field(default_factory=dict[str, PlainTree])
    failure_reason: str | None = None
    native_revisions: Mapping[str, str] = field(default_factory=dict[str, str])
    input_digests: Mapping[str, str] = field(default_factory=dict[str, str])
    run_id: str | None = None
    provenance: Record = field(default_factory=dict[str, PlainTree])

    @classmethod
    def from_receipt(cls, receipt: RunReceipt) -> ExecutionResult:
        """Recover the execution a receipt finalized.

        Args:
          receipt: A receipt ``to_receipt`` wrote.

        Returns:
          result: Its execution, diagnostics read back from its provenance.

        """
        return cls(
            status=receipt.status,
            artifacts=receipt.artifacts,
            native_ids=receipt.native_ids,
            metrics=receipt.metrics,
            diagnostics=from_plain(
                receipt.provenance.get("diagnostics"),
                dict[str, PlainTree],
                default={},
            ),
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
        """Finalize this execution outcome into a standard receipt.

        Args:
          campaign_id: The campaign run.
          evaluation_id: The evaluation run.
          treatment: The treatment arm.
          run_id: The run.

        Returns:
          receipt: The receipt; non-empty diagnostics join its provenance.

        """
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
    """Accept either an execution result or a receipt from a native executor.

    Args:
      value: The executor's return value.

    Returns:
      result: The execution result.

    """
    if isinstance(value, RunReceipt):
        return ExecutionResult.from_receipt(value)
    return value


__all__ = ["ExecutionResult", "normalize_execution_result"]
