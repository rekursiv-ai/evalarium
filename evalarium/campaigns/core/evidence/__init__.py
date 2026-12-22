"""Immutable evidence records, reports, references, and verification helpers."""

from evalarium.campaigns.core.evidence.inputs import (
    InputRef,
    InputResolver,
    resolve_input,
    verify_input,
    verify_inputs,
)
from evalarium.campaigns.core.evidence.manifests import write_manifest
from evalarium.campaigns.core.evidence.receipts import (
    RunReceipt,
    load_receipts,
    merge_receipts,
)
from evalarium.campaigns.core.evidence.references import (
    FactoryReference,
    NativeReference,
    RepositoryReference,
)
from evalarium.campaigns.core.evidence.revisions import (
    GitState,
    git_revision,
    git_state,
)


__all__ = [
    "FactoryReference",
    "GitState",
    "InputRef",
    "InputResolver",
    "NativeReference",
    "RepositoryReference",
    "RunReceipt",
    "git_revision",
    "git_state",
    "load_receipts",
    "merge_receipts",
    "resolve_input",
    "verify_input",
    "verify_inputs",
    "write_manifest",
]
