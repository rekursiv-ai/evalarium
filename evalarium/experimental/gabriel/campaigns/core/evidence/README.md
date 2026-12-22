# Evidence

Provenance, integrity, and durable records produced by campaign runs.

| Module | Owns |
| --- | --- |
| `receipts.py` | `RunReceipt` schema, loading, and merging |
| `references.py` | `NativeReference`, `RepositoryReference`, and `FactoryReference` |
| `artifacts.py` | Artifact hashing and manifest helpers |
| `inputs.py` | `InputResolver`, `resolve_input()`, `verify_input()`, `verify_inputs()` |
| `manifests.py` | Evidence manifest writing |
| `revisions.py` | `sha256()`, `git_revision()`, and `git_state()` capture |
