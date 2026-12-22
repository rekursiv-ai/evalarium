# Adapters

Thin translation boundaries between `evalarium.experimental.gabriel.campaigns.core` and the native
Rekursiv repositories. Native implementations remain in their owning repos.

| Module | Owns |
| --- | --- |
| `priml.py` | PriML factory validation and CLI command construction |
| `sagent.py` | Sagent CLI argument helpers (`tool_args`) |
| `knowop.py` | KnowOp session submission, connection checks, and result parsing |
| `knowop_gpu_preflight.py` | KnowOp GPU host preflight checks before spending budget |
| `trackinizer.py` | `TrackinizerTarget` validation, probing, and `TrackinizerLifecycleAdapter` |
| `trackinizer_deployment.py` | Local Trackinizer server startup/shutdown lifecycle |
