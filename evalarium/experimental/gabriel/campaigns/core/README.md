# Campaign core

`evalarium.experimental.gabriel.campaigns.core` is the shared, domain-neutral engine that loads
`configgle`-backed campaigns and connects them to native Rekursiv tools
(PriML, Sagent, KnowOp, Trackinizer), and produces standardized run receipts
and reports.

Concrete campaigns live in [`../../experimental/campaigns/`](../../experimental/campaigns/).
Comparison protocols live in [`../../experimental/evals/`](../../experimental/evals/).
Native implementations stay in their owning repositories.

The neutral evaluation composition boundary lives in
[`../../evals/core/`](../../evals/core/). Campaign core owns campaign mechanics
and native adapters; it does not own benchmark or evaluation composition.

## Subpackages

| Package | Responsibility |
| --- | --- |
| [`config/`](config/) | Typed `configgle.Fig` configs for campaigns, prompts, local runtimes, and native runtime bindings. |
| [`runtime/`](runtime/) | Execution engine (`executors.py`), CLI launcher (`launch.py`), and `ExecutionResult`. |
| [`adapters/`](adapters/README.md) | Thin bridges to PriML, Sagent, KnowOp, and Trackinizer. |
| [`evidence/`](evidence/) | Run receipts, references, artifact hashing, input verification, and git revision capture. |

Top-level CLI modules:
- `python -m evalarium.experimental.gabriel.validation`
- `python -m evalarium.experimental.gabriel.campaigns.core.runtime`

## How a run flows

```text
campaign.py + experiments.py
  → config/ defines typed configgle factories
  → config/local.py binds runtime.local.json overrides
  → runtime/executors.py resolves budget, prompts, and target lifecycle
  → native executor runs the workload and returns ExecutionResult
  → optional eval-owned ResultCollector extracts metrics
  → evidence/ writes RunReceipt; evals.core.reporting compares treatment receipts
```

## Quick checks

```bash
python -m evalarium.experimental.gabriel.validation
```
