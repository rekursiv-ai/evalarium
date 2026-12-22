# Campaigns

Reusable mechanics for bounded autonomous research campaigns.

## Layout

```text
campaigns/
  core/                    # Shared foundation (zero imports from experimental/)
    config/                # Configgle specs (runtime, campaign, local)
    runtime/               # ExecutionPlan runners, CLI launch, preflight
    adapters/              # Thin bridges to KnowOp, PriML, Sagent, and Trackinizer
    evidence/              # RunReceipt (treekle), artifact references, inputs, hashes
    prompts/               # Shared prompt blocks and base profiles
```

Concrete campaigns live under `evalarium/experimental/campaigns/` until they
are promoted to the root.

## Design rule

- **Knobs you compose or A/B test** → Python `configgle.Fig` factories under `config/`.
- **Frozen facts and recorded outcomes** → JSON loaded safely with `treekle.from_plain(..., allow_imports=False)` (no `PyYAML`).
- **Execution mechanics** → plain Python under `runtime/` and `adapters/`.
- **Treatment comparisons** belong in `evals/`, not in this directory.

## Quick checks

```bash
python -m evalarium.experimental.gabriel.validation
pytest evalarium/experimental/gabriel/campaigns/core
```
