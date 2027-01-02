---
name: evalarium
description: ALWAYS invoke this skill when creating an Evalarium treatment, editing experiments.py, launching or comparing Evalarium configs, reading a RunReceipt, or recording an Evalarium result in Trackinizer. Do not invent an Evalarium experiment procedure -- invoke first.
---

# evalarium — autonomous experiment workflow

This is the single Evalarium skill for the swarm that creates, runs, compares,
and records an A/B experiment. Read the repository READMEs for architecture;
use this skill for the operational procedure.

Native repository procedures remain in their owning skills. Invoke `configgle`
for Config mechanics, `priml` for PriML workloads, KnowOp skills for launch
and jobs, and `trax-*` skills for Trackinizer records.

## 1. Evalarium model

- A **campaign** is a reusable autonomous procedure: prompts, inputs, and
  optional campaign skills.
- A **benchmark** is a reusable measurement procedure: facts, panels, cases,
  executors, evaluators, and scoring.
- An **evaluation** is one complete `Evaluation.Config`. It composes named
  campaigns and/or benchmarks and contains the settings needed to execute that
  experiment.
- An **A/B comparison** is multiple complete evaluation configs. It is not a
  treatment list inside one config and it is not a tuple-returning factory in
  `experiments.py`.

Evalarium owns composition, execution orchestration, collectors, local
receipts, and comparison. KnowOp launches the session, Sagent performs agent
work, PriML owns native ML workloads, and Trackinizer owns durable scientific
records.

### Building-block rule

Every live implementation must use the existing Evalarium building blocks:
Configgle declarations, `Evaluation.Config`, `Benchmark.Config`,
`Panel.Config`, case providers, panel executors/evaluators, and the shared
runtime/deployment adapters. Do not create a parallel mock, synthetic
executor, or standalone driver as the production experiment path.

A panel-specific bridge or worker may adapt the real upstream substrate, but
the catalog must invoke it through the panel executor contract. A direct
driver command is not an Evalarium experiment entrypoint. If a workload has
no Configgle-bound benchmark and no evaluation factory, stop and add that
composition first; do not bypass it to obtain a run.

## 2. Author `experiments.py`

Open the catalog's `experiments.py` and understand the existing `baseline()`
before editing it. A factory returns an editable `Evaluation.Config`; it must
not call `.make()`, launch anything, or write a receipt.

### Baseline and treatment

Use the smallest shape that describes the actual study:

```python
def baseline() -> Evaluation.Config:
    """Complete reference configuration."""
    evaluation = Evaluation.Config()
    # Compose the complete baseline.
    return evaluation


def treatment() -> Evaluation.Config:
    """Fork baseline with one controlled change."""
    evaluation = baseline()
    evaluation.name = "catalog.treatment"
    # Change only the intended factor.
    return evaluation
```

Rules:

- Every public factory returns one complete `Evaluation.Config`.
- The baseline contains the full reference configuration.
- A treatment calls the baseline and changes only the experimental factor.
- Preserve all controls, inputs, prompts, budgets, models, and collectors that
  are not part of the treatment.
- A treatment is not required when the experiment is genuinely baseline-only;
  do not invent one.
- Use a domain-specific treatment name when that communicates the factor
  better than the word `treatment`.
- A smoke factory is separate, explicitly unscored, and never part of the
  scientific comparison.

### Factory contents

`experiments.py` is only the catalog of runnable evaluation configurations.
Do not add:

- `protocol()` or other tuple-returning comparison helpers;
- runners, result aggregation, or receipt-writing code;
- generic `_make_eval(...)` helpers that hide experiment lineage;
- unrelated convenience abstractions.

Do not import or invoke a panel's private driver directly from a swarm run.
The factory must compose the real benchmark and let the standard executor
launch its panel implementation.

Put shared mechanics in the appropriate core package only when they are real
reusable behavior. Keep the baseline and treatment differences visible in the
factory bodies.

Use this order in a factory:

1. Create the `Evaluation.Config`.
2. Set its explicit identity and compose campaigns or benchmarks.
3. Add per-entry settings under `campaign_settings` or `benchmark_settings` as needed.
4. Bind `runtime = settings.runtime` and configure the component’s backend or collector.
5. Configure prompts, inputs, skills, and session paths.
6. Return the config.

Use the same key for the catalog entry and its settings. For an attached
Oscillator campaign, the settings can be authored like this.

```python
settings = evaluation.campaign_settings["oscillator"] = ComponentSettings()
runtime = settings.runtime
trackinizer = runtime.trackinizer
trackinizer.graph = TrackinizerGraph.Config()
trackinizer.graph.name = "baseline"
trackinizer.final_export = True
trackinizer.deployment.start_server = True
```

Do not create separate `graph` or `deployment` aliases that hide ownership.
Aliases are local Python names; they do not add Configgle fields.

Keep `Trackinizer` settings under `runtime.trackinizer`, KnowOp settings under
`runtime.knowop`, and Sagent settings under `runtime.sagent`.

### Identity and documentation

- Keep a stable explicit `evaluation.name` when direct comparisons or receipt
  identities require it, using `<catalog>.<factory>`.
- Put the human research contract in the factory docstring.
- Do not assign `evaluation.doc`; the launcher copies the function docstring
  when `doc` is blank.
- A derived factory docstring should identify its parent and list the changed
  fields. Do not invent hypotheses, references, or results.
- Use ordinary comments only for non-obvious implementation boundaries.

## 3. Inspect before running

Use the Evalarium CLI with a dotted factory path:

```bash
uv run python -m evalarium.experimental.gabriel.evals.core.execution \
  evalarium.experimental.gabriel.evals.catalog.<catalog>.experiments.baseline \
  --print-only
```

`--print-only` shows the finalized config. Use `--diff-with` to inspect a
baseline/treatment field diff. Do not hide a treatment change in an override;
if it is scientifically meaningful, put it in a named factory so the config
is reproducible and reviewable.

Machine-local paths belong in a gitignored `runtime.local.json`, passed with
`--local-runtime`. Do not bake host paths, secrets, or operator-specific URLs
into a catalog factory.

## 4. Run the A/B

Run each complete config as an independent evaluation. Do not share session
history, output directories, Trackinizer state, or candidate handoffs unless
the experiment explicitly defines that dependency.

The CLI launches one factory:

```bash
uv run python -m evalarium.experimental.gabriel.evals.core.execution \
  evalarium.experimental.gabriel.evals.catalog.<catalog>.experiments.baseline \
  --output-dir /opt/scratch/runs/baseline
```

For a paired Python run, pass factories directly to `EvaluationRunner`; do not
create a `protocol()` function:

```python
from evalarium.experimental.gabriel.evals.core.execution.batch import (
    EvaluationRunner,
)

run = EvaluationRunner.run(
    (baseline(), treatment()),
    run_id_prefix="catalog-ab",
    output_dir=output_dir,
    local_runtimes=(baseline_local, treatment_local),
)
```

Each config receives its own run and receipt. `EvaluationRunner` only
sequences complete configs and repetitions; it does not synthesize arms.

## 5. Read and compare receipts

Treat every outcome as evidence, including failed or incomplete runs. Do not
invent metrics when collection failed.

Inspect at least:

- `status` and `failure_reason`;
- evaluation, campaign, and run identities;
- native IDs, including the KnowOp/Sagent session;
- declared artifacts and benchmark reports;
- measured `metrics` and their conditions/denominators;
- config, prompt, and skill provenance digests;
- native revisions and input digests.

Comparison is offline and explicit. Choose the metric, direction, and required
complete arms. Equal scores do not imply a winner without a stated rule.

## 6. Record the scientific result

The same swarm that creates and runs the treatment records the result. Evalarium
Python writes a local `RunReceipt`; it does not automatically create the
durable scientific record in Trackinizer.

Use `trax` and the relevant specialized skills. At minimum:

1. Create or identify the Trackinizer `Issue` containing the research question.
2. Create one Trackinizer `Experiment` for each evaluation arm/run, including
   failed or invalid runs.
3. Link each experiment to the issue with the appropriate provenance edge.
4. Record the resolved config identity, exact metrics, conditions,
   denominators, artifacts, native IDs, and full source revisions.
5. Link real `CodeChange`, `AgentSession`, `WebSearch`, `WebResult`, and
   `Paper` records when they exist.
6. Update the same experiment in place from `active` to `complete`, `invalid`,
   or `abandoned`; do not create a second result row for the same run.
7. Create a `Belief` only when the completed evidence supports a claim, with
   judgement, confidence, and the proper `proves`/`favors` edges.

Failed and negative runs remain part of the scientific history. Do not copy the
entire local receipt or Trackinizer graph into another record. Preserve the
receipt as Evalarium's local launch, measurement, and comparison envelope.

## 7. Native skill ownership

Do not duplicate native procedures in this skill:

- `configgle` owns Config mechanics, finalization, overrides, and diffs;
- `priml` owns PriML workloads and native experiment chains;
- `knowop-run`, `knowop-job`, and `knowop-connect` own KnowOp execution;
- `trax` and `trax-*` own Trackinizer grammar and record authoring.

Read and invoke those skills when the task reaches their boundary.
