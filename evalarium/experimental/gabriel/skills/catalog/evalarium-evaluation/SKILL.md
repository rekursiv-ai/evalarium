---
name: evalarium-evaluation
description: ALWAYS invoke this skill when launching, inspecting, repeating, or comparing Evalarium evaluations, reading a RunReceipt, or running an A/B of complete Evaluation.Config factories. Do not invent a launch or comparison procedure -- invoke first.
---

# evalarium-evaluation

Run and compare complete Evalarium evaluations. Read the `evalarium` skill
for what a campaign, benchmark, and evaluation MEAN. This skill covers
launch, receipts, and A/B comparison.

Native launch, jobs, and Trackinizer field rules stay in the KnowOp, PriML,
and Trax skills. What Evalarium work an agent writes to Trackinizer is in
`evalarium-record`.

## 1. One complete config per arm

Each factory returns one `Evaluation.Config`. An A/B pair is two complete
factories.

```python
from evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments import (
    webmainbench,
    wcxb,
)
```

Inspect before launching:

```bash
uv run python -m evalarium.experimental.gabriel.evals.core.execution \
    evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments.webmainbench \
    --print-only

uv run python -m evalarium.experimental.gabriel.evals.core.execution \
    evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments.webmainbench \
    --diff-with evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments.wcxb
```

`--print-only` pretty-prints the finalized config. `--diff-with` compares
two factories by field.

Machine-local paths belong in a gitignored local runtime file, passed
with `--local-runtime`. Each evaluation launch may use a different file.
Do not bake host paths into the evaluation factory.

## 2. Launch

```bash
uv run python -m evalarium.experimental.gabriel.evals.core.execution \
    evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments.wcxb \
    --output-dir /opt/scratch/runs/pilot-out
```

Useful flags:

- `--override PATH=VALUE` — repeatable Configgle override
- `--local-runtime PATH` — operator runtime manifest
- `--output-dir PATH` — where the local receipt is written
- `--run-id ID` — explicit run identifier

The launcher resolves a factory that returns `Evaluation.Config`, applies
overrides, stamps a blank `name` and `doc` from the factory, runs it, and
writes a local receipt.

A campaign evaluation uses KnowOp when `executor` is empty. A Sagent
evaluation without a campaign sets KnowOp. Use the KnowOp skills for
session launch, jobs, and host placement.

## 3. Repeat and sequence

`EvaluationRunner` sequences complete configs and repetitions. It does not
synthesize hidden arms.

```python
from evalarium.experimental.gabriel.evals.core.execution.launch import (
    evaluation_from_factory,
)
from evalarium.experimental.gabriel.evals.core.execution.runner import EvaluationRunner

EvaluationRunner.run(
    (
        evaluation_from_factory(
            "evalarium.experimental.gabriel.evals.catalog."
            "wesearch_example.experiments.webmainbench"
        ),
        evaluation_from_factory(
            "evalarium.experimental.gabriel.evals.catalog."
            "wesearch_example.experiments.wcxb"
        ),
    ),
    output_dir=output_dir,
    repetitions=1,
    local_runtimes=(baseline_local, systemone_local),
)
```

Each cell writes its own receipt. The aggregate record stores orchestration
identity and receipt references.

## 4. Read the receipt

`RunReceipt` is the local control record for one run.

Keep these fields:

- `status` and `failure_reason`
- `eval_id`, `campaign_id`, `run_id`
- `native_ids`, including the KnowOp session
- `artifacts` — declared paths
- `metrics` — measured values used for comparison
- `provenance` — config hashes and prompt/skill digests
- `native_revisions` and `input_digests`

Load a directory of receipts with `load_receipts()`.

A dry run, a missing collector artifact, or a failed native session is a
real outcome. Record it. Do not invent metrics.

## 5. Compare

Comparison is offline and explicit. Choose the metric and its direction.

```python
from evalarium.experimental.gabriel.evals.core.evidence.receipts import load_receipts
from evalarium.experimental.gabriel.evals.core.execution.launch import (
    evaluation_from_factory,
)
from evalarium.experimental.gabriel.evals.core import build_comparison

webmainbench = evaluation_from_factory(
    "evalarium.experimental.gabriel.evals.catalog."
    "wesearch_example.experiments.webmainbench"
)
wcxb = evaluation_from_factory(
    "evalarium.experimental.gabriel.evals.catalog.wesearch_example.experiments.wcxb"
)
receipts = load_receipts(output_dir)
report = build_comparison(
    receipts,
    metric="primary_score",
    higher_is_better=True,
    evaluations=(webmainbench.name, wcxb.name),
    require_all_evaluations=True,
)
```

`build_comparison` aggregates one scalar metric over complete runs. An
evaluation may expose several metrics; the caller names the one this
analysis uses. `evaluations` is the stamped receipt names from launch.

## 6. Scientific record

After each evaluation completes (including benchmark-only runs that never
connect to Trackinizer themselves), invoke `evalarium-record` and record its
`RunReceipt` in Trackinizer the same way you record a PriML `result.json`.
Use the Trax skills for record fields. Evalarium receipts remain the local
source for launch, measurement, and comparison.
