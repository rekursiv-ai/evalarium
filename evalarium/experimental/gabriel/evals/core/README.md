# Evaluation core

`evals.core` is the neutral layer that wires **campaigns** and **benchmarks**
together into reproducible A/B comparisons. It does not own swarm execution,
benchmark scoring, prompts, or datasets — it declares what changes between arms,
runs each arm independently, and compares their receipts.

## Modules

| Module | What it owns |
| --- | --- |
| [`config/evaluation.py`](config/evaluation.py) | `Evaluation`, `EvalComponent`, `EvaluationProtocolRunner`, `CampaignBenchmarkPipelineExecutor`, and default executor/collector protocols |
| [`config/plan.py`](config/plan.py) | `ExecutionPlan` (the per-run handoff to executors and integrations) and the `SessionEnvBuilder`/`PreflightCheck` hooks that read it |
| [`config/treatments.py`](config/treatments.py) | `TreatmentSpec`, `TreatmentFactor`, and `IntegrationBinding` (what varies per arm) |
| [`config/benchmark.py`](config/benchmark.py) | `BenchmarkRunExecutor` (runs a benchmark via `benchmarks.core.run_benchmark()` and writes a receipt + report) |
| [`evidence.py`](evidence.py) | `CandidateManifest` (typed handoff from campaign output to benchmark input) |
| [`reporting.py`](reporting.py) | `EvaluationComparison`, `build_comparison()`, and `write_comparison()` (offline A/B comparison across treatment receipts) |

## How the pieces fit

- **Benchmark-only run:** `BenchmarkRunExecutor` loads the factual benchmark
  definition, runs `benchmarks.core.run_benchmark()`, and records the normal
  receipt plus a benchmark report artifact.
- **Campaign + benchmark run:** `CampaignBenchmarkPipelineExecutor` runs the
  campaign first, passes its normalized outputs through `CandidateManifest`
  (no raw executor objects or native internals), and emits one receipt with
  namespaced `campaign.*` and `benchmark.*` metrics.
- **One arm per run:** Each invocation executes a single selected treatment;
  `reporting.py` compares receipts across arms afterward.

## How treatments work

- **`overrides`** are typed Configgle `PATH=VALUE` overlays. Each arm is
  resolved from a fresh base config, with base and resolved snapshot hashes
  recorded on `ExecutionPlan`. (`changes` is only a human-readable summary.)
- **`factors`** hold reusable domain A/B variables — runtime code reads them by
  name, and benchmarks receive them under `candidate["treatment_factors"]`.
- **Explicit arm fields** (`target_name`, `prompt_profile`, `sagent`,
  `integrations`) declare what differs between arms. Everything else stays
  controlled unless an override names it.
