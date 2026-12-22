# Benchmark core

`benchmarks.core` contains the domain-neutral building blocks shared by every
benchmark family. It owns benchmark definitions, panel and case manifests,
provenance, acquisition verification, execution contracts, normalized results,
reports, and benchmark validation.

It must not import campaign runtimes or a concrete benchmark family. Campaigns
and evals may compose benchmark definitions, while WeSearch, Sagent, and
Trackinizer benchmark packages depend on this package for their common
contracts.

Large datasets, indexes, traces, and run outputs remain outside Git. Core only
declares and verifies them; it never downloads data implicitly.

## Benchmark definition boundaries

At the package level, the canonical ownership path is:

```text
benchmarks/<repo>/<topic>/
└── categories/<category>/
    └── panels/<panel>/
```

`repo` is the Rekursiv system being measured (for example, `wesearch`,
`sagent`, or `trackinizer`). `topic` is the holistic measurement program.
Every active benchmark definition declares both identities.

The executable/composable version of this hierarchy is defined by
`evalarium.experimental.gabriel.benchmarks.core.config`: `RepoSpec.Config` composes `TopicSpec.Config`, which
composes `CategorySpec.Config`, which composes `PanelSpec.Config`. The JSON
manifests (`facts.json`) beside those configs remain factual data, not a second executable
configuration system.

Benchmark packages use the following ownership hierarchy:

```text
Benchmark
└── Category
    └── Panel
        ├── substrate references
        ├── case and split manifests
        ├── panel recipe
        ├── runner/evaluator references
        └── provenance references
```

`PanelDefinition` describes a measurement surface; it does not own or
reimplement the native runner. `SubstrateReference` identifies the source
material, while `PanelRecipe` describes transformations or explicit
augmentations applied to that material. `ProvenanceEntry` records source,
derivation, synthetic, controlled, and generated lineage.

`PanelDefinition.cases` contains executable cases when they are already
materialized. A benchmark may instead declare `case_manifests`; in that case a
Configgle-injected `BenchmarkCaseProvider` materializes cases lazily from the
owning benchmark's data source at run time. Core never assumes that a large
dataset is embedded in the definition.

`PanelSpec` may also inject the panel executor and evaluator. The evaluation
bridge discovers those bindings from the Configgle topic composition and uses
the explicit evaluation-level bindings only as overrides. Benchmark packages
therefore own their native adapters without requiring every eval to duplicate
the adapter registry.

Adapters may be case-level (`execute`/`evaluate`) or panel-batch-level
(`execute_panel`/`evaluate_panel`). The batch form is intentional: native
benchmarks that share a process, index, server, stateful memory, or evaluator
lifecycle can remain one native program. The core runner normalizes their
case-level results without forcing them into a fabricated per-case interface.

Categories group panels by capability. They are not themselves source
substrates. A holistic benchmark composes categories and suites select panels;
shared runner and evaluator code remains in the owning category or native
repository.

Active benchmark definitions should use `provenance_manifest` and panel/case
provenance references. Large source assets remain external to the repository;
the definition records their URI, revision, digest, acquisition status, and
transformation history.

## Reusable building blocks

In addition to definitions, provenance, cache verification, and validation,
`benchmarks.core` provides domain-neutral modules shared across benchmark
families:

- `definitions/splits.py` — deterministic hash-based unit selection
  (`selection_key`, `sort_units_deterministically`, `allocate_suites`) and
  protected-suite guards (`ensure_suite_allowed`).
- `execution/stateful.py` — stateful lifecycle contract
  (`StatefulMemoryBackend`: `reset`, `ingest`, `maintenance`, `checkpoint`,
  `query`) and evaluator-only gold separation (`TreatmentInput`,
  `EvaluatorGold`, `IsolatedCasePair`, `assert_no_forbidden_keys`).
- `execution/predictions.py` — immutable raw prediction persistence and
  versioned re-scoring (`RawPredictionRecord`, `write_raw_predictions`,
  `load_raw_predictions`, `rescore_predictions`).
- `execution/resources.py` — standardized resource phases (`ingest`,
  `maintenance`, `retrieve`, `answer`, `judge`, `storage_bytes`).
- `reporting/stats.py` — cluster bootstrap confidence intervals and paired
  cluster diffs (`cluster_bootstrap_ci`, `paired_cluster_diff`).
- `reporting/summary.py` — read-only markdown/JSON operator summary generator
  (`summarize_benchmark`, `python -m evalarium.experimental.gabriel.benchmarks.core.reporting <facts.json>`).

## Standard benchmark README / operator-guide sections

Every benchmark family's `README.md` should cover:

1. What the benchmark measures (and what it deliberately excludes).
2. Categories, panels, and active vs. expansion vs. deferred status.
3. Storage breakdown (source data, expanded assets, model weights, generated
   treatment state) and why disk size is not a scientific weight.
4. Workload scale, suite sizes, and protected-suite rules.
5. Cost tiers, acquisition policy (`implicit_download: false`), and exact
   local cache layout.
6. Gold isolation, treatment ladder (`evals/`), and standardized resource phases.
7. Native metrics (no forced cross-panel average), licenses, known gaps, and an
   operator checklist.
