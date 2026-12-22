# Benchmarks

Reusable measurement suites for Rekursiv systems.

## Hierarchy

Every benchmark follows the same 4-level vocabulary:

```text
benchmarks/
  <repo>/                    # 1. Repo     (sagent, trackinizer, wesearch)
    <topic>/                 # 2. Topic    (holistic benchmark: pruning, long_horizon_memory, ...)
      facts.json             #             consolidated factual manifest (benchmark, categories, panels, acquisition, provenance)
      configs.py             #             executable Configgle composition
      categories/            # 3. Category (optional capability group inside a topic)
        <category>/
          panels/            # 4. Panel    (one research substrate / source dataset)
            <panel>/
```

- **`core/`** holds the domain-neutral contracts shared by every benchmark
  (definitions, acquisition verification, execution, reporting, validation).
- **Large datasets, holdouts, and gold answers** stay outside Git under
  `${REKURSIV_DATA_DIR}` and are referenced via `facts.json` / `acquisition.json`
  + SHA-256 lock files.
- **Treatment comparisons** belong in `evals/`, not in this directory.

Concrete benchmarks live under `evalarium/experimental/benchmarks/` until they
are promoted to the root.

Each topic's `README.md` should include an **At a glance** table summarizing
its panels, split counts (`development`, `validation`, `holdout`), and rough
cost profile.
