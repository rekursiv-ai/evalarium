# Runtime

The runtime package owns domain-neutral execution primitives for declarative
campaigns. Native integrations and concrete campaign/eval implementations are
owned by their respective packages outside `campaigns/core`.

| Module | Owns |
| --- | --- |
| `launch.py` | Runtime launch orchestration and execution entrypoints |
| `lifecycle.py` | Target lifecycle phases (`preflight`, `prepare`, `restore`, `inspect`, `collect_artifacts`) |
| `capabilities.py` | Optional typed target capability protocols |
| `results.py` | `ExecutionResult`, `ResultCollector`, and receipt normalization |
| `execution.py` | Subprocess execution, timeout cleanup, and stdout log draining |
| `executors.py` | Injected executor interfaces and generic executor dispatch |
| `native_runtime.py` | Pinned native checkout, revision, and import checks |
| `preflight.py` | Generic deployment and runtime topology preflight checks |

Concrete benchmark, campaign, and eval validation belongs to the repository
validation layer. It must not become a dependency of reusable runtime
building blocks.

By default, runs wait for terminal native results. `--submit-only` is an
explicit opt-in for asynchronous submission and is not benchmark evidence.
