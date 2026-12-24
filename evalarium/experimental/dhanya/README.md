# Local Evaluation Core (`evalarium.experimental.dhanya`)

Local, zero-cloud task orchestration, isolated post-run verification, and typed
`Treekle` trial receipts built directly on top of
`evalarium.experimental.community.campaign.Campaign`, `configgle`, and `treekle`.

## Modules

- `models.py` — `TrialResult`, `Score`, `ScoreReason`, `TrialStatus`, `Validity`,
  SHA-256 prompt/skill digests, and atomic JSONL receipt helpers.
- `runtime.py` — Local implementations of `community.types`: `LocalEnvironment`
  (offline sandbox + `SubprocessShell`), `ResourceBudget`, `MessageBus`, and
  `CommandAgent` / `render_agent_prompt` for plugging in any CLI agent
  (`sagent`, `claude`, `codex`, `gemini`).
- `contracts.py` — `WorkspaceSetup` (`DirectorySetup`) and isolated `Verifier`
  implementations (`CommandVerifier` with hidden-test staging and positive test
  execution checks, `FileArtifactVerifier`, `CompositeVerifier`, and
  vendor-neutral `RubricJudgeVerifier` / `JudgeBackend`).
- `trial.py` — `TaskSpec` and `TrialRunner` orchestrating
  `setup -> Campaign -> isolated Verifier` while separating candidate failures
  from infrastructure/verifier errors.
- `stats.py` — Unbiased `pass_at_k`, reliability `pass_pow_k`, and deterministic
  `cluster_bootstrap_ci` / `paired_cluster_diff` intervals.
- `matrix.py` — `TreatmentSpec` (`Configgle` override/skill/prompt arms),
  resumable JSONL checkpointing (`load_trial_receipts`), parallel `MatrixRunner`
  with infra-error circuit breaking, paired A/B `MatrixReport` summaries, and
  `format_matrix_markdown`.
- `replay.py` — Session loaders for `Sagent`/`KnowOp` `.jsonl` and `Trackinizer`
  `.json` exports, `session_to_task_spec`, and non-destructive `regrade_workspace`
  / `regrade_trial_result`.
- `auditing.py` — Weighted hierarchical `RubricTreeVerifier` / `RubricNode` with
  hard gates, `WorkspaceDiffVerifier` (scope/anti-tamper diff auditor),
  `TrajectoryVerifier` (tool-budget/loop/evidence transcript auditor), and
  `calibrate_judge` (agreement, precision/recall/F1, and Cohen's Kappa).
- `optimizer.py` — Closed-loop train/val reflective `SkillOptimizer` with
  vendor-neutral `CommandProposalBackend`, rejected-edit memory, SHA-256
  lineage, strict held-out validation promotion gates, and
  `compute_pareto_frontier`.
