# Statistical Receipt Comparison (`evalarium.experimental.dhanya`)

Lightweight post-run statistical comparison built directly on top of
`evalarium.experimental.gabriel.evals.core.evidence.receipts.RunReceipt`
(`load_receipts`).

## What is in `stats.py`

- `pass_at_k`, `pass_pow_k`: unbiased `pass@k` and consistency `pass^k` estimators.
- `cluster_bootstrap_ci`, `paired_cluster_diff`: deterministic percentile bootstrap
  confidence intervals and paired deltas across shared clusters.
- `compare_receipts`, `main`: reads baseline and treatment `RunReceipt` folders
  via `load_receipts()` (plus per-case scores from `benchmark_report` files when
  present, or pairing across `eval_id` / `campaign_id` / repetitions otherwise) and
  reports completion/failure rates, mean CIs, paired diffs, and `pass@k` / `pass^k`.

## CLI Usage

```bash
uv run python -m evalarium.experimental.dhanya \
    runs/baseline runs/treatment \
    --metric "bench:panel.accuracy" \
    --k 1 --k 3
```
