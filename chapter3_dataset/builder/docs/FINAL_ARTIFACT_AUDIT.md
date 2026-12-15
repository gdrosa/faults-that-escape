# Final artifact audit

`scripts/final_artifact_audit.py` is the last, independent completion gate for
the artifact-only phase. It writes only
`results/validation/final_artifact_audit.json` and
`manifests/10_final_artifact_audit.json`.

The auditor first reads only contracts, code, and JSON manifests. It does not
open any Parquet unless all three publication gates already exist, are marked
complete, are mutually SHA-256-bound, and refer to the current assembler,
validator, and analysis implementation. Therefore a run against an unfinished
pipeline reports `blocked` without consuming a partial Parquet.

## Completion checklist

- The frozen union contains exactly 89 scalar metrics: 60 source metrics (35
  function, 12 file, and 13 class), 25 process metrics, one entropy metric,
  and three issue metrics. The repair schema contains all 23 base metrics.
- The assembly preserves 294,351 ledger rows, 289,839 extractable rows,
  283,690 observations, 216,855 clean labelled observations (10,753 residual
  and 206,102 non-residual), and all 4,505 Python predictor rows.
- Current custom-source, project-index, process-history, exact-source entropy,
  and issue-lifecycle proof chains all pass. Only then may the manifests state
  `understand_used=false` and `released_numeric_metrics_used=false`.
- Every final metric/status/provenance map has the exact union keys; values and
  statuses are consistent; Python-only metrics are null/not-applicable outside
  Python; all final dataset keys and cardinalities match the authoritative
  ledgers; no missing value is converted to zero.
- Issue extraction is terminal for all 8,118 canonical issues: 8,034 closed,
  83 open, and one permanently unavailable. Time-to-close, users-to-close,
  and issue developer-experience coverage remain explicit rather than being
  zero-filled.
- The final schema and every coverage group contain the complete metric union.
  All assembly outputs and all characterization/prediction outputs and
  checkpoints retain their declared hashes and row counts.
- The complete analysis contains every configured characterization and
  prediction job, raw and adjusted tests, confidence intervals, exact repair
  views, leakage-safe splits, row predictions, model comparisons, and the
  runtime-budget proof.
- No authoritative descriptor points into quarantined attempts, smoke runs,
  probes, validation benchmarks, the initial incomplete issue run, or the old
  ledger-snippet entropy artifact. These directories may remain as historical
  evidence; they simply cannot feed a final artifact.
- `overleaf/mainmatter/5` is absent and `overleaf/main.tex` does not include it.

## Publication sequence

Run these from the thesis workspace after all upstream metric producers have
finished:

```bash
python material/experiments/full_population_metrics/scripts/assemble_final_datasets.py preflight
python material/experiments/full_population_metrics/scripts/assemble_final_datasets.py assemble
python material/experiments/full_population_metrics/scripts/validate_final_datasets.py preflight
python material/experiments/full_population_metrics/scripts/validate_final_datasets.py validate
python material/experiments/full_population_metrics/scripts/benchmark_full_population_analysis.py
python material/experiments/full_population_metrics/scripts/run_full_population_analysis.py preflight
python material/experiments/full_population_metrics/scripts/run_full_population_analysis.py plan
python material/experiments/full_population_metrics/scripts/run_full_population_analysis.py characterize --workers 4
python material/experiments/full_population_metrics/scripts/run_full_population_analysis.py predict --workers 4
python material/experiments/full_population_metrics/scripts/run_full_population_analysis.py finalize
```

Then run the independent final audit:

```bash
python material/experiments/full_population_metrics/scripts/final_artifact_audit.py
```

Exit code 0 means the artifact phase is complete. Exit code 2 means a required
final artifact is not yet complete. Exit code 1 means completed artifacts exist
but an integrity, provenance, coverage, staleness, or chapter-absence check
failed. Thesis-chapter writing must not begin unless the audit exits 0 and
`manifests/10_final_artifact_audit.json` has `complete=true`.
