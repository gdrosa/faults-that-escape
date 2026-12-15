# Complete-population structural sampling control — 9 October 2026

Completed: nine model fits (three languages, three training policies), plus
two constant baselines per language. All saved scores were checked independently
against scikit-learn metrics; all training/test row, component and body overlaps
are zero. Ten unit tests check weighting, baselines, feature scope and sampling.

This is an additional retrospective control, not a replacement for the primary
prediction experiment and not a new experiment on BugGen. Both training and test
retain the assembled population's class proportions. The balanced policy is a
within-training, per-project subsample evaluated on exactly the same imbalanced
test as the two full-training policies. Class-balanced test metrics give each
class half of the total evaluation weight. They do not change raw recall or
specificity and do not estimate natural prevalence.

The frozen protocol was amended **before any fits or scores** because the
original full numeric cohort is absent. The experiment uses a separately
versioned structural input: fifteen product metrics and four fixed per-LOC
ratios, with fixed primary learner settings, rather than primary full-feature
models. Exact archived row-level product measurements are retained where they
survive; remaining measurements use the preserved canonical extractor output.
Missing measurements remain missing. No values or labels are guessed.
Class-specific feature coverage and exact-row measurement provenance are in
`inputs/manifest.json` and the global result manifest.

The reconstructed pre-exclusion cohort contains 67,267 C/C++, 68,872 Java and
135,742 Python bodies. It reproduces all archived pool/test identities and
assignments. The Java source snapshot recovers one more body than the historical
68,871-row cohort; it is not silently discarded to match an old aggregate.
External-component exclusions remain 0, 22 and 285. Complete fix/body components
are rebuilt over ledger aliases, including verified recovered source spans.

Training/test NR/R counts:

| Language | Full training | Balanced training | Test |
|---|---:|---:|---:|
| C/C++ | 52,258 / 1,553 | 1,167 / 1,167 | 13,067 / 389 |
| Java | 52,755 / 2,325 | 1,238 / 1,238 | 13,188 / 582 |
| Python | 104,534 / 3,832 | 2,436 / 2,436 | 26,133 / 958 |

The two full policies differ only in fitting weights. The balanced comparison
also changes project support and row count. The structural view, measurement
coverage and larger project scope preclude direct numerical comparison with
the primary metrics/embedding models. Original collection/class confounding,
uncertain source labels and Python event identifiers remain unresolved.

## Reproduction and artifacts

Run the scripts in this original material directory. The Overleaf directory
`revisions/experiments_20261009/` contains compact copies for inspection, not a
standalone full-data package. All required source data are in `material`.

```bash
python3 -m unittest discover -s material/experiments/prediction_imbalance_ablation_20261009 -p 'test_*.py' -v
python3 material/experiments/prediction_imbalance_ablation_20261009/reconstruct_cohort.py
python3 material/experiments/prediction_imbalance_ablation_20261009/run_ablation.py
python3 material/experiments/prediction_imbalance_ablation_20261009/verify_results.py
python3 material/experiments/prediction_imbalance_ablation_20261009/export_results.py
```

Reconstruction and fitting refuse to overwrite existing inputs/results. Use a
separate copy of the experiment directory for a fresh reproduction, preserving
the original result archive. The exporter only regenerates derivative tables
and compact mirrors; it does not refit models.

`inputs/` preserves the reconstructed numeric cohort, complete component ledger,
source byte/hash proofs and coverage/provenance manifest. `results/` preserves
all memberships, test probabilities, raw/weighted confusion matrices, metric
summaries, input/code hashes, versions, fixed settings and measured runtimes.
The original full feature matrix's historical hash is retained for comparison,
but is not claimed to match the reconstructed structural input.
