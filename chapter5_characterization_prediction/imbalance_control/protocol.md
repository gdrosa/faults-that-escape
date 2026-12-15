# Prediction imbalance ablation

Status: input reconstruction specified before model fitting. No scores have
been produced, and no new results have been inserted into the thesis.

The author's 9 October 2026 request specifies naturally imbalanced training
and test populations. The main prediction results, their test identities and
all BugGen material remain unchanged. This is an additional retrospective
sampling/weighting control, not an unseen confirmatory prediction experiment.

## Inputs

The original `fullpop_cohort.parquet` (271,880 byte-distinct faulty bodies:
67,267 C/C++, 68,871 Java, 135,742 Python) is unavailable. Its SHA-256 is recorded in
the archived represented-project data audit:
`e2aabbb776c2af879dbd6ca0af3cb24f5f0ca6a0448aa8724db3e6b7266d51e4`.
Its historical location no longer exists in this workspace. The complete
historical feature matrix cannot be recovered by guessing missing measurements
or converting source-ledger unknown labels into verified negatives.

Protocol amendment, before fitting: use a separately identified structural
sampling control, reconstructed from the immutable ledger, preserved selected
source measurements and exact-row archived prediction measurements. C/C++ and
Python counts and all archived pool/test identities are reproduced. Java uses
only the original builder's `pre-release` source-classification rows, excludes
the eleven cross-label body hashes, and retains exact recovered bodies whose
source files, byte spans and SHA-256 values can be verified. The present source
selection recovers one additional Java body: 68,872 rather than 68,871. Do not
delete an observation just to match a historical aggregate. Report this version
difference; this is not byte-identical reproduction of the historical matrix.

Product measurements are retained at exact archived row identities when
available; otherwise use the preserved canonical structural extractor output.
Do not substitute inherited Understand values, values from similar functions,
or values from another corrective event. All three fitting policies share the
same feature table. Nulls remain null and all observations enter the split,
including those with unavailable measurements. Archive class-specific feature
coverage and measurement provenance. The feature view is fifteen product
metrics and the four original fixed per-LOC product ratios (19 predictors),
not the primary 47/48-feature metrics or metric-plus-embedding models. Process
extraction shards are incomplete and full-population code embeddings are
absent; neither is simulated or silently filled from a different experiment.

Reuse the immutable source ledger and recorded fix/body component procedure.
Assignments preserve the original collection-based population-builder rules,
not automatic reinterpretation of unknown source-ledger labels. Recover external
benchmark commits from the original compressed ManyBugs/Defects4J inputs after
verifying their uncompressed hashes against the historical audit; use the
preserved BugsInPy ledger rows for Python. Rows formerly
excluded only because they touched the original test can enter this separate
ablation, but their complete recorded component must remain in one new split.
Verify the archived counts: 0 C/C++, 22 Java and 285 Python external-connected
rows excluded. Extend fix/body components using the verified recovered body
hashes, retaining aliases over the full ledger. Verify that every archived
component still remains together, although stronger identity evidence may merge
components. Preserve the limitations of recorded fixing identifiers.

## Frozen design, before observing new scores

- Analyze each language separately, including single-class projects.
- Construct fix/body components over the complete language ledger, retaining
  aliases before splitting. Use five stratified group folds, seed 20261009;
  fold zero is the sole test fold and the remaining four form training.
  Do not choose another fold based on class counts or model outcomes.
- Training and test retain their observed class proportions. These proportions
  describe the assembled collections, not natural fault prevalence.
- Use the common 19 structural predictors described above.
  Do not reuse characterization-fold entropy, and do not substitute missing
  full-population embeddings. This metric-only control is separate from the
  selected primary metric and metric-plus-code policies.
- Fix the primary experiment's learner configuration: `hist_7` in C/C++ and
  `xgb_d6` in Java and Python. Retain seed 20260910, threshold 0.5, the archived
  numeric transformation and learner settings, and two requested threads.
  There is no new model search or threshold tuning.
- Fit three policies on the identical new split:
  1. **Balanced:** sample equal class counts within each training project that
     contains both classes, using the original sampling seed 20260906.
  2. **Full:** keep every eligible training observation, with unit weights.
  3. **Full + class weights:** keep the exact same full training observations,
     with weight `N_train / (2 * n_train,class)`.
- Do not apply a second internal class correction. The last two policies
  isolate training weights because they retain identical rows. Comparison
  with Balanced also changes row count and project support; report that scope.
- Numeric preprocessing stays within the fitting policy. The two chosen tree
  learners handle missing numeric values natively; no test-derived imputation
  or learned code preprocessing is used.

## Evaluation

Retain row-level probabilities, raw confusion counts and all three policies.
Report ordinary accuracy, residual-class precision/recall/F1, specificity,
ROC-AUC and average precision. Separately weight test class `c` by
`N_test / (2 * n_test,c)` and recompute precision/F1 from the weighted confusion
matrix. Call this score class-balanced F1, not macro-F1 and not F1 at the
collection's observed prevalence.

Balanced accuracy is `(residual recall + specificity) / 2`. These weights do
not change either class-conditional rate. An always-non-residual classifier
can have high ordinary accuracy, but has balanced accuracy 0.5 and residual
recall/F1 zero. Always-residual has balanced accuracy 0.5, specificity zero,
and class-balanced F1 2/3. Report both baselines on each actual test.

Do not select a replacement primary result from this ablation. Archive exact
counts, input/code hashes, split identities, overlap checks, fitting weights,
runtime, package versions and predictions. No score is a newly verified
residuality label or a prospective population estimate.

## Commands

```bash
python3 material/experiments/prediction_imbalance_ablation_20261009/reconstruct_cohort.py
python3 material/experiments/prediction_imbalance_ablation_20261009/run_ablation.py
python3 -m unittest discover \
  -s material/experiments/prediction_imbalance_ablation_20261009 -p 'test_*.py'
```

Results go into a fresh `results/` directory beside the runner. Existing
results are never overwritten. Before manuscript integration, pull any new
author edits and add one compact result table plus targeted sampling rationale.
