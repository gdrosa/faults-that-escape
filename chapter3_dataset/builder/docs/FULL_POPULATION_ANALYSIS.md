# Post-assembly characterization and prediction

This analysis is deliberately downstream of final dataset assembly. It cannot
read an interim extraction table or a superseded released numeric column. The
entry point first requires both the complete, hash-bound
`manifests/08_final_dataset_assembly.json` and the independent, valid
`manifests/09_final_dataset_validation.json`. An absent, incomplete, stale, or
invalid gate exits with status 2 before any final Parquet is opened.

The executable contract is
`config/full_population_analysis_protocol.yaml`. It is separate from the
frozen extraction contract `config/paper_metric_union.yaml`, whose hash it
binds without modifying it. Every output/checkpoint also binds the analysis
contract, complete assembly manifest, input Parquet hashes, implementation,
job definition, and seed.

## Protocol map

Paper-reconstruction and extension results remain distinguishable through the
`protocol_role`, `scenario`, `analysis_view`, and `model_protocol` fields.

- Characterization reconstructs the table's 44 candidates and the exact
  released 36-metric C/C++ and Java selections. It adds named 84-metric common
  and 86-metric Python views. Paper reconstruction uses a deterministic,
  label-balanced sample from the shared residual/non-residual project pool;
  every observation is retained separately in the full-population extension.
  It emits per-label distributions, two-sided KS,
  tie-aware signed Cliff's delta, project-cluster bootstrap confidence
  intervals, Benjamini-Hochberg values, pairwise-complete Spearman
  correlations, full PCA loadings, paper-category PCA aggregations (including
  the PC1/PC2 display fields), and both reconstructed Ward and explicitly named
  absolute-Spearman clustering.
- Repair analysis accepts only exact faulty/fixed pairs, recomputes each pair's
  lineage hash from the request, locator, source hash, qualified entity, exact
  line/byte span, and matched-entity hash on both sides, and reports faulty,
  fixed, signed-delta, and absolute-delta summaries/effects for all 23 frozen
  repair metrics. The paper-primary comparison is the signed `fixed - faulty`
  delta; absolute change is a named magnitude-sensitivity extension. Issue
  analysis deduplicates by canonical issue URL before
  testing time-to-close, users-to-close, and supplemental participant
  experience.
- Prediction runs Logistic Regression, Random Forest, XGBoost, and CatBoost,
  plus mixed-training paper-diagnostic and clean-only extension variants of
  Isolation Forest, one-class SVM, and LOF. Scenarios are within-language
  grouped CV, pooled grouped CV, leave-one-language-out, the corrected released
  Python external split, its project-disjoint sensitivity, and leakage-safe
  C/C++/Java characterization-model diagnostics.
- The corrected characterization-model diagnostics use the same balanced
  project-pool cohort as the paper; their grouped split and train-only
  preprocessing remain explicitly named corrections to the legacy replay.
- Eight feature views implement full, per-family removal, entropy removal,
  product-only, and process-only ablations. Predictors must be exact members of
  a frozen metric list; labels, issue/outcome, fixed-side, repair, source,
  split, identifier, and provenance fields are rejected.
- Project, faulty revision, fixed revision, exact-code, entity, and issue keys
  form transitive leakage components.
  Outer split audits must be zero except the explicitly retained project
  overlap in the released Python question; that split still purges revision and
  exact-code overlap. Missingness filtering, median imputation, scaling, and
  tuning are re-fit inside every inner training fold. Clean-only anomaly-model
  preprocessing is fit on clean training rows only.
- Outputs retain row predictions, fold and aggregate metrics, grouped
  bootstrap intervals, complete tuning trials, native importance/coefficient
  values, the three paper-required TreeSHAP summaries, and exact two-sided
  McNemar tests with FDR. Every ablation has a materialized proof that its
  parameters came from the same scenario/fold/model full-view checkpoint.
  Duplicate/no-op Python views are recorded as aliases and are not rerun.
- Unified clean-only one-class extensions fit a deterministic,
  leakage-component-diverse sample of at most 5,000 clean training rows, while
  evaluating every held-out row. The released mixed Python diagnostic still
  fits every train+dev row exactly as specified by its artifact.
- `posthoc_model_summary.parquet` is descriptive only. Its rankings are made
  after predictions are fixed and are explicitly forbidden from being
  interpreted as unbiased model-selection performance estimates.

The frozen job matrix contains 854 characterization checkpoints and 355
prediction checkpoints. Only three prediction jobs execute the released full
hyperparameter grids; 160 ablation jobs reuse their matching full-view
parameters. Characterization is checkpointed at individual
metric/cell jobs so the project-cluster bootstraps can resume. Prediction is
checkpointed at scenario/fold/view/model jobs. A stale checkpoint is never
silently reused; rerun only its ID with `--restart-job`.

The measured planning benchmark is conservative: estimators use one internal
thread and independent checkpoints use a bounded four-worker pool (maximum
eight). The finalizer requires a current, hash-bound benchmark that meets the
24-hour wall-clock target.

## Safe execution order

The only command appropriate before final assembly is:

```bash
python scripts/run_full_population_analysis.py preflight
```

When it reports `ready_to_run=true`, execute:

```bash
python scripts/benchmark_full_population_analysis.py --workers 4
python scripts/run_full_population_analysis.py plan
python scripts/run_full_population_analysis.py characterize --workers 4
python scripts/run_full_population_analysis.py predict --workers 4
python scripts/run_full_population_analysis.py finalize
```

`predict` accepts repeatable `--scenario`, `--model`, `--feature-view`, and
`--fold` filters for bounded batches. A filtered run leaves the prediction
manifest incomplete until all frozen job IDs exist with valid checkpoints.
The full-view parent wave always completes before dependent ablations start.
The finalizer refuses publication until plan, characterization, prediction,
and runtime-benchmark artifacts are complete and bind the same protocol,
implementation, and assembly.

## Reference-only protocols and known ambiguities

Some paper experiments cannot be truthfully executed from the final metric
datasets alone:

- zero-shot closed-model and fine-tuned source-model predictions need source
  prompts/weights or external inference;
- the released CodeLlama embeddings/CCA and metric-embedding hybrid analyses
  require separately manifest-bound embeddings and predictions;
- the characterization archive omits clustering and repair-analysis code, so
  the reconstructed Ward input/distance and the signed-versus-absolute repair
  distinction are frozen explicitly rather than claimed as byte-exact replay;
- the characterization paper's row-random/global-imputation diagnostic is
  recorded as a defective legacy reference. Executed diagnostics use the
  paper's LR/XGBoost parameters on the balanced paper cohort with grouped
  leakage-safe splits and train-only transforms;
- Python Table I visibly names 82 metrics while prose says 83; the released
  83-feature list additionally contains CBO. Both exact views are retained;
- the archive contains no Python entropy model/training protocol for its
  external test. Unified entropy remains a separately documented custom,
  leakage-safe metric and is not smuggled into the released 83-feature replay.

These are named `reference_only` or corrected/extension protocols in the YAML;
they do not prevent execution of the fully specified metric experiments.

## Verification

Focused tests are in `tests/test_full_population_analysis.py`. They exercise
the fail-closed assembly/validation boundary, exact metric/job sets, predictor
exclusion, transitive component splitting, fold leakage audits, exact repair
lineage/formulas, train-only inner CV, bounded clean-only one-class sampling,
statistical primitives, McNemar/aggregate results, tuning reuse, post-hoc
ranking labels, and SHAP scope. The runtime planning artifact is written to
`results/validation/full_population_analysis_runtime_benchmark.json`.
