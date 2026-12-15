# Protocol — project-represented, commit-disjoint residual-fault prediction

Frozen on 2026-09-10, before any score of `final_v1` was produced.

## Question

Can residual faults be predicted when the evaluation rows come from projects that
are also represented in training, while training and evaluation never share a
fixing commit? Sharing projects is permitted by design; sharing commits is not.

## Cohorts

Evaluation uses the published per-project balanced test partition of
`rq4_improvement_20260906` unchanged: 612 C/C++, 540 Java and 1,218 Python
functions. Every metric is therefore directly comparable with the tables already
in Chapter 5.

The training pool is rebuilt from the Chapter 3 full population. Event components
are connected components of the bipartite graph over fixing-commit SHAs and
byte-identical faulty-code hashes, computed over the whole language ledger, not
only over the retained cohort. A pool row is removed when its component contains
any test row or any external-benchmark commit. Consequently no training row
shares a fixing commit, a code hash, or a transitive alias of either with a test
row. Projects are deliberately not separated.

Two pools are searched:

- `frozen`: the published balanced development partition (unit weights).
- `matched`: every remaining pool row of a project that contains both lifecycle
  classes, weighted so that each project/class cell carries the mass the
  per-project balanced design would have assigned to it. This uses all available
  non-residual rows of those projects instead of one random balanced subsample.

## Predictors

Three views, all available before the fix is known:

- `metrics`: the 15 product, 20 process and 2 age columns of the published
  feature set, the faulty-code entropy, and the 10 published derived ratios.
- `metrics_noentropy`: the same without faulty-code entropy, declared as an
  ablation of the one predictor that is not part of the published reference set.
- `metrics+embed`: adds 256-dimensional frozen CodeT5+ vectors of the
  layout-controlled method view. Rows whose method could not be recovered take
  the training-set mean vector; no availability indicator is exposed.

No label, fixing delta, tracker text, release evidence, project identity or
future process value enters any view.

**Provenance exclusions (audit-driven, recorded before this stage's scores).**
In all three languages the `source_corpus` field is perfectly collinear with the
lifecycle label, so any predictor that carries collection provenance carries the
label. An explicit audit of two candidate views found such channels and both
were removed from the search space:

- File-path and function-name shape: Python residual methods average 19.2
  characters of function name against 11.8 for non-residual ones, 85 residual
  rows carry no file extension against none among non-residual rows, and the
  `test` path rate is 1.6% against 6.5%. These are release-artifact formats, not
  properties of residual code. The exploratory grid that included them is kept in
  `refine_v1` and reported only as a disclosed artifact.
- Hashed character/token n-grams of the raw method text, for the same reason and
  without the layout control applied to the encoder view.

The `metrics+embed` view retains a residual risk of the same kind: Java method
recovery succeeds for 96.3% of residual rows and 74.8% of non-residual ones. The
availability indicator is therefore removed, but the imputed rows remain
identifiable in principle. This limitation is reported, not claimed to be solved.

## Models and selection

Fourteen candidates: two XGBoost, two CatBoost, two histogram boosters, random
forest, extra trees, two logistic regressions and four RBF support-vector
machines. Two compute constraints are declared in advance, before any score of
this stage exists: the `matched` pool searches only the four views minus
`metrics+embed` and only six candidates (`xgb_d3`, `xgb_d6`, `cat_d6`,
`hist_31`, `rf`, `logit_1`), because its 10,000-25,000 weighted rows make the
quadratic support-vector fits and the full grid impractical here.

Five-fold `StratifiedGroupKFold` over event components inside the pool produces
out-of-fold scores. The selected configuration maximises the minimum of accuracy,
recall, F1 and specificity at threshold 0.5 under the pool's own weights, then
their mean, then the configuration name. The threshold stays 0.5 for the primary
result; a cross-validation-selected threshold is reported separately and is also
computed without test data.

The whole grid is scored once on the test partition for transparency. Those
scores do not participate in selection, and no configuration is added after
reading them.

## Reported uncertainty

Differences against the published reference predictions on the identical rows use
paired bootstrap resampling of test event components. Intervals are
prediction-conditional: they describe sampling variation of the fixed prediction
vectors, not refitting, and they are not adjusted for the number of comparisons
or for the history of experimentation on this benchmark.
