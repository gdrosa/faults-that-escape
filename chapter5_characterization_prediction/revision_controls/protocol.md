# New reviewer-driven experiments (Chapters 3–5 only)

Date: 2 October 2026. Prior thesis revision: 8ffcf52.
Frozen introductions, publication text and the BugGen chapter are not modified
by these experiments. No BugGen generation, execution or reanalysis is allowed.
Historical input data, memberships and predictions remain read-only.

## Aim

Distinguish experimentally repairable evaluation problems from the lifecycle
target's identifiability problem. A corrected score does not certify labels,
and better discrimination is not the criterion for retaining an experiment.
All completed configurations and unfavorable results must be retained.

## Prediction isolation

1. Recover the frozen represented-project experiment from its supplied archive.
   Keep the original training/test memberships for a paired correction
   sensitivity; this is not a fresh confirmatory test.
2. Remove characterization-fold entropy from every repaired configuration.
   Fit a new fifth-order language model from permitted training code only for
   each prediction fold when the corresponding code is recoverable. An
   unavailable body remains missing, never substituted with test code.
3. Estimate numeric preprocessing and missing-vector replacement from the
   current training fold only. The frozen encoder is not retrained. Neither
   validation nor test vectors contribute to their replacement mean.
4. Keep the archived balanced-pool learner grid and selection objective when
   reproducible. Compare metrics, metrics without entropy and metrics plus code
   under the same permitted training information and threshold 0.5. Selection
   uses development predictions only, never corrected test performance.
5. Retain row-level predictions, split/feature hashes, missingness counts,
   fitting settings and overlap checks. Include always-positive/negative
   baselines, event-weighted metrics and project-cluster uncertainty.
6. If archive/runtime differences prevent an exact paired rerun, document
   those differences and run an explicitly separate, predefined comparison;
   do not attach new scores to old trained models.

### Executable prediction specification (fixed before new scores)

Only the original balanced training pools are rerun: 2,429 C/C++ functions,
2,537 Java functions and 4,916 Python functions. The three views and fourteen
archived learner configurations give 42 development candidates per language.
Five event-grouped folds and seed 20260910 are retained. Each view's winner is
chosen by the archived minimum/mean four-metric objective at threshold 0.5;
only development scores enter this choice. All 42 development predictions are
retained. Test evaluation is limited to the three development-selected views,
the historical primary configuration, and an unchanged-feature replay of that
historical configuration in the current runtime. This replay separates runtime
differences from the correction at a fixed learner/view; it does not reselect
the historical model. No outcome-dependent enlargement of the grid is allowed.

Entropy uses normalized faulty bodies recovered by exact row identity from the
source ledger. The archived lexical normalizer in full_population_metrics is
used, with its content hash recorded. In each selection fold, training entropy
is cross-fitted in four additional event-grouped folds, and validation entropy
uses a model fitted on the entire permitted training fold. Final training
entropy is the five-fold out-of-fold entropy, and final test entropy uses only
the complete development set. Thus neither a validation/test record nor its
observed event component enters the language model that constructs training
features for its evaluation. The training/test corpus-size difference remains
a documented cross-fitting approximation. Fifth-order modified Kneser--Ney,
90th-percentile line entropy, |tokens|+2 denominator and literal/comment
normalization are retained; KenLM discount fallback is enabled for sparse
orders. Numeric transformations are fitted by the archived estimator pipelines;
embedding replacement uses available vectors from the current fitting rows.

Frozen encoder vectors are reused, not regenerated. Exact faulty-code hashes,
event components and row identities are checked at all outer boundaries.
Version differences are reported rather than silently described as exact
historical reproduction. New test uncertainty uses 5,000 paired project-cluster
bootstrap draws (seed 20261002), with each project's observations and both
classes kept together. Event-weighted metrics give each observed component
total weight one. Intervals condition on saved predictions and model selection;
they do not provide fresh-test or verified-lifecycle guarantees.

## Label provenance

Inspect whether both explicit source classes exist within the same acquisition
collection and projects before fitting any within-collection sensitivity.
Unknown/missing-issue rows are not negative evidence; contradictions do not
justify automatically reversing all labels. Ledger-supported labels are still
distinct from independently release-verified labels.

Previously evidence-reviewed benchmark subsets retain their admission gates;
small or confounded subsets are not promoted into a definitive prediction
test merely to obtain a score.

The C/C++ mining collection contains explicit ledger labels for both classes.
Check its feasibility separately: require exact full-source function metrics,
a genuine recorded fix SHA, consistent body labels, at least twenty observed
fix components per class overall and at least three projects with five
components in each class. Do not relax this gate after observing extraction
coverage. If the gate passes, report three fixed metric-only controls (hist_7,
rf, logit_1 from the archived grid) with five event-grouped folds, seed
20260910, threshold 0.5 and no test-based model choice. Training weights give
each represented project/class equal total weight after giving each observed
event equal weight. Report all three controls and their constant baselines;
do not select a best test performer. This sensitivity classifies explicit
source-ledger assignments within one acquisition collection, not newly
human-verified release outcomes. If the gate fails, report admission counts
and the failed criterion, without fitting a model.

## Dependence

For taxonomy, investigate project-level distribution comparisons while retaining
both classes of a shared project together. For Chapter 5 characterization,
estimate dependence-aware effect uncertainty on recoverable frozen inputs.
Function-level results remain archived. Inferential units and multiple-testing
scope must be explicit; no new human audit reference is fabricated.

### Executable taxonomy specification (fixed before new results)

The frozen 5,568-commit ledger and six-category vocabulary are retained. Draw
10,000 project-cluster bootstrap samples (seed 20261002) from the union of
project identities across languages, retaining every class/language record of
a sampled project together. For the original commit-weighted category
differences, use the 95th percentile of the maximum absolute centered bootstrap
deviation scaled by its bootstrap standard deviation across all eighteen
language/category contrasts. Report the resulting simultaneous intervals,
not a replacement Pearson p-value. This is a dependence-aware exploratory
assessment conditional on the supplied typed labels and sampled projects.

Separately estimate the equally weighted mean of within-project category
differences among projects containing typed observations in both classes.
Resample the same project identities jointly and calculate simultaneous
intervals within this second eighteen-contrast family. The estimand differs
from the commit-weighted contrast and excludes single-class projects; it is a
project-concentration sensitivity, not evidence that annotation routes are
exchangeable. At least five paired projects per language are required for
reporting an interval. No annotation, lifecycle label or denominator is changed
after inspecting either set of results.

## Reporting

These are post-review exploratory experiments. Code and outputs are versioned
separately from the earlier sensitivity run. Manuscript integration uses the
author's blue/shared and red/R2-only revision commands and reviewer labels.
The original chapter sequence and introductory logic are preserved.
