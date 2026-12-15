# RQ4 extension — protocol fixed before new benchmark evaluation

Date: 2026-09-06. This is an exploratory extension of an already inspected
corpus, not a preregistered confirmatory experiment.

## Data and independence

Start from the byte-distinct, full-population RQ1/RQ2 cohort and its corrected
local metrics. Reserve the external benchmarks in their entirety. Exclude from
the source pool every fixing commit represented in a benchmark, every function
hash linked to such a commit in any ledger alias, and every hash linked to the
explicit BugsInPy source. Do not use benchmark labels for this exclusion.
Balance the remaining source functions within project, using seed 20260906.
Keep functions from the same fixing commit together. Use the first fold of a
five-fold stratified group split as the source test set (approximately 20%).
Tune only in the remaining source development pool. Preserve identifiers and
audit the split and benchmark exclusions. Corpus revision means that these
scores are not directly paired with the previously published 85/15 scores.

Use the 15 common product metrics and the 20 non-age process metrics from the
full-population cohort. Age is excluded because the stored benchmark age and
the corrected common-reference age have different clocks. Entropy is excluded
because external benchmark entropy from the same language model is unavailable.
For Python, recompute these product metrics from the repaired faulty snippets
and BugsInPy faulty snippets with the same local AST extractor. Exclude file,
class, comment/blank-line, indentation, and missingness-indicator features.
The process measurements retain a history-reconstruction domain difference;
product-only and process-only ablations explicitly probe dependence on it.

## Search

The fixed search compares Random Forest, Extra Trees, XGBoost, CatBoost,
histogram gradient boosting, logistic regression, and RBF SVM. Feature sets:
product+process, product only, process only, and product+process with within-row
ratios (size-normalized complexity/churn and method/file churn fractions).
Fit imputers and scalers inside each training fold; never condition on labels.
Use three folds grouped by fixing commit for source discrimination and three
folds grouped by project for transfer-oriented development. Neither source test
nor external scores participate in selection.

Select two operating policies. `f1` maximizes source fixing-commit-fold F1;
`transfer` maximizes project-fold F2. Both require specificity >= 0.60 on their
respective pooled out-of-fold predictions, to exclude the all-positive rule.
Thresholds are searched on a fixed 0.05–0.95 grid (step 0.01). Compare individual
candidates and an unweighted probability average of the top three candidates
under each source criterion. Save selections before external scoring. Also fit
fixed RF/XGBoost/CatBoost reference configurations at threshold 0.5 on the exact
same cleaned development data, and report the all-positive baseline.

## Reporting

Report the source test precision, recall, F1, specificity and ROC-AUC together.
BugsInPy has 284 positive and 221 negative labels in the provided artifact;
report all binary metrics there, alongside the all-positive F1 baseline.
ManyBugs and Defects4J have only positive labels: report recall only, and do not
infer their precision/F1 or false-positive rates from source negatives.
Bootstrap confidence intervals by fixing commit, with the selected model and
threshold frozen. Include project-disjoint development scores as development
scores, not as an unbiased nested-validation estimate. Report all failures and
unmet targets. Do not change selection rules after looking at external scores.

## Source-driven extension, still before external evaluation

The first 168 configurations gave weak C/C++ and Java source-development scores
without age. Timestamp inspection established that a common age clock can be
reconstructed. Before any new source-test or external evaluation, add three
feature sets with the same 14 model configurations each: all metrics plus raw
common-reference age, all metrics plus project-normalized age, and ratios plus
both ages. The search now contains 98 configurations per language, 294 in total.
Preserve the first-stage selections as selected_without_age.json.

Use exactly 2025-09-18T08:15:54Z, the RQ1/RQ2 reference. Python's benchmark
first-touch timestamps are supplied directly; C/C++ and Java first-touch dates
are approximated from their stored integer age-at-observation and the local Git
timestamp of the observation commit. Project start is the earliest root-commit
timestamp of the local, non-shallow repository (Python uses the existing project
age inventory; unavailable project dates remain missing). The 60-file-commit
cap of the external history walk, name-based lookup, and file-level fallback
remain limitations; clock harmonization does not remove those limitations.

No selection objective, specificity constraint, split, or threshold grid changes.
The two operating policies are reselected across the complete source-only search.
The fixed reference models also receive the richest feature set (including both
ages and ratios), so any gain over them cannot be credited merely to withholding
age from the reference models. Their fixed threshold remains 0.5.

The validation and threshold choices follow the scikit-learn documentation on
[grouped cross-validation](https://scikit-learn.org/1.5/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)
and [decision thresholds](https://scikit-learn.org/1.5/modules/classification_threshold.html).
