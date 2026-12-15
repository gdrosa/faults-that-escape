# RQ4 prediction extension — 2026-09-06

The search tested 294 configurations across C/C++, Java, and Python, plus
18 source-validation configurations for unsupervised rank adaptation and
six supervised Python strategy/budget combinations with nested fixing-commit CV.

The intended zero-shot OOD target around 0.70 in every language was not achieved.
Useful Python target adaptation was found, but it requires labeled target data.

## Independence corrections

- Original Python fitting data share fixing commits with 345/505 BugsInPy rows.
- Original test functions sharing a nonempty training function hash: C/C++ 63, Java 11, Python 4.
- The revised source/test partitions and benchmarks share no fixing commits, including ledger aliases.
- Source data, feature coverage, and splits changed; comparisons with old 85/15 scores are not paired improvements.

## Frozen primary policies

| Language | Source F1 | Source recall | Source specificity | OOD recall | OOD F1 |
|---|---:|---:|---:|---:|---:|
| C/C++ | 0.703 | 0.752 | 0.531 | 0.533 | -- |
| Java | 0.745 | 0.838 | 0.587 | 0.227 | -- |
| Python | 0.811 | 0.934 | 0.665 | 0.468 | 0.479 |

All three fixed references and the independently selected transfer policies are
reported in results/results.csv. C/C++ source F1 is below the fixed RF reference
(0.721), and close to the always-residual F1 (0.707). Java and Python source F1
gains over their strongest fixed references are small; paired fixing-commit
bootstrap intervals are recorded rather than claiming significant superiority.

## Domain adaptation

Unlabeled percentile normalization yields Java OOD recall 0.541 (pooled ranks)
and Python recall 0.648/F1 0.582 (project ranks); Python specificity is only 0.258.
C/C++ does not benefit from these rank variants. These methods are transductive
and cannot establish an OOD false-positive rate on positive-only benchmarks.

| Python strategy | Mean labeled target functions per fit | Precision | Recall | F1 | Specificity |
|---|---:|---:|---:|---:|---:|
| joint_xgb | 77 | 0.694 | 0.623 | 0.657 | 0.647 |
| joint_xgb | 404 | 0.748 | 0.792 | 0.769 | 0.656 |
| score_calibration | 77 | 0.671 | 0.338 | 0.450 | 0.787 |
| score_calibration | 404 | 0.659 | 0.511 | 0.575 | 0.661 |
| target_hist | 77 | 0.787 | 0.599 | 0.680 | 0.792 |
| target_hist | 404 | 0.755 | 0.845 | 0.797 | 0.647 |

Target HGB also receives the frozen source-model score. Five outer folds keep
fixing commits separate; inner folds choose thresholds without seeing outer test
labels. Small fits average 77 functions/46.2 fixes; large fits 404 functions/240 fixes.
These are exploratory supervised adaptation estimates, not zero-shot OOD results.

BugsInPy contains 284 positives and 221 negatives. Always predicting positive
already gives F1 0.720 and recall 1.0, with specificity 0.0. A standalone F1 target
of 0.70 therefore does not establish discriminative usefulness on this dataset.
Defects4J and ManyBugs have no negative labels in the supplied artifacts:
their OOD precision/F1 and target-supervised binary adaptation cannot be evaluated.

## Reproduction

Use the thesis-analysis environment and a new output directory; preserve this run.
From this directory:

```bash
/home/giuseppe/miniconda3/envs/thesis-analysis/bin/python run_experiments.py prepare --output-dir /tmp/rq4-replica
/home/giuseppe/miniconda3/envs/thesis-analysis/bin/python run_experiments.py add-age --output-dir /tmp/rq4-replica
/home/giuseppe/miniconda3/envs/thesis-analysis/bin/python run_experiments.py search --jobs 8 --output-dir /tmp/rq4-replica
/home/giuseppe/miniconda3/envs/thesis-analysis/bin/python run_experiments.py evaluate --output-dir /tmp/rq4-replica
/home/giuseppe/miniconda3/envs/thesis-analysis/bin/python run_adaptation.py unsupervised --output-dir /tmp/rq4-replica
/home/giuseppe/miniconda3/envs/thesis-analysis/bin/python run_adaptation.py supervised --output-dir /tmp/rq4-replica
```

The archived executed script matches evaluation_receipt.json. The maintained runner
subsequently adds output-directory/cache guards and fixes an audit count of empty
historical identifiers; these changes do not alter fitting or predictions.
The first age-free search is retained in selected_without_age.json for provenance;
a fresh combined search reproduces the final candidate set directly.

Full models, feature matrices and out-of-fold arrays remain at:
`/home/giuseppe/characterization/repro_outputs/rq4_improvement_20260906`.
Compact results, memberships, per-row predictions, selection receipts and input
checksums accompany this report. No original dataset or previous result was overwritten.
