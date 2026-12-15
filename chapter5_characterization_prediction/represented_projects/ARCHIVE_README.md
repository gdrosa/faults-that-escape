# Project-represented, commit-disjoint residual-fault prediction — 2026-09-10

## Question and outcome

Training rows and evaluation rows are allowed to come from the same projects and
are never allowed to come from the same fixing commit. Under that rule the
retained RQ4 models improve in all three languages, and Python and Java improve
on every reported metric against the strongest previously published model on
**identical** test rows.

| Language | Policy | Acc. | P | R | F1 | Sp. | AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| C/C++ | published metrics reference | .662 | .677 | .731 | .703 | .578 | .699 |
| C/C++ | published best of four | .667 | .670 | .770 | .717 | .542 | .714 |
| C/C++ | **project-represented model** | **.681** | **.681** | **.785** | **.730** | .556 | .713 |
| Java | published metrics reference | .724 | .691 | .815 | .748 | .632 | .826 |
| Java | published best of four | .748 | .745 | .756 | .751 | .740 | .848 |
| Java | **project-represented model** | **.761** | **.755** | **.775** | **.765** | **.747** | **.849** |
| Python | published metrics reference | .804 | .812 | .766 | .788 | .839 | .907 |
| Python | published best of four | .860 | .850 | .859 | .854 | .862 | .945 |
| Python | **project-represented model** | **.887** | **.875** | **.890** | **.882** | **.884** | **.963** |

Paired bootstrap of test event components, 8,000 replicates, against the
strongest published policy: Python improves accuracy by .026 [.006, .046],
recall by .031 [.002, .060] and F1 by .028 [.007, .049], with specificity .022
[-.005, .050]. Java improves all four point estimates against the published
event-selected policy (accuracy +.031, recall +.018, F1 +.028, specificity
+.045) and its specificity gain over the metrics reference is +.115
[.056, .175]; against the published project-selected policy the four gains are
small and their intervals include zero. C/C++ improves recall by .054
[.006, .079] and F1 by .027 [-.009, .048], with specificity -.022 [-.066, .022].

Intervals are prediction-conditional. They describe sampling variation of fixed
prediction vectors, not refitting, and they are not adjusted for the number of
comparisons or for the history of experimentation on this benchmark.

## Cohorts

The evaluation partition is the published per-project balanced test set of
`rq4_improvement_20260906`, unchanged: 612 C/C++, 540 Java, 1,218 Python
functions. Every number above is therefore directly comparable with the tables
already in Chapter 5, and `code/test_project_represented.py` asserts the row-set
identity.

Event components are connected components of the bipartite graph over
fixing-commit SHAs and byte-identical faulty-code hashes, computed over the whole
language ledger rather than over the retained cohort alone. Any pool row in a
component that contains a test row, or an external-benchmark commit, is removed.

| | C/C++ | Java | Python |
|---|---:|---:|---:|
| Full population | 67,267 | 68,871 | 135,742 |
| Test rows / positives | 612 / 335 | 540 / 271 | 1,218 / 580 |
| Test projects / event components | 18 / 273 | 46 / 361 | 12 / 897 |
| Test projects represented in training | 18 | 46 | 12 |
| Test rows in represented projects | 612 | 540 | 1,218 |
| Training pool after purges | 65,298 | 66,261 | 133,990 |
| Rows removed as test-connected | 1,357 | 2,048 | 249 |
| Rows removed as benchmark-connected | 0 | 22 | 285 |
| Shared commits / code hashes with test | 0 / 0 | 0 / 0 | 0 / 0 |

The transitive closure is stricter than the published one: it removes 9 C/C++ and
15 Java rows that the published development partition retained.

## Search space and selection

`code/protocol.md` was frozen before any score of `final_v1` existed. Two
training pools (`frozen`, the published balanced development partition;
`matched`, all rows of both-class projects reweighted to the balanced design),
three predictor views and fourteen learners, with two declared compute limits for
the matched pool. Selection maximises the minimum of accuracy, recall, F1 and
specificity on five-fold event-grouped cross-validation inside the pool, then
their mean, then the name. Threshold stays 0.5. The full 54-configuration grid per
language is scored once on the test partition and none of those scores is used to
select. 972 model fits in `final_v1`, plus 1,764 exploratory fits in `refine_v1`.

Selected: C/C++ balanced pool, metrics only, shallow histogram booster; Java
balanced pool, metrics with code vectors, XGBoost depth 6; Python balanced pool,
metrics with code vectors, histogram booster.

## What did not work

- **More corpus rows do not help.** Adding every remaining function of the same
  projects (or of the whole corpus) lowers every metric under a fixed threshold,
  and reweighting those rows to the balanced design recovers calibration without
  recovering accuracy: C/C++ falls from .681 to .649 accuracy, Java metrics-only
  from .726 to .654, Python from .827 to .825. The published per-project balanced
  design is already close to the best training distribution for this task. The one
  exception is Java with code vectors, where the design-matched pool reaches the
  highest observed AUC (.870) and specificity (.807) but not the selection rule's
  objective.
- **Code vectors do not help C/C++** (.681 to .627 accuracy), reproducing the
  earlier representation finding, while they carry the Java and Python gains.
- **Faulty-code entropy matters.** Removing it costs Python .066 F1 and C/C++
  .019 F1; Java is unchanged in accuracy and trades recall for specificity.

## Provenance audit and excluded predictors

`source_corpus` is perfectly collinear with the lifecycle label in all three
languages (`report_v1/provenance_audit.json`): residual rows come from one
collection and non-residual rows from another. Any predictor that carries
collection provenance therefore carries the label, and no purely statistical test
on this cohort can separate the two.

Two candidate views were removed from the search space for that reason, after the
audit and before the final stage:

- **File path and function name.** Python residual function names average 19.2
  characters against 11.8 for non-residual ones; 85 residual rows carry no file
  extension against none among non-residual rows; the `test`-path rate is 1.6%
  against 6.5%. In the exploratory `refine_v1` grid these features lift Python
  from .818 to .937 F1 and, with hashed n-grams, to .972. **Those numbers are a
  release-format artifact and are not reported as prediction quality.**
- **Hashed character and token n-grams of the raw method text**, which have no
  layout control beyond the published normalisation.

A weaker channel remains inside the retained space and is disclosed rather than
solved: Java method recovery succeeds for 96.3% of residual rows and 74.8% of
non-residual ones. The availability indicator is not exposed to any model and
unavailable rows take the training mean vector, but imputed rows stay identifiable
in principle, so part of the Java code-vector gain may reflect recovery success.

## Do benchmark projects need to be represented?

The published direct-transfer evaluation excludes benchmark rows from training at
fixing-commit and code-hash level only; whole projects were never removed. Each
external row can therefore be labelled by whether its project also appears in the
training corpus (`code/external.py`).

| Benchmark | Represented projects | Represented rows | Recall repr. | Recall unrepr. | Difference [95%] |
|---|---|---:|---:|---:|---|
| ManyBugs | 0/3 | 0/92 | -- | .533 | -- |
| Defects4J | 4/16 | 107/532 | .439 | .174 | +.265 [-.149, +.433] |
| BugsInPy | 15/16 | 503/505 | .468 | .500 | -.032 [-.086, +.041] |

Defects4J recall is 2.5 times higher on the four projects the corpus also
contains (`gson`, `jackson-databind`, `joda-time`, `mockito`) than on the twelve
it does not. With only four represented projects the project-clustered interval
includes zero, and represented and unrepresented projects differ in many ways
besides representation, so this is an observational contrast, not a controlled
one. ManyBugs shares no project with the C/C++ corpus at all, which is why the
project-represented rule cannot be applied to it; BugsInPy is almost entirely
represented already, so its weak transfer is not explained by unfamiliar projects.

## Verification

`code/verify.py` replays every reported quantity from the stored artifacts: the
three disjointness invariants, the identity of the evaluation partition with the
published one, the fact that the selection is the cross-validation argmax, the
alignment of stored predictions with evaluation rows, the reported metrics and
the published policies' metrics recomputed from their own prediction files, the
consistency of every reported difference and interval, out-of-fold completeness
and the 55 package member hashes. 70 checks pass. `code/test_project_represented.py`
adds 23 unit tests over the component construction, the design weights, the metric
and threshold rules and the predictor views, including an assertion that no view
exposes a path, name or availability column.

Where the cross-validated choice falls in the test ordering is recorded rather
than required: by the four-metric minimum on test data it ranks 26th of 54 in
C/C++, 1st of 54 in Java and 3rd of 54 in Python. The C/C++ rank shows the cost of
selecting on a criterion the language does not satisfy well; the Java rank is a
coincidence of a rule that reads cross-validation columns only.

## Limitations

Labels remain the DSN lifecycle heuristic of Chapter 3, not independently
verified release evidence. The evaluation is retrospective and per-project
balanced, so the reported operating points do not describe the natural 2-4%
residual prevalence of the population. Selection used cross-validation only, but
the same benchmark has been examined repeatedly across this chapter's
experiments, and the intervals do not adjust for that history.

## Reproduction

Interpreter:
`/home/giuseppe/characterization/repro_outputs/rq4_representation_20260907/encoder_env/bin/python`
(Python 3.11.16, numpy 1.26.4, pandas 3.0.5, scikit-learn 1.5.2, xgboost 2.0.3,
catboost 1.2.10, torch 2.14.0+cpu, transformers 4.57.6).

```sh
cd /home/giuseppe/characterization/repro_outputs/rq4_project_represented_20260910
py=../rq4_representation_20260907/encoder_env/bin/python
"$py" code/prepare.py                       # data_v1  (cohorts + disjointness audit)
"$py" code/embed.py --workers 6 --threads 6 # embed_v1 (56,548 unique code inputs)
"$py" code/final.py --languages cpp         # final_v1 (one language per process)
"$py" code/report.py --models final_v1 --output report_v1
"$py" code/external.py
"$py" code/audit_provenance.py
"$py" code/tables.py
env PYTHONPATH=code "$py" -m unittest discover -s code -p 'test_*.py'
```

`code/refine.py` reproduces the exploratory stage, including the excluded path and
n-gram views. The method view, comment removal and literal/blank-line abstraction
are imported unchanged from `experiments/rq4_representation/prepare_code.py` and
`experiments/rq4_format_normalized/run_normalized.py`, so the encoder input recipe
is the chapter's existing one applied to more rows. No earlier artifact is
modified; Python's frozen release artifacts are untouched.
