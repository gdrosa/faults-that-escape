# Prediction in represented projects

This archive preserves the executed experiment. The chapter review and its
[verification report](../review/REVIEW_IT.md) distinguish replayable scores from
lifecycle-label validity and fully isolated preprocessing. The frozen archive is
unchanged; this README corrects the interpretation of its results.

## Primary results

The test partition contains 612 C/C++, 540 Java and 1,218 Python functions.
All 18, 46 and 12 respective test projects occur in the primary training sets.
The selected models classify the supplied lifecycle assignments of known faulty
functions; they do not establish prospective release-risk prediction.

| Language | Selected view / learner | Acc. | P | R | F1 | Sp. | AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| C/C++ | Metrics / hist_7 | .681 | .681 | .785 | .730 | .556 | .713 |
| Java | Metrics + code / xgb_d6 | .761 | .755 | .775 | .765 | .747 | .849 |
| Python | Metrics + code / hist_31 | .887 | .875 | .890 | .882 | .884 | .963 |

The saved representation controls use the same test row identities. They are
specific comparison policies, not the best of every historical model. Against
`event_selected`, Python gains .026 accuracy [.006, .046], .031 recall
[.002, .060], .028 F1 [.007, .049] and .022 specificity [-.005, .050]. Java exceeds
`project_selected` in all four point estimates, with every interval including
zero. Against `event_reference`, C/C++ gains .054 recall [.006, .079] and loses
.022 specificity. These comparisons also change training membership, feature
measurement or selection; they cannot isolate a learner effect.

## Executed protocol

Whole-ledger components connect fixing commits and byte-identical faulty bodies.
Training excludes components touching test rows or external benchmarks. The
additional test-connected exclusions are 1,357 C/C++, 2,048 Java and 249 Python
rows. The retained balanced training sets contain 2,429, 2,537 and 4,916 rows.
Recorded fixing commits and body hashes do not cross the primary train/test split.

The grid executes 14 learners × 3 views on the balanced pool, plus 6 learners × 2
views on the larger design-matched pool: 54 configurations per language. The
balanced views are metrics, metrics without entropy, and metrics plus code; the
larger pool uses metrics and metrics plus code. `code/protocol.md` has a stale
larger-pool view description; `code/final.py`, `MATCHED_VIEWS` and the saved grids
establish what was executed.

Five event-grouped development folds select the maximum minimum of accuracy,
recall, F1 and specificity, then their mean, at threshold .5. The selector reads
development columns only. Test rows have nevertheless been inspected during
research, so their evaluation remains exploratory.

The tested larger-pool policies do not replace the balanced selections under that
objective. Java's larger code view improves test accuracy, specificity and AUC,
while losing recall and F1. The smaller learner grid prevents a general conclusion
that more data cannot help.

## Limits that successful replay does not resolve

- Source collection and supplied class are perfectly associated in every language.
  Source-ledger and release-evidence audits identify unknown and contradictory
  negative assignments. Removing collection metadata does not validate the labels.
- `embeddings(lang, [train])` computes one development-wide replacement vector
  before inner splitting. It excludes the final test, but not inner validation
  code. Missing development vectors number 10 C/C++, 364 Java and 37 Python.
- Entropy comes from four characterization folds. Those folds do not isolate the
  prediction train/test partition: other test bodies may train an entropy model.
  A fully inductive rerun must fit preprocessing inside the permitted training
  folds and use fresh evaluation data.
- Path/name shape and raw-text n-grams carry source-collection cues and are excluded
  from the primary views. Java method recovery remains class-dependent, so mean
  imputation can still convey availability indirectly.
- Paired bootstrap intervals condition on saved predictions. They do not include
  model-refitting uncertainty or adjust for the full research history.

## External evidence

The archived external controls use different metric-only models and selection
rules. They are not external evaluations of the primary entropy-bearing models.
Defects4J recall is .439 on 107 functions from four represented projects and .174
on 425 functions from twelve other projects, with a project-bootstrap difference
interval [-.149, .433]. This observational comparison is uncertain. ManyBugs shares
no source project; BugsInPy has 503 of 505 functions in represented projects.
Project unfamiliarity alone therefore cannot explain BugsInPy's weak transfer.

## Reproduction and contents

`code/verify.py` passes 70 checks, and the original suite passes 23 tests. The
chapter's `review/verify_sources.py` independently replays all twelve paired
8,000-replicate bootstrap comparisons, primary metrics and AUC, and audits the
preprocessing and active LaTeX inputs. Logs and limitations are retained beside
that script.

`rq4_project_represented.tar.gz` preserves code, protocol, memberships, vectors for
the primary pool/test, grids, predictions, reports and member hashes. It omits raw
corpus text and the larger pool's extra vectors. The canonical workspace is
`/home/giuseppe/characterization/repro_outputs/rq4_project_represented_20260910`.
The recorded interpreter is
`/home/giuseppe/characterization/repro_outputs/rq4_representation_20260907/encoder_env/bin/python`.
The corrected chapter interpretation does not modify archived predictions,
protocols, tables or manifest hashes.
