# Python predictor-cohort lineage

The released 4,505-row Python predictor dataset is a cohort view, not a
separate population to append to the full dataset.  Its first 4,000 rows were
selected from the PyResBugs residual and historical pre-release populations;
its 505 test rows come from BugsInPy.  Appending all three would double-count
the cohort.

`scripts/build_python_predictor_membership.py` recovers this relationship
without treating the view's `commit_sha` as a universal fixing identifier.
It uses exact repository, path, function, and faulty-source identity first,
and uses the recorded revision only when it agrees with a population record.
The external BugsInPy sequence is checked field by field against its packaged
source member.

The authoritative outputs are:

- `data/interim/python_predictor_membership_summary.parquet`: one row for
  every released cohort member;
- `data/interim/python_predictor_membership_candidates.parquet`: every
  defensible population link, including alternatives; and
- `results/coverage/python_predictor_membership.csv`: split/label/status
  accounting.

All 4,505 members have population lineage.  Exactly 4,494 identify one source
observation.  Eleven non-residual members retain two historical observations
with the same source identity after the released assembly discarded the
disambiguating provenance.  They are deliberately marked
`ambiguous_observation`; no revision is selected by row order or convenience.
This ambiguity affects history-dependent metrics, while the common exact
source text remains valid evidence for snippet-local metrics.
