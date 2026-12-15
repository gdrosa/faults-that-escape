# Original human-audit metrics

The reference remains the original two-reviewer human audit reported in the
thesis and confirmed by the author. This package performs arithmetic on its
published aggregate counts; it does not replace that audit or reconstruct
human decisions from an AI re-audit.

Use `REPORT.md`, `exact_results.json` and `exact_language_routes.csv` for the
uniform, exact-count report covering C/C++, Java and Python. The integer counts
are exact; percentages are their ratios rounded to two decimal places.
Unavailable human counts remain unavailable. Inapplicable routes are marked
N/A, not zero agreement.

Sources:

- `human_summary.json`: the human aggregate counts already reported in the
  manuscript, not record-level agent decisions.
- `consensus_remediation/validation_sample_400.jsonl`: routing and sample
  composition metadata only. Its identity with the reported human sample is
  an explicit assumption; matching aggregate counts do not independently
  establish that identity.

The report reads no archived or new agent decisions. Class-specific C/C++ and
Java numerators and fault-category confusion matrices cannot be identified
from these aggregates. Obtaining those requires the original human decisions
or further human review; a new AI audit does not supply them.

Verification, from this directory:

```sh
python3 -m unittest -v test_analyze test_report_exact
```

`report_exact.py` exports the report once, with exclusive file creation.
`calculate()` is read-only and can be used to verify it again. Input hashes are
recorded in `exact_results.json`.

`analyze.py` and the earlier `results.json` preserve the algebraic feasibility
analysis prepared before the exact-only reporting request. Their possible
allocations are **not observed results, estimates, or imputed human labels**
and are not included in the thesis or the exact report. The historical source
hashes in that frozen output refer to the manuscript before this reporting
revision, not to its subsequently edited text.
