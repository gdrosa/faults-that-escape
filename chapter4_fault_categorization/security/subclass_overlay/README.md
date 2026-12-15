# Security defects as a residual-fault subclass

This directory is a read-only overlay. It does **not** revise, replace, or
reinterpret any released pre-/post-release classification.

Run:

```bash
# Only when refreshing the frozen NVD snapshot:
python3 security_subclass/fetch_nvd_lifecycle.py

python3 security_subclass/analyze.py
```

The analysis triangulates five evidence layers:

1. the already-classified 2,160-fix cross-class sample;
2. source-explicit CVEs in the residual PyResBugs workbook;
3. the three vulnerable-function CVE datasets; and
4. the frozen zero-day ODC and CVE-vs-residual process summaries; and
5. NVD JSON 2.0 vulnerable-product applicability statements.

It writes:

- `security_subclass_results.json`: all counts, estimates, intervals, and
  construct-validity qualifications;
- `cve_provenance_overlay.csv`: one row per language-specific CVE cluster;
- `nvd_lifecycle_overlay.csv`: the 68 DESSERT CVEs with the frozen lifecycle
  decision;
- `nvd_affected_version_evidence.csv`: every vulnerable NVD CPE match used by
  that decision; and
- `nvd_lifecycle_snapshot.json`: NVD feed dates and hashes, counts, rule, and
  coverage interval.

The overlay deliberately distinguishes facts that must not be collapsed:

- `explicit_cve`: the record is associated with a CVE;
- `source_asserted_ex_zero_day`: the curated source identifies it as a
  historical zero-day;
- `release_affected_zero_day`: DESSERT supplies zero-day provenance and NVD
  supplies at least one vulnerable CPE with a concrete version or explicit
  version boundary;
- `release_boundary_unverified`: the available curated table does not contain
  enough version-level evidence to infer residuality.

MegaVul Java and CVEfixes Python entries remain `unverified_general_cve` and
`not_inferred`. A CVE identifier alone is not used to infer zero-day status or
residuality. DESSERT's 68 C/C++ CVEs retain their source-asserted historical
zero-day provenance. NVD identifies concrete vulnerable versions or version
ranges for 65, which are classified as release-affecting only in this external
overlay. CVE-2014-8509, CVE-2015-5685, and CVE-2021-1048 have product-level NVD
CPE matches but no version evidence and remain unverified. The 65/68 evidence
coverage is 95.5882%, with a two-sided 95% Wilson interval of
[87.8128%, 98.4883%]; this interval describes coverage of the fixed corpus, not
random-sample inference to all zero-days.

## Claim supported by the evidence

Within the residual population, security relevance defines the cross-cutting
subclass $S_R=R\cap S$. A zero-day verified to affect a released version
necessarily belongs to that subclass. The frozen overlay provides 65 concrete
instances by combining DESSERT provenance with NVD affected-version evidence.
This is lifecycle containment, not a statistical-equivalence claim. The
corrections still belong to ordinary defect mechanisms; the frozen external ODC
overlay places 44 curated cases across six source labels.

The process comparison is corroborating rather than definitional. Its pooled
point effects are negligible, but its joint equivalence criterion failed.
Consequently, the artifacts do not claim statistical identity between
zero-days and the full residual-fault population.
