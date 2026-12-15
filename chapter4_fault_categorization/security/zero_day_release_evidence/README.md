# Zero-day release-evidence catalogue

Snapshot: 12 October 2026. There are 472 unique candidates and 454 cases with explicit affected-version evidence. The union comprises the original 68 DESSERT CVEs and 411 Google Project Zero tracker entries, with seven overlaps. The original collection contributes 66 release-supported cases and the additional collection contributes 388.

Files:

- `zero_day_release_catalogue.csv`: one row per candidate CVE. `release_evidence_confirmed` selects the 454 admitted cases. The 18 unresolved cases are not non-residual examples.
- `affected_version_evidence.csv`: the affected-version statements and their primary URLs. Multiple product/version rows do not multiply the CVE count. Admission is supported by NVD for 451 CVEs, publisher CNA records for two, and a primary root-cause analysis for one.
- `new_patch_function_metadata.csv`: 19 before-fix methods for five new CVEs, with parent/fixing commits, source paths, line ranges and source hashes. The method bodies are recoverable through the upstream URLs. They are a separate source-code layer, not 454 newly recovered functions.
- `code_backed_case_coverage.csv`: 71 confirmed CVEs associated with the frozen source collections or the additional public-patch recovery.
- `summary.json`: counts for this snapshot.
- `verification.json`: checks against the frozen inputs, official feed hashes, source statements and method preimages.

The original taxonomy and prediction labels are not changed. The security-enrichment comparison retains OR = 2.26. This externally selected positive corpus expands release-level documentary evidence rather than providing a new prevalence, enrichment or equivalence estimate.

Sources: [DESSERT](https://github.com/dessertlab/Zero-Day-Detection), [Google Project Zero tracker](https://projectzero.google/0day.html), [NVD feeds](https://nvd.nist.gov/vuln/data-feeds), [official CVE List V5](https://github.com/CVEProject/cvelistV5), and [CVE-2021-1048 primary analysis](https://googleprojectzero.github.io/0days-in-the-wild/0day-RCAs/2021/CVE-2021-1048.html).

Version strings and publisher statements are preserved as supplied. In particular, the Microsoft CNA upper-bound marker `publication` is not converted to a numeric software version. The Linux ranges in the primary analysis refer to upstream stable releases; specific Android firmware versions are not inferred.
