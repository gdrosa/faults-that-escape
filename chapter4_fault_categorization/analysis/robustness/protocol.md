# Reviewer-driven Chapter 4 sensitivity checks

These are exploratory, post-review diagnostics, not new confirmatory tests.
No lifecycle labels, fault annotations or existing result files are changed.
No BugGen experiment or analysis is run.

Input: the archived 5,568-commit consensus ledger. Before use, its six-category
counts must exactly match the dissertation's published tables. Results describe
this ledger and its inherited lifecycle assignments, not independent lifecycle
truth. The archived simulated-expert reference is not used as the human audit.

Checks:

1. Report typed inclusion by language, assigned lifecycle class and route.
2. Recompute algorithm/logic share differences, excluding each project in turn.
   Remove both classes of a shared project together; report the range of valid
   leave-one-project-out differences, not a confidence interval.
3. Compute the smallest number of adversarial algorithm/non-algorithm label
   switches, within the existing typed denominators, sufficient to erase a
   positive difference. This is a fragility threshold, not an estimated error
   rate or a correction based on the validation sample.
4. For the main security contrast, resample project clusters within language,
   preserving both classes jointly, and recompute the language-stratified
   Mantel--Haenszel odds ratio. Use 5,000 percentile-bootstrap replicates, seed
   20261002. Keep infinite ORs as outcomes and report failed draws.
5. Inspect provenance of the separate 2,160-row security contrast. Exact
   cross-cohort overlap is not established by this diagnostic and is not
   claimed as an independent replication.

All outputs include input hashes. Missing audit frames and confusion matrices
are reported as unavailable; they are not inferred from overall agreement.
