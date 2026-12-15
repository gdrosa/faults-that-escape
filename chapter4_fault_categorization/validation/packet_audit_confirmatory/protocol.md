# Decision-scoped semantic preservation audit

This protocol is fixed before drawing or viewing the new audit sample. The
previous 400 records are excluded and remain available as a development audit;
their decisions are not revised or pooled with this evaluation.

## Target

The audit estimates the proportion of evidence packets that preserve the
semantic information needed to classify the facets requested for that record.
It does not ask whether the packet reproduces every useful sentence in the
original report.

For each record, compare the complete admissible commit and report evidence
with the exact packet supplied to the classifier. Do not inspect the campaign
label. Identify the propositions needed to decide:

- the reported fault or corrective operation;
- security relevance, when requested;
- the primary scope when the commit or report contains several changes;
- ambiguity, confidence, and whether abstention is required.

Use these outcomes:

- `complete`: all propositions needed for those decisions remain explicit in
  the packet. Omitted repetition, examples, reproduction steps, symptoms,
  environment data, and project background do not count as semantic loss.
- `sufficient_but_partial`: a non-redundant semantic detail about the same
  fault is omitted, but the labels, confidence, primary scope, rationale, and
  abstention do not change.
- `insufficient`: an omission can change a label, confidence, primary scope,
  rationale, or abstention. Resolve uncertainty conservatively as
  `insufficient`.

The primary measure is semantic completeness (`complete`). Decision
sufficiency (`complete` plus `sufficient_but_partial`) is secondary. Both use
two-sided 95% Wilson intervals. The method is considered adequate when
decision sufficiency is at least 95% and its Wilson lower bound is at least
90%.

## Frozen design

- Target population: residual and non-residual records with a classifier
  evidence packet.
- Development records excluded: the 400 records in
  `semantic_packet_audit_iid400/sample_400.jsonl`.
- Evaluation design: uniform simple random sampling without replacement.
- Evaluation size: 400 unique records.
- Seed: `2026081102`.
- Reviewer: one reviewer, blinded to campaign labels.
