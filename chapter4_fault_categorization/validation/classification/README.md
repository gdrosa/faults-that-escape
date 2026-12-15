# Frozen consensus-remediation campaign

This directory is the final mechanism campaign used by the taxonomy chapter.
It supersedes the diagnostic pilot under `remediation_iid400/` without
overwriting it.

## Population and protected inputs

- 5,568 distinct fixing commits: C/C++ residual 568, and 1,000 records in each
  of the other five language/lifecycle cells.
- 4,568 text-derived mechanisms and 1,000 deterministic PyResBugs ODC
  mechanisms.
- Inherited residuality was never modified.
- All 5,568 security labels were preserved.
- Protected-field SHA-256 before and after freeze is identical:
  `5e29bd6719f394e64051cc849ae0d134749ae2036f8d19e97e0800e73e1865d8`.

## Consensus campaign

The first blind pass was retained as annotator A.  A fresh lifecycle-neutral
blind pass labelled the same 4,568 text records.  There were 3,541 exact label
agreements and 1,027 disagreements; every disagreement was adjudicated from
the evidence and codebook.  The frozen ledger is
`frozen_remediated_ledger.jsonl`, SHA-256
`706afb8eb7191806938ef8971eb4b8f64627fc7b6b2f750c70c1404f7b9e666d`.

The rejected multi-batch outputs for chunks 046 and 047 are retained under
`rejected_multibatch_20260808/` and are excluded from the accepted output tree.
Both chunks were regenerated in fresh contexts before freeze.

## Final validation

The final sample was drawn only after ledger freeze with seed `2026080804`.
The 400 pilot IDs were excluded, leaving a 5,168-record sampling frame; the
new 400-record SRSWOR has no duplicates and zero pilot overlap.  Its SHA-256 is
`b95dfee4198e2b48c258b83b373eab7d7b08919a1973455fbe06ca5bceeb7303`.

Two fresh blind expert-role reviewers produced 400 decisions each:

- Reviewer A: `b42f6c87f8f2ff6656c27b1224a73b92712623e650bf80a68acdd3a0e4507205`.
- Reviewer B: `21aa01ebb2793e45b3fd434f1879edd735bfadb43513cba3fca090f206cd23d0`.
- Pre-adjudication agreement: 348/400 = 87.0000%, Cohen's kappa 0.8452.
- Text disagreements adjudicated: 52/52; unresolved: 0.
- Deterministic ODC reference records: 74.
- Frozen reference: `bd0642458dec4fc01ad819232a3b436f87a9885f1d891440827f25e06fb8c96f`.

Final exact campaign accuracy is 342/400 = 85.5000%, with a two-sided 95%
Wilson interval of [81.7117%, 88.6130%].  By language: C/C++ 97/119 =
81.5126% [73.5920%, 87.4623%], Java 122/146 = 83.5616% [76.7049%,
88.6975%], Python 123/135 = 91.1111% [85.1052%, 94.8421%].  By route: text
268/326 = 82.2086% [77.6892%, 85.9777%], deterministic ODC 74/74 = 100%
[95.0650%, 100%].  These results are recorded in `final_accuracy.json`; they
do not support a 90% overall mechanism-accuracy claim.

The reviewers and adjudicators are model agents simulating specialist roles,
not human research participants.  The reported accuracy is agreement with the
fully adjudicated simulated-expert reference, not a human gold standard.
