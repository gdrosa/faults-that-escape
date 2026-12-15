# DSN heuristic transfer to complete external catalogues

This is a separate experiment, not an overwrite of the historical benchmarks,
the two evidence-reviewed snapshots, or the Python DSN result.

Full application: 185 ManyBugs + 833 Defects4J catalogue records. Existing metric
coverage: 92 + 532. Portable usable metric cohorts: 59 (20/39) and 526 (110/416),
respectively negative/positive. Whole-group 40--60% balanced metric views: 50
(20/30) and 275 (110/165). Historical BugsInPy remains 505 (221/284). Catalogue
counts must not be mistaken for functions with newly extracted features.

`dsn_frozen.py` is the byte-identical available DSN implementation; only its
decision function is invoked with frozen offline helpers, followed by its exact
no-issue override. Its original CLI is not executed. The file does not establish
which exact historical source revision generated all BugsInPy labels.

Read `protocol.md` for the two release-resolution tracks and tracker adapters.
All decisions, reasons and unavailable inputs are retained. Usable target labels
exclude missing-information defaults, failed report retrieval and decisions
depending on incomplete contributor absence. This is not the earlier manual
20-groups/three-mixed-projects gate. The class-ratio constraint is on rows;
dependency groups are indivisible, but their class proportions need not be
40--60%. No predictions are used to select the balanced views.
Hash tie preferences use small MILP objective perturbations; across solver
versions the archived selected IDs, not an exact lexicographic guarantee,
define the authoritative cohort.

## Reproduction in the existing workspace

Environment: `/home/giuseppe/miniconda3/envs/thesis-analysis/bin/python`.
The workspace root and output root are explicit constants in `collect.py`.
Public responses are cached with payload hashes and request format; failed
requests do not automatically retry. No tokens are required by these wrappers.

1. `collect.py` inventories every catalogue ID and caches original report data.
2. `enrich.py` obtains public HTML fallback and DSN release/contributor context.
3. Independent `release_review.json` provides dated publication witnesses;
   its `projects` mapping is preserved as `portable_releases.json`.
4. `replay.py --output NEW_DIRECTORY` generates both label tracks and exports.
5. `evaluate.py --replay REPLAY_DIRECTORY --output NEW_DIRECTORY --jobs 6`
   runs the predeclared five-candidate histogram-boosting strict/hybrid protocol.
6. `verify.py --replay REPLAY_DIRECTORY --models MODEL_DIRECTORY --output RECEIPT`
   checks every replay, feature preservation, split and metric.
7. `python -m unittest discover -s THIS_DIRECTORY -p 'test_*.py'` runs unit tests.

Results are immutable; use new output paths for another run. `results/` stores
lossless compact snapshots of classifier inputs, original metrics, original
model inputs, new memberships/features, predictions, selections and reviews.
The raw HTTP cache stays in the local campaign directory; its hashes/URLs are
archived. `archive_manifest.json` records compressed and uncompressed hashes.
The independent receipt supplements the replay manifest with hashes of the
pre-existing dependency and body-identity inputs used for grouping.

## Interpretation

All scores are conditional on heuristic target labels and previously challenged
inherited source labels. The targeted reviewed sample has only 24/36 agreement;
it is not a random accuracy estimate. ManyBugs' balanced metric cohort is 49 PHP
rows and one gzip row, both C implementations. Its project outer target counts
are 0, 0, 1, 0, 49: these are not five informative target-project evaluations.

New event-held-out hybrid F1: C/C++ .600, Java .604, Python .758; specificity:
.400, .273, .683. All-positive F1 is already .750, .750, .720 respectively,
with zero specificity. Python benefits from represented-domain adaptation;
neither uniform four-metric improvement nor robust unseen-project prediction
is established. Full results, including source scores and project holdouts,
are retained. Changing labels/cohorts prevents attribution of old/new score
differences solely to an improved learning algorithm.
