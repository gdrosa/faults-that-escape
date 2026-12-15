# Exact-revision project index

`scripts/project_source_index.py` is the separate cross-file pass for the
source metrics that a single file cannot determine. It uses only Git objects,
Python AST/tokenization, and the C/C++/Java tree-sitter grammars. Its frozen
rules are in `config/project_index_semantics.yaml`.

## Metrics produced

- resolved distinct caller and callee entities for `product_fan_in` and
  `product_fan_out`;
- incoming resolved call/reference sites for C/C++/Java/Python
  `product_componentreuse` (repeated sites in one caller count repeatedly);
- immediate project subclasses for `class_countclassderived`;
- maximum transitive inheritance depth for `class_maxinheritancetree`;
- local plus transitive inherited, override/diamond-deduplicated method
  signatures for `class_countdeclmethodall`;
- resolved project type coupling for `class_countclasscoupled`.

Each numeric value is paired with `ok_exact_revision` or
`resolved_lower_bound`. The latter preserves the computed resolved count while
reporting unresolved dynamic calls, ambiguous overloads, missing/external
types, parser recovery, or incomplete hierarchy evidence in diagnostics.
Candidate order and fuzzy name similarity are never used.

`product_componentreuse` follows the
[official SciTools definition](https://docs.scitools.com/metrics/ComponentReuse.html):
the number of times a C/C++ function or class is reused through CallBy or
Typedby references. To unify the three-language papers, the engine applies the
same language-independent idea to function targets in C/C++/Java/Python as
incoming resolved call/reference sites; Typedby is a class/type relation and
is explicitly not applied to a function target. Fan-in remains distinct
calling functions. Unresolved or ambiguous potential sites make the resolved
site count a lower bound.

## Exact revision and reuse strategy

The unit of indexing is `(repository, fully resolved faulty commit, language)`.
The program resolves parent expressions such as `fix_sha^` to a 40-character
commit, enumerates that exact Git tree, and never substitutes the default
branch or a nearby revision.

Work is reused without weakening revision semantics:

1. A language-filtered path/blob manifest is cached for each exact revision.
2. Each immutable Git blob is parsed once per language and engine version.
3. `scripts/build_project_temporal_index.py` unions blob OIDs across all
   requested revisions per repository/language and builds an exact identifier
   posting database after the 100%-coverage gate.
4. Each revision registers its tree and blob-set digests. Query postings are
   intersected with that exact tree, then a revision symbol/call/inheritance
   graph is assembled from cached blob facts. Unchanged blobs are therefore
   neither reparsed nor rescanned across revisions.

The cache lives under `cache/project_index/` and is content-addressed. By
default `GIT_NO_LAZY_FETCH=1` is set, so the metric engine is not a hidden
repository downloader. `scripts/project_source_coverage.py` is the explicit
prerequisite stage: it inventories every relevant exact-tree source blob,
deduplicates missing OIDs per repository, and can bulk-fetch them from the
configured promisor remote in bounded batches. The manifest records initial
and final missing OID/path cardinalities, per-group coverage, fetch failures,
and compressed object-store growth (Git does not expose exact wire bytes).

Production targeted mode requires both the complete source-coverage manifest
and the complete repository-temporal-index manifest. It independently rechecks
100% source coverage and the exact revision tree/blob-set digest before using
identifier postings. `ok_exact_revision` is possible only when both proofs are
valid, discovery reaches a fixed point without query errors or limits, and
parsing is clean. Missing promised blobs remain valid interim
`resolved_lower_bound` evidence, but final consolidation must set
`complete=false`. A cached target file is accepted only when its bytes
reproduce the exact Git blob OID; it cannot substitute for complete repository
coverage.

## Corpus preflight and capacity gate

The 2026-08-13 extractable-ledger workload audit is stored at
`results/validation/project_population_workload.json`. It found:

- 289,839 extractable rows per side across 996 repositories;
- 148,826 faulty repository/revision/language groups (92,676 Python,
  34,536 Java, 21,614 C/C++);
- 148,428 fixed groups (92,361 Python, 34,536 Java, 21,531 C/C++).

This count is intentionally a capacity gate, not a completed metric run.
Project-wide fan-in requires examining the exact caller graph, so a full-tree
parse repeated for roughly 149 thousand revisions is prohibited. The temporal
blob union makes this tractable by parsing each immutable blob once and
composing exact snapshots. The CLI refuses an unbounded run unless the operator
passes `--full-pass`. Candidate runs must use `--limit-revisions`; partitions
can additionally use `--start-group` and `--repo-slug`.

The preflight used the canonical ledger, where row IDs are unique. The later
expanded PyResBugs path-candidate request must retain every candidate with
`extraction_request_id = hash(row_id, side, source_request_id, candidate_rank,
candidate_path, revision)`. Both metric engines and validators now resume on
that ID while preserving canonical `row_id` for joins.

## Commands

Read-only preflight:

```bash
python scripts/project_source_index.py \
  --input data/interim/source_record_ledger.parquet \
  --preflight-only \
  --preflight-report results/coverage/project_index_preflight.json
```

One-revision candidate run after repository and blob materialization:

```bash
python scripts/project_source_index.py \
  --input data/interim/project_metric_requests.parquet \
  --repository-status data/interim/repository_materialization_status.parquet \
  --output-dir data/interim/project_metric_shards_candidate \
  --limit-revisions 1
```

Validation:

```bash
python scripts/validate_project_metric_shards.py \
  data/interim/project_metric_shards_candidate \
  --report results/validation/project_metric_candidate.json
```

Atomic shards and run manifests hash the input, repository status, all semantic
contracts, both source-engine implementations, parser versions, the
source-coverage proof, and the temporal-index proof. Resume refuses mismatched
provenance.
Matched rows also expose the Git path/blob, exact revision locator, full-source
SHA-256/byte size, entity line/byte spans, and entity SHA-256 so downstream
passes can recover the exact entity without copying repository source into every row.

## Test evidence

`tests/test_project_source_index.py` builds real temporary Git repositories
with multiple files in Python, Java, and C++. It verifies exact cross-file
caller/callee resolution, inheritance, derived classes, inherited-method
deduplication (including C++ header declarations/out-of-class definitions),
coupling, ComponentReuse site-versus-caller semantics, explicit ambiguous-call
lower bounds, fixed-side revision/path/snippet matching, tree-sitter recovery
lower bounds, two historical revisions, blob cache reuse, bounded deduplicated
promisor fetch, the 100%-coverage exact-status gate, temporal union reuse over
multiple revisions (including Unicode identifiers), CLI resumption, and shard
validation.
