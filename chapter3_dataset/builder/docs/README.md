# Full-population residual-fault metric dataset

This directory is the authoritative workspace for completing the three-language
dataset before any thesis characterization or prediction chapter is written.
The earlier `residual_characterization_prediction` experiment used matched or
metric-complete subsets and is not a substitute for this population build.

## Completion gate

The dataset is complete only when all of the following hold:

1. every released or recoverable C/C++, Java, and Python population row has a
   stable `row_id`, an audited lifecycle label, and immutable source provenance;
2. the faulty revision, file, and function/class entity are either matched
   exactly or carry an explicit terminal failure reason;
3. every language-independent metric used by either DSN paper is calculated by
   the custom extractors in `scripts/` at method/function, enclosing-class, file,
   process/history, statistical, repair, and issue-lifecycle levels;
4. Python-only product metrics are retained for Python but are not required for
   C/C++ or Java;
5. missing values are never silently replaced by zero, and every unavailable
   cell is explained by row-, family-, and metric-level provenance;
6. coverage, semantic validation, input/output checksums, and deterministic
   rerun checks pass; and
7. the processed per-language datasets and their union are written under
   `data/processed/` with a machine-readable manifest.

No SciTools Understand binary, database, API, or measurement is used in this
experiment.  Source metrics are computed with open custom parsers and explicit
formulas.  Released Understand-derived values may be retained only in a
separate comparison table; they cannot populate the authoritative metric
columns.

## Population rule

The starting target is the union of the complete populations reported by the
two DSN artifacts, rather than their balanced analysis samples.  Exact released
row counts and the discrepancy between paper-level counts and locally available
records are frozen by the inventory stage before extraction starts.  A reported
paper count is not treated as a fabricated row: if the public artifact omits
records, the manifest records that gap until the original rows are recovered or
re-mined.

## Layout

- `config/`: frozen metric dictionary, aliases, population policy, and tool
  versions.
- `scripts/`: deterministic, resumable builders and extractors.
- `data/interim/`: canonical row ledger and normalized extraction requests.
- `cache/source_files/`: content-addressed faulty source files.
- `cache/repositories/`: bare Git repositories used for history metrics.
- `cache/github_api/`: immutable issue/commit responses, with request URL and
  retrieval status.
- `data/processed/`: final language datasets and unified Parquet/CSV outputs.
- `results/coverage/`: row-, family-, and metric-level completion accounting.
- `results/validation/`: semantic checks and comparisons against released
  reference values.
- `manifests/`: hashes, code/config digests, counts, run IDs, and invariants.
- `logs/`: append-only operational logs.

The thesis chapter remains intentionally absent until the completion gate is
satisfied.

## Final assembly

The fail-closed publishing CLI, frozen input/output paths, final view
definitions, and status/provenance schema are documented in
[`FINAL_DATASET_ASSEMBLY.md`](FINAL_DATASET_ASSEMBLY.md). Run
`python scripts/assemble_final_datasets.py preflight` before attempting final
assembly. It reports every missing or incompatible upstream artifact without
launching any extractor.

## Repository-backed faulty-source resolution

`scripts/resolve_sources_from_repositories.py` replaces the rate-limited raw
HTTP path with the shared bare, blobless repositories. It resolves every
faulty revision to a full commit, performs a literal historical-path lookup
first, and only walks safe first-parent rename edges when that direct lookup is
absent. Missing object IDs are checked directly in loose objects and pack
indexes, fetched per repository in bounded multi-object `git fetch --stdin`
batches, read with `git cat-file --batch`, and published to the existing
content-addressed `cache/source_files/` layout only after byte-count and SHA-256
verification. `GIT_NO_LAZY_FETCH=1` is set on every Git command, so a source
request cannot silently become one network operation per object.

The resolver appends to `data/interim/source_download_events.jsonl` and
atomically compacts `source_download_status.parquet`. Existing valid HTTP/cache
successes are preserved; a repository verification either upgrades them to a
repository-backed success or records that the still-valid prior bytes were
preserved. Terminal path/revision/materialization errors and retryable fetch
errors remain explicit. It is resumable and does not rewrite successful source
files.

First inspect readiness without writing anything:

```bash
python scripts/resolve_sources_from_repositories.py --dry-run
```

Without `--repo-slug` or the explicit
`--allow-incomplete-materialization` override, the resolver refuses a global
run while any requested repository is not in a stable materialized state. This
prevents it from racing `.partial` clones or pack locks. The implementation was
smoked only against a synthetic small bare partial clone; the full source run
has not been launched by its validation step.

## Custom process/history extraction

`scripts/process_metrics.py` computes the 25 process fields frozen in
`config/paper_metric_union.yaml`. Its exact cutoff, rename, churn, statement,
bug-fix, author-alias, and developer-experience rules are versioned in
`config/process_metric_semantics.yaml`. It uses only the Git CLI and open
language parsers; it does not clone repositories and does not read released
numeric process columns.

The repository materialization stage places shared bare, blobless repositories
under `cache/repositories/`. The process resolver accepts the canonical
`owner__repository.git` layout, several compatible nested layouts, or an
explicit YAML `--repo-map`. Production uses `path-replay`: one zero-context raw
history stream is cached for every distinct repository/path/observation cutoff.
A later cutoff is never filtered to derive an earlier result because Git path
simplification is cutoff-sensitive. Entity state is propagated independently
through the exact-cutoff reachable DAG; a lifetime start stops only that branch.
Clean merges are transparent when the output equals any parent, while a true
merge resolution is compared to parent zero. The exact entity range is mapped
backward until its physical introduction. The retained `git -L` mode is an
independent validation baseline, not the production engine.

Do not launch against ledger snippets. First publish the complete canonical
faulty static table; `--entity-map` then validates its exact source SHA-256,
byte span, entity SHA-256, and derived line span against the Git observation
blob. The production benchmark and launcher both fail closed if that table or
its complete manifest changes.

Regenerate both independent histories from the exact current code and canonical
entity map, validate replay equivalence, benchmark whole path keys, then launch
all 64 shards with the benchmark-approved worker count:

```bash
python scripts/benchmark_process_metrics.py --history-mode line --per-language 4 \
  --entity-map data/processed/canonical_source_metrics_faulty.parquet \
  --work-dir data/interim/process_metric_equivalence_line_current \
  --output results/validation/process_metric_equivalence_line_current.json

python scripts/benchmark_process_metrics.py --history-mode path-replay --per-language 4 \
  --entity-map data/processed/canonical_source_metrics_faulty.parquet \
  --work-dir data/interim/process_metric_equivalence_replay_current \
  --output results/validation/process_metric_equivalence_replay_current.json

python scripts/validate_process_path_replay_equivalence.py \
  --baseline-dir data/interim/process_metric_equivalence_line_current \
  --replay-dir data/interim/process_metric_equivalence_replay_current \
  --output results/validation/process_metric_path_replay_equivalence.json

python scripts/benchmark_process_path_batches.py --production-gate \
  --entity-map data/processed/canonical_source_metrics_faulty.parquet \
  --entity-map-manifest manifests/canonical_source_metrics_faulty.json \
  --history-cache-dir data/interim/process_metric_benchmark_cold_cache \
  --work-dir data/interim/process_metric_path_batch_benchmark_current \
  --output results/validation/process_metric_path_batch_benchmark.json

python scripts/run_process_metric_shards.py --full-pass
```

Rows are assigned by exact repository/path/language key, so every requested
cutoff and entity for that path is co-located. Every distinct-cutoff raw
history is computed independently and exact duplicates alone reuse the cache;
there are no timestamp, reachability, or future-history shortcuts. Each shard
maintains a reconciled JSONL checkpoint, request-level evidence JSONL, an
atomically finalized Parquet file, and a hash manifest. Each checkpoint
transaction binds the exact code/contracts/entity map and hashes its complete
metric/evidence payload. The
launcher records an input/code fingerprint, resumes only an identical run, and
requires explicit `--restart` before invalidating stale checkpoints. After all
64 shards pass, it invokes `consolidate_process_metrics.py`, which publishes
exactly 289,839 unique row IDs to
`data/processed/canonical_process_metrics.parquet` and writes
`manifests/canonical_process_metrics.json`. Publication is refused on any
row-set, path-shard, entity-map hash, 25-key status-map, or metric-algebra drift.

Repository stages coordinate through
`data/interim/repository_object_store_access.lock`: any bounded blob fetch holds
an exclusive lease, while read-only project inventory/index runs hold a shared
lease. The process launcher owns one exclusive lease for its complete run and
passes that same lease to its parallel shard children. A lock file merely
existing is harmless; only an actively held incompatible lease blocks work.

The read-only workload audit is reproducible with:

```bash
python scripts/analyze_process_workload.py
```

Its current report is in
`results/validation/process_metric_workload_estimate.{json,md}`. The audit
separates exact cardinality from arithmetic runtime scenarios: it does not
pretend that an assumed `git -L` time is a benchmark. Measure a stratified
sample and cap aggregate workers before launching all shards against the shared
blobless repository cache.

## Issue-lifecycle extraction

`scripts/issue_lifecycle_metrics.py` replaces the archived row-corrupting issue
collector. It normalizes and deduplicates linked GitHub issues, calculates one
record per stable issue key, and joins results back through `row_id` with a
validated many-to-one merge. Exact elapsed seconds and fractional days are
retained alongside the paper-compatible whole-day field. User counts require
complete comments and timeline pagination; developer experience requires a
complete local Git history and unambiguous pre-closure participant identities.
Missing evidence is always null with a named status.

Before inventory, the script builds a separate, immutable row-to-issue link
layer. It combines ledger URLs, original C/C++ and Java source columns, and
`residual-taxonomy-labeling/data/commit_evidence.jsonl`. Taxonomy assertions
must match language, normalized repository (or a constrained project fallback),
exact fixing commit, and the available path/function key. Every assertion and
its provenance is retained in `data/interim/issue_link_candidates.parquet`.
Rows with more than one eligible canonical issue stay conflicted; no source is
silently preferred. The ledger itself is never rewritten. To build only this
layer:

```bash
python scripts/issue_lifecycle_metrics.py enrich-links
```

The safe first command is entirely offline and does not require a token:

```bash
python scripts/issue_lifecycle_metrics.py inventory
```

It reuses `residual-taxonomy-labeling/data/.github_cache` read-only by indexing
the URL embedded in each response envelope, never its hash filename. The frozen
link and metric semantics and current cache-gap report are in
`config/issue_link_sources.yaml`, `config/issue_lifecycle_semantics.yaml`, and
`results/validation/issue_lifecycle_metric_protocol.md`. The inventory also
writes the exact next-call ledger and its bounded cost summary to
`results/coverage/issue_lifecycle_request_plan.csv` and
`issue_lifecycle_request_plan_summary.json`.

Online retrieval is opt-in and always requires an explicit hard request cap.
The safer launcher is a dry-run unless `--execute` is present, accepts tokens
only through `GITHUB_TOKEN`, `GITHUB_TOKENS`, or a private
`GITHUB_TOKENS_FILE`, stops the batch on rate-limit responses, and reruns the
offline inventory after a successful batch:

```bash
python scripts/run_issue_lifecycle_online_batch.py --request-limit 1000
# Add --execute only after reviewing the redacted plan and setting a token.
```

Direct bounded invocation remains available:

```bash
python scripts/issue_lifecycle_metrics.py extract \
  --online --network-request-limit 25
```

Responses from an online run are written only to `cache/github_api/`; the
legacy cache is never modified. Omit both online flags to materialize only what
the current caches support.

## Post-assembly validation

The final datasets have a separate fail-closed status, value, key, provenance,
and predictor-feature audit. Its safe preflight hashes the complete assembly
chain but does not parse any final Parquet dataset:

```bash
python scripts/validate_final_datasets.py preflight
```

Only after that command reports `ready_to_validate=true` should the streaming
validation run:

```bash
python scripts/validate_final_datasets.py validate
```

An absent or incomplete assembly exits with status 2. A completed assembly
that violates an invariant exits with status 1. The validator is read-only
apart from its atomic report and report-manifest outputs under
`results/validation/` and `manifests/`.
