# Source and project metric production runbook

This runbook freezes the order, paths, gates, and cardinality proofs for the
custom source-metric pipeline. All commands run from
`material/experiments/full_population_metrics/`. No step reads Understand or a
released source-metric value.

## Frozen identities and outputs

Candidate extraction is keyed by `(extraction_request_id, source_side)`.
Canonical artifacts are keyed by unique `(row_id, source_side)`. The only
successful candidate-selection literal is `selected_unique_exact`, produced
only when exactly one candidate has `entity_match_status=matched_exact`.
Candidate rank, input order, and path order are never tie-breakers.

The final assembler consumes exactly:

- `data/processed/canonical_source_metrics_faulty.parquet` and
  `manifests/canonical_source_metrics_faulty.json`;
- `data/processed/canonical_source_metrics_fixed.parquet` and
  `manifests/canonical_source_metrics_fixed.json`;
- `data/production/project_metric_requests_{faulty,fixed}.parquet`;
- `data/processed/canonical_project_metric_overrides_{faulty,fixed}.parquet`
  and matching manifests under `manifests/`.

Each canonical source table must contain exactly 289,839 unique row IDs and the
complete 60-key `metric_status_map`. Each sparse project override manifest must
set `complete=true` only when `request_rows == output_rows ==
unique_row_side_count`, with zero missing, unexpected, or duplicate rows and a
complete seven-key `project_metric_status_map` per row.

## 1. Freeze source retrieval before request preparation

Do not prepare or launch while a resolver still writes its event/status files.
After the faulty resolver exits, validate that its completion manifest is true
and record SHA-256 hashes of `source_download_status.parquet`, the resolver
manifest, the ledger, and the row-candidate map.

The fixed-side request table must be regenerated with preparer v1.1.0. It
prefers the ledger path recorded at the fixing commit and retains recovered
faulty-revision paths only as explicit fallbacks; earlier fixed request tables
that mapped every row to the historical candidate path are obsolete.

```bash
python scripts/prepare_metric_requests.py \
  --source-side faulty \
  --download-status data/interim/source_download_status.parquet \
  --output-dir data/production/source_metric_requests/faulty/shards \
  --shard-count 64 --overwrite

python scripts/prepare_metric_requests.py \
  --source-side fixed \
  --download-status data/interim/fixed_source_download_status.parquet \
  --output-dir data/production/source_metric_requests/fixed/shards \
  --shard-count 64 \
  --emit-fixed-source-requests data/interim/fixed_source_file_requests.parquet \
  --overwrite
```

The first fixed preparation emits the correct retrieval plan; its extraction
shards are provisional until fixed retrieval completes. Resolve fixed files:

```bash
python -u scripts/resolve_sources_from_repositories.py \
  --input data/interim/fixed_source_file_requests.parquet \
  --repository-status data/interim/repository_materialization_status.parquet \
  --repository-cache cache/repositories \
  --source-cache cache/fixed_source_files \
  --events data/interim/fixed_source_download_events.jsonl \
  --status data/interim/fixed_source_download_status.parquet \
  --manifest manifests/fixed_repository_source_resolution.json \
  --lock data/interim/fixed_source_resolution.lock \
  --allow-incomplete-materialization
```

After that process exits and its status/manifest are frozen, rerun the fixed
preparer with the same command and `--overwrite`. Verify both request manifests
report 289,839 canonical rows, unique request-side identities, and a SHA-256
matching the corresponding frozen download-status Parquet.

## 2. Within-file static production

The cached stratified benchmark is
`results/validation/static_metric_partition_benchmark.json`. It approved four
workers: 4 and 8 were effectively tied, so four is the smallest worker count
within 95% of peak. Each worker scans one prepared Parquet only and writes to a
separate resumable directory.

```bash
python scripts/run_static_metric_partitions.py \
  --input-dir data/production/source_metric_requests/faulty/shards \
  --output-root data/production/source_metric_outputs/faulty \
  --source-side faulty --max-workers 4 --shard-size 1000 \
  --full-pass \
  --benchmark-report results/validation/static_metric_partition_benchmark.json \
  --manifest manifests/static_metric_partitions_faulty.json

python scripts/run_static_metric_partitions.py \
  --input-dir data/production/source_metric_requests/fixed/shards \
  --output-root data/production/source_metric_outputs/fixed \
  --source-side fixed --max-workers 4 --shard-size 1000 \
  --full-pass \
  --benchmark-report results/validation/static_metric_partition_benchmark.json \
  --manifest manifests/static_metric_partitions_fixed.json
```

If interrupted, execute the identical command: isolated engine manifests check
input, side, contracts, and implementation hashes before resume. Never change
the implementation or contracts while any side is running.

Validate every nested worker directory, then select candidates only after all
prepared requests for that side have output. Before selection, run the strict
Python artifact-encoding recovery. This is a post-run derived layer: it binds
the complete baseline partition manifest and every request/output hash, never
changes baseline files, and emits sparse recovered candidates plus a separate
cardinality-preserving overlay. It accepts only reversible quote undoubling,
the same full-source locator and SHA-256, an exact requested name/class scope,
and one exact token/body or AST entity. Multiple recovered path candidates are
left unresolved. Java and C/C++ are never transformed.

Faulty-side commands (replace every `faulty` token by `fixed` for the fixed
side):

```bash
python scripts/validate_static_metric_shards.py \
  data/production/source_metric_outputs/faulty/shard-*-of-* \
  --report results/validation/source_metric_baseline_faulty.json

python scripts/recover_python_artifact_encoding_metrics.py \
  --request-shards data/production/source_metric_requests/faulty/shards \
  --metric-shards data/production/source_metric_outputs/faulty \
  --baseline-partition-manifest manifests/static_metric_partitions_faulty.json \
  --source-side faulty \
  --derived-output data/production/python_encoding_recovery/faulty/derived_candidates.parquet \
  --audit-output data/production/python_encoding_recovery/faulty/audit.parquet \
  --overlay-output-dir data/production/source_metric_outputs_recovered/faulty \
  --manifest manifests/python_artifact_encoding_recovery_faulty.json

python scripts/validate_static_metric_shards.py \
  data/production/source_metric_outputs_recovered/faulty \
  --report results/validation/source_metric_recovered_overlay_faulty.json
```

The recovery manifest must have `complete=true`, equal baseline/overlay row
counts and key sets, unchanged baseline hashes, Python-only derived rows, and
at most one derived exact candidate per canonical row. Record its before/after
exact-row counts even when recovery yields zero rows. Candidate selection then
uses the recovered overlay only:

```bash
python scripts/select_metric_candidates.py \
  --request-shards data/production/source_metric_requests/faulty/shards \
  --metric-shards data/production/source_metric_outputs_recovered/faulty \
  --baseline-partition-manifest manifests/static_metric_partitions_faulty.json \
  --recovery-manifest manifests/python_artifact_encoding_recovery_faulty.json \
  --require-provenance-chain \
  --source-side faulty \
  --output data/processed/canonical_source_metrics_faulty.parquet \
  --project-requests-output data/production/project_metric_requests_faulty.parquet \
  --audit-output data/processed/source_candidate_selection_faulty.parquet \
  --manifest manifests/canonical_source_metrics_faulty.json
```

Repeat with every `faulty` token changed to `fixed`. Selection manifests must
set `complete=true`; one canonical null/status row is still emitted for rows
with zero or multiple exact matches. Repair deltas are eligible only when both
sides have `selection_status=selected_unique_exact`.

## 3. Partition and benchmark the post-selection project requests

Project metrics are the seven authoritative fields listed in
`config/metric_pipeline_artifacts.yaml`. `product_componentreuse` is repeated
resolved incoming call/reference sites for C/C++/Java/Python; fan-in is
distinct callers. Class coupling applies to C++/Java/Python. Targeted mode
searches locally present exact-revision Git blobs, uses only Git-OID-verified
target source-cache fallbacks, records source coverage, and marks partial
static resolution as `resolved_lower_bound`.

The pre-selection stratified benchmark is evidence only and deliberately has
`full_launch_recommended=false`. First partition each canonical request table
by repository. Freeze the explicit manifest paths because both the benchmark
and launcher verify these exact files and hashes:

```bash
python scripts/partition_project_requests.py \
  --requests data/production/project_metric_requests_faulty.parquet \
  --source-side faulty \
  --output-dir data/production/project_metric_request_shards/faulty \
  --shard-count 32 --overwrite \
  --manifest manifests/project_metric_request_partitions_faulty.json

python scripts/partition_project_requests.py \
  --requests data/production/project_metric_requests_fixed.parquet \
  --source-side fixed \
  --output-dir data/production/project_metric_request_shards/fixed \
  --shard-count 32 --overwrite \
  --manifest manifests/project_metric_request_partitions_fixed.json
```

Inventory source-object completeness before any project benchmark. This first
faulty-side command is deliberately non-mutating and may return nonzero while
still writing the complete disk/network-cardinality inventory:

```bash
python scripts/project_source_coverage.py \
  --request-dir data/production/project_metric_request_shards/faulty \
  --canonical-project-requests data/production/project_metric_requests_faulty.parquet \
  --partition-manifest manifests/project_metric_request_partitions_faulty.json \
  --repository-status data/interim/repository_materialization_status.parquet \
  --source-side faulty --full-pass --max-workers 4 \
  --output-dir data/production/project_source_coverage/faulty \
  --manifest manifests/project_source_coverage_faulty.json
```

Review missing unique OIDs per repository and the projected storage/network
cardinality. If missing promised blobs exist and retrieval is feasible, rerun
the identical command with `--fetch-missing --fetch-workers 2
--fetch-batch-size 256`. Git does not expose exact transport bytes, so the
manifest records exact requested OID counts and compressed object-store byte
growth as a storage/transfer proxy. The final coverage manifest must have
`complete=true`, `source_coverage_complete=true`, zero missing source-blob path
occurrences, and zero incomplete revision groups. A lower-bound inventory is
an interim artifact and cannot authorize final project outputs.

The project-index engine runs on the **faulty side only**. The fixed side is
declared under `omitted_inputs` in `config/final_dataset_assembly.yaml`, which
states the decision, its measured cost, and its exact consequence: three
assembled columns (`product_fan_out_fixed` and its two deltas) carry null with
status `project_index_not_produced_for_side`. Do not run the fixed side of this
section, and never synthesize a fixed override table to satisfy the assembler:
its manifest would have to declare a temporal-index binding that was never
built. Every remaining `fixed` instruction in this section is retained only for
the case where that decision is revisited.

Build the repository-temporal exact index after coverage succeeds. This parses
each unique immutable blob once across all requested revisions and registers
each exact revision tree/blob-set digest:

```bash
python scripts/build_project_temporal_index.py \
  --request-dir data/production/project_metric_request_shards/faulty \
  --canonical-project-requests data/production/project_metric_requests_faulty.parquet \
  --partition-manifest manifests/project_metric_request_partitions_faulty.json \
  --source-coverage-manifest manifests/project_source_coverage_faulty.json \
  --repository-status data/interim/repository_materialization_status.parquet \
  --cache-dir cache/project_index --source-side faulty --max-workers 4 \
  --output-dir data/production/project_temporal_index/faulty \
  --manifest manifests/project_temporal_index_faulty.json --full-pass
```

Repeat for fixed. A production manifest must have `complete=true`, no failed
jobs, one index per selected repository/language, and hashes for every SQLite
database. A candidate or partial temporal index cannot authorize exact output.

Benchmark each frozen side directly from its production partitions and exact
coverage proof. These are
the faulty-side commands; substitute `fixed` in every side-bearing path
and in `--source-side` for the fixed side:

```bash
python scripts/benchmark_project_index_stratified.py \
  --request-dir data/production/project_metric_request_shards/faulty \
  --canonical-project-requests data/production/project_metric_requests_faulty.parquet \
  --partition-manifest manifests/project_metric_request_partitions_faulty.json \
  --source-coverage-manifest manifests/project_source_coverage_faulty.json \
  --temporal-index-manifest manifests/project_temporal_index_faulty.json \
  --source-side faulty --production-gate \
  --output-dir results/validation/project_index_stratified_benchmark_faulty \
  --report results/validation/project_index_stratified_benchmark_faulty.json \
  --cases-per-cell 3 --pool-per-cell 256 \
  --worker-count 4 --worker-count 8 --case-timeout-seconds 300 --overwrite
```

The benchmark sets `full_launch_recommended=true` only when the canonical
table, partition manifest, shard hashes and cardinalities agree; every cold
and warm case completes; targets match exactly; query errors are zero; warm
query caches are complete; all nine language/size strata are represented; and
repository status plus object membership stay frozen. Each benchmark case must
also reobserve `source_coverage_complete=true`. The report freezes the
coverage, temporal-index, engine, and contract hashes. Until then the launcher refuses
`--full-pass`.

Launch with the report's exact `recommended_workers` value (four or eight).
For an eight-worker-approved faulty report:

```bash
python scripts/run_project_metric_partitions.py \
  --input-dir data/production/project_metric_request_shards/faulty \
  --output-root data/production/project_metric_outputs/faulty \
  --source-side faulty --max-workers 8 --shard-size 500 \
  --full-pass \
  --benchmark-report results/validation/project_index_stratified_benchmark_faulty.json \
  --source-coverage-manifest manifests/project_source_coverage_faulty.json \
  --temporal-index-manifest manifests/project_temporal_index_faulty.json \
  --manifest data/production/project_metric_outputs/faulty/partition_run_manifest.json
```

Repeat independently for fixed. Resume requires the identical request shards,
repository status and object membership, cache policy, contracts, engine, and
benchmark report. The launcher rechecks repository object membership after the
run and will not mark the pass complete if it changed.

## 4. Validate and consolidate project overrides

```bash
python scripts/validate_project_metric_shards.py \
  data/production/project_metric_outputs/faulty/shard-*-of-* \
  --report results/validation/project_metric_production_faulty.json

python scripts/consolidate_project_metrics.py \
  --requests data/production/project_metric_requests_faulty.parquet \
  --project-shards data/production/project_metric_outputs/faulty/shard-*-of-* \
  --request-dir data/production/project_metric_request_shards/faulty \
  --partition-manifest manifests/project_metric_request_partitions_faulty.json \
  --source-side faulty \
  --require-complete-source-coverage \
  --source-coverage-manifest manifests/project_source_coverage_faulty.json \
  --require-temporal-index \
  --temporal-index-manifest manifests/project_temporal_index_faulty.json \
  --output data/processed/canonical_project_metric_overrides_faulty.parquet \
  --manifest manifests/canonical_project_metric_overrides_faulty.json
```

Run the same validator and consolidator with every `faulty` token changed to
`fixed`. The consolidator writes incomplete output for audit but
returns nonzero and sets `complete=false` unless the strict request/output
proof passes. Every output row also carries a SHA-256 of the current worker
signature; consolidation recomputes that signature from the frozen repository
partition, current project/custom-parser implementations and contracts, source
coverage proof, and temporal-index proof. This makes an interrupted/resumed
part auditable even when the process exits before its final run manifest. The
final assembler must reject a missing or incomplete manifest; no absent project
value is zero-filled.

## 5. Process/history production

Process extraction starts only after
`data/processed/canonical_source_metrics_faulty.parquet` and
`manifests/canonical_source_metrics_faulty.json` are complete. That table is
the authoritative entity map: the process engine validates the selected file
hash/size, entity byte span/hash, and line span against the exact Git blob at
the faulty cutoff. A mismatch is an integrity failure, never a silent
name/snippet fallback for a selected entity.

Production uses the path-replay semantics in
`config/process_metric_semantics.yaml`, not one `git -L` process per entity.
All observations for one repository/path/language key are scheduled together.
One raw zero-context history is persisted independently for every distinct
cutoff; no later cutoff is filtered by commit-graph reachability to fabricate
an earlier path history. Entity states follow the path-rewritten reachable DAG
independently, so an introduction stops only its branch. A clean merge is
transparent when its entity output equals any parent; a conflict resolution is
counted against parent zero. Rename segments are explicit, and replay stops at
physical entity introduction. First regenerate both sides of the independent
equivalence proof from the exact current extractor, semantics, contract, and
canonical entity-map bytes. Use fresh work directories; the benchmark refuses
stale extra cases. Then validate the proof and run the canonical path-key
benchmark:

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
  --equivalence-report results/validation/process_metric_path_replay_equivalence.json \
  --history-cache-dir data/interim/process_metric_benchmark_cold_cache \
  --work-dir data/interim/process_metric_path_batch_benchmark_current \
  --output results/validation/process_metric_path_batch_benchmark.json
```

The benchmark runs one cold-cache, instrumented extractor over at least eight
path keys per language, covering one, two-to-five, six-to-twenty, and
twenty-one-or-more cutoff strata. It projects the 70,491 repository/path keys,
64 process startups, and observed finalization cost. It approves production only if every
batch completes, at least 80% of sampled rows yield complete history metrics,
no integrity-failure row occurs, mean and p95 path-key times are at most 60 and
300 seconds, the conservative
50%-overhead projection is at most 24 hours, memory supports at least four
workers, and the replay-equivalence proof is bound to the current extractor,
semantics, metric contract, and exact canonical entity-map SHA-256. Every
equivalence input manifest and its metric/evidence JSONL hashes are checked;
printing current hashes over stale rows cannot satisfy the gate. Its memory
measurement determines the allowed and recommended outer worker counts.

After both source resolvers have exited, launch with this exact command. A
zero/default `--max-workers` means the launcher reads the benchmark's exact
recommendation and verifies it belongs to the approved set:

```bash
python scripts/run_process_metric_shards.py --full-pass \
  --benchmark-report results/validation/process_metric_path_batch_benchmark.json \
  --entity-map data/processed/canonical_source_metrics_faulty.parquet \
  --entity-map-manifest manifests/canonical_source_metrics_faulty.json
```

The launcher writes deterministic shards named
`data/interim/process_metrics/shard-00000-of-00064.{jsonl,parquet}` with
matching evidence and manifests. Identical reruns resume; input, code,
semantics, benchmark, or entity-map drift is rejected unless `--restart` is
explicit. Checkpoint transactions bind the exact script, metric contract,
semantics, entity map, mode, and semantic policies, and hash their complete
metric/evidence payload. On success, the fail-closed consolidator atomically publishes exactly
289,839 rows to `data/processed/canonical_process_metrics.parquet` and a
complete `manifests/canonical_process_metrics.json`. It validates the frozen
assembler schema (25 authoritative values plus status, provenance, and the
released-ACCA sensitivity fields), exact
row IDs and shard assignment, all 25 per-metric statuses, null/status
consistency, algebraic aliases, and the canonical entity-map hash on every row.
It also holds the exclusive
`data/interim/repository_object_store_access.lock` lease for the entire shard
run and consolidation, because history extraction may materialize promised
blobs. Project source coverage with `--fetch-missing` uses the same exclusive
lease; read-only project inventory/index/benchmark stages use a shared lease.
Thus a later project fetch waits for process completion, while unlocked stale
lock files never prevent a run. The two legacy resolver lock descriptors are
checked separately because active resolvers predate this shared contract.
