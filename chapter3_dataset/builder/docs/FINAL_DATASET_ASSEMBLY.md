# Final dataset assembly

`scripts/assemble_final_datasets.py` is the only publishing layer for the
completed metric population. It does not run an extractor and it never reads a
released numeric metric. Its inputs, expected snapshot counts, completion
manifests, and output paths are frozen in
`config/final_dataset_assembly.yaml`.

Run the preflight at any time:

```bash
python scripts/assemble_final_datasets.py preflight
```

The command writes
`results/coverage/final_dataset_assembly_preflight.json` and exits with status
2 while a required artifact is missing, incomplete, stale, schema-incompatible,
or has the wrong key set. In particular, the assembler does not read process
shards directly. It requires the atomically validated
`data/processed/canonical_process_metrics.parquet` and its `complete=true`
manifest. The same rule applies to both selected source sides and both sparse
project-index override tables. A sparse project table is accepted only when its
manifest proves exact equality with the corresponding project request table.
The issue-by-row table must likewise have a `complete=true` extraction
manifest. An offline-cache-only or request-capped table can preserve useful
null/status evidence, but it is an interim artifact and cannot satisfy the
publication gate merely because it has one row per ledger row.
The report's `blocked_artifacts` array gives the exact expected path, manifest,
row count (where dense), and complete required-column schema for every current
blocker; it is the machine-readable handoff between upstream stages and this
assembler. `manifests/final_dataset_assembly_preflight.json` hashes that report
and records that preflight launched no extractor and wrote no final dataset.

After preflight reports `ready_to_assemble=true`, publish the views with:

```bash
python scripts/assemble_final_datasets.py assemble
```

Existing final outputs are not replaced unless `--force` is supplied. The
assembly manifest is written last, so its presence with `complete=true` is the
publication commit marker.

## Published views

- `full_population_metrics_by_row.parquet`: every extractable released/local
  row, preserving `row_id` and duplicate lineage.
- `full_population_metrics_by_observation.parquet`: one deterministic
  `canonical_row_id` representative per stable `observation_id`, with all
  contributing row IDs retained as JSON.
- `clean_labelled_metrics_{unified,c_cpp,java,python}.parquet`: the
  observation-deduplicated residual/non-residual analysis population. Unknown
  and conflicting labels remain in the two full views and are excluded only
  here.
- `python_predictor_cohort_metrics.parquet`: exactly the 4,505 released Python
  predictor rows. The 11 revision-ambiguous rows remain present, receive no
  arbitrarily selected population metrics, and carry explicit ambiguity
  statuses.
- `repair_metrics_by_row.parquet`: all rows with faulty/fixed values, signed
  and absolute changes for the frozen 23-metric repair protocol, plus explicit
  pair and per-output status maps. Entropy faulty/fixed/delta evidence is
  retained separately in the same file.
- `repair_pairs_clean_observations.parquet`: clean, observation-deduplicated
  rows whose faulty and fixed source selections are both exactly matched.

Every main row has an exact 89-key `metric_status_map` and an exact 89-key
`metric_provenance_map`. Family-specific extractor status/evidence columns are
also preserved. Project-index metrics can only be populated by the seven-field
custom project override artifacts. Nulls remain null; no extraction failure,
inapplicability, unknown label, or unresolved membership is encoded as zero.

`data/processed/final_dataset_schema.json` describes every published Parquet
column and status-map contract. Coverage and cardinality tables are written to
`results/coverage/final_dataset_metric_coverage.csv` and
`final_dataset_view_counts.csv`. Checksums, input lineage, counts, and invariants
are recorded in `manifests/08_final_dataset_assembly.json`.
