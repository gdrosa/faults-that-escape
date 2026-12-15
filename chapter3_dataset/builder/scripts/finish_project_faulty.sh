#!/usr/bin/env bash
# Valida e consolida gli shard project del lato faulty.
# Da lanciare quando l'orchestratore a finestre ha chiuso tutte le partizioni.
# Non prende lease: sono entrambi passi di sola lettura sugli output.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/production/project_metric_outputs/faulty

echo "== validazione shard"
python3 scripts/validate_project_metric_shards.py \
  "$OUT"/shard-*-of-032/part-*.jsonl \
  --report results/validation/project_metric_shards_faulty.json

echo "== consolidamento"
python3 scripts/consolidate_project_metrics.py \
  --requests data/production/project_metric_requests_faulty.parquet \
  --project-shards "$OUT"/shard-*-of-032 \
  --source-side faulty \
  --output data/processed/canonical_project_metric_overrides_faulty.parquet \
  --manifest manifests/canonical_project_metric_overrides_faulty.json \
  --require-complete-source-coverage \
  --source-coverage-manifest manifests/project_source_coverage_faulty.json \
  --require-temporal-index \
  --temporal-index-manifest manifests/project_temporal_index_faulty.json \
  --request-dir data/production/project_metric_request_shards/faulty \
  --partition-manifest manifests/project_metric_request_partitions_faulty.json

echo "== verdetto"
python3 -c "
import json
m = json.load(open('manifests/canonical_project_metric_overrides_faulty.json'))
print('complete =', m.get('complete'))
for k in ('output_rows','missing_request_ids','unexpected_request_ids','duplicate_rows',
          'coverage_incomplete_output_rows','temporal_incomplete_output_rows'):
    if k in m:
        v = m[k]
        print(f'  {k} =', len(v) if isinstance(v, list) else v)
"
