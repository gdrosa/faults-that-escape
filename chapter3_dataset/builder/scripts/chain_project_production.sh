#!/bin/bash
# Wait for the running production gate, then launch the project metric run only
# if the gate actually approved it. Removes the human turnaround between the two
# stages without ever launching production on an unapproved report.
set -u
cd /mnt/ssd/giuseppe/tesi/material/experiments/full_population_metrics

GATE_PID="$1"
REPORT=results/validation/project_index_stratified_benchmark_faulty.json

while kill -0 "$GATE_PID" 2>/dev/null; do sleep 60; done

if [ ! -f "$REPORT" ]; then
  echo "CHAIN: gate uscito SENZA report - produzione non avviata"
  exit 1
fi

WORKERS=$(python3 -c "
import json
d = json.load(open('$REPORT'))
print(d['recommended_workers'] if d.get('full_launch_recommended') is True else '')
")

if [ -z "$WORKERS" ]; then
  echo "CHAIN: gate NON approvato - produzione non avviata"
  python3 -c "
import json
d = json.load(open('$REPORT'))
bad = [k for k, v in (d.get('production_requirements') or {}).items()
       if v is not True and k not in {'allowed_worker_range', 'discovery_gap_policy', 'cases_partial_index_by_parser_only'}]
print('CHAIN: requisiti falliti =', bad)
for w in d.get('worker_scaling', []):
    print(f\"CHAIN: w{w['workers']} cold={w['cold_success_count']}/{w['case_count']} warm={w['warm_success_count']}/{w['case_count']}\")
"
  exit 1
fi

echo "CHAIN: gate APPROVATO con $WORKERS worker - avvio produzione project"
systemd-run --user --scope -q --unit=projrun \
  -p MemoryHigh=16G -p MemoryMax=22G -p MemorySwapMax=0 \
  nice -n 15 ionice -c2 -n7 python3 -u scripts/run_project_metric_partitions.py \
  --input-dir data/production/project_metric_request_shards/faulty \
  --output-root data/production/project_metric_outputs/faulty \
  --source-side faulty --max-workers "$WORKERS" --shard-size 500 \
  --full-pass \
  --benchmark-report "$REPORT" \
  --source-coverage-manifest manifests/project_source_coverage_faulty.json \
  --temporal-index-manifest manifests/project_temporal_index_faulty.json \
  --manifest data/production/project_metric_outputs/faulty/partition_run_manifest.json \
  > logs/project_metric_production_faulty.log 2>&1
echo "CHAIN: produzione project terminata con exit $?"
