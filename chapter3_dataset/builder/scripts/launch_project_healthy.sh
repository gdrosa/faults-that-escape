#!/usr/bin/env bash
# Come launch_project_windows.sh, ma differisce solo 006 e 011, le due
# partizioni che contengono gruppi di revisione non processabili su questa
# macchina.  Serve a finire il lavoro raggiungibile senza restare bloccati.
# Uso: launch_project_healthy.sh <unit> <high> <max> <window> <workers>
set -euo pipefail
cd "$(dirname "$0")/.."
unit=$1; high=$2; max=$3; window=$4; workers=$5
exec systemd-run --user --scope --unit="$unit" \
  -p MemoryHigh="$high" -p MemoryMax="$max" -p MemorySwapMax=0 \
  nice -n 12 ionice -c2 -n5 python3 -u scripts/run_project_metric_windows.py \
  --input-dir data/production/project_metric_request_shards/faulty \
  --output-root data/production/project_metric_outputs/faulty \
  --source-side faulty \
  --source-coverage-manifest manifests/project_source_coverage_faulty.json \
  --temporal-index-manifest manifests/project_temporal_index_faulty.json \
  --window "$window" --max-workers "$workers" \
  --defer-partition 6 --defer-partition 11 \
  --report results/validation/project_metric_windows_faulty.json
