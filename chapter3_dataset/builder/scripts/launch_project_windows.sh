#!/usr/bin/env bash
# Avvia l'orchestratore a finestre delle project metrics dentro uno scope
# systemd con tetti di memoria espliciti.
# Uso: launch_project_windows.sh <unit> <high> <max> <window> <workers>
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
  --defer-partition 12 --defer-partition 6 --defer-partition 22 \
  --defer-partition 10 --defer-partition 1 \
  --report results/validation/project_metric_windows_faulty.json
