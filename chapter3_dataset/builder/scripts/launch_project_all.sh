#!/usr/bin/env bash
# Orchestratore a finestre senza differimenti: tutte le partizioni residue in
# round-robin.  Da usare quando restano poche partizioni aperte, perche'
# concentrare i motori su una sola scala male (misurato: ~1600 righe/h contro
# ~3300 in round-robin).
# Uso: launch_project_all.sh <unit> <high> <max> <window> <workers>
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
  --report results/validation/project_metric_windows_faulty.json
