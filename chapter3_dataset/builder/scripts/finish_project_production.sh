#!/bin/bash
# Drive the faulty project pass to completion.  Partitions on very large
# repositories grow past the memory budget and get killed, so the driver exits
# with them unfinished; each pass therefore retries with a smaller
# --chunk-groups, which caps how far the engine's in-memory index can grow.
# Every pass resumes: partitions already finished skip in minutes, and killed
# partitions keep every row written before the kill because their directory
# already holds a provenance manifest.  Stops as soon as the driver writes the
# partition manifest, which it does only when all 32 partitions succeeded.
set -u
cd /mnt/ssd/giuseppe/tesi/material/experiments/full_population_metrics
OUT=data/production/project_metric_outputs/faulty
MANIFEST=$OUT/partition_run_manifest.json

for CHUNK in 800 500 300 200 120 80 50 30; do
  # Parts with no manifest cannot prove signature compatibility, so the engine
  # refuses to resume from them.  Never synthesize a manifest: drop the rows.
  for d in $OUT/shard-*; do
    ls $d/run-*.manifest.json >/dev/null 2>&1 || rm -f $d/part-*.jsonl
  done
  rm -f $OUT/_logs/*.chunk-*.stderr.log
  echo "=== passata con --chunk-groups $CHUNK ($(date +%H:%M)) righe=$(cat $OUT/shard-*/part-*.jsonl 2>/dev/null | wc -l)"
  systemd-run --user --scope -q --unit=projfinish$CHUNK \
    -p MemoryHigh=21G -p MemoryMax=26G -p MemorySwapMax=0 \
    nice -n 10 ionice -c2 -n2 python3 -u scripts/run_project_metric_partitions.py \
    --input-dir data/production/project_metric_request_shards/faulty \
    --output-root $OUT --source-side faulty \
    --max-workers 5 --shard-size 25 --chunk-groups $CHUNK \
    --full-pass --skip-benchmark-gate \
    --source-coverage-manifest manifests/project_source_coverage_faulty.json \
    --temporal-index-manifest manifests/project_temporal_index_faulty.json \
    --manifest $MANIFEST >> logs/project_metric_production_faulty.log 2>&1
  echo "=== passata $CHUNK finita con exit $? righe=$(cat $OUT/shard-*/part-*.jsonl 2>/dev/null | wc -l)"
  if [ -f "$MANIFEST" ]; then
    echo "=== PRODUZIONE PROJECT COMPLETA con chunk $CHUNK"
    exit 0
  fi
done
echo "=== ESAURITE LE PASSATE senza manifest: restano partizioni non completabili"
exit 1
