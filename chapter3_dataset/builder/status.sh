#!/bin/bash
# Compact pipeline status: running stages + key artifacts.
cd /mnt/ssd/giuseppe/tesi/material/experiments/full_population_metrics
echo "== running =="
ps -eo etime,pcpu,rss,args --no-headers 2>/dev/null | grep -E 'scripts/[a-z_]+\.py' | grep -v grep \
  | sed 's|python3 -u scripts/|
|; s| --.*||' | awk 'NF' | paste - - 2>/dev/null | head -12
ps -eo etime,pcpu,args --no-headers 2>/dev/null | grep -oE '(scripts/[a-z_]+\.py)' | sort | uniq -c
echo "== artifacts =="
for f in data/processed/canonical_source_metrics_faulty.parquet \
         data/processed/canonical_source_metrics_fixed.parquet \
         manifests/project_source_coverage_faulty.json manifests/project_source_coverage_fixed.json \
         manifests/project_temporal_index_faulty.json manifests/project_temporal_index_fixed.json \
         data/processed/canonical_project_metric_overrides_faulty.parquet \
         data/processed/canonical_project_metric_overrides_fixed.parquet \
         data/processed/canonical_process_metrics.parquet \
         data/processed/canonical_entropy_metrics.parquet \
         manifests/08_final_dataset_assembly.json manifests/09_final_dataset_validation.json \
         manifests/full_population_analysis/04_complete.json; do
  [ -e "$f" ] && echo "  OK   $f" || echo "  --   $f"
done
