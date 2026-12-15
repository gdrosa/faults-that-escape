#!/usr/bin/env bash
# Rigenera le due prove di equivalenza delle process metrics, in SEQUENZA.
# process_metrics.py prende il lease esclusivo a ogni invocazione, quindi due
# benchmark in parallelo si bloccano a vicenda e falliscono tutti i campioni.
set -euo pipefail
cd "$(dirname "$0")/.."
stamp=$(date +%Y%m%dT%H%M%SZ)
echo "$stamp" > logs/process_equiv_stamp
for mode in line path-replay; do
  wd="data/interim/process_equiv_${mode}_${stamp}"
  out="results/validation/process_metric_runtime_benchmark_${mode}_${stamp}.json"
  echo "== $mode -> $wd"
  nice -n 5 python3 -u scripts/benchmark_process_metrics.py \
    --history-mode "$mode" --per-language 8 --timeout 1800 \
    --entity-map data/processed/canonical_source_metrics_faulty.parquet \
    --work-dir "$wd" --output "$out" >> "logs/process_equiv_${mode}.log" 2>&1
  echo "== $mode finito"
done
echo "PROVE COMPLETATE stamp=$stamp"
