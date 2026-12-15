#!/usr/bin/env bash
# Prepara il bundle da mettere su git per calcolare shard su un'altra macchina.
#
# Lo sharding e' per hash (row_id[:16] % 64), quindi gli shard sono indipendenti.
# Uno shard calcolato altrove si fonde qui se e solo se i cinque file che
# completed_shard() verifica sono BYTE-IDENTICI: estrattore, semantica,
# contratto metriche, ledger, mappa entita'. SHA256SUMS e' quella garanzia,
# non una formalita': se un hash non torna lo shard va rifatto, non aggiustato.
#
# Uso: bash scripts/offload_prepare.sh [dir-bundle] [shard-primo] [shard-ultimo]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-offload}
FIRST=${2:-40}
LAST=${3:-63}
CHUNK=90M   # sotto il limite di 100 MB per file di GitHub senza LFS

rm -rf "$OUT"
mkdir -p "$OUT"/{scripts,config,manifests,data/interim,data/processed,results/validation}

cp scripts/*.py "$OUT/scripts/"
cp config/*.yaml config/runtime_dependencies.json "$OUT/config/"
cp manifests/canonical_source_metrics_faulty.json "$OUT/manifests/"
cp results/validation/process_metric_path_batch_benchmark.json \
   results/validation/process_path_replay_equivalence.json "$OUT/results/validation/"
cp data/interim/source_file_requests.parquet "$OUT/data/interim/"
cp scripts/offload_run.sh "$OUT/"

# I due parquet grossi non stanno in un file solo su GitHub senza LFS.
for src in data/interim/source_record_ledger.parquet \
           data/processed/canonical_source_metrics_faulty.parquet; do
  split -b "$CHUNK" -d "$src" "$OUT/$src.part."
  echo "  spezzato $src -> $(ls "$OUT/$src".part.* | wc -l) parti"
done

# Gli hash sono sui file RICOMPOSTI, che sono quelli che il motore legge.
{
  sha256sum data/interim/source_record_ledger.parquet
  sha256sum data/processed/canonical_source_metrics_faulty.parquet
  sha256sum manifests/canonical_source_metrics_faulty.json
  sha256sum config/process_metric_semantics.yaml
  sha256sum config/paper_metric_union.yaml
  sha256sum scripts/process_metrics.py
} > "$OUT/SHA256SUMS"

printf '%s %s\n' "$FIRST" "$LAST" > "$OUT/SHARD_RANGE"

cat > "$OUT/README.md" <<EOF
# Offload process metrics — shard $FIRST-$LAST

Su questa macchina servono: python3 con pandas/pyarrow/tree-sitter, git, ~60 GB
di disco liberi (38 GB di repo + cache di storia) e rete verso GitHub.

    bash offload_run.sh

Fa tutto: ricompone i parquet, verifica gli hash, clona i 994 repo sorgente
(cloni parziali \`blob:none\`, ~38 GB) e calcola gli shard $FIRST-$LAST.

Al termine rimanda indietro SOLO questi file (~$(( (LAST-FIRST+1) )) MB in tutto):

    data/interim/process_metrics/shard-*.parquet
    data/interim/process_metrics/shard-*.manifest.json

I \`.jsonl\` restano qui: sono checkpoint locali, il consolidatore non li legge.
EOF

echo
echo "bundle in $OUT/  ($(du -sh "$OUT" | cut -f1)), shard $FIRST-$LAST"
echo "file piu' grande: $(find "$OUT" -type f -printf '%s %p\n' | sort -rn | head -1 | awk '{printf "%.0f MB  %s", $1/1048576, $2}')"
