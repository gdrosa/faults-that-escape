#!/usr/bin/env bash
# Da eseguire sulla macchina remota, dentro il bundle scaricato da git.
# Idempotente: si puo' rilanciare dopo un'interruzione e riprende dai checkpoint.
set -euo pipefail
cd "$(dirname "$0")"
read -r FIRST LAST < SHARD_RANGE
WORKERS=${1:-10}
MEM_HIGH=${2:-25G}
MEM_MAX=${3:-28G}

echo "== 1/4 ricomposizione parquet"
for dst in data/interim/source_record_ledger.parquet \
           data/processed/canonical_source_metrics_faulty.parquet; do
  [ -f "$dst" ] && { echo "   $dst gia' presente"; continue; }
  cat "$dst".part.* > "$dst" && rm -f "$dst".part.*
  echo "   $dst ricomposto"
done

echo "== 2/4 verifica hash"
# Se un hash non torna, gli shard prodotti qui verrebbero RIFIUTATI al merge:
# completed_shard() confronta questi stessi hash. Fermarsi ora costa minuti,
# accorgersene dopo costa l'intera corsa.
sha256sum -c SHA256SUMS || { echo "HASH NON CORRISPONDENTI: bundle corrotto o incompleto"; exit 1; }

echo "== 3/4 clonazione repo sorgente (~38 GB, lunga la prima volta)"
python3 -u scripts/materialize_repositories.py \
  --input data/interim/source_file_requests.parquet \
  --cache-dir cache/repositories \
  --alias-config config/repository_aliases.yaml \
  --workers 4 --batch-size 20

echo "== 4/4 calcolo shard $FIRST-$LAST con $WORKERS worker"
# NOTA ONESTA: --shard-index esclude --full-pass, e solo --full-pass esegue
# benchmark_approval(). Quindi questa corsa NON ripassa dal gate di produzione.
# E' accettabile perche' il gate ha gia' approvato ESATTAMENTE questo codice e
# questi input (SHA256SUMS lo verifica sopra) e perche' gli artefatti prodotti
# qui vengono comunque rivalidati al rientro da offload_merge.sh. Cio' che NON
# viene verificato e' la capacita' di QUESTA macchina: i tetti di memoria e il
# numero di worker qui sotto sono assunti, non misurati. Se questa macchina e'
# sensibilmente piu' piccola, abbassa $WORKERS.
shard_args=()
for i in $(seq "$FIRST" "$LAST"); do shard_args+=(--shard-index "$i"); done

# Il tetto di memoria NON e' conservativo per scelta: sui repo grandi ogni
# worker vuole ~1,9 GB e un memory.high troppo basso manda il cgroup in reclaim
# continuo, azzera la page cache e fa crollare il throughput di 10x.
runner=(python3 -u scripts/run_process_metric_shards.py
        --history-cache-dir cache/process_path_history_prod
        --max-workers "$WORKERS" --engine-workers 1
        --no-consolidate "${shard_args[@]}")

if command -v systemd-run >/dev/null && systemctl --user show-environment >/dev/null 2>&1; then
  systemd-run --user --scope --unit=processoffload.scope \
    -p MemoryHigh="$MEM_HIGH" -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 \
    nice -n 5 "${runner[@]}"
else
  echo "   systemd-run non disponibile: niente tetto di memoria, sorveglia la RAM"
  nice -n 5 "${runner[@]}"
fi

echo
echo "== FATTO. Rimanda indietro solo:"
ls -la data/interim/process_metrics/shard-*.parquet data/interim/process_metrics/shard-*.manifest.json 2>/dev/null | tail -5
du -ch data/interim/process_metrics/shard-*.parquet data/interim/process_metrics/shard-*.manifest.json 2>/dev/null | tail -1
