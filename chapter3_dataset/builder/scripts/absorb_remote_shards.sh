#!/usr/bin/env bash
# Riavvia l'orchestratore della .43 quando la .42 consegna shard che la .43 non
# ha ancora iniziato, cosi' li salta invece di rifarli.
#
# Perche' serve un riavvio: completed_shard() e' valutato UNA SOLA VOLTA,
# all'avvio, quando run_process_metric_shards.py costruisce la lista pending.
# Fondere uno shard mentre la corsa e' in volo non la cambia. Solo al riavvio
# successivo la lista viene ricalcolata e gli shard gia' presenti vengono
# saltati.
#
# Perche' conviene: se le due macchine calcolano lo stesso shard il risultato e'
# identico e il merge tiene quello gia' presente -- nessun problema di
# correttezza. Il costo e' il LEASE: finche' l'orchestratore non esce tiene
# LOCK_EX sull'object store e la fase project non puo' partire. Saltare il
# lavoro della .42 fa uscire la .43 circa 35 ore prima.
#
# Il riavvio costa poco: gli shard in volo riprendono dai checkpoint, quindi si
# perdono al massimo 25 righe ciascuno.
set -uo pipefail
cd "$(dirname "$0")/.."
EXPERIMENT=$(pwd -P)
OUT="$EXPERIMENT/data/interim/process_metrics"
LOG="$EXPERIMENT/logs/absorb_remote.log"
MIN_GAIN=${1:-3}          # non riavviare per meno di questi shard: il riavvio
                          # ha un costo fisso e batchare conviene
MIN_INTERVAL=${2:-14400}  # e comunque non piu' di una volta ogni 4 ore
last_restart=0

say() { printf '%s %s\n' "$(date -Is)" "$*" >> "$LOG"; }

while systemctl --user is-active processprod.scope >/dev/null 2>&1; do
  sleep 900
  # Shard che la .43 ha gia' dispatchato in QUESTA corsa: rifarli non si evita
  # piu', il riavvio non li salterebbe comunque perche' sono in volo.
  dispatched=$(grep -o '"event": "shard_started", "shard": [0-9]*' \
    "$EXPERIMENT/logs/process_production.log" 2>/dev/null | awk '{print $NF}' | sort -un)
  # Istante di avvio della corsa IN VOLO. Serve perche' "mai dispatchato" da solo
  # non basta: uno shard della .42 non viene dispatchato nemmeno DOPO che il
  # riavvio l'ha fatto saltare, quindi resterebbe a guadagno per sempre e
  # l'orchestratore si riavvierebbe ogni MIN_INTERVAL senza guadagnare nulla
  # (successo due volte il 2026-08-28). Cio' che conta e' se la corsa in volo
  # ignora l'esistenza dello shard, cioe' se e' comparso dopo il suo avvio.
  opid=$(ps -eo pid,comm,args | awk '$2 ~ /^python/ && /run_process_metric_shards\.py/ {print $1; exit}')
  [ -n "$opid" ] || { say "orchestratore non trovato: salto il controllo"; continue; }
  run_started=$(( $(date +%s) - $(ps -o etimes= -p "$opid" | tr -d ' ') ))
  gain=0
  for parquet in "$OUT"/shard-*-of-00064.parquet; do
    [ -e "$parquet" ] || continue
    # Gia' presente quando la corsa e' partita: l'ha gia' saltato da sola.
    [ "$(stat -c %Y "$parquet")" -gt "$run_started" ] || continue
    index=$(basename "$parquet" | sed 's/shard-0*\([0-9]\+\)-of.*/\1/')
    [ -z "$index" ] && index=0
    # Fra i nuovi, solo quelli che la .43 non ha dispatchato: i propri shard
    # chiusi in volo sono nel log e non vanno contati.
    grep -qx "$index" <<<"$dispatched" || gain=$((gain + 1))
  done
  now=$(date +%s)
  if [ "$gain" -lt "$MIN_GAIN" ]; then
    say "guadagno $gain shard, sotto la soglia $MIN_GAIN: non riavvio"
    continue
  fi
  if [ $((now - last_restart)) -lt "$MIN_INTERVAL" ]; then
    say "guadagno $gain shard ma ultimo riavvio $((( now - last_restart ) / 60)) min fa: aspetto"
    continue
  fi
  say "guadagno $gain shard non dispatchati: riavvio l'orchestratore"
  rows_before=$(cat "$OUT"/shard-*-of-00064.jsonl 2>/dev/null | wc -l)
  systemctl --user stop processprod.scope 2>/dev/null
  until [ "$(ps -eo args | grep -c '[p]rocess_metrics.py --ledger')" = "0" ]; do sleep 3; done
  # Tetti espliciti perche' il riavvio ricrea lo scope da zero: qualunque
  # memory.high impostato a caldo sullo scope precedente sparisce, e un default
  # piu' largo qui rimetterebbe la macchina dell'utente in swap. Vedi il
  # commento in launch_process_production.sh per la misura.
  nohup bash "$EXPERIMENT/scripts/launch_process_production.sh" 6 1 14G 20G \
    >> "$EXPERIMENT/logs/process_production.log" 2>&1 &
  sleep 45
  workers=$(ps -eo args | grep -c '[p]rocess_metrics.py --ledger')
  say "ripartita: $workers worker, righe $rows_before -> $(cat "$OUT"/shard-*-of-00064.jsonl 2>/dev/null | wc -l)"
  [ "$workers" -eq 0 ] && say "ATTENZIONE: nessun worker dopo il riavvio, controlla il log"
  last_restart=$now
done
say "orchestratore non piu' attivo: esco"
