#!/usr/bin/env bash
# Traccia di avanzamento + guardiano del throttling di memoria.
# Una riga ogni 15 min: timestamp, righe, eventi memory.high cumulativi.
# Il costo per riga varia di ordini di grandezza, quindi le finestre corte non
# dicono niente: serve l'orizzonte lungo. La colonna high e' la sentinella --
# se cresce di milioni fra due righe la corsa e' in reclaim, non al lavoro.
cd "$(dirname "$0")/.."
prev=""
while pgrep -f run_process_metric_shards.py >/dev/null; do
  cg=$(systemctl --user show processprod.scope -p ControlGroup --value 2>/dev/null)
  high=$(awk '/^high /{print $2}' "/sys/fs/cgroup$cg/memory.events" 2>/dev/null || echo 0)
  rows=$(cat data/interim/process_metrics/shard-*-of-00064.jsonl 2>/dev/null | wc -l)
  printf '%s %s %s\n' "$(date +%s)" "$rows" "$high" >> logs/process_progress.tsv
  if [ -n "$prev" ] && [ "$((high - prev))" -gt 1000000 ]; then
    printf '%s THROTTLE_ALLARME delta_high=%s\n' "$(date +%s)" "$((high - prev))" \
      >> logs/process_throttle_alarm.log
  fi
  prev=$high
  sleep 900
done
