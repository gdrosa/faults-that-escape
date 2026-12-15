#!/usr/bin/env bash
# Registra la curva RSS-vs-eta dei motori di una partizione, per capire se la
# crescita e' graduale (finestra corta aiuta) o immediata (non aiuta).
set -u
S=${1:-011}
LOG=/mnt/ssd/giuseppe/tesi/material/experiments/full_population_metrics/logs/growth-$S.log
ENG=$(printf 'project_%s_index.py' source)
while true; do
  for p in $(pgrep -f "$ENG"); do
    tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | grep -q "shard-$S-of-032" || continue
    kb=$(awk '/^VmRSS:/{print $2}' /proc/$p/status 2>/dev/null) || continue
    echo "$(date +%FT%T) pid=$p eta=$(ps -o etimes= -p $p | tr -d ' ')s rss=$((kb/1024))MB" >> "$LOG"
  done
  sleep 60
done
