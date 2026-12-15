#!/bin/bash
# Kill the largest project engine whenever the engines together cross the memory
# budget.  Without this the box goes to reclaim thrash: engines land in D-state,
# throughput collapses to near zero and swap climbs.  A controlled kill costs at
# most one window (the orchestrator retries it in a later pass), while the cgroup
# OOM killer picks its victim arbitrarily and can take down the whole run.
# Runs detached so it outlives the session that started it.
set -u
LIMIT_KB=${1:-20971520}
# ponytail: un singolo motore che si gonfia a 8-10 GB strozza tutti gli altri
# molto prima che la somma superi LIMIT_KB, perche inchioda il cgroup a
# memory.high.  Il tetto per-motore lo prende subito.  Alzarlo se una finestra
# legittima non chiude mai sotto questa soglia.
PER_KB=${2:-7340032}
LOG=/mnt/ssd/giuseppe/tesi/material/experiments/full_population_metrics/logs/project_watchdog.log
ENG=$(printf 'project_%s_index.py' source)
while true; do
  sleep 60
  pgrep -f "$ENG" > /dev/null 2>&1 || continue
  TOT=0; BIG=""; BIGKB=0
  for p in $(pgrep -f "$ENG"); do
    KB=$(awk '/^VmRSS:/{print $2}' /proc/$p/status 2>/dev/null) || continue
    [ -z "$KB" ] && continue
    TOT=$((TOT+KB))
    [ "$KB" -gt "$BIGKB" ] && { BIGKB=$KB; BIG=$p; }
    if [ "$KB" -gt "$PER_KB" ]; then
      SH=$(tr '\0' '\n' < /proc/$p/cmdline 2>/dev/null | grep -o 'shard-[0-9]*-of-[0-9]*' | head -1)
      kill -9 "$p" 2>/dev/null
      echo "$(date +%FT%T) ucciso $SH pid=$p rss=$((KB/1024))MB (tetto per-motore $((PER_KB/1024))MB)" >> "$LOG"
    fi
  done
  if [ "$TOT" -gt "$LIMIT_KB" ] && [ -n "$BIG" ]; then
    SH=$(tr '\0' '\n' < /proc/$BIG/cmdline 2>/dev/null | grep -o 'shard-[0-9]*-of-[0-9]*' | head -1)
    kill -9 "$BIG" 2>/dev/null
    echo "$(date +%FT%T) ucciso $SH pid=$BIG rss=$((BIGKB/1024))MB totale=$((TOT/1024))MB" >> "$LOG"
  fi
done
