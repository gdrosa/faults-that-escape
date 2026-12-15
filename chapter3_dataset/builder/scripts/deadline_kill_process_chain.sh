#!/usr/bin/env bash
# Tetto di tempo assoluto sulla catena process (rerun equivalenza + gate).
# Uccide per unita' systemd e per albero di PID: mai pkill -f, che si
# auto-matcha e ammazza la shell chiamante.
set -uo pipefail
cd "$(dirname "$0")/.."
deadline=$1        # epoch seconds
chain_pid=$2
log=logs/deadline_kill.log
while [ "$(date +%s)" -lt "$deadline" ]; do
  if ! [ -d "/proc/$chain_pid" ] && ! systemctl --user is-active --quiet replayfix.scope; then
    echo "$(date +%FT%T) catena finita da sola, nessun kill" >> "$log"; exit 0
  fi
  sleep 30
done
echo "$(date +%FT%T) SCADENZA RAGGIUNTA: uccido la catena" >> "$log"
systemctl --user stop replayfix.scope 2>>"$log"
# discendenti del chain pid, dal piu' profondo
kids=$(pstree -p "$chain_pid" 2>/dev/null | grep -o '([0-9]\+)' | tr -d '()' | tac)
for p in $kids; do [ "$p" != "$chain_pid" ] && kill -9 "$p" 2>/dev/null; done
kill -9 "$chain_pid" 2>/dev/null
echo "$(date +%FT%T) catena uccisa" >> "$log"
