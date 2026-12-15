#!/usr/bin/env bash
# Limite sulla riga bloccata: se non finisce entro la scadenza, ferma lo scope
# e lascia gli artefatti vuoti, che il chiamante rimuovera'.
set -uo pipefail
cd "$(dirname "$0")/.."
deadline=$1
while [ "$(date +%s)" -lt "$deadline" ]; do
  systemctl --user is-active --quiet replayfix.scope || { echo "$(date +%FT%T) finita da sola" >> logs/bound_row.log; exit 0; }
  sleep 20
done
echo "$(date +%FT%T) scadenza: fermo replayfix.scope" >> logs/bound_row.log
systemctl --user stop replayfix.scope
