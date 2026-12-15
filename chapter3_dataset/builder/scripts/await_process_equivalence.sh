#!/usr/bin/env bash
# Attende la fine di run_process_equivalence_proofs.sh (per PID, mai per
# pattern: pgrep -f si auto-matcha e uccide la shell chiamante) e poi valida.
set -uo pipefail
cd "$(dirname "$0")/.."
pid=$1
while [ -d "/proc/$pid" ]; do sleep 30; done
stamp=$(cat logs/process_equiv_stamp)
python3 scripts/validate_process_path_replay_equivalence.py \
  --baseline-dir "data/interim/process_equiv_line_${stamp}" \
  --replay-dir "data/interim/process_equiv_path-replay_${stamp}" \
  --output results/validation/process_path_replay_equivalence.json
