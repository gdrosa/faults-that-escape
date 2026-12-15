#!/usr/bin/env bash
# Attende la fine di replayfix.scope (rerun + validazione equivalenza) e poi
# esegue il benchmark-gate. Il gate pretende una history-cache VUOTA per avere
# un limite a freddo, quindi usa una directory nuova che poi la produzione
# riusera' gia' calda.
set -uo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet replayfix.scope; do sleep 30; done
echo "== equivalenza:"
python3 - <<'PY'
import json
d=json.load(open("results/validation/process_path_replay_equivalence.json"))
for k in ("full_validation_passed","sample_rows","strict_all_25_and_touch_equal_rows",
          "verified_replay_superset_rows","baseline_failure_recovered_rows",
          "common_touch_value_mismatches","baseline_only_touch_commits"):
    print(f"   {k} = {d.get(k)}")
PY
if ! python3 -c "import json,sys; sys.exit(0 if json.load(open('results/validation/process_path_replay_equivalence.json')).get('full_validation_passed') is True else 1)"; then
  echo "== EQUIVALENZA NON PASSATA: non lancio il gate"; exit 1
fi
rm -rf cache/process_path_history_prod
echo "== benchmark-gate"
nice -n 5 ionice -c2 -n6 python3 -u scripts/benchmark_process_path_batches.py \
  --production-gate \
  --equivalence-report results/validation/process_path_replay_equivalence.json \
  --history-cache-dir cache/process_path_history_prod \
  --work-dir data/interim/process_path_batch_gate \
  --output results/validation/process_metric_path_batch_benchmark.json
echo "== GATE FINITO rc=$?"
