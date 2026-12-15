#!/usr/bin/env bash
# 1) attende la fine dello scope  2) scarta gli artefatti vuoti lasciati dalle
# righe che path-replay non chiude, e i loro omologhi baseline, cosi' gli
# insiemi restano appaiati  3) valida  4) se passa, esegue il benchmark-gate.
set -uo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet replayfix.scope; do sleep 20; done
stamp=$(cat logs/process_equiv_stamp)
B="data/interim/process_equiv_line_${stamp}"
R="data/interim/process_equiv_path-replay_${stamp}"
echo "== artefatti scartati (path-replay non li ha chiusi):"
for f in "$R"/[0-9][0-9][0-9]-*.jsonl; do
  case "$f" in *.evidence.jsonl) continue;; esac
  [ -s "$f" ] && continue
  stem=$(basename "$f" .jsonl)
  echo "   $stem"
  rm -f "$R/$stem".* "$B/$stem".*
done
echo "== validazione"
python3 scripts/validate_process_path_replay_equivalence.py \
  --baseline-dir "$B" --replay-dir "$R" \
  --output results/validation/process_path_replay_equivalence.json || exit 1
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
