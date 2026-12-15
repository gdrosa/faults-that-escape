#!/usr/bin/env bash
# Catena completa: prove di equivalenza (sequenziali, il lease e' esclusivo),
# scarto degli artefatti non chiusi, validazione, benchmark-gate.
set -uo pipefail
cd "$(dirname "$0")/.."
bash scripts/run_process_equivalence_proofs.sh
stamp=$(cat logs/process_equiv_stamp)
B="data/interim/process_equiv_line_${stamp}"
R="data/interim/process_equiv_path-replay_${stamp}"
echo "== artefatti scartati:"
for f in "$R"/[0-9][0-9][0-9]-*.jsonl; do
  case "$f" in *.evidence.jsonl) continue;; esac
  [ -s "$f" ] && continue
  stem=$(basename "$f" .jsonl); echo "   $stem"; rm -f "$R/$stem".* "$B/$stem".*
done
echo "== validazione"
python3 scripts/validate_process_path_replay_equivalence.py \
  --baseline-dir "$B" --replay-dir "$R" \
  --output results/validation/process_path_replay_equivalence.json || true
python3 - <<'PY'
import json
from collections import Counter
d=json.load(open("results/validation/process_path_replay_equivalence.json"))
for k in ("full_validation_passed","sample_rows","strict_all_25_and_touch_equal_rows",
          "verified_replay_superset_rows","baseline_failure_recovered_rows",
          "common_touch_value_mismatches","baseline_only_touch_commits"):
    print(f"   {k} = {d.get(k)}")
print("   classificazioni:", dict(Counter(x["classification"] for x in d["cases"])))
print("   replay_status  :", dict(Counter(x["replay_status"] for x in d["cases"])))
PY
if ! python3 -c "import json,sys; sys.exit(0 if json.load(open('results/validation/process_path_replay_equivalence.json')).get('full_validation_passed') is True else 1)"; then
  echo "== EQUIVALENZA NON PASSATA: mi fermo qui"; exit 1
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
