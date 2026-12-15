#!/bin/bash
# Fold whatever fetch_commit_evidence.py has collected so far into the augmented
# corpus, re-classify it, re-validate it, and refresh run_summary.json.  Safe to
# run while the fetch is still going: every step reads a checkpointed file and
# rewrites its output, so this is just a snapshot of the current state.
#
#   ./refresh_augmented.sh
#
# The fetch itself is separate and resumable (data/commit_evidence.jsonl):
#   GITHUB_TOKENS=$(tr -d '[:space:]' < /path/to/token) \
#     python fetch_commit_evidence.py --language all --residuality all --workers 3
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
CLASSIFIED=data_dist_classified/evidence_augmented_classified.jsonl
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

$PY merge_commit_evidence.py --output data/evidence_augmented.jsonl | tee "$work/merge.json"
$PY classify_all_records.py --input data/evidence_augmented.jsonl --output "$CLASSIFIED" \
    > "$work/classification.json"
$PY validate_classified_records.py --input data/evidence_augmented.jsonl --output "$CLASSIFIED" \
    > "$work/validation.json"

$PY -c '
import json, sys
work, path = sys.argv[1], "data_dist_classified/run_summary.json"
with open(path) as fh:
    summary = json.load(fh)
summary["evidence_augmented"] = {
    part: json.load(open(f"{work}/{part}.json"))
    for part in ("merge", "classification", "validation")
}
with open(path, "w") as fh:
    json.dump(summary, fh, indent=2)
    fh.write("\n")
print(json.dumps(summary["evidence_augmented"]["validation"]["violations"]), "violations")
' "$work"
