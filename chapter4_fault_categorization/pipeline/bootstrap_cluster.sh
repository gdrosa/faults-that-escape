#!/bin/bash
# One-shot cluster setup: shared conda env + vLLM + evidence data + model.
# Idempotent: safe to re-run; every step skips work already done.
# Paths (conda root, shared env, HF cache, models dir) come from
# cluster_env.sh, which start_classification.sh sources too.
#
#   ./bootstrap_cluster.sh                 # full setup, default model
#   MODEL=Qwen/Qwen3-32B ./bootstrap_cluster.sh
#   MODEL=/scratch/gderosa/models/GLM-4.5-Air-AWQ ./bootstrap_cluster.sh
#   SKIP_MODEL=1 ./bootstrap_cluster.sh    # everything except weights
#
# Knobs: MODEL (HF id or local dir), CONDA_ROOT, CONDA_ENV, SKIP_PIP,
#        SKIP_MODEL, HF_TOKEN (only for gated models)
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source ./cluster_env.sh

MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}

echo "== [1/4] environment checks =="
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "WARNING: nvidia-smi not found (fine on a login node; needed to run)"
fi

echo "== [2/4] shared conda env: $CONDA_ENV =="
if ! taxenv_activate; then
    echo "env not found, creating"
    # The shared package cache lives under scratch/tmp and can rot (purged
    # files inside extracted packages -> CondaVerificationError). On failure,
    # remove exactly the corrupted cache entries and retry.
    for attempt in 1 2 3; do
        log=$(mktemp)
        if taxenv_create 2>&1 | tee "$log"; then
            rm -f "$log"
            break
        fi
        bad=$(grep -oE "located at [^[:space:]]+" "$log" | awk '{print $3}' | sort -u)
        rm -f "$log"
        if [ -z "$bad" ] || [ "$attempt" -eq 3 ]; then
            echo "conda env creation failed (attempt $attempt)"; exit 1
        fi
        echo "removing corrupted package cache entries and retrying:"
        echo "$bad"
        # shellcheck disable=SC2086
        rm -rf $bad
        conda clean -y --tarballs >/dev/null 2>&1 || true
    done
    taxenv_activate
fi
python - <<'EOF'
import sys
assert sys.version_info >= (3, 10), f"need python>=3.10, have {sys.version}"
print(f"python {sys.version.split()[0]} at {sys.executable}")
EOF
if [ -z "${SKIP_PIP:-}" ]; then
    pip install -q -U pip
    pip install -q -U vllm huggingface_hub
    python -c 'import vllm; print(f"vllm {vllm.__version__} OK")'
else
    echo "SKIP_PIP set, skipping"
fi

echo "== [3/4] evidence data =="
# Re-unpack whenever the shipped archive is newer than what is on disk: after a
# git pull the old data/evidence.jsonl is still there and would otherwise be
# used silently, which now means missing heuristic fields and missing ODC
# priors rather than a visible failure.
if [ -s data/evidence.jsonl ] && [ ! data_dist/evidence.jsonl.gz -nt data/evidence.jsonl ]; then
    echo "data/evidence.jsonl is current ($(du -h data/evidence.jsonl | cut -f1))"
else
    [ -s data/evidence.jsonl ] && echo "shipped archive is newer, replacing data/evidence.jsonl"
    mkdir -p data
    (cd data_dist && sha256sum -c SHA256SUMS)
    gunzip -c data_dist/evidence.jsonl.gz > data/evidence.jsonl
    echo "unpacked $(wc -l < data/evidence.jsonl) records -> data/evidence.jsonl"
fi
python - <<'EOF'
import json
r = json.loads(open("data/evidence.jsonl", encoding="utf-8").readline())
missing = [f for f in ("commit_message_heuristic", "issue_message_heuristic",
                       "fault_type_prior", "issue_link") if f not in r]
raise SystemExit(f"evidence.jsonl predates this code (no {', '.join(missing)}); "
                 "delete data/evidence.jsonl and re-run" if missing else 0)
EOF

echo "== [4/4] model: $MODEL =="
if [ -n "${SKIP_MODEL:-}" ]; then
    echo "SKIP_MODEL set, skipping"
elif [ -d "$MODEL" ]; then
    echo "local checkpoint directory, nothing to download"
elif [ -d "$MODELS_DIR/$MODEL" ]; then
    echo "found at $MODELS_DIR/$MODEL; pass MODEL=$MODELS_DIR/$MODEL to use it"
else
    # huggingface_hub >= 1.x ships `hf`; `huggingface-cli` is removed there
    if command -v hf >/dev/null; then
        hf download "$MODEL" >/dev/null
    else
        huggingface-cli download "$MODEL" >/dev/null
    fi
    echo "cached under $HUGGINGFACE_HUB_CACHE"
fi

echo
echo "Bootstrap complete. Smoke tests:"
echo "  ./start_classification.sh --dry-run --limit 2   # no GPU needed"
echo "  ./start_classification.sh --test                # 400-record benchmark run"
echo "Real run:"
echo "  nohup ./start_classification.sh > run.log 2>&1 &"
