#!/bin/bash
# Run the taxonomy classification on one A100 80GB, inside the same shared
# conda env that bootstrap_cluster.sh prepared (see cluster_env.sh).
# Resumable: re-running continues where the output file stops.
#
#   ./start_classification.sh                                  # full corpus
#   ./start_classification.sh --test                           # 147-record benchmark
#   ./start_classification.sh --filter-residuality residual    # 4,815 residual faults first
#   ./start_classification.sh --dry-run --limit 2              # smoke test, no GPU
#   MODEL=/scratch/gderosa/models/GLM-4.5-Air-AWQ ./start_classification.sh
#
# Extra args go straight to run_labeling.py (see python run_labeling.py -h).
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source ./cluster_env.sh
taxenv_activate || { echo "shared env missing - run ./bootstrap_cluster.sh first"; exit 1; }

MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507}
EVIDENCE=${EVIDENCE:-data/evidence.jsonl}
case " $* " in *" --test "*) TESTRUN=1 ;; *) TESTRUN= ;; esac
# these load no model, so they must work with no weights and no GPU
case " $* " in *" --dry-run "*|*" --dump-schema "*) NOMODEL=1 ;; *) NOMODEL= ;; esac
# The run needs no network: the evidence ships with the clone and the weights
# are either a local directory or already in the hub cache. Offline by default
# so a missing checkpoint fails immediately instead of hanging on a fetch;
# HF_HUB_OFFLINE=0 ./start_classification.sh restores downloading.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
# a --test run must not land in the production labels file: resume would then
# skip those records in the real campaign
OUT=${OUT:-labels/${TESTRUN:+test_}$(basename "$MODEL" | tr '/' '_').jsonl}

[ -s "$EVIDENCE" ] || { echo "missing $EVIDENCE - run ./bootstrap_cluster.sh first"; exit 1; }
mkdir -p labels

echo "model:     $MODEL"
echo "hub cache: $HUGGINGFACE_HUB_CACHE (offline=$HF_HUB_OFFLINE)"
echo "evidence:  $EVIDENCE"
echo "output:    $OUT"
# Offline runs fail on a missing checkpoint anyway, but only after vLLM has
# started; say so now instead of a minute into an allocated GPU.
if [ -z "$NOMODEL" ] && [ ! -d "$MODEL" ] && [ "$HF_HUB_OFFLINE" != "0" ]; then
    cached="$HUGGINGFACE_HUB_CACHE/models--$(echo "$MODEL" | sed 's#/#--#g')"
    [ -d "$cached" ] || {
        echo "ERROR: $MODEL is not in $HUGGINGFACE_HUB_CACHE and is not a local"
        echo "directory. Download it where there is network, point HF_HOME or"
        echo "HUGGINGFACE_HUB_CACHE at the cache that holds it, or pass"
        echo "MODEL=/path/to/checkpoint. HF_HUB_OFFLINE=0 re-enables downloading."
        exit 1
    }
fi

# A100 80GB (Ampere) settings: BF16/AWQ, no FP8; prompts are <=~3k tokens,
# so 12288 context leaves ample room for the 800-token JSON answer.
exec python run_labeling.py \
    --model "$MODEL" \
    --tp "${TP:-1}" \
    --max-model-len "${MAX_LEN:-12288}" \
    --gpu-mem-util "${GPU_UTIL:-0.93}" \
    --chunk "${CHUNK:-512}" \
    --evidence "$EVIDENCE" \
    --out "$OUT" \
    "$@"
