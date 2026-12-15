#!/bin/bash
#SBATCH --job-name=tax-label
#SBATCH --output=slurm-tax-label-%j.out
#SBATCH --error=slurm-tax-label-%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus=1
# Adjust partition/account to the cluster:
##SBATCH --partition=gpu
##SBATCH --account=...

# Single-GPU job using the shared conda env. Everything is driven by
# start_classification.sh; pass run_labeling.py flags via EXTRA_ARGS.
#
#   sbatch slurm/label.sbatch                                  # full corpus
#   EXTRA_ARGS="--test" sbatch --export=ALL slurm/label.sbatch # benchmark run
#   MODEL=/scratch/gderosa/models/GLM-4.5-Air-AWQ sbatch --export=ALL slurm/label.sbatch
set -euo pipefail

cd /scratch/gderosa/residual-taxonomy-labeling

echo "[tax] host=$(hostname)"
# shellcheck disable=SC2086
./start_classification.sh ${EXTRA_ARGS:-}
echo "[tax] PASS"
