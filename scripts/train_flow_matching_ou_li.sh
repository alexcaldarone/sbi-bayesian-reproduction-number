#!/usr/bin/env bash
#SBATCH --job-name=train_flow_matching_ou_li
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=32G
#SBATCH --output=logs/train_flow_matching_ou_li_%j.out
#SBATCH --error=logs/train_flow_matching_ou_li_%j.err
#SBATCH --time=48:00:00
#SBATCH --gpus=1

# Variable-length flow-matching posterior for joint (L, I, phi?, sigma?) inference.
# Hyperparameters are passed through, e.g.:
#   sbatch scripts/train_flow_matching_ou_li.sh --n-sims 50000 --n-epochs 80
#   sbatch scripts/train_flow_matching_ou_li.sh --min-T 60 --max-T 180 --n-ode-steps 100
#   sbatch scripts/train_flow_matching_ou_li.sh --d-model 256 --batch-size 64
#   sbatch scripts/train_flow_matching_ou_li.sh --infer-phi --infer-sigma
# For the reproducible three-run AR(1) extension, use
# `scripts/train_flow_matching_ar1_extensions.sh`.
# See `python -m scripts.train_flow_matching_ou_li --help` for all options.

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

mkdir -p logs

echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"

echo "Using Python: $PY"
"$PY" --version

exec "$PY" -m scripts.train_flow_matching_ou_li --tag "$SLURM_JOB_ID" "$@"
