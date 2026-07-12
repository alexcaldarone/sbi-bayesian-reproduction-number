#!/usr/bin/env bash
#SBATCH --job-name=paired_t100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/paired_t100_%j.out
#SBATCH --error=logs/paired_t100_%j.err
#SBATCH --time=12:00:00
#SBATCH --gpus=1

# Main paper comparison: both frozen models are evaluated on the same 200
# T=100 epidemics with 2,000 posterior draws. Arguments pass through to Python.

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"
echo "Using Python: $PY"
"$PY" --version

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$PY" -m scripts.evaluate_paired_t100 --tag "$SLURM_JOB_ID" "$@"
