#!/usr/bin/env bash
#SBATCH --job-name=eval_rolling_li
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/eval_rolling_li_%j.out
#SBATCH --error=logs/eval_rolling_li_%j.err
#SBATCH --time=48:00:00
#SBATCH --gpus=1

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs
PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
exec "$PY" -m scripts.evaluate_rolling_window_li --tag "${SLURM_JOB_ID:-local}" "$@"
