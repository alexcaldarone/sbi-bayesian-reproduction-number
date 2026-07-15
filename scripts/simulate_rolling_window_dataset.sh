#!/usr/bin/env bash
#SBATCH --job-name=simulate_rolling_windows
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/simulate_rolling_windows_%j.out
#SBATCH --error=logs/simulate_rolling_windows_%j.err
#SBATCH --time=12:00:00

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs
PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
exec "$PY" -m scripts.simulate_rolling_window_dataset "$@"
