#!/usr/bin/env bash
#SBATCH --job-name=paper-07
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --time=120:00:00
#SBATCH --output=logs/paper_07_%j.out
#SBATCH --error=logs/paper_07_%j.err
set -euo pipefail
REPO_ROOT="${PAPER_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PAPER_VENV="${PAPER_VENV:-$REPO_ROOT/.venv}"
PYTHON="$PAPER_VENV/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing Python environment at $PAPER_VENV. Use experiments/submit_all_slurm.sh." >&2
  exit 1
fi
cd "$REPO_ROOT"
"$PYTHON" "$REPO_ROOT/experiments/07_horizon_scaling/run.py" "${1:-all}"
