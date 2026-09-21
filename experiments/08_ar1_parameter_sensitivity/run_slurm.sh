#!/usr/bin/env bash
#SBATCH --job-name=paper-08
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/paper_08_%j.out
#SBATCH --error=logs/paper_08_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
set -euo pipefail
REPO_ROOT="${PAPER_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PAPER_VENV="${PAPER_VENV:-$REPO_ROOT/.venv}"
PYTHON="$PAPER_VENV/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing Python environment at $PAPER_VENV. Use experiments/submit_all_slurm.sh." >&2
  exit 1
fi
cd "$REPO_ROOT"
"$PYTHON" "$REPO_ROOT/experiments/08_ar1_parameter_sensitivity/run.py" "${1:-all}"
