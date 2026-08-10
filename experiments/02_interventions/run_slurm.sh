#!/usr/bin/env bash
#SBATCH --job-name=paper-02
#SBATCH --output=logs/paper_02_%j.out
#SBATCH --error=logs/paper_02_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PAPER_VENV="${PAPER_VENV:-$REPO_ROOT/.venv}"
PYTHON="$PAPER_VENV/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing Python environment at $PAPER_VENV. Use experiments/submit_all_slurm.sh." >&2
  exit 1
fi
cd "$REPO_ROOT"
"$PYTHON" experiments/02_interventions/run.py "${1:-all}"
