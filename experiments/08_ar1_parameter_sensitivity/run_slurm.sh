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
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing .venv. Run 'uv sync --frozen' from the repository root before sbatch." >&2
  exit 1
fi
cd "$REPO_ROOT"
"$PYTHON" experiments/08_ar1_parameter_sensitivity/run.py "${1:-all}"
