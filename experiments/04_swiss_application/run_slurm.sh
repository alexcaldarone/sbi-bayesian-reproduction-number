#!/usr/bin/env bash
#SBATCH --job-name=paper-04
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=64G
#SBATCH --output=logs/paper_04_%j.out
#SBATCH --error=logs/paper_04_%j.err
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
"$PYTHON" experiments/04_swiss_application/run.py "${1:-all}"
