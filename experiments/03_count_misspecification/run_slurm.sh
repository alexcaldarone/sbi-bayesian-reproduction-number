#!/usr/bin/env bash
#SBATCH --job-name=paper-03
#SBATCH --output=logs/paper_03_%j.out
#SBATCH --error=logs/paper_03_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="$REPO_ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo "Missing .venv. Run 'uv sync --frozen' from the repository root before sbatch." >&2
  exit 1
fi
cd "$REPO_ROOT"
"$PYTHON" experiments/03_count_misspecification/run.py "${1:-all}"
