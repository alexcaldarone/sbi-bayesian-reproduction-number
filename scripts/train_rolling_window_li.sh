#!/usr/bin/env bash
#SBATCH --job-name=train_rolling_li
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/train_rolling_li_%A_%a.out
#SBATCH --error=logs/train_rolling_li_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --gpus=1

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs
PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"

args=("$@")
has_model=false
for arg in "${args[@]}"; do
  if [[ "$arg" == "--model" || "$arg" == --model=* ]]; then
    has_model=true
  fi
done
if [[ "$has_model" == false ]]; then
  models=(flow_matching discrete_nf ar_li transformer_ar_li)
  if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "pass --model or submit with: sbatch --array=0-3 $0 --dataset PATH" >&2
    exit 2
  fi
  args+=(--model "${models[$SLURM_ARRAY_TASK_ID]}")
fi

exec "$PY" -m scripts.train_rolling_window_li --tag "${SLURM_JOB_ID:-local}" "${args[@]}"
