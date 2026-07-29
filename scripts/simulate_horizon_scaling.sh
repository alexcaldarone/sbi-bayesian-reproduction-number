#!/usr/bin/env bash
#SBATCH --job-name=horizon-sim
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=48:00:00
#SBATCH --array=0-4%2
#SBATCH --output=logs/horizon_sim_%A_%a.out
#SBATCH --error=logs/horizon_sim_%A_%a.err

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs

IFS=',:' read -r -a HORIZON_VALUES <<< "${HORIZONS:-100,200,308,400,500}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID >= ${#HORIZON_VALUES[@]} )); then
  echo "task $TASK_ID is outside configured horizon list" >&2
  exit 2
fi
T="${HORIZON_VALUES[$TASK_ID]}"
PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

SMOKE_ARGS=()
if [[ "${SMOKE:-0}" == "1" ]]; then
  SMOKE_ARGS+=(--smoke)
fi

"$PY" scripts/simulate_horizon_scaling.py \
  --T "$T" \
  --n-train "${N_TRAIN:-100000}" \
  --n-validation "${N_VALIDATION:-2000}" \
  --n-test "${N_TEST:-200}" \
  --phi 0.95 --sigma 0.08 --mean-kind flat --lam0 300 \
  --observation poisson --seed "${DATA_SEED:-20260729}" \
  --output-dir "data/simulated/horizon_scaling/T$(printf '%04d' "$T")" \
  "${SMOKE_ARGS[@]}"
