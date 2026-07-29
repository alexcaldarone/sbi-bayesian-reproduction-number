#!/usr/bin/env bash
#SBATCH --job-name=horizon-eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --time=120:00:00
#SBATCH --array=0-29%3
#SBATCH --output=logs/horizon_eval_%A_%a.out
#SBATCH --error=logs/horizon_eval_%A_%a.err

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs

IFS=',:' read -r -a HORIZON_VALUES <<< "${HORIZONS:-100,200,308,400,500}"
IFS=',:' read -r -a METHODS <<< "${METHODS:-bayesflow,cfm}"
IFS=',:' read -r -a SEEDS <<< "${TRAINING_SEEDS:-0,1,2}"
N_METHODS=${#METHODS[@]}
N_SEEDS=${#SEEDS[@]}
TOTAL=$((${#HORIZON_VALUES[@]} * N_METHODS * N_SEEDS))
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID >= TOTAL )); then
  echo "task $TASK_ID is outside 0..$((TOTAL - 1))" >&2
  exit 2
fi

SEED_INDEX=$((TASK_ID % N_SEEDS))
METHOD_INDEX=$(((TASK_ID / N_SEEDS) % N_METHODS))
HORIZON_INDEX=$((TASK_ID / (N_SEEDS * N_METHODS)))
T="${HORIZON_VALUES[$HORIZON_INDEX]}"
METHOD="${METHODS[$METHOD_INDEX]}"
SEED="${SEEDS[$SEED_INDEX]}"

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
DATASET="data/simulated/horizon_scaling/T$(printf '%04d' "$T")"
MODEL_ROOT="results/horizon_scaling/models/T$(printf '%04d' "$T")/$METHOD/seed$SEED"
OUTPUT="results/horizon_scaling/evaluation/T$(printf '%04d' "$T")/$METHOD/seed$SEED"
if [[ "$METHOD" == "bayesflow" ]]; then
  CHECKPOINT="$MODEL_ROOT/checkpoints/posterior.pkl"
else
  CHECKPOINT="$MODEL_ROOT/checkpoints/flow_matching_li.pt"
fi

EXTRA=()
if [[ "${SMOKE:-0}" == "1" ]]; then
  EXTRA+=(--smoke)
fi

"$PY" scripts/evaluate_horizon_scaling.py \
  --dataset "$DATASET" --method "$METHOD" --checkpoint "$CHECKPOINT" \
  --training-seed "$SEED" --output-dir "$OUTPUT" \
  --n-post "${N_POST:-1000}" --n-ode-steps "${N_ODE_STEPS:-100}" \
  --timing-datasets "${TIMING_DATASETS:-25}" \
  --timing-repetitions "${TIMING_REPETITIONS:-10}" \
  --device "${DEVICE:-cuda}" "${EXTRA[@]}"
