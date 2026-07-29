#!/usr/bin/env bash
# Submit the fixed-horizon experiment as dependency-linked Slurm arrays.
#
# Environment overrides:
#   HORIZONS=100,200,308,400,500
#   TRAINING_SEEDS=0,1,2

set -euo pipefail

HORIZONS="${HORIZONS:-100,200,308,400,500}"
TRAINING_SEEDS="${TRAINING_SEEDS:-0,1,2}"
IFS=',:' read -r -a HORIZON_VALUES <<< "$HORIZONS"
IFS=',:' read -r -a SEED_VALUES <<< "$TRAINING_SEEDS"
N_HORIZONS=${#HORIZON_VALUES[@]}
N_SEEDS=${#SEED_VALUES[@]}
N_MODEL_TASKS=$((N_HORIZONS * 2 * N_SEEDS))

HORIZONS_EXPORT="${HORIZONS//,/:}"
SEEDS_EXPORT="${TRAINING_SEEDS//,/:}"
COMMON_EXPORT="ALL,HORIZONS=$HORIZONS_EXPORT,TRAINING_SEEDS=$SEEDS_EXPORT"
SIM_JOB=$(sbatch --parsable --array="0-$((N_HORIZONS - 1))%2" \
  --export="$COMMON_EXPORT" scripts/simulate_horizon_scaling.sh)
TRAIN_JOB=$(sbatch --parsable --dependency="afterok:$SIM_JOB" \
  --array="0-$((N_MODEL_TASKS - 1))%3" --export="$COMMON_EXPORT" \
  scripts/train_horizon_scaling.sh)
EVAL_JOB=$(sbatch --parsable --dependency="afterok:$TRAIN_JOB" \
  --array="0-$((N_MODEL_TASKS - 1))%3" --export="$COMMON_EXPORT" \
  scripts/evaluate_horizon_scaling.sh)

echo "simulation_job=$SIM_JOB"
echo "training_job=$TRAIN_JOB"
echo "evaluation_job=$EVAL_JOB"

SUMMARY_JOB=$(sbatch --parsable --dependency="afterok:$EVAL_JOB" \
  scripts/summarize_horizon_scaling.sh)
echo "summary_job=$SUMMARY_JOB"
