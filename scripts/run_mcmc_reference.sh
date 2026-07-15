#!/bin/bash
#SBATCH --job-name=mcmc-reference
#SBATCH --output=logs/mcmc_reference_%A_%a.out
#SBATCH --error=logs/mcmc_reference_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
# 24G total with four CPUs; this cluster requires per-CPU memory requests.
#SBATCH --mem-per-cpu=6G

set -euo pipefail
mkdir -p logs

TASK_ARGS=("$@")
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  TASK_ARGS+=(--task-id "${SLURM_ARRAY_TASK_ID}")
fi

uv run python scripts/run_mcmc_reference.py "${TASK_ARGS[@]}"
