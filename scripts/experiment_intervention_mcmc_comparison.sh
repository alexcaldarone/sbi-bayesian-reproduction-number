#!/bin/bash
#SBATCH --job-name=intervention-compare
#SBATCH --output=logs/intervention_compare_%A_%a.out
#SBATCH --error=logs/intervention_compare_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
# 32G total with four CPUs; this cluster requires per-CPU memory requests.
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p logs
uv run python scripts/experiment_intervention_mcmc_comparison.py "$@"
