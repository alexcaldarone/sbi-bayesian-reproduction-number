#!/bin/bash
#SBATCH --job-name=intervention-compare
#SBATCH --output=logs/intervention_compare_%A_%a.out
#SBATCH --error=logs/intervention_compare_%A_%a.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p logs
uv run python scripts/experiment_intervention_mcmc_comparison.py "$@"
