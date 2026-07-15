#!/bin/bash
#SBATCH --job-name=poisson-negbin
#SBATCH --output=logs/poisson_negbin_%j.out
#SBATCH --error=logs/poisson_negbin_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p logs
uv run python scripts/experiment_poisson_negbin_misspec.py "$@"
