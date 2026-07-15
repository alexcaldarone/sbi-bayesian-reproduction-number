#!/bin/bash
#SBATCH --job-name=poisson-negbin
#SBATCH --output=logs/poisson_negbin_%j.out
#SBATCH --error=logs/poisson_negbin_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
# 32G total with four CPUs; this cluster requires per-CPU memory requests.
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p logs
uv run python scripts/experiment_poisson_negbin_misspec.py "$@"
