#!/bin/bash
#SBATCH --job-name=prefix-forecast
#SBATCH --output=logs/prefix_forecast_%j.out
#SBATCH --error=logs/prefix_forecast_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
# 32G total with four CPUs; this cluster requires per-CPU memory requests.
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p logs
uv run python scripts/evaluate_prefix_forecast_comparison.py "$@"
