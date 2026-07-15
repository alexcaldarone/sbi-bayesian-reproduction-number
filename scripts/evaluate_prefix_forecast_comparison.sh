#!/bin/bash
#SBATCH --job-name=prefix-forecast
#SBATCH --output=logs/prefix_forecast_%j.out
#SBATCH --error=logs/prefix_forecast_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p logs
uv run python scripts/evaluate_prefix_forecast_comparison.py "$@"
