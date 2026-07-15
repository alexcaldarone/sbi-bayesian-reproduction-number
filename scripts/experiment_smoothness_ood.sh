#!/bin/bash
#SBATCH --job-name=smoothness-ood
#SBATCH --output=logs/smoothness_ood_%j.out
#SBATCH --error=logs/smoothness_ood_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p logs
uv run python scripts/experiment_smoothness_ood.py "$@"
