#!/bin/bash
#SBATCH --job-name=prefix-bayesflow
#SBATCH --output=logs/prefix_bayesflow_%j.out
#SBATCH --error=logs/prefix_bayesflow_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
# 48G total with four CPUs; this cluster requires per-CPU memory requests.
#SBATCH --mem-per-cpu=12G
#SBATCH --gres=gpu:1

set -euo pipefail
mkdir -p logs
uv run python scripts/train_prefix_bayesflow_li.py "$@"
