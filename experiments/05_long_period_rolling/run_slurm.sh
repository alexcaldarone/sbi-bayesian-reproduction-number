#!/usr/bin/env bash
#SBATCH --job-name=paper-05
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/paper_05_%j.out
#SBATCH --error=logs/paper_05_%j.err
#SBATCH --time=48:00:00
#SBATCH --gpus=1
set -euo pipefail
uv run python experiments/05_long_period_rolling/run.py "${1:-all}"
