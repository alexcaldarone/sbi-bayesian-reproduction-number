#!/usr/bin/env bash
#SBATCH --job-name=paper-06
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/paper_06_%j.out
#SBATCH --error=logs/paper_06_%j.err
set -euo pipefail
uv run python experiments/06_runtime/run.py "${1:-all}"
