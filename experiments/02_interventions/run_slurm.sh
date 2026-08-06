#!/usr/bin/env bash
#SBATCH --job-name=paper-02
#SBATCH --output=logs/paper_02_%j.out
#SBATCH --error=logs/paper_02_%j.err
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
set -euo pipefail
uv run python experiments/02_interventions/run.py "${1:-all}"
