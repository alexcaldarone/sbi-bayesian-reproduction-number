#!/usr/bin/env bash
#SBATCH --job-name=paper-09
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/paper_09_%j.out
#SBATCH --error=logs/paper_09_%j.err
set -euo pipefail
uv run python experiments/09_eu_application/run.py "${1:-all}"
