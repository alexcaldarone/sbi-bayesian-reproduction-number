#!/usr/bin/env bash
#SBATCH --job-name=paper-08
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/paper_08_%j.out
#SBATCH --error=logs/paper_08_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
set -euo pipefail
uv run python experiments/08_ar1_parameter_sensitivity/run.py "${1:-all}"
