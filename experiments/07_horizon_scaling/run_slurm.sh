#!/usr/bin/env bash
#SBATCH --job-name=paper-07
#SBATCH --time=24:00:00
#SBATCH --mem=64G
set -euo pipefail
uv run python experiments/07_horizon_scaling/run.py "${1:-all}"
