#!/usr/bin/env bash
#SBATCH --job-name=paper-08
#SBATCH --time=24:00:00
#SBATCH --mem=32G
set -euo pipefail
uv run python experiments/08_ar1_parameter_sensitivity/run.py "${1:-all}"
