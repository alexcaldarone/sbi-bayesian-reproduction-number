#!/usr/bin/env bash
#SBATCH --job-name=paper-05
#SBATCH --time=24:00:00
#SBATCH --mem=32G
set -euo pipefail
uv run python experiments/05_long_period_rolling/run.py "${1:-all}"
