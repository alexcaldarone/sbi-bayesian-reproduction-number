#!/usr/bin/env bash
#SBATCH --job-name=paper-03
#SBATCH --time=24:00:00
#SBATCH --mem=32G
set -euo pipefail
uv run python experiments/03_count_misspecification/run.py "${1:-all}"
