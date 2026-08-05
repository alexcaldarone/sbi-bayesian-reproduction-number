#!/usr/bin/env bash
#SBATCH --job-name=paper-04
#SBATCH --time=08:00:00
#SBATCH --mem=32G
set -euo pipefail
uv run python experiments/04_swiss_application/run.py "${1:-all}"
