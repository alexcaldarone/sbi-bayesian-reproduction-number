#!/usr/bin/env bash
#SBATCH --job-name=paper-09
#SBATCH --time=12:00:00
#SBATCH --mem=32G
set -euo pipefail
uv run python experiments/09_eu_application/run.py "${1:-all}"
