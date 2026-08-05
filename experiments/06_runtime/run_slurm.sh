#!/usr/bin/env bash
#SBATCH --job-name=paper-06
#SBATCH --time=08:00:00
#SBATCH --mem=32G
set -euo pipefail
uv run python experiments/06_runtime/run.py "${1:-all}"
