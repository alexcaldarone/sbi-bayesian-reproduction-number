#!/usr/bin/env bash
#SBATCH --job-name=paper-01
#SBATCH --time=08:00:00
#SBATCH --mem=32G
set -euo pipefail
uv run python experiments/01_paired_recovery/run.py "${1:-all}"
