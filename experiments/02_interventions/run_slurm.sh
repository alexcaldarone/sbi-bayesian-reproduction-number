#!/usr/bin/env bash
#SBATCH --job-name=paper-02
#SBATCH --time=24:00:00
#SBATCH --mem=32G
set -euo pipefail
uv run python experiments/02_interventions/run.py "${1:-all}"
