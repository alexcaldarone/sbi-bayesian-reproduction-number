#!/usr/bin/env bash
#SBATCH --job-name=sbi-simulate
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --mem=16G

set -euo pipefail
python scripts/simulate.py "$@"
