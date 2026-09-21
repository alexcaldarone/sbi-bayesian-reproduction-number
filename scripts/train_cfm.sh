#!/usr/bin/env bash
#SBATCH --job-name=sbi-cfm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --mem=32G

set -euo pipefail
python scripts/train_cfm.py "$@"
