#!/usr/bin/env bash
#SBATCH --job-name=train_sbi_ou_li
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/train_sbi_ou_li_%j.out
#SBATCH --error=logs/train_sbi_ou_li_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1

# Joint (L, I) normalizing-flow over the OU prior. Hyperparameters pass through, e.g.:
#   sbatch scripts/train_sbi_ou_li.sh --n-sims 50000 --num-transforms 8
#   sbatch scripts/train_sbi_ou_li.sh --density-estimator maf --lstm-hidden 256
#   sbatch scripts/train_sbi_ou_li.sh --mean-kind smooth --no-real-data
# See `python -m scripts.train_sbi_ou_li --help` for all options.

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"

echo "Using Python: $PY"
"$PY" --version

exec "$PY" -m scripts.train_sbi_ou_li --tag "$SLURM_JOB_ID" "$@"
