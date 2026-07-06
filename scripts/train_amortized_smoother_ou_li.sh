#!/usr/bin/env bash
#SBATCH --job-name=train_amortized_smoother_ou_li
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/train_amortized_smoother_ou_li_%j.out
#SBATCH --error=logs/train_amortized_smoother_ou_li_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1

# Structured amortized smoother over the joint (L, I) OU-prior target.
# Hyperparameters are passed through, e.g.:
#   sbatch scripts/train_amortized_smoother_ou_li.sh --n-sims 50000 --n-epochs 40
#   sbatch scripts/train_amortized_smoother_ou_li.sh --mean-kind smooth --num-mixture-components 10
#   sbatch scripts/train_amortized_smoother_ou_li.sh --no-real-data
# See `python -m scripts.train_amortized_smoother_ou_li --help` for all options.

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

mkdir -p logs

echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"

echo "Using Python: $PY"
"$PY" --version

exec "$PY" -m scripts.train_amortized_smoother_ou_li --tag "$SLURM_JOB_ID" "$@"
