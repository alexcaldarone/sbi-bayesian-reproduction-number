#!/usr/bin/env bash
#SBATCH --job-name=train_sbi_ou
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/sbc_real_r_L_tau_embedded_%j.out
#SBATCH --error=logs/sbc_real_r_L_tau_embedded_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1

# Hyperparameters pass through to the Python module, e.g.:
#   sbatch scripts/train_sbi_ou.sh --n-sims 50000 --num-transforms 8
#   sbatch scripts/train_sbi_ou.sh --lstm-hidden 256 --no-bidirectional
#   sbatch scripts/train_sbi_ou.sh --mean-kind smooth --real-data
# See `python -m scripts.train_sbi_ou --help` for all options.

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"

echo "Using Python: $PY"
"$PY" --version

exec "$PY" -m scripts.train_sbi_ou --tag "$SLURM_JOB_ID" "$@"
