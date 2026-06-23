#!/usr/bin/env bash
#SBATCH --job-name=sbc_real_r_L_tau_embedded
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/sbc_real_r_L_tau_embedded_%j.out
#SBATCH --error=logs/sbc_real_r_L_tau_embedded_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1

# Hyperparameters are passed through to the Python module as flags, e.g.:
#   sbatch scripts/sbc_real_r_L_tau_embedded.sh --n-train 50000
#   sbatch scripts/sbc_real_r_L_tau_embedded.sh --num-transforms 8 --hidden-features 128
#   sbatch scripts/sbc_real_r_L_tau_embedded.sh --tau2-concentration 3 --tau2-rate 0.003
#   sbatch scripts/sbc_real_r_L_tau_embedded.sh --max-num-epochs 200
# See `python -m scripts.sbc_real_r_L_tau_embedded --help` for all options.

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"

echo "Using Python: $PY"
"$PY" --version

exec "$PY" -m scripts.sbc_real_r_L_tau_embedded --tag "$SLURM_JOB_ID" "$@"
