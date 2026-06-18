#!/usr/bin/env bash
#SBATCH --job-name=sbc_LI_embedded
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=64G
#SBATCH --output=logs/sbc_LI_embedded_%j.out
#SBATCH --error=logs/sbc_LI_embedded_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --mem-per-gpu=64G

# Simulation study for the joint (L, I) flow (W1): SBC + coverage for R AND infections,
# plus the I posterior over several independent ground-truth epidemics.
# Hyperparameters are passed through to the Python module as flags, e.g.:
#   sbatch scripts/sbc_LI_embedded.sh --device cuda --n-train 50000
#   sbatch scripts/sbc_LI_embedded.sh --phi 0.95 --sigma 0.08 --mean-kind flat
#   sbatch scripts/sbc_LI_embedded.sh --seed-grid 0,1,2,3,4,5,6,7,8
# See `python -m scripts.sbc_LI_embedded --help` for all options.

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"

echo "Using Python: $PY"
"$PY" --version

exec "$PY" -m scripts.sbc_LI_embedded --tag "$SLURM_JOB_ID" --device cuda "$@"
