#!/usr/bin/env bash
#SBATCH --job-name=obs_noise_grid
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=64G
#SBATCH --output=logs/obs_noise_grid_%j.out
#SBATCH --error=logs/obs_noise_grid_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --mem-per-gpu=64G

# Initial Poisson / negative-binomial observation-noise grid.
# Edit globals at the top of scripts/experiment_observation_noise_grid.py, then run:
#   sbatch scripts/experiment_observation_noise_grid.sh

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs

echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"

echo "Using Python: $PY"
"$PY" --version

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$PY" scripts/experiment_observation_noise_grid.py "$@"
