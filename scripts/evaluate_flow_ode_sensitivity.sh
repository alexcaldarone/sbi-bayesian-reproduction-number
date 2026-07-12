#!/usr/bin/env bash
#SBATCH --job-name=fm_ode_sensitivity
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=12G
#SBATCH --output=logs/fm_ode_sensitivity_%j.out
#SBATCH --error=logs/fm_ode_sensitivity_%j.err
#SBATCH --time=08:00:00
#SBATCH --gpus=1

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"
echo "Using Python: $PY"
"$PY" --version

export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m scripts.evaluate_flow_ode_sensitivity --tag "$SLURM_JOB_ID" "$@"
