#!/usr/bin/env bash
#SBATCH --job-name=forecast_est_pred
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/forecast_est_pred_%j.out
#SBATCH --error=logs/forecast_est_pred_%j.err
#SBATCH --time=02:00:00
#SBATCH --gpus=1

# Estimation-vs-prediction forecast plot on FROZEN posteriors (inference only).
# Faithful forecast: condition up to a cutoff, then propagate log-R via the OU prior
# and push through the renewal equation. Works with flow_matching and/or discrete_nf.
# Pass the checkpoints + any overrides, e.g.:
#   sbatch scripts/forecast_estimation_prediction.sh \
#       --fm-checkpoint results/<run>/checkpoints/flow_matching_li.pt \
#       --nf-checkpoint results/<run>/checkpoints/posterior.pkl \
#       --models both --datasets both --cutoffs 60,75
# OU/observation params default to each checkpoint's sibling config.json.
# See `python scripts/forecast_estimation_prediction.py --help` for all options.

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

exec "$PY" scripts/forecast_estimation_prediction.py --tag "$SLURM_JOB_ID" "$@"
