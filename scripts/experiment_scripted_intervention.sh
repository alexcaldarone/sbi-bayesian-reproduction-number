#!/usr/bin/env bash
#SBATCH --job-name=scripted_intervention
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/scripted_intervention_%j.out
#SBATCH --error=logs/scripted_intervention_%j.err
#SBATCH --time=06:00:00
#SBATCH --gpus=1

# Intervention / spike stress-test on a FROZEN posterior (inference only -- it does
# NOT retrain on the scenario). Works with --model {flow_matching, discrete_nf}.
# Pass --model, --checkpoint and any overrides, e.g.:
#   sbatch scripts/experiment_scripted_intervention.sh \
#       --model flow_matching --checkpoint results/<run>/checkpoints/flow_matching_li.pt --scenario all
#   sbatch scripts/experiment_scripted_intervention.sh \
#       --model discrete_nf --checkpoint results/<run>/checkpoints/posterior.pkl --scenario all
# Match --lam0/--observation(/--gamma) to the checkpoint's training.
# See `python scripts/experiment_scripted_intervention.py --help` for all options.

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

exec "$PY" scripts/experiment_scripted_intervention.py --tag "$SLURM_JOB_ID" "$@"
