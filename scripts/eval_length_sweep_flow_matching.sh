#!/usr/bin/env bash
#SBATCH --job-name=length_sweep_fm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --output=logs/length_sweep_fm_%j.out
#SBATCH --error=logs/length_sweep_fm_%j.err
#SBATCH --time=06:00:00
#SBATCH --gpus=1

# Length sweep for a trained flow-matching (L, I) | D posterior (inference only;
# no retraining). Pass --checkpoint and any overrides, e.g.:
#   sbatch scripts/eval_length_sweep_flow_matching.sh \
#       --checkpoint results/<run>/checkpoints/flow_matching_li.pt \
#       --grid 60,80,100,120,140,160,180 --mean-kind smooth --lam0 300
# Match --phi/--sigma/--mean-kind/--lam0/--observation to the checkpoint's training.
# See `python scripts/eval_length_sweep_flow_matching.py --help` for all options.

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

exec "$PY" scripts/eval_length_sweep_flow_matching.py --tag "$SLURM_JOB_ID" "$@"
