#!/usr/bin/env bash
#SBATCH --job-name=eu_li_ou_pipeline
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=64G
#SBATCH --output=logs/eu_li_ou_pipeline_%j.out
#SBATCH --error=logs/eu_li_ou_pipeline_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1
#SBATCH --mem-per-gpu=64G

# Train the (L, I) flow on the OU-prior simulated dataset, then estimate R and
# infections for the EU countries. With no flags it runs the full job
# (--countries all --device auto). Extra flags are passed through to the Python
# script and override the defaults, e.g.:
#   sbatch scripts/eu_li_ou_pipeline.sh --countries Germany,France
#   sbatch scripts/eu_li_ou_pipeline.sh --num-sims 50000 --n-epochs 40
#   sbatch scripts/eu_li_ou_pipeline.sh --checkpoint results/<run>/checkpoints/li_ou_flow.pt
# See `.venv/bin/python scripts/eu_li_ou_pipeline.py --help` for all options.

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"

mkdir -p logs

echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"

echo "Using Python: $PY"
"$PY" --version

# Run by path (not `-m`): the script imports `from _common import ...`, which
# resolves only when scripts/ is on sys.path[0] (i.e. invoked as a file).
exec "$PY" scripts/eu_li_ou_pipeline.py "$@"
