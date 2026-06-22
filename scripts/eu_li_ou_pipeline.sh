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

# Resolve the Python interpreter. Priority:
#   1. $PYTHON_BIN (explicit override)
#   2. a local .venv in the submit dir
#   3. the .venv of the *main* checkout — git worktrees share .git but have no
#      .venv of their own, so resolve it via the common git dir's parent.
PY="${PYTHON_BIN:-}"
if [ -z "$PY" ]; then
  if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PY="$REPO_ROOT/.venv/bin/python"
  else
    COMMON_DIR="$(git -C "$REPO_ROOT" rev-parse --git-common-dir 2>/dev/null || true)"
    if [ -n "$COMMON_DIR" ]; then
      case "$COMMON_DIR" in /*) ;; *) COMMON_DIR="$REPO_ROOT/$COMMON_DIR" ;; esac
      MAIN_ROOT="$(cd "$(dirname "$COMMON_DIR")" && pwd)"
      [ -x "$MAIN_ROOT/.venv/bin/python" ] && PY="$MAIN_ROOT/.venv/bin/python"
    fi
  fi
fi
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
  echo "ERROR: no python venv found. Set PYTHON_BIN=/path/to/.venv/bin/python" >&2
  exit 1
fi

echo "Using Python: $PY"
"$PY" --version

# Run by path (not `-m`): the script imports `from _common import ...`, which
# resolves only when scripts/ is on sys.path[0] (i.e. invoked as a file).
exec "$PY" scripts/eu_li_ou_pipeline.py "$@"
