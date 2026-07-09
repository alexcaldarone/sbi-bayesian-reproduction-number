#!/usr/bin/env bash
#SBATCH --job-name=sbc_LI_transformer_CH
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=64G
#SBATCH --output=logs/sbc_LI_transformer_CH_%j.out
#SBATCH --error=logs/sbc_LI_transformer_CH_%j.err
#SBATCH --time=24:00:00
#SBATCH --gpus=1

# Train the transformer-conditioned (L, I) flow on simulated OU/AR(1) epidemics,
# run held-out SBC/coverage, then apply to the Swiss CH detections and compare
# posterior R against data/raw/R_true_cache.json.
#
# Example overrides:
#   sbatch scripts/sbc_LI_transformer_CH.sh --n-train 50000 --n-epochs 40
#   sbatch scripts/sbc_LI_transformer_CH.sh --d-model 256 --n-heads 8
#   sbatch scripts/sbc_LI_transformer_CH.sh --no-delay-bias

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs

echo "Running from: $(pwd)"
echo "Job ID: $SLURM_JOB_ID"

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

exec "$PY" -m scripts.sbc_LI_embedded \
  --model li_transformer_flow \
  --device cuda \
  --tag "sbc_LI_transformer_CH_${SLURM_JOB_ID}" \
  "$@"
