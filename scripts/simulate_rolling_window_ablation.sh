#!/usr/bin/env bash
#SBATCH --job-name=sim_roll_ablation
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --output=logs/sim_roll_ablation_%A_%a.out
#SBATCH --error=logs/sim_roll_ablation_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --array=0-2

# Generate the three matched rolling-window training populations used by the
# W={42,70,100} ablation.  Training remains a separate array because each W can
# be evaluated with several posterior architectures.
#
# Example:
#   sbatch scripts/simulate_rolling_window_ablation.sh
#   sbatch --export=ALL,N_TRAIN_WINDOWS=100000,N_VALIDATION_WINDOWS=10000 \
#       scripts/simulate_rolling_window_ablation.sh

set -euo pipefail

REPO_ROOT="$SLURM_SUBMIT_DIR"
cd "$REPO_ROOT"
mkdir -p logs
PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"

WINDOWS=(42 70 100)
TASK="${SLURM_ARRAY_TASK_ID:-0}"
if [[ "$TASK" -lt 0 || "$TASK" -ge "${#WINDOWS[@]}" ]]; then
  echo "SLURM_ARRAY_TASK_ID must be in 0..2" >&2
  exit 2
fi
W="${WINDOWS[$TASK]}"

DATA_ROOT="${ROLLING_DATA_ROOT:-data/simulated/rolling_windows_ablation}"
OUT_DIR="$DATA_ROOT/W${W}"
LENGTH_GRID="${LENGTH_GRID:-100,140}"
N_TRAIN_WINDOWS="${N_TRAIN_WINDOWS:-100000}"
N_VALIDATION_WINDOWS="${N_VALIDATION_WINDOWS:-10000}"
WINDOWS_PER_PARENT="${WINDOWS_PER_PARENT:-10}"
SEED_BASE="${SEED_BASE:-4200}"

exec "$PY" -m scripts.simulate_rolling_window_dataset \
  --out-dir "$OUT_DIR" \
  --window-size "$W" \
  --stable-days 21 \
  --length-grid "$LENGTH_GRID" \
  --n-train-windows "$N_TRAIN_WINDOWS" \
  --n-validation-windows "$N_VALIDATION_WINDOWS" \
  --windows-per-parent "$WINDOWS_PER_PARENT" \
  --seed "$((SEED_BASE + W))"
