#!/usr/bin/env bash
#SBATCH --job-name=cfm_ar1_extensions
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/cfm_ar1_extensions_%A_%a.out
#SBATCH --error=logs/cfm_ar1_extensions_%A_%a.err

# Train the three AR(1)-parameter extensions under the fixed-CFM design:
#   0: infer sigma, hold phi=0.95 fixed
#   1: infer phi, hold sigma=0.08 fixed
#   2: infer phi and sigma jointly
#
# All three use T ~ DiscreteUniform(60, 180), then evaluate on both that
# distribution and a separate T=100 set. Extra CLI arguments override defaults:
#   sbatch scripts/train_flow_matching_ar1_extensions.sh --seed 12

set -euo pipefail

TASK_ID="${SLURM_ARRAY_TASK_ID:?this launcher requires a Slurm array task}"

case "$TASK_ID" in
  0)
    MODE="sigma"
    ;;
  1)
    MODE="phi"
    ;;
  2)
    MODE="phi_sigma"
    ;;
  *)
    echo "Unexpected SLURM_ARRAY_TASK_ID=$TASK_ID; expected 0, 1, or 2" >&2
    exit 2
    ;;
esac

export RUN_TAG="infer-${MODE}-${SLURM_ARRAY_JOB_ID}-${TASK_ID}"
exec "${SLURM_SUBMIT_DIR:?}/scripts/_run_flow_matching_ar1_extension.sh" "$MODE" "$@"
