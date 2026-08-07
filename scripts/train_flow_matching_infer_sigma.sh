#!/usr/bin/env bash
#SBATCH --job-name=cfm_infer_sigma
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/cfm_infer_sigma_%j.out
#SBATCH --error=logs/cfm_infer_sigma_%j.err

# Infer sigma with phi fixed at 0.95.
# Submit from the repository root:
#   sbatch scripts/train_flow_matching_infer_sigma.sh

set -euo pipefail
exec "${SLURM_SUBMIT_DIR:?}/scripts/_run_flow_matching_ar1_extension.sh" sigma "$@"
