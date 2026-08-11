#!/usr/bin/env bash

# Submit every neural paper experiment in dependency order. MCMC references are
# deliberately separate; see experiments/README.md after these jobs finish.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p logs

PAPER_REPO_ROOT="$REPO_ROOT"
export PAPER_REPO_ROOT
if [[ -z "${PAPER_OUTPUT_ROOT:-}" && -n "${SCRATCH:-}" ]]; then
  PAPER_OUTPUT_ROOT="$SCRATCH/sbi-paper/outputs"
fi
if [[ -n "${PAPER_OUTPUT_ROOT:-}" ]]; then
  export PAPER_OUTPUT_ROOT
  bash "$REPO_ROOT/experiments/setup_output_root.sh" "$PAPER_OUTPUT_ROOT"
fi
PAPER_VENV="${PAPER_VENV:-$REPO_ROOT/.venv}"
export PAPER_VENV
printf 'Synchronizing the locked Python environment at %s...\n' "$PAPER_VENV"
UV_PROJECT_ENVIRONMENT="$PAPER_VENV" uv sync --frozen --no-config

JOB_01="$(sbatch --parsable experiments/01_paired_recovery/run_slurm.sh)"
JOB_05="$(sbatch --parsable experiments/05_long_period_rolling/run_slurm.sh)"

JOB_02="$(sbatch --parsable --dependency="afterok:${JOB_01}" experiments/02_interventions/run_slurm.sh)"
JOB_03="$(sbatch --parsable --dependency="afterok:${JOB_01}" experiments/03_count_misspecification/run_slurm.sh)"
JOB_04="$(sbatch --parsable --dependency="afterok:${JOB_01}" experiments/04_swiss_application/run_slurm.sh)"
JOB_06="$(sbatch --parsable --dependency="afterok:${JOB_01}" experiments/06_runtime/run_slurm.sh)"
JOB_09="$(sbatch --parsable --dependency="afterok:${JOB_01}" experiments/09_eu_application/run_slurm.sh)"

JOB_07="$(sbatch --parsable --dependency="afterok:${JOB_05}" experiments/07_horizon_scaling/run_slurm.sh)"
JOB_08="$(sbatch --parsable --dependency="afterok:${JOB_01}:${JOB_04}" experiments/08_ar1_parameter_sensitivity/run_slurm.sh)"
JOB_CHECK="$(sbatch --parsable --dependency="afterok:${JOB_02}:${JOB_03}:${JOB_06}:${JOB_07}:${JOB_08}:${JOB_09}" experiments/check_results_slurm.sh)"

printf 'Submitted neural paper experiments:\n'
printf '  01 paired recovery:          %s\n' "$JOB_01"
printf '  02 interventions:            %s\n' "$JOB_02"
printf '  03 count misspecification:   %s\n' "$JOB_03"
printf '  04 Swiss application:        %s\n' "$JOB_04"
printf '  05 long-period rolling:      %s\n' "$JOB_05"
printf '  06 runtime:                  %s\n' "$JOB_06"
printf '  07 horizon scaling:          %s\n' "$JOB_07"
printf '  08 AR(1) sensitivity:        %s\n' "$JOB_08"
printf '  09 EU application:           %s\n' "$JOB_09"
printf '  final output validation:     %s\n' "$JOB_CHECK"
printf '\nMCMC was not submitted. See experiments/README.md for the separate commands.\n'
