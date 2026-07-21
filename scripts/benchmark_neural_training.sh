#!/usr/bin/env bash
#SBATCH --job-name=neural-training-time
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --gpus=1
#SBATCH --time=48:00:00
#SBATCH --output=logs/neural_training_%j.out
#SBATCH --error=logs/neural_training_%j.err

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_ROOT"
mkdir -p logs

PY="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
export PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

JOB_ID="${SLURM_JOB_ID:-local}"
DEVICE="${DEVICE:-cuda}"

echo "job_id=$JOB_ID node=$(hostname)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
fi

BAYESFLOW_SMOKE=()
CFM_SMOKE=()
if [[ "${SMOKE:-0}" == "1" ]]; then
  BAYESFLOW_SMOKE=(--smoke --max-num-epochs 1)
  CFM_SMOKE=(--smoke)
fi

for METHOD in cnn_lstm transformer cfm; do
  TAG="runtime-${METHOD}-${JOB_ID}"
  echo
  echo "method=$METHOD tag=$TAG"

  COMMON_BAYESFLOW=(
    --n-sims 100000 --phi 0.95 --sigma 0.08 --mean-kind smooth
    --observation poisson --lam0 300 --density-estimator maf
    --summary-dim 128 --hidden-features 128 --num-transforms 8
    --batch-size 256 --learning-rate 1e-4 --stop-after-epochs 30
    --clip-max-norm 5 --n-test 1 --n-test-shown 1 --n-post-samples 2
    --no-real-data --device "$DEVICE" --seed 0 --tag "$TAG"
  )

  case "$METHOD" in
    cnn_lstm)
      "$PY" -m scripts.train_sbi_ou_li \
        "${COMMON_BAYESFLOW[@]}" \
        "${BAYESFLOW_SMOKE[@]}" \
        --embedding cnn_lstm --cnn-branch-channels 32 \
        --lstm-hidden 128 --lstm-layers 2 --bidirectional
      METRICS_NAME="sbc_ou_li_metrics.json"
      ;;
    transformer)
      "$PY" -m scripts.train_sbi_ou_li \
        "${COMMON_BAYESFLOW[@]}" \
        "${BAYESFLOW_SMOKE[@]}" \
        --embedding transformer --d-model 128 --n-heads 4 \
        --n-encoder-layers 1 --n-cross-layers 1 --dim-feedforward 256 \
        --dropout 0.1 --use-delay-bias --num-summary-tokens 1 \
        --no-use-latent-self-attention
      METRICS_NAME="sbc_ou_li_metrics.json"
      ;;
    cfm)
      "$PY" -m scripts.train_flow_matching_ou_li \
        --n-sims 100000 --n-test 1 --min-T 60 --max-T 180 \
        --phi 0.95 --sigma 0.08 --mean-kind smooth --lam0 300 \
        --observation poisson --d-model 128 --n-heads 4 \
        --n-encoder-layers 2 --n-vector-layers 3 --dim-feedforward 256 \
        --dropout 0.1 --n-epochs 100 --lr 1e-4 --batch-size 128 \
        --n-post-samples 2 --sample-batch 2 --n-ode-steps 100 \
        --no-real-data --device "$DEVICE" --seed 0 --tag "$TAG" \
        "${CFM_SMOKE[@]}"
      METRICS_NAME="flow_matching_metrics.json"
      ;;
  esac

  RUN_DIR=$(find results -maxdepth 1 -type d -name "*-${TAG}" | sort | tail -n 1)
  METRICS="$RUN_DIR/$METRICS_NAME"
  echo "metrics=$METRICS"
  "$PY" -c 'import json, sys; print(json.dumps(json.load(open(sys.argv[1]))["timing"], indent=2))' "$METRICS"
done
