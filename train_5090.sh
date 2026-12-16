#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Usage:
#   bash train_5090.sh                 # trains ALL stages (-1) with stage-balanced sampling
#   bash train_5090.sh 1               # trains Stage 1 only
# Override paths if needed:
#   DATA_DIR=/path/to/Roco_ChamberTask STAGE_CACHE_DIR=/path/to/stage_latent_cache bash train_5090.sh

STAGE_ID="${1:--1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ -z "${DATA_DIR:-}" ]; then
  if [ -d "$SCRIPT_DIR/Roco_ChamberTask" ]; then
    DATA_DIR="$SCRIPT_DIR/Roco_ChamberTask"
  elif [ -d "$HOME/Roco_ChamberTask" ]; then
    DATA_DIR="$HOME/Roco_ChamberTask"
  else
    DATA_DIR="/mnt/B01819AF18197596/ecm2027_sim_data/Roco_ChamberTask"
  fi
fi

if [ -z "${STAGE_CACHE_DIR:-}" ]; then
  if [ -d "$SCRIPT_DIR/stage_latent_cache" ]; then
    STAGE_CACHE_DIR="$SCRIPT_DIR/stage_latent_cache"
  elif [ -d "$HOME/stage_latent_cache" ]; then
    STAGE_CACHE_DIR="$HOME/stage_latent_cache"
  else
    STAGE_CACHE_DIR="/mnt/B01819AF18197596/classifier_complete_model_ecm/stage_latent_cache"
  fi
fi

POOL_GRID="${POOL_GRID:-12}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"
SAMPLE_STRIDE="${SAMPLE_STRIDE:-1}"
EXTRA_ARGS=()
if [ "$STAGE_ID" -lt 0 ]; then
  MAX_STEPS="${MAX_STEPS:-100000}"
  EXTRA_ARGS+=(--balance-stages)
else
  MAX_STEPS="${MAX_STEPS:-20000}"
fi
SAVE_EVERY="${SAVE_EVERY:-500}"
WANDB_PROJECT="${WANDB_PROJECT:-ecm2027-robomamba-stagewise}"
WANDB_MODE="${WANDB_MODE:-online}"

echo "[train_5090] Checking Python dependencies..."
if ! "$PYTHON_BIN" -c "import torch, torchvision, h5py, numpy, yaml, tqdm, wandb" >/dev/null 2>&1; then
  echo "[train_5090] Installing missing packages from requirements.txt..."
  "$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements.txt"
fi

if [ ! -d "$DATA_DIR" ]; then
  echo "[ERROR] DATA_DIR not found: $DATA_DIR"
  echo "Run with: DATA_DIR=/path/to/Roco_ChamberTask STAGE_CACHE_DIR=/path/to/stage_latent_cache bash train_5090.sh $STAGE_ID"
  exit 1
fi

if [ ! -f "$STAGE_CACHE_DIR/manifest.json" ]; then
  echo "[ERROR] stage_latent_cache/manifest.json not found in: $STAGE_CACHE_DIR"
  echo "Run with: DATA_DIR=/path/to/Roco_ChamberTask STAGE_CACHE_DIR=/path/to/stage_latent_cache bash train_5090.sh $STAGE_ID"
  exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -n "${INIT_CHECKPOINT:-}" ]; then
  EXTRA_ARGS+=(--init-checkpoint "$INIT_CHECKPOINT")
fi

echo "[train_5090] Starting Stage=$STAGE_ID | pool_grid=$POOL_GRID | batch=${BATCH_SIZE}x${GRAD_ACCUM} | max_steps=$MAX_STEPS"
exec "$PYTHON_BIN" "$SCRIPT_DIR/train_stage.py" \
  --stage-id "$STAGE_ID" \
  --data-dir "$DATA_DIR" \
  --stage-cache-dir "$STAGE_CACHE_DIR" \
  --pool-grid "$POOL_GRID" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --num-workers "$NUM_WORKERS" \
  --sample-stride "$SAMPLE_STRIDE" \
  --max-steps "$MAX_STEPS" \
  --save-every "$SAVE_EVERY" \
  --wandb-project "$WANDB_PROJECT" \
  --wandb-mode "$WANDB_MODE" \
  "${EXTRA_ARGS[@]}"
