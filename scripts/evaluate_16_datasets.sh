#!/usr/bin/env bash
set -euo pipefail

GPU="${1:-0}"
HEAD="${2:-semantic}"
: "${DATA_ROOT:?Set DATA_ROOT to the dataset directory}"
: "${CHECKPOINT:?Set CHECKPOINT to a trained checkpoint}"
: "${CLIP_WEIGHTS:?Set CLIP_WEIGHTS to local OpenCLIP ViT-B/32 weights}"

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVAL_FRACTION="${EVAL_FRACTION:-0.10}"
TINY_MAX_SAMPLES="${TINY_MAX_SAMPLES:-1000}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-8}"

cd "$PACKAGE_ROOT/evaluation"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES="$GPU" python -u eval_TGA.py \
  --data_root "$DATA_ROOT" \
  --checkpoint_path "$CHECKPOINT" \
  --local_model_path "$CLIP_WEIGHTS" \
  --head "$HEAD" \
  --official_preprocess true \
  --prompt_ensemble true \
  --dataset_templates true \
  --tinyimagenet_max_samples "$TINY_MAX_SAMPLES" \
  --sun397_max_samples "${SUN_MAX_SAMPLES:-1000}" \
  --eval_fraction "$EVAL_FRACTION" \
  --dataset_seed 0 \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --pgd_steps 100 \
  --attacks pgd_eps1,pgd_eps2,pgd_eps4 \
  --eval_datasets all \
  --device cuda
