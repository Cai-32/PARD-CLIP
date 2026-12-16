#!/usr/bin/env bash
set -euo pipefail

GPU="${1:-0}"
: "${DATA_ROOT:?Set DATA_ROOT to the dataset directory}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to an output directory}"

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_ROOT="$PACKAGE_ROOT/train"
MODEL_ROOT="$OUTPUT_ROOT/pard_clip"
mkdir -p "$MODEL_ROOT"

cd "$TRAIN_ROOT"
python -u FT.py \
  --root "$DATA_ROOT" --dataset tinyImageNet --testdata tinyImageNet \
  --Method PARD-CLIP --model_dir "$MODEL_ROOT" \
  --batch_size 128 --epochs 10 --learning_rate 0.0001 \
  --weight_decay 0 --warmup 1000 \
  --train_eps 1 --train_numsteps 2 --train_stepsize 1 \
  --test_eps 1 --test_numsteps 100 --test_stepsize 1 \
  --skip_validation --patience 1000 --seed 0 --gpu "$GPU" \
  --VPbaseline 0 --adaptation_method FT --last_num_ft 0 \
  --enable_rsd --enable_mcni --enable_patc \
  --enable_semantic_attack --semantic_attack_numsteps 2 \
  --rsd_vector_losses --semantic_ce_weight 0.05 \
  --reconstruction_weight 0.5 --anchor_weight 0.0 \
  --rsd_weight 0.04 --residual_routing_weight 1.0 \
  --semantic_preservation_weight 0.02 --raw_anchor_weight 0.02 \
  --mcni_weight 0.60 --mcni_mode expected \
  --mcni_target_gate_mean 0.50 \
  --mcni_noise_floor 0.000392156862745098 \
  --mcni_noise_max 0.00392156862745098 \
  --mcni_temperature 0.25 --mcni_reference_momentum 0.99 \
  --mcni_warmup_epochs 1 --mcni_consistency_weight 4.0 \
  --mcni_label_ce_weight 0.05 --mcni_raw_ce_weight 0.5 \
  --mcni_noise_center interior --mcni_interior_scale 0.5 \
  --mcni_loss_gate_weighting --mcni_gate_power 1.0 \
  --mcni_student_consistency_weight 0.5 \
  --mcni_noisy_reconstruction_weight 0.10 \
  --mcni_residual_routing_weight 1.0 \
  --patc_lr 0.0001 --patc_gamma 0.99 --patc_clip_eps 0.2 \
  --patc_ppo_epochs 4 --patc_ema_decay 0.9 \
  --patc_warmup_epochs 1 --patc_block_steps 20 \
  --patc_rollout_size 8 --patc_probe_size 32 \
  --patc_probe_attack_steps 2 \
  --patc_clean_min 0.85 --patc_clean_max 1.15 \
  --patc_adv_min 0.90 --patc_adv_max 1.25 \
  --patc_sep_min 0.85 --patc_sep_max 1.25 \
  --patc_lr_min 1.0 --patc_lr_max 1.0 \
  --patc_reward_adv_multiplier 2.0 \
  --patc_clean_drop_penalty 2.0 \
  --patc_probe_accuracy_weight 0.25 \
  --mcni_diagnostics --mcni_diag_freq 100 \
  --mcni_diag_max_batches 2

