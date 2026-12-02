#!/usr/bin/env bash
# LoRA SFT for Qwen2.5-VL-3B on the generated Sokoban+Maze data (ms-swift).
#
# Run on a Slurm GPU node, from FinalProject/topic2-vlm-games.
#   DATA=my-data/sft/cot OUT=outputs/sft-cot bash ours/train/sft_lora.sh
#
# Every flag below is a normal ms-swift 4.x argument, but the cluster image is
# the authority: if `swift sft --help` disagrees, fix the flag here, not the data.
set -euo pipefail

DATA="${DATA:-my-data/sft/cot}"
OUT="${OUT:-outputs/sft-cot}"
BASE="${BASE:-/path/to/Qwen2.5-VL-3B-Instruct}"

swift sft \
  --model "$BASE" \
  --train_type lora \
  --dataset "$DATA/train.jsonl" \
  --val_dataset "$DATA/val.jsonl" \
  --split_dataset_ratio 0 \
  --torch_dtype bfloat16 \
  --num_train_epochs "${EPOCHS:-2}" \
  --per_device_train_batch_size "${BS:-1}" \
  --gradient_accumulation_steps "${GA:-16}" \
  --learning_rate "${LR:-1e-4}" \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.03 \
  --lora_rank "${RANK:-32}" \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --target_modules all-linear \
  --freeze_vit true \
  --max_length "${MAXLEN:-4096}" \
  --gradient_checkpointing true \
  --eval_strategy steps \
  --eval_steps "${EVAL_STEPS:-200}" \
  --save_steps "${EVAL_STEPS:-200}" \
  --save_total_limit 3 \
  --load_best_model_at_end true \
  --metric_for_best_model eval_loss \
  --logging_steps 10 \
  --dataloader_num_workers 4 \
  --output_dir "$OUT" \
  --report_to none
