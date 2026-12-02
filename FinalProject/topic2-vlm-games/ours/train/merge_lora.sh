#!/usr/bin/env bash
# Merge the LoRA adapter produced by sft_lora.sh into a standalone HF model dir.
#
#   CKPT=outputs/sft-cot/v2-xxxx/checkpoint-600 OUT=outputs/merged-cot bash ours/train/merge_lora.sh
#
# The course requires HF-format full weights with the adapter already merged.
set -euo pipefail

CKPT="${CKPT:?set CKPT to a checkpoint dir containing adapter_config.json}"
OUT="${OUT:?set OUT to the merged model directory}"
BASE="${BASE:-/path/to/Qwen2.5-VL-3B-Instruct}"

swift export \
  --adapters "$CKPT" \
  --model "$BASE" \
  --merge_lora true \
  --output_dir "$OUT"

# Sanity check: a merged dir must carry the full config + weights, not just an adapter.
test -f "$OUT/config.json" || { echo "missing config.json in $OUT" >&2; exit 1; }
test ! -f "$OUT/adapter_config.json" || { echo "adapter_config.json still present" >&2; exit 1; }
echo "merged model ready: $OUT"
