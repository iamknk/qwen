#!/usr/bin/env bash
set -euo pipefail

# --- Environment Setup for Apple Silicon ---
# This setting tells the training process to use all available memory,
# which is what you asked for.
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
echo "✅ MPS high watermark ratio set to 0.0 (unlimited memory allocation)"
# -----------------------------------------

echo "🚀 Starting optimized LoRA training on base model: ${1:-Qwen/Qwen2.5-3B-Instruct}"

# --- Training Command ---
# To ensure the training does not crash, we are using the safest possible settings.
# The most important change is reducing --max_seq_len from 512 to 384.
# This has the biggest impact on memory use and is the best way to guarantee stability.
.venv/bin/python scripts/train_lora.py \
  --base_model "${1:-Qwen/Qwen2.5-3B-Instruct}" \
  --data_path "data/annotations.jsonl" \
  --save_dir "outputs/checkpoints/qwen25-3b-lora" \
  --batch_size 1 \
  --gradient_accumulation_steps 4 \
  --max_seq_len 384
