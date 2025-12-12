#!/bin/bash

# ==============================================================================
# Configuration Variables
# Adjust these paths and parameters to match your specific setup.
# ==============================================================================

# 1. Model Configuration
# Path or Hugging Face ID of the base pre-trained model
BASE_MODEL="Qwen/Qwen2.5-3B-Instruct" 
# Path to your trained LoRA adapter directory (Updated to Qwen path)
LORA_PATH="./outputs/checkpoints/qwen25-3b-lora" 

# 2. Data and Output Paths
# Source data file path
DATA_PATH="./data/annotations.jsonl"
# Percentage of data to randomly sample (15.0 for 15%)
SAMPLE_PERCENT=15.0

# 3. Prompting Strategy
# Options: 'zero', 'few', 'cot' (Chain-of-Thought)
PROMPT_MODE="cot" 

# 4. Hardware/Loading Configuration
# Set to true if the model was trained/should be loaded in 4-bit mode (recommended for large models)
# LOAD_IN_4BIT="--load_in_4bit" 
LOAD_IN_4BIT="" # COMMENTED OUT to avoid bitsandbytes error
# If not using 4-bit, you can try 8-bit, or leave both empty for full precision (slowest/highest memory)
# LOAD_IN_8BIT="" 

# 5. Generation Parameters
TEMPERATURE=0.1        # Low temperature for deterministic/factual tasks (e.g., 0.1)
TOP_P=0.9              # Nucleus sampling
MAX_NEW_TOKENS=160     # Max tokens the model is allowed to generate

# 6. Dynamic Output Path based on Mode and Sample
OUT_PATH="./predictions/qwen_${PROMPT_MODE}_sampled_${SAMPLE_PERCENT}pct_$(date +%Y%m%d_%H%M%S).jsonl"


# ------------------------------------------------------------------------------
# Script Execution
# ------------------------------------------------------------------------------

# Optional: Activate your Python environment (uncomment if using venv/conda)
# source /path/to/your/venv/bin/activate

echo "Starting inference run with the following configuration:"
echo "  Base Model:       ${BASE_MODEL}"
echo "  LoRA Path:        ${LORA_PATH}"
echo "  Data File:        ${DATA_PATH}"
echo "  Output File:      ${OUT_PATH}"
echo "  Prompt Mode:      ${PROMPT_MODE}"
echo "  Quantization:     ${LOAD_IN_4BIT} (NOTE: 4-bit disabled due to environment error)"
echo "  Sampling %:       ${SAMPLE_PERCENT}" 

# Run the inference script
# Execution line includes --sample_percent
.venv/bin/python scripts/infer.py \
    --base_model "${BASE_MODEL}" \
    --lora_path "${LORA_PATH}" \
    --data_path "${DATA_PATH}" \
    --out_path "${OUT_PATH}" \
    --prompt_mode "${PROMPT_MODE}" \
    ${LOAD_IN_4BIT} \
    --temperature "${TEMPERATURE}" \
    --top_p "${TOP_P}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --sample_percent "${SAMPLE_PERCENT}"

echo "Inference finished. Results saved to: ${OUT_PATH}"
