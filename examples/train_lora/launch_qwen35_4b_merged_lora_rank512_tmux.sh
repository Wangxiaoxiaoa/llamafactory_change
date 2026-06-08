#!/usr/bin/env bash
set -euo pipefail

SESSION="qwen35_4b_merged_lora_rank512"
LLAMAFACTORY_DIR="/mnt/data0/xiao/sft/LlamaFactory"
RUN_SCRIPT="${LLAMAFACTORY_DIR}/examples/train_lora/run_qwen35_4b_merged_lora_rank512.sh"

chmod +x "${RUN_SCRIPT}"

# Kill existing sessions to avoid conflicts
tmux kill-session -t qwen35_4b_merged_lora_rank128 2>/dev/null || true
tmux kill-session -t qwen35_4b_merged_lora_rank256 2>/dev/null || true
tmux kill-session -t "${SESSION}" 2>/dev/null || true

# Start new session
tmux new-session -d -s "${SESSION}" -n train "${RUN_SCRIPT}"

echo "Started tmux session: ${SESSION}"
echo "To attach: tmux attach -t ${SESSION}"
