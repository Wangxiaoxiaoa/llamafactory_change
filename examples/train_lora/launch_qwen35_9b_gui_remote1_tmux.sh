#!/usr/bin/env bash
set -euo pipefail

REMOTE="${REMOTE:-10.83.115.19}"
SESSION="${SESSION:-gui-sft-lora-9b}"
LLAMAFACTORY_DIR="${LLAMAFACTORY_DIR:-/mnt/data0/xiao/sft/LlamaFactory}"
DATA_DIR="${DATA_DIR:-/mnt/data1/datas/rl_train_datas-sft-preprocessed}"

rsync -az "${LLAMAFACTORY_DIR}/src/llamafactory/" "${REMOTE}:${LLAMAFACTORY_DIR}/src/llamafactory/"
rsync -az \
  "${LLAMAFACTORY_DIR}/examples/train_lora/qwen35_9b_gui_rendered_sft_remote1.yaml" \
  "${LLAMAFACTORY_DIR}/examples/train_lora/run_qwen35_9b_gui_rendered_sft_remote1.sh" \
  "${REMOTE}:${LLAMAFACTORY_DIR}/examples/train_lora/"
rsync -az \
  "${DATA_DIR}/dataset_info.json" \
  "${DATA_DIR}/rl.train_random_eval1000_seed20260523.jsonl" \
  "${DATA_DIR}/rl.eval_random1000_seed20260523.jsonl" \
  "${DATA_DIR}/rl.eval_random1000_seed20260523.indices.txt" \
  "${REMOTE}:${DATA_DIR}/"

ssh "${REMOTE}" "chmod +x '${LLAMAFACTORY_DIR}/examples/train_lora/run_qwen35_9b_gui_rendered_sft_remote1.sh'"

if ssh "${REMOTE}" "tmux has-session -t '${SESSION}' 2>/dev/null"; then
  echo "tmux session already exists on ${REMOTE}: ${SESSION}" >&2
  exit 4
fi

ssh "${REMOTE}" "tmux new-session -d -s '${SESSION}' '${LLAMAFACTORY_DIR}/examples/train_lora/run_qwen35_9b_gui_rendered_sft_remote1.sh'"
ssh "${REMOTE}" "tmux ls; sleep 1; tmux capture-pane -pt '${SESSION}' -S -80"
