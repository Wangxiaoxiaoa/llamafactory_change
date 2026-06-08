#!/usr/bin/env bash
set -euo pipefail

SESSION="${SESSION:-qwen35_gui_sft_lf_2node}"
REMOTE="${REMOTE:-10.83.115.19}"
LLAMAFACTORY_DIR="${LLAMAFACTORY_DIR:-/mnt/data0/xiao/sft/LlamaFactory}"
DATA_DIR="${DATA_DIR:-/mnt/data1/datas/rl_train_datas-sft-preprocessed}"
RUN_SCRIPT="${LLAMAFACTORY_DIR}/examples/train_lora/run_qwen35_gui_rendered_sft_2node.sh"
CONFIG_FILE="${LLAMAFACTORY_DIR}/examples/train_lora/qwen35_gui_rendered_sft_2node.yaml"

ssh "${REMOTE}" "mkdir -p '${LLAMAFACTORY_DIR}/src' '${LLAMAFACTORY_DIR}/examples/train_lora' '${DATA_DIR}'"
rsync -a --delete "${LLAMAFACTORY_DIR}/src/llamafactory" "${REMOTE}:${LLAMAFACTORY_DIR}/src/"
rsync -a "${CONFIG_FILE}" "${RUN_SCRIPT}" "${REMOTE}:${LLAMAFACTORY_DIR}/examples/train_lora/"
rsync -a "${DATA_DIR}/dataset_info.json" "${REMOTE}:${DATA_DIR}/dataset_info.json"
rsync -a "${DATA_DIR}/rl.preprocessed.jsonl" "${REMOTE}:${DATA_DIR}/rl.preprocessed.jsonl"
rsync -a "${DATA_DIR}/rl.eval1000.jsonl" "${REMOTE}:${DATA_DIR}/rl.eval1000.jsonl"

chmod +x "${RUN_SCRIPT}"
ssh "${REMOTE}" "chmod +x '${RUN_SCRIPT}'"

tmux kill-session -t "${SESSION}" 2>/dev/null || true
ssh "${REMOTE}" "tmux kill-session -t '${SESSION}_remote' 2>/dev/null || true" || true
pkill -TERM -f "run_qwen35_gui_rendered_sft_2node.sh|qwen35_gui_rendered_sft_2node.yaml|/src/llamafactory/launcher.py|llamafactory.cli train" 2>/dev/null || true
ssh "${REMOTE}" "pkill -TERM -f 'run_qwen35_gui_rendered_sft_2node.sh|qwen35_gui_rendered_sft_2node.yaml|/src/llamafactory/launcher.py|llamafactory.cli train' 2>/dev/null || true" || true
sleep 5
pkill -KILL -f "run_qwen35_gui_rendered_sft_2node.sh|qwen35_gui_rendered_sft_2node.yaml|/src/llamafactory/launcher.py|llamafactory.cli train" 2>/dev/null || true
ssh "${REMOTE}" "pkill -KILL -f 'run_qwen35_gui_rendered_sft_2node.sh|qwen35_gui_rendered_sft_2node.yaml|/src/llamafactory/launcher.py|llamafactory.cli train' 2>/dev/null || true" || true

tmux new-session -d -s "${SESSION}" -n node0 "NODE_RANK=0 '${RUN_SCRIPT}'"
tmux split-window -t "${SESSION}:0" -h "ssh '${REMOTE}' \"NODE_RANK=1 '${RUN_SCRIPT}'\""
tmux select-layout -t "${SESSION}:0" tiled

echo "started tmux session: ${SESSION}"
echo "attach: tmux attach -t ${SESSION}"
