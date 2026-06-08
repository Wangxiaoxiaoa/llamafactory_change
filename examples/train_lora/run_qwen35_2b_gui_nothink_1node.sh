#!/usr/bin/env bash
set -euo pipefail

LLAMAFACTORY_DIR="${LLAMAFACTORY_DIR:-/mnt/data0/xiao/sft/LlamaFactory}"
VENV_DIR="${VENV_DIR:-/mnt/data0/xiao/sft/trl/.venv-qwen35-gui-sft}"
CONFIG_FILE="${CONFIG_FILE:-${LLAMAFACTORY_DIR}/examples/train_lora/qwen35_2b_gui_nothink_1node.yaml}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29637}"
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NODE_RANK="${NODE_RANK:-0}"

source "${VENV_DIR}/bin/activate"
cd "${LLAMAFACTORY_DIR}"

export PYTHONPATH="${LLAMAFACTORY_DIR}/src:${PYTHONPATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDACXX="${CUDACXX:-${CUDA_HOME}/bin/nvcc}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_PROJECT="${WANDB_PROJECT:-gui-sft-lora}"
export DISABLE_VERSION_CHECK="${DISABLE_VERSION_CHECK:-1}"
export FORCE_TORCHRUN="${FORCE_TORCHRUN:-1}"

OUT_DIR="/mnt/data1/outputs/qwen3.5-2B-gui-lora-sft-llamafactory-1node-8gpu-sdpa-full-len49152-all-eval1000-bs1"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_node${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"
echo "${LOG_FILE}" > "${OUT_DIR}/current_log_node${NODE_RANK}"

python -m llamafactory.cli train "${CONFIG_FILE}" 2>&1 | tee "${LOG_FILE}"
