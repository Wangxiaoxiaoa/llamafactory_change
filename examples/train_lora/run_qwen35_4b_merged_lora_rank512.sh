#!/usr/bin/env bash
set -euo pipefail

LLAMAFACTORY_DIR="${LLAMAFACTORY_DIR:-/mnt/data0/xiao/sft/LlamaFactory}"
VENV_DIR="${VENV_DIR:-/mnt/data0/xiao/sft/trl/.venv-qwen35-gui-sft}"
CONFIG_FILE="${CONFIG_FILE:-${LLAMAFACTORY_DIR}/examples/train_lora/qwen35_4b_merged_lora_rank512_2epoch.yaml}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29640}"
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-6}"
NODE_RANK="${NODE_RANK:-0}"

source "${VENV_DIR}/bin/activate"
cd "${LLAMAFACTORY_DIR}"

export PYTHONPATH="${LLAMAFACTORY_DIR}/src:${PYTHONPATH:-}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDACXX="${CUDACXX:-${CUDA_HOME}/bin/nvcc}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_PROJECT="${WANDB_PROJECT:-gui-sft-lora-merged}"
export DISABLE_VERSION_CHECK="${DISABLE_VERSION_CHECK:-1}"
export FORCE_TORCHRUN="${FORCE_TORCHRUN:-1}"

OUT_DIR="/mnt/data1/outputs/qwen3.5-4B-gui-merged-lora-rank512-2epoch"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_node${NODE_RANK}_$(date +%Y%m%d_%H%M%S).log"
echo "${LOG_FILE}" > "${OUT_DIR}/current_log_node${NODE_RANK}"

python -m llamafactory.cli train "${CONFIG_FILE}" 2>&1 | tee "${LOG_FILE}"
