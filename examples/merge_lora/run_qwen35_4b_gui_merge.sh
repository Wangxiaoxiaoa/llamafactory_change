#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="/mnt/data0/xiao/sft/trl/.venv-qwen35-gui-sft"
LLAMAFACTORY_DIR="/mnt/data0/xiao/sft/LlamaFactory"
CONFIG_FILE="${LLAMAFACTORY_DIR}/examples/merge_lora/qwen35_4b_gui_merge.yaml"

source "${VENV_DIR}/bin/activate"
cd "${LLAMAFACTORY_DIR}"

export PYTHONPATH="${LLAMAFACTORY_DIR}/src:${PYTHONPATH:-}"
export DISABLE_VERSION_CHECK=1

python -m llamafactory.cli export "${CONFIG_FILE}"
