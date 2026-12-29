#!/usr/bin/env bash
# Self-contained Ascend 910B offline Difix3D+ / diffusion data generation environment.
# All caches and virtual environments stay inside the project directory.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${PROJECT_ROOT}/cache/huggingface"
export TORCH_HOME="${PROJECT_ROOT}/cache/torch"
export PIP_CACHE_DIR="${PROJECT_ROOT}/cache/pip"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "${HF_HOME}" "${TORCH_HOME}" "${PIP_CACHE_DIR}" "${PROJECT_ROOT}/data" "${PROJECT_ROOT}/outputs"

echo "[setup_hw_env] Project root: ${PROJECT_ROOT}"
echo "[setup_hw_env] Source CANN toolkit before running offline generation:"
echo "  source /usr/local/Ascend/ascend-toolkit/set_env.sh"
echo "  export ASCEND_RT_VISIBLE_DEVICES=<idle_npu_id>"
