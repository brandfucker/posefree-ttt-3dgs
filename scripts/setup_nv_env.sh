#!/usr/bin/env bash
# Self-contained NVIDIA CUDA environment setup strictly inside the project directory.
# Keeps caches, venv, and third-party baselines isolated without polluting system dirs.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export UV_CACHE_DIR="${PROJECT_ROOT}/cache/uv"
export PIP_CACHE_DIR="${PROJECT_ROOT}/cache/pip"
export HF_HOME="${PROJECT_ROOT}/cache/huggingface"
export TORCH_HOME="${PROJECT_ROOT}/cache/torch"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "${UV_CACHE_DIR}" "${PIP_CACHE_DIR}" "${HF_HOME}" "${TORCH_HOME}" "${PROJECT_ROOT}/third_party" "${PROJECT_ROOT}/data" "${PROJECT_ROOT}/outputs"

UV_BIN="$(command -v uv || echo "${HOME}/.local/bin/uv")"
if [[ ! -x "${UV_BIN}" ]]; then
  echo "ERROR: uv not found. Install uv or add it to PATH." >&2
  exit 1
fi

if [[ ! -d "${PROJECT_ROOT}/.venv" ]]; then
  "${UV_BIN}" venv "${PROJECT_ROOT}/.venv" --python 3.11
fi

# Install PyTorch with CUDA 12.8 (Blackwell / sm_120 compatible) + core deps
"${UV_BIN}" pip install --python "${PROJECT_ROOT}/.venv/bin/python" \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch torchvision

"${UV_BIN}" pip install --python "${PROJECT_ROOT}/.venv/bin/python" \
  -e "${PROJECT_ROOT}[dev]" \
  einops pyyaml numpy pillow tqdm scipy lpips timm safetensors huggingface_hub diffusers transformers accelerate

echo "[setup_nv_env] Core environment ready at ${PROJECT_ROOT}/.venv"
echo "[setup_nv_env] Note: Install gsplat on an idle GPU node via:"
echo "  ${UV_BIN} pip install --python ${PROJECT_ROOT}/.venv/bin/python gsplat --no-build-isolation"
