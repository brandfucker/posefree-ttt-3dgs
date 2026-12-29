# PoseFree-TTT-3DGS

**Pose-Free Sparse-View 3D Gaussian Splatting with Looped Test-Time Training (TTT), Residual-Driven Adaptive Densification, and Zero-Diffusion-at-Test Distillation.**

## Motivation & Positioning

| Method | Pose-Free | Linear Scaling ($\mathcal{O}(N)$) | Adaptive Prune & Spawn | Zero-Diffusion at Inference |
| :--- | :---: | :---: | :---: | :---: |
| AnySplat / Depth Anything 3 | Yes | Partial | No | Yes |
| ReSplat (2025/2026) | No | No ($\mathcal{O}(N^2)$) | No (fixed count) | Yes |
| GIFSplat (CVPR 2026) | Yes | No | No | No (Difix at test time) |
| LoopT3 (Dec 2026) | No | Yes (TTT) | No | No (Video diffusion at test time) |
| **PoseFree-TTT-3DGS (Ours)** | **Yes** | **Yes (LaCT/TTT)** | **Yes (Residual+Uncertainty)** | **Yes (Offline Difix3D+ Distillation)** |

## Architecture Overview

1. **Pose-Free Compact Initialization**: Extracts camera poses, depth, and multi-view features from unposed sparse images (2–8+ views) via pretrained geometry backbones (e.g., AnySplat / Depth Anything 3) in a compact subsampled 3D space.
2. **Looped Linear TTT Neural Optimizer (`src/posefree_ttt_gs/models/ttt_block.py`)**: Replaces quadratic global attention with Large-Chunk TTT (LaCT) fast-weight updates driven by leave-one-out photometric residuals, accumulated opacity, and uncertainty maps, jointly refining Gaussian parameters and SE(3) camera pose residuals (`pose_refiner.py`).
3. **Residual & Uncertainty-Driven Adaptive Prune/Spawn (`adaptive_gs.py`)**: Soft-prunes redundant overlapping primitives and spawns new Gaussians via learnable Spawn Tokens queried from TTT fast weights in high-residual / low-opacity occluded regions.
4. **Uncertainty-Gated Offline Diffusion Distillation (`losses/distillation.py`)**: Uses offline single-step diffusion restoration (Difix3D+) during training to supervise high-uncertainty / occluded regions while keeping visible regions strictly anchored to real observations—achieving **zero diffusion overhead at test time**.

## Repository Layout

```text
posefree-ttt-3dgs/
├── configs/                # Training & evaluation YAML configs (RE10K, DL3DV)
├── scripts/                # Isolated env setup, polite idle-GPU selector, offline Difix3D+ generator
├── src/posefree_ttt_gs/    # Core PyTorch modules, losses, metrics
├── tests/                  # Fast unit tests
└── autoresearch/           # Guardrailed program.md for automated proxy-set ablations
```

## Quickstart (Self-Contained Environment)

All environments, caches, and third-party baselines stay strictly inside the project directory:

```bash
# Check idle GPUs politely before launching any GPU workload
python scripts/check_gpu_idle.py --min-free-gb 30 --max-util 15

# Setup isolated environment on NVIDIA CUDA server
bash scripts/setup_nv_env.sh

# Run unit tests
.venv/bin/pytest -q
```
