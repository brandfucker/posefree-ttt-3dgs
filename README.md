# PoseFree-TTT-3DGS (v4)

**Joint First-Order Learned Spatially-Preconditioned Trust-Region Optimizer for Uncalibrated Pose-Free 3D Gaussian Splatting.**

PoseFree-TTT-3DGS v4 bridges feed-forward pose-free 3DGS (`YoNoSplat`) and test-time photometric bundle adjustment by unrolling a learned 2D+3D spatially-preconditioned optimizer driven by **exact coupled differentiable rendering gradients** $(\nabla_{\mathcal{G}}\mathcal{L}_{\text{ctx}}, \nabla_{\mathbf{T}}\mathcal{L}_{\text{ctx}})$ with respect to both 3D Gaussian primitives and uncalibrated `Sim(3)` camera poses — requiring **zero ground-truth poses, zero ground-truth intrinsics (`Pred-K`), and zero diffusion at test time**, running in **0.79–0.92 s** per scene.

---

## Key Verified Results (Strict FP32, Uncalibrated `Pred-K`)

Full tables, 95% paired bootstrap CIs, ablations, and latency profiles are in [`docs/v4_experiment_report.md`](docs/v4_experiment_report.md) and [`results/v4/`](results/v4/).

| Benchmark | Method | PSNR (dB) ↑ | ΔPSNR vs YoNoSplat | SSIM ↑ | LPIPS ↓ | Runtime (p50) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RE10K-278** (No-EPA) | Frozen `YoNoSplat` | 25.63 | — | 0.8451 | 0.0740 | 0.15 s |
| **RE10K-278** (No-EPA) | `YoNoSplat` + 200-step Joint Adam | 26.07 | `+0.44` (53.6% win) | 0.8425 | **0.0607** | 3.72 s |
| **RE10K-278** (No-EPA) | **Ours `v4.1` Stage-2 (`K=4 / K=6`)** | **26.33 / 26.34** | **`+0.70 / +0.71` (77.3% win)** | **0.8506** | 0.0624 *(98.6% impr)* | **0.92 s** |
| **RE10K-278** (+EPA) | Frozen `YoNoSplat` | 28.89 | — | 0.9211 | 0.0568 | 0.15 s |
| **RE10K-278** (+EPA) | **Ours `v4.1` Stage-2 (`K=4`)** | **30.23** | **`+1.34` (92.1% win)** | **0.9284** | **0.0443** *(96.0% impr)* | **0.92 s** |
| **ACID-99 Zero-Shot** (No-EPA) | Frozen `YoNoSplat` | 23.93 | — | 0.7359 | 0.1277 | 0.15 s |
| **ACID-99 Zero-Shot** (No-EPA) | `YoNoSplat` + 200-step Joint Adam | 24.56 | `+0.63` (53.5% win) | 0.7386 | 0.1155 | 3.53 s |
| **ACID-99 Zero-Shot** (No-EPA) | **Ours `v4.1` Stage-2 (`K=4 / K=6`)** | **24.81 / 24.83** | **`+0.87 / +0.89` (79.8% win)** | **0.7455** | **0.1142** *(86.9% impr)* | **0.92 s** |
| **ACID-99 Zero-Shot** (+EPA) | Frozen `YoNoSplat` | 28.16 | — | 0.8721 | 0.0880 | 0.15 s |
| **ACID-99 Zero-Shot** (+EPA) | **Ours `v4.1` Stage-2 (`K=4`)** | **29.32** | **`+1.16` (81.8% win)** | **0.8790** | **0.0743** *(84.9% impr)* | **0.92 s** |

- **1-Bit Causal Proof (`val200`)**: Disabling only the differentiable rendering gradient probe (`use_grad_probe=False`) drops the gain to statistical zero (`+0.015 dB [-0.088, +0.138]`), whereas enabling it (`use_grad_probe=True`) yields **`+0.504 dB [+0.415, +0.600]`** (`80.0%` win) at only **50 ms** total probe cost across 4 loops.
- **Zero-Shot Multi-View Scaling (`V = 4 → 12`)**: Trained only on `V=4`, scales smoothly to `V=12` (`3.25 s`, `12.8 GB` VRAM) with **`+0.81 to +0.92 dB`** PSNR gain and up to **`-23.7%`** camera rotation error reduction (`0.847° → 0.646°` at `V=12`).

---

## Repository Layout

```text
posefree-ttt-3dgs/
├── src/posefree_ttt_gs/
│   ├── models/
│   │   ├── yonosplat_adapter.py      # Exact FP32 YoNoSplat <-> gsplat adapter (75.36 dB parity)
│   │   ├── learned_grad_optimizer.py # Coupled 3DGS + Sim(3) first-order learned optimizer (v4.1)
│   │   └── ...
│   └── data/                         # Sharded RE10K & ACID PyTorch chunk loaders
├── scripts/
│   ├── train_v4_grad_pilot.py        # Multi-GPU DDP pilot & Stage-2 optimization-aware trainer
│   ├── eval_v4_pilot_gate.py         # Paired bootstrap causal verdict evaluator
│   ├── eval_v4_paper_suite.py        # Full paper benchmark (RE10K/ACID, Pred-K/Known-K, K=0..8, V=4..12)
│   └── eval_v4_adam200_baseline.py   # 200-step Joint Adam photometric BA baseline
├── tests/
│   └── test_v4_grad_probe.py         # Bilateral finite-difference & invariance verification gate
├── results/v4/                       # All verified strict-FP32 JSON evaluation logs
└── docs/v4_experiment_report.md      # Full publication-grade experiment report
```

---

## Quickstart

```bash
# 1. Run bilateral finite-difference & Step-0 identity verification gate
pytest -q tests/test_v4_grad_probe.py

# 2. Launch Stage-2 optimization-aware multi-GPU training (strict FP32 backbone, head-only adaptation)
torchrun --nproc_per_node=7 scripts/train_v4_grad_pilot.py \
    --arm on --train-backbone --unfreeze-decoder-blocks 0 \
    --backbone-lr 1.5e-6 --lr 1e-4 --lambda-proxy-k0 0.50 \
    --shard-train-by-rank --random-tuples --max-steps 3500

# 3. Run full strict-FP32 paper benchmark suite
python scripts/eval_v4_paper_suite.py --ckpt outputs/v4_stage2_full/ckpt_on.pt \
    --out results/v4/paper_eval_stage2_step3500_fp32.json
```
