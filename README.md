# PoseFree-TTT-3DGS (v5)

**Lightweight (`1.38M` Active Params, `0.41 s`) Coupled First-Order Learned Optimizer for Uncalibrated Pose-Free 3D Gaussian Splatting.**

`PoseFree-TTT-3DGS v5` bridges feed-forward pose-free 3DGS (`YoNoSplat`) and test-time photometric bundle adjustment by unrolling a **`1.38M`-parameter** learned first-order optimizer driven by **exact coupled differentiable rendering gradients** $(\nabla_{\mathcal{G}}\mathcal{L}_{\text{ctx}}, \nabla_{\mathbf{T}}\mathcal{L}_{\text{ctx}})$ with respect to all 5 Gaussian attributes (`xyz, scale, rotation, opacity, SH`) and uncalibrated `Sim(3)` camera poses—requiring **zero ground-truth poses, zero ground-truth intrinsics (`Pred-K`), and zero diffusion at test time**, running in **`0.41 s`** per scene (**46.6× fewer active params** and **2.24× faster** than `v4.1`, **9.1× faster** than 200-step Joint Adam).

---

## Key Verified Results (Strict FP32, Uncalibrated `Pred-K`, `280 × 518`)

Full tables, 95% paired bootstrap CIs, 6-arm controlled ablations, and `K=0..8` horizon analysis are in [`docs/v5_experiment_report.md`](docs/v5_experiment_report.md) and [`results/v5/`](results/v5/) (with `v4.1` archive in [`docs/v4_experiment_report.md`](docs/v4_experiment_report.md) and [`results/v4/`](results/v4/)).

| Benchmark | Method | Active Opt. Params | PSNR (dB) ↑ | ΔPSNR vs YoNoSplat | SSIM ↑ | LPIPS ↓ | Warm p50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RE10K-278** (No-EPA) | `AnySplat` | — | `18.98` | `-6.65` | `0.6534` | `0.2030` | `0.16 s` |
| **RE10K-278** (No-EPA) | `Depth Anything 3 Giant` | — | `19.28` | `-6.35` | `0.6652` | `0.2260` | `0.21 s` |
| **RE10K-278** (No-EPA) | Frozen `YoNoSplat` | `0` | `25.63` | `—` | `0.8451` | `0.0740` | `0.15 s` |
| **RE10K-278** (No-EPA) | `YoNoSplat` + 200-step Joint Adam | `0` | `26.07` | `+0.44` *(53.6% win)* | `0.8425` | **`0.0607`** | `3.71 s` |
| **RE10K-278** (No-EPA) | `DeltaSplat` Repro *(Matched S2)* | `1.36M` | `26.07` | `+0.44` *(68.7% win)* | `0.8478` | `0.0636` | `0.34 s` |
| **RE10K-278** (No-EPA) | `Ours v4.1` *(Stage-2, w/ 3D Precond)* | `64.4M` | **`26.33`** | **`+0.70`** *(77.3% win)* | **`0.8506`** | `0.0624` | `0.92 s` |
| **RE10K-278** (No-EPA) | **`Ours v5-Clean` *(Matched Stage-2)*** | **`1.38M`** | **`26.30`** | **`+0.67`** *(75.5% win)* | **`0.8503`** | `0.0625` *(97.5% impr)* | **`0.41 s`** |
| **RE10K-278** (+EPA) | Frozen `YoNoSplat` | `0` | `28.89` | `—` | `0.9211` | `0.0568` | `0.15 s` |
| **RE10K-278** (+EPA) | `DeltaSplat` Repro *(Matched S2)* | `1.36M` | `29.67` | `+0.78` *(89.9% win)* | `0.9251` | `0.0458` | `0.34 s` |
| **RE10K-278** (+EPA) | **`Ours v5-Clean` *(Matched Stage-2)*** | **`1.38M`** | **`30.13`** | **`+1.24`** *(92.1% win)* | **`0.9277`** | **`0.0446`** *(96.8% impr)* | **`0.41 s`** |
| **ACID-99 Zero-Shot** (No-EPA) | Frozen `YoNoSplat` | `0` | `23.93` | `—` | `0.7359` | `0.1277` | `0.15 s` |
| **ACID-99 Zero-Shot** (No-EPA) | `DeltaSplat` Repro *(Matched S2)* | `1.36M` | `24.58` | `+0.65` *(70.7% win)* | `0.7396` | `0.1154` | `0.34 s` |
| **ACID-99 Zero-Shot** (No-EPA) | **`Ours v5-Clean` *(Matched Stage-2)*** | **`1.38M`** | **`24.79`** | **`+0.86`** *(**80.8% win**)* | **`0.7444`** | **`0.1149`** *(86.9% impr)* | **`0.41 s`** |
| **ACID-99 Zero-Shot** (+EPA) | Frozen `YoNoSplat` | `0` | `28.16` | `—` | `0.8720` | `0.0880` | `0.15 s` |
| **ACID-99 Zero-Shot** (+EPA) | `DeltaSplat` Repro *(Matched S2)* | `1.36M` | `28.94` | `+0.79` *(67.7% win)* | `0.8755` | `0.0753` | `0.34 s` |
| **ACID-99 Zero-Shot** (+EPA) | **`Ours v5-Clean` *(Matched Stage-2)*** | **`1.38M`** | **`29.22`** | **`+1.06`** *(77.8% win)* | **`0.8777`** | **`0.0753`** *(78.8% impr)* | **`0.41 s`** |

- **Matched Stage-2 `DeltaSplat` Paired Bootstrap (`val200`, `N = 200`, 10k resamples)**: Identical `k=0` (`-0.006 dB`, CI `[-0.032, +0.020]`), **`2.60×` larger pure iterative gain (`+0.521` vs `+0.201 dB`)**, **`+0.294 / +0.314 dB`** final `k=4` advantage (`75–77%` win, `81.5%` LPIPS win), and `-0.122°` lower camera RRE (`0.788°` vs `0.910°`).
- **6-Arm Controlled Ablation**: Disabling only the first-order rendering gradient (`no_probe`) cuts `RE10K +EPA` gain by **3.9×** (`+0.24` vs `+0.93 dB`) and collapses below `k=0` at `k=8`; removing the `64M` ViT and 3D voxel `scatter_add` grid (`v5-Clean`) improves `k=4` while cutting params **46.6×** and latency **2.24×**.
- **Miscalibrated Intrinsics (`Known-K`) Stress Test**: **`+1.97 dB [+1.86, +2.07]` (`99.64%` win)** No-EPA and **`+1.44 dB`** (`98.56%` win) +EPA at `0.41 s`.

---

## Repository Layout

```text
posefree-ttt-3dgs/
├── src/posefree_ttt_gs/
│   ├── adapters/
│   │   ├── yonosplat_adapter.py      # Exact FP32 YoNoSplat <-> gsplat adapter (75.36 dB parity)
│   │   └── anysplat_adapter.py       # AnySplat adapter utilities
│   ├── data/
│   │   └── re10k_torch.py            # Sharded RE10K & ACID PyTorch chunk loaders
│   ├── models/
│   │   ├── v5_light_optimizer.py     # Lightweight 1.38M coupled 1st-order optimizer (v5 + 6 ablation switches)
│   │   ├── v4_optimizer_core.py      # Exact FP32 gradient probe, Adam moments & Sim(3) pose head
│   │   ├── pipeline_v4.py            # v4.1 spatially-preconditioned optimizer (64.4M)
│   │   └── ...                       # Core GaussianState, pose & rendering helpers
│   ├── renderers/
│   │   └── gsplat_renderer.py        # Strict FP32 gsplat rasterizer wrapper
│   └── utils/
│       └── metrics.py                # PSNR / SSIM / camera RRE metrics
├── scripts/
│   ├── train_ddp_v5.py               # Multi-GPU DDP trainer for v5 (all 6 variants + Stage-2 L2-SP)
│   ├── eval_v5_paper_tables.py       # Full strict-FP32 paper benchmark (RE10K/ACID, Pred-K/Known-K, K=0..8, V=4..12)
│   ├── eval_v5_ablation_matrix.py    # 10,000-resample paired bootstrap matrix across all 6 ablation arms
│   ├── eval_external_baselines.py    # Native-parity evaluators for AnySplat, DA3-GIANT & HunyuanWorld-Mirror
│   ├── make_paper_figures.py         # Reproducible vector SVG figure generator from verified JSONs
│   ├── export_qualitative_grid.py    # Side-by-side RGB + error-heatmap qualitative grid exporter (GPU)
│   ├── train_ddp_v4.py               # v4.1 DDP trainer
│   └── eval_v4_paper_tables.py       # v4.1 benchmark suite
├── tests/
│   ├── test_v5_grad_probe.py         # v5 Step-0 identity, finite-difference & ablation toggle gate
│   └── test_v4_grad_probe.py         # v4 bilateral finite-difference & invariance gate
├── paper/
│   ├── main.tex                      # Complete LaTeX paper manuscript (populated from verified JSONs)
│   └── references.bib                # BibTeX references
├── results/
│   ├── v5/                           # All verified v5 Stage-2, 6-arm ablation & external SOTA JSON logs
│   └── v4/                           # Verified v4.1 & Adam-200 FP32 JSON logs
└── docs/
    ├── figures/                      # Publication vector SVG charts (Pareto, Ablation, Horizon, ACID/Known-K)
    ├── v5_experiment_report.md       # Full v5 publication-grade benchmark & ablation report
    └── v4_experiment_report.md       # v4.1 experiment report
```

---

## Quickstart

```bash
# 1. Run v5 verification gate (Step-0 FP32 identity, gradient flow, all 6 ablation toggles)
pytest -q tests/test_v5_grad_probe.py

# 2. Train matched Stage-2 optimization-aware v5-Clean (3x GPU DDP, strict FP32 YoNoSplat)
torchrun --nproc_per_node=3 scripts/train_ddp_v5.py \
    --variant no_3d_precond --train-backbone --backbone-lr 1.5e-6 --lr 1e-4 \
    --lambda-proxy-k0 0.50 --lambda-pose-l2sp 1e-3 \
    --shard-train-by-rank --random-tuples --max-steps 4500 \
    --out-dir outputs/v5_stage2_clean

# 3. Run full strict-FP32 paper benchmark suite
python scripts/eval_v5_paper_tables.py \
    --ckpt outputs/v5_stage2_clean/best_ckpt_no_3d_precond.pt \
    --eval-ks 0 1 2 4 6 8 --eval-views 4 6 8 12 --mv-scenes 50 --run-epa \
    --out-json results/v5/stage2_paper_eval_v5_clean_best_fp32.json
```
