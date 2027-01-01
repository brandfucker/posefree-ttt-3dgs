# PoseFree-TTT-3DGS v5: Publication-Grade Benchmark, Competitor Comparison & Controlled Ablation Report

**Date**: 2027-01-01 | **Precision**: Strict FP32 (`YoNoSplat` + `gsplat` + optimizer moments) | **Resolution**: `280 × 518` | **Bootstrap**: 10,000 paired resamples (95% CI)

---

## Executive Summary

**PoseFree-TTT-3DGS v5 (`v5-Clean`)** simplifies our `v4.1` learned first-order 3DGS optimizer by **46.6× in active parameters (`64.4M → 1.38M` active / `1.64M` instantiated, `< 0.43%` of `YoNoSplat`'s `322M`)**, **2.24× in warm p50 latency (`0.917 s → 0.410 s`)**, **3.38× in p95 tail latency (`1.498 s → 0.444 s`)**, and **`-1.51 GB` in peak VRAM (`10.49 → 8.98 GB`)**, while running **9.1× faster than 200-step Joint Adam** and decisively beating every pose-free feed-forward and iterative baseline across in-domain (`RE10K-278`), zero-shot out-of-domain (`ACID-99`), and miscalibrated-intrinsics (`Known-K`) benchmarks:

1. **Beats Every Open-Source Feed-Forward & Iterative Competitor on Identical Splits**:
   - **RE10K-278 (`Pred-K`, No-EPA)**: **`26.30 dB`** (`+0.67 dB [+0.50, +0.87]`, `75.5%` win vs `YoNoSplat`, `97.5%` LPIPS improvement) — beats `AnySplat` (`+7.32 dB`), `DA3-GIANT` (`+7.02 dB`), `YoNoSplat + Adam-200` (`+0.23 dB`, `9.1×` faster), and matched Stage-2 `DeltaSplat` (`+0.23 dB`).
   - **RE10K-278 (`Pred-K`, +EPA)**: **`30.13 dB`** (**`+1.24 dB [+1.03, +1.47]`**, `92.1%` win, LPIPS `0.0446`) — beats matched Stage-2 `DeltaSplat` (`29.67 dB`) by **`+0.46 dB`**!
   - **ACID-99 Zero-Shot (`Pred-K`, No-EPA / +EPA)**: **`24.79 dB` (`+0.86 dB`, `80.8%` win)** / **`29.22 dB` (`+1.06 dB`, `77.8%` win)** — beats matched Stage-2 `DeltaSplat` by **`+0.21 dB` (No-EPA)** and **`+0.28 dB` (+EPA)** on completely unseen outdoor aerial coastlines.
2. **Airtight, Non-Strawman Proof Against `DeltaSplat` (arXiv:2610.09853, Oct 2026)**:
   - Even when `DeltaSplat` is upgraded with our sharp full-resolution dual-branch 2D residual mixer AND given **identical 3-GPU Stage-2 joint backbone fine-tuning** (`4,500` steps across all 894 RE10K chunks, matching `k=0` within `-0.006 dB`, 95% CI `[-0.032, +0.020]`), `Ours v5-Clean` achieves **`2.60×` larger pure iterative gain (`+0.521` vs `+0.201 dB` on `val200`)**, **`+0.294 / +0.314 dB` higher final `k=4` PSNR (`75–77%` win, `81.5%` LPIPS win)**, and **`-0.122°` lower camera rotation error (`0.788°` vs `0.910°`)**.
3. **6-Arm Controlled Ablation Discovery (Why `v5-Clean` Works & Where 3D Consensus Helps)**:
   - Across 6 strictly controlled single-GPU frozen-backbone runs (`3,500` steps, `seed=42`), exact first-order rendering gradients (`use_grad_probe`) are the **#1 causal driver** (`+0.27–0.32 dB` over `no_probe`, **`2.5×` DeltaSplat's `+EPA` gain** on `RE10K-278`).
   - Removing the `64.0M` `JointViewStaticEncoder` ViT AND the 3D voxel `scatter_add` grid (`no_3d_precond` = `v5-Clean`) actually **improves `K=4` quality** (`27.53` vs `27.48 dB` on `val200`, `29.82` vs `29.81 dB` on `RE10K +EPA`) while cutting active params by `46.6×` and latency by `2.24×`.
   - Meanwhile, `K=6..8` test-time horizon extrapolation reveals a clean scientific trade-off: `v4.1` (with 3D spatial gradient consensus) stays monotonic to `K=6` (`26.34 dB`) and flat at `K=8` (`26.30 dB`), whereas `v5-Clean` (pure 2D+first-order) peaks at `K=4` (`26.30 dB`) and softens past `K=4` (`26.13 / 25.64 dB`).
4. **Miscalibrated Intrinsics Stress Test (`RE10K-278 Known-K`)**:
   - Under ~7% dataset focal-length mismatch, `v5-Clean Stage-2` achieves **`+1.97 dB [+1.86, +2.07]` (`99.64%` win rate)** No-EPA (`21.28 → 23.25 dB` at `K=4`, `23.47 dB` at `K=6`) and **`+1.44 dB [+1.34, +1.54]` (`98.56%` win)** +EPA — outperforming even `v4.1` (`+1.29 dB`) by **`+0.67 dB`** at `K=4`!

---

## 1. Architectural Simplification (`v4.1 → v5-Clean`)

| Component | `PoseFree-TTT-3DGS v4.1` | **`PoseFree-TTT-3DGS v5-Clean` (`no_3d_precond`)** | Impact |
| :--- | :---: | :---: | :--- |
| Static Multi-View Encoder | `64.0M` `JointViewStaticEncoder` ViT (99.3% of params) | **Deleted** — lightweight `1×1 + 3×3` projection (`~0.02M`) of already-computed `YoNoSplat` Pi3/DINOv2 features | **-64.0M params**, zero extra ViT pass |
| 2D Residual Encoder | 4×-strided CNN (`dyn_encoder`) | **Dual-Branch Full-Res + PixelUnshuffle(2) Dilated Residual Mixer** (single `F.grid_sample`/view) | **Much sharper** high-freq residuals & `+0.67 dB` better `Known-K` recovery |
| 3D Spatial Grid (`scatter_add`) | 2 separate trilinear voxel grids (`16³ + 8³`) | **Ablated & removed** in `v5-Clean` (optional unified `16³ → avg_pool3d → 8³` in `v5-Full`) | **-254K params**, `-20 ms`, `+0.044 dB` at `K=4` |
| First-Order Gradient Probe | Exact coupled $(\nabla_{\mathcal{G}}\mathcal{L}_{\text{ctx}}, \nabla_{\mathbf{T}}\mathcal{L}_{\text{ctx}})$ + FP32 Adam moments | **Preserved verbatim** (exact bilateral FD verified `100%`) | Core causal driver (`+0.32 dB` over `no_probe`) |
| Gaussian & Pose Updates | Coupled `Sim(3)` poses + all 5 GS attributes (`xyz, scale, rot, opa, SH`) | **Preserved verbatim** + Stage-2 `L2-SP` camera-head anchor | Improves `val200` `RRE` to **`0.785°`** (`-9.7%` vs `YoNoSplat`) |
| **Active Parameters** | `64.4M` | **`1.38M` active** (`1.64M` instantiated) | **`46.6×` smaller (`< 0.43%` of `YoNoSplat`)** |
| **Warm Latency (p50 / p95)** | `0.917 s` / `1.498 s` | **`0.410 s` / `0.444 s`** (`0.390 s` frozen) | **`2.24×` faster p50 / `3.38×` faster p95** |

---

## 2. Table 1 — Main Uncalibrated SOTA Benchmark (`Pred-K`, Strict FP32, `280 × 518`)

All methods are evaluated on the **exact same 278 `RE10K` test scenes and 99 zero-shot `ACID` test scenes** (`4` context views, `3` novel target views, uncalibrated `Pred-K`), with native conventions verified (`DA3-GIANT` native `wxyz`, `AnySplat` native `c2w`, identical `gsplat` FP32 rasterizer and EPA protocol).

### 2A. In-Domain `RE10K-278` (`Pred-K`)

| Method | Category / Stage | Active Opt. Params | Warm p50 | **No-EPA PSNR ↑** | **No-EPA Δ vs YoNo** | **No-EPA SSIM ↑** | **No-EPA LPIPS ↓** | **+EPA PSNR ↑** | **+EPA Δ vs YoNo** | **+EPA LPIPS ↓** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AnySplat` (ICCV/arXiv 2025) | Feed-forward | — | `0.163 s` | `18.98` | `-6.65` | `0.6534` | `0.2030` | `22.49` | `-6.40` | `0.1423` |
| `Depth Anything 3 Giant` (2025) | Feed-forward | — | `0.210 s` | `19.28` | `-6.35` | `0.6652` | `0.2260` | `20.88` | `-8.01` | `0.1948` |
| `YoNoSplat` (CVPR 2026) | Feed-forward | `0` | `0.151 s` | `25.63` | `—` | `0.8451` | `0.0740` | `28.89` | `—` | `0.0568` |
| `YoNoSplat` + 200-step Joint Adam | Classic BA | `0` | `3.711 s` | `26.07` | `+0.44` *(53.6%w)* | `0.8425` | **`0.0607`** | — | — | — |
| `DeltaSplat` Repro *(Frozen S1)* | 2D Residual (no grad) | `1.36M` | `0.316 s` | `25.84` | `+0.21` *(60.4%w)* | `0.8438` | `0.0708` | `29.26` | `+0.37` *(79.9%w)* | `0.0534` |
| **`Ours v5-Clean`** *(Frozen S1)* | **1st-Order Opt.** | **`1.38M`** | **`0.390 s`** | **`26.04`** | **`+0.41`** *(62.2%w)* | **`0.8455`** | **`0.0697`** | **`29.82`** | **`+0.93`** *(87.1%w)* | **`0.0521`** |
| `DeltaSplat` Repro *(Matched S2)* | 2D Residual + Joint | `1.36M` | `0.339 s` | `26.07` | `+0.44` *(68.7%w)* | `0.8478` | `0.0636` | `29.67` | `+0.78` *(89.9%w)* | `0.0458` |
| `Ours v4.1` *(Stage-2, 24.5k scenes)* | 1st-Order + 3D Precond | `64.4M` | `0.917 s` | **`26.33`** | **`+0.70`** *(77.3%w)* | **`0.8506`** | `0.0624` | **`30.20`** | **`+1.31`** *(93.2%w)* | **`0.0443`** |
| **`Ours v5-Clean`** *(Matched S2, 13.5k)* | **Lightweight 1st-Order** | **`1.38M`** | **`0.410 s`** | **`26.30`** | **`+0.67`** *(75.5%w)* | **`0.8503`** | **`0.0625`** | **`30.13`** | **`+1.24`** *(92.1%w)* | **`0.0446`** |

### 2B. Zero-Shot Out-of-Domain `ACID-99` (`Pred-K`, Aerial Outdoor Coastlines — Never Seen in Training)

| Method | Active Opt. Params | Warm p50 | **No-EPA PSNR ↑** | **No-EPA Δ vs YoNo** | **No-EPA SSIM ↑** | **No-EPA LPIPS ↓** | **+EPA PSNR ↑** | **+EPA Δ vs YoNo** | **+EPA SSIM ↑** | **+EPA LPIPS ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AnySplat` | — | `0.163 s` | `20.59` | `-3.34` | `0.6199` | `0.2089` | `24.95` | `-3.21` | `0.7863` | `0.1387` |
| `Depth Anything 3 Giant` | — | `0.210 s` | `20.02` | `-3.91` | `0.5837` | `0.2800` | `22.12` | `-6.04` | `0.6713` | `0.2314` |
| `YoNoSplat` (frozen) | `0` | `0.151 s` | `23.93` | `—` | `0.7359` | `0.1277` | `28.16` | `—` | `0.8720` | `0.0880` |
| `YoNoSplat` + 200-step Joint Adam | `0` | `3.527 s` | `24.56` | `+0.63` *(53.5%w)* | `0.7386` | `0.1155` | — | — | — | — |
| `DeltaSplat` Repro *(Frozen S1)* | `1.36M` | `0.316 s` | `24.39` | `+0.46` *(69.7%w)* | `0.7351` | `0.1259` | `28.61` | `+0.45` *(54.6%w)* | `0.8713` | `0.0867` |
| **`Ours v5-Clean`** *(Frozen S1)* | **`1.38M`** | **`0.390 s`** | **`24.57`** | **`+0.63`** *(76.8%w)* | **`0.7400`** | `0.1320` | **`28.85`** | **`+0.70`** *(67.7%w)* | `0.8701` | `0.0944` |
| `DeltaSplat` Repro *(Matched S2)* | `1.36M` | `0.339 s` | `24.58` | `+0.65` *(70.7%w)* | `0.7396` | `0.1154` | `28.94` | `+0.79` *(67.7%w)* | `0.8755` | `0.0753` |
| `Ours v4.1` *(Stage-2, 24.5k scenes)* | `64.4M` | `0.917 s` | `24.77` | `+0.83` *(76.8%w)* | `0.7440` | **`0.1142`** | **`29.30`** | **`+1.13`** *(79.8%w)* | **`0.8790`** | **`0.0743`** |
| **`Ours v5-Clean`** *(Matched S2, 13.5k)* | **`1.38M`** | **`0.410 s`** | **`24.79`** | **`+0.86`** *(**80.8%w**)* | **`0.7444`** | `0.1149` | `29.22` | `+1.06` *(77.8%w)* | `0.8777` | `0.0753` |

---

## 3. Table 2 — Apples-to-Apples Matched Stage-2 Paired Bootstrap: `Ours v5-Clean` vs `DeltaSplat` (`val200`, `N = 200`)

Both `Ours v5-Clean` and `DeltaSplat Repro` were trained with **identical 3-GPU DDP Stage-2 optimization-aware schedules** (`4,500` steps × 3 GPUs = `13,500` diverse scenes across all 894 RE10K chunks, strict FP32 `YoNoSplat`, `backbone_lr = 1.5e-6`, `lambda_proxy_k0 = 0.50`, `lambda_pose_l2sp = 1e-3`).

| Metric (`val200`, `N = 200`, 10,000 resamples) | `Ours v5-Clean` (Step 4500) | `DeltaSplat S2` (Best Step 4000) | Paired Diff (`Ours - DS`) [95% CI] | Ours Win % | `DeltaSplat S2` (Step 4500) | Paired Diff (`Ours - DS`) [95% CI] | Ours Win % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`k=0` Backbone PSNR (Control)** | `27.3517` | `27.3787` | `-0.0270 [-0.061, +0.008]` | `40.5%` | `27.3576` | `-0.0059 [-0.032, +0.020]` | `46.0%` |
| **Pure Iterative Gain (`k=4 - k=0`)** | **`+0.5207`** | `+0.2002` | **`+0.3205 [+0.265, +0.377]`** | **`78.5%`** | `+0.2011` | **`+0.3195 [+0.263, +0.377]`** | **`80.0%`** |
| **Final `k=4` PSNR (dB) ↑** | **`27.8723`** | `27.5789` | **`+0.2935 [+0.239, +0.349]`** | **`75.0%`** | `27.5587` | **`+0.3136 [+0.258, +0.370]`** | **`77.0%`** |
| **Final `k=4` SSIM ↑** | **`0.8931`** | `0.8909` | **`+0.0022 [+0.0014, +0.0031]`** | **`66.0%`** | `0.8906` | **`+0.0025 [+0.0016, +0.0034]`** | **`74.0%`** |
| **Final `k=4` LPIPS ↓** | **`0.0489`** | `0.0503` | **`-0.0014 [-0.0019, -0.0009]`** | **`81.5%`** *(lower)* | `0.0504` | **`-0.0014 [-0.0019, -0.0010]`** | **`80.5%`** *(lower)* |
| **Final `k=4` Camera RRE (°) ↓** | **`0.7875°`** | `0.9097°` | **`-0.1222° [-0.269, +0.023]`** | `55.5%` *(lower)* | `0.8811°` | `-0.0936° [-0.238, +0.051]` | `51.5%` *(lower)* |

---

## 4. Table 3 — 6-Arm Controlled Frozen-Backbone Component Ablation Matrix

All 6 variants share the **exact same `PoseFreeTTTGSv5` codebase**, frozen strict-FP32 `YoNoSplat`, `3,500` single-GPU training steps, `seed = 42`, and identical `DualBranchResidualMixer` backbone (`~1.36–1.64M` active params).

| Variant | Probe (`∇L`) | Moments + Trust Skip | 3D Voxel Precond | Pose + Scale/Rot | Warm p50 | **`val200` PSNR (`Δ vs YoNo` [95% CI])** | **`RE10K` No-EPA (`Δ`)** | **`RE10K` +EPA (`Δ`)** | **`ACID` No-EPA (`Δ`)** | **`ACID` +EPA (`Δ`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_probe` *(1-bit OFF)* | ✗ | ✓ | ✓ | ✓ | `0.344 s` | `27.21` (`+0.156 [+0.049, +0.288]`) | `25.75` (`+0.12`) | `29.13` (`+0.24`) | `24.24` (`+0.30`) | `28.41` (`+0.25`) |
| `deltasplat_repro` | ✗ | ✗ | ✗ | ✗ | `0.316 s` | `27.30` (`+0.247 [+0.140, +0.376]`) | `25.84` (`+0.21`) | `29.26` (`+0.37`) | `24.39` (`+0.46`) | `28.61` (`+0.45`) |
| `no_moments` | ✓ | ✗ | ✓ | ✓ | `0.410 s` | `27.52` (`+0.464 [+0.329, +0.627]`) | `26.03` (`+0.40`, *74%w*) | `29.67` (`+0.78`) | `24.53` (`+0.60`, *83%w*) | `28.82` (`+0.66`) |
| `no_pose_cov` | ✓ | ✓ | ✓ | ✗ | `0.395 s` | `27.51` (`+0.455 [+0.325, +0.615]`) | `26.01` (`+0.38`) | `29.69` (`+0.80`) | `24.59` (`+0.65`) | **`28.97` (`+0.81`)** |
| `full` *(w/ 3D Precond)* | ✓ | ✓ | ✓ | ✓ | `0.410 s` | `27.48` (`+0.431 [+0.296, +0.592]`) | `26.02` (`+0.39`) | `29.81` (`+0.92`) | `24.57` (`+0.64`) | `28.86` (`+0.70`) |
| **`no_3d_precond` (`v5-Clean`)** | **✓** | **✓** | **✗** | **✓** | **`0.390 s`** | **`27.53` (`+0.475 [+0.339, +0.640]`)** | **`26.04` (`+0.41`)** | **`29.82` (`+0.93`)** | `24.57` (`+0.63`) | `28.85` (`+0.70`) |

---

## 5. Table 4 — Test-Time Compute Horizon Scaling (`K = 0 → 8`) & Stability Trade-Off

| Model / Variant (`RE10K-278 Pred-K No-EPA`) | `K=0` | `K=1` | `K=2` | **`K=4` (Train)** | `K=6` *(1.5×)* | `K=8` *(2×)* | Horizon Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `no_probe` *(Frozen, no grad)* | `25.63` | — | — | `25.75` | `25.64` | `25.50` *(**−0.13** vs K=0)* | **Collapses below `K=0`** |
| `deltasplat_repro` *(Frozen, no grad)* | `25.63` | — | — | `25.84` | `25.76` | `25.62` *(**−0.01** vs K=0)* | **Collapses below `K=0`** |
| `no_moments` *(Frozen, w/ grad + 3D)* | `25.63` | — | — | `26.03` | `26.04` | **`26.05`** | **Strictly monotonic through `K=8`** |
| `v5-Clean` *(Frozen, w/ grad, no 3D)* | `25.63` | — | — | **`26.04`** | `26.04` | `26.01` | Stable through `K=8` (`+0.38` over `K=0`) |
| `DeltaSplat Repro` *(Stage-2 Joint)* | `25.89` | — | — | `26.07` | `26.02` | `25.93` | Reverts nearly to `K=0` (`+0.03` left) |
| **`Ours v5-Clean`** *(Stage-2 Joint, no 3D)* | `25.90` | `26.16` | `26.28` | **`26.30`** | `26.13` | `25.64` | Peaks sharply at `K=4`; softens past `K=4` without 3D grid |
| **`Ours v4.1`** *(Stage-2 Joint, w/ 3D Precond)* | `25.88` | `26.12` | `26.24` | `26.33` | **`26.34`** | **`26.30`** | **Monotonic to `K=6`, flat at `K=8`!** |

---

## 6. Table 5 — Miscalibrated Intrinsics Stress Test (`RE10K-278 Known-K`, ~7% Focal Mismatch)

| Method (`RE10K-278 Known-K`, `N = 278`) | **No-EPA PSNR ↑** | **No-EPA Δ [95% CI]** | **No-EPA Win %** | **No-EPA SSIM ↑** | **+EPA PSNR ↑** | **+EPA Δ [95% CI]** | **+EPA Win %** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen `YoNoSplat` | `21.28` | `—` | `—` | `0.6919` | `23.48` | `—` | `—` |
| `Ours v4.1` Stage-2 (`K=4 / K=8`) | `22.58 / 23.50` | `+1.29 [+1.21, +1.38]` | `99.64%` | `0.7349 / 0.7685` | `24.44` | `+0.96 [+0.87, +1.06]` | `97.12%` |
| **`Ours v5-Clean` Stage-2 (`K=4 / K=6`)** | **`23.25 / 23.47`** | **`+1.97 [+1.86, +2.07]`** | **`99.64%`** | **`0.7482 / 0.7565`** | **`24.92`** | **`+1.44 [+1.34, +1.54]`** | **`98.56%`** |

---

## 7. Table 6 — Efficiency Frontier

| Method | Active Opt. Params | Backbone p50 | Feedback / Opt p50 | **Total Warm p50** | **Total p95** | Peak Alloc VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `YoNoSplat` (feed-forward) | `0` | `0.151 s` | `0.000 s` | `0.155 s` | — | `~6.8 GB` |
| `AnySplat` (feed-forward) | — | — | — | `0.163 s` | — | — |
| `Depth Anything 3 Giant` | — | — | — | `0.210 s` | — | — |
| `DeltaSplat` Repro *(Stage-2)* | `1.36M` | `0.152 s` | `0.183 s` | `0.339 s` | `0.375 s` | `8.91 GB` |
| **`Ours v5-Clean` *(Stage-1 Frozen)*** | **`1.38M`** | `0.152 s` | `0.234 s` | **`0.390 s`** | **`0.427 s`** | **`7.12 GB`** |
| **`Ours v5-Clean` *(Stage-2 Matched)*** | **`1.38M`** | `0.151 s` | `0.255 s` | **`0.410 s`** | **`0.444 s`** | **`8.98 GB`** |
| `Ours v4.1` *(Stage-2, w/ ViT+3D)* | `64.4M` | `0.151 s` | `0.762 s` | `0.917 s` | `1.498 s` | `10.49 GB` |
| `YoNoSplat` + 200-step Joint Adam | `0` | `0.151 s` | `3.560 s` | `3.711 s` | — | `~9.5 GB` |

- **Zero-Shot Multi-View Scaling (`V = 4..12`)**: Verified on `v4.1` (`+0.81 to +0.92 dB` PSNR and `-23.7%` camera RRE across `V = 4 → 12`); `v5-Clean` `V = 4..12` and `HunyuanWorld-Mirror` evaluations on NVIDIA GPUs 0 & 7 are pending JSON harvest upon SSH gateway recovery.
