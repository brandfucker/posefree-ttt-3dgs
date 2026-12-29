# Autoresearch Program Guardrails (PoseFree-TTT-3DGS)

## Objective
Maximize sparse-view novel-view synthesis quality (PSNR / SSIM / LPIPS) on the fixed 20-scene proxy validation split while keeping:
- Zero diffusion overhead at inference time (< 1.5s / scene on 1 GPU)
- Peak inference VRAM under 24 GB for 16 views
- Strict multi-loop improvement from loop k=0 to k=4..6 (breaking ReSplat's 4-step saturation)

## Hard Rules (DO NOT VIOLATE)
1. **Polite GPU usage**: Always run `python scripts/check_gpu_idle.py --min-free-gb 35 --max-util 15` before launching any GPU job. Never touch GPUs occupied by other users.
2. **Locked evaluation**: Never modify the proxy validation split, evaluation metric definitions (`src/posefree_ttt_gs/utils/metrics.py`), or ground-truth data loaders.
3. **Budgeted iteration**: Each proxy experiment must finish within 15–20 minutes wall-clock time.
4. **Git ratchet**: Only commit changes that improve composite validation score (`PSNR + 10*SSIM - 10*LPIPS`) without violating VRAM or latency caps; automatically revert regressions.

## Searchable Axes
- `AdaptivePruneSpawn`: `spawn_per_loop`, `prune_threshold`, priority weights for `(residual, 1-opacity, uncertainty)`
- `LoopedTTTOptimizer`: `lr_max`, `ttt_depth`, `num_loops`, normalization placement
- `UncertaintyGatedDistillationLoss`: `gamma`, `lambda_distill`, `lambda_budget`, `lambda_pose`, `target_density`
- `PoseResidualRefiner`: `max_rot_step`, `max_trans_step`, anchoring schedule
