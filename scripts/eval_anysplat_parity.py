#!/usr/bin/env python3
"""Gate-0 verification: AnySplat native vs Adapter k=0 parity + latency & VRAM probe.

Verifies before spending any GPU training hours:
1. Adapter k=0 matches native AnySplat DecoderSplattingCUDA within < 0.05 dB PSNR.
2. Measures warmed synchronized p95 latency (t0) and peak VRAM of frozen AnySplat.
3. Measures warmed synchronized latency & peak VRAM of 6-loop PoseFreeTTTGS forward.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from posefree_ttt_gs.adapters import AnySplatAdapter
from posefree_ttt_gs.models import PoseFreeTTTGS
from posefree_ttt_gs.renderers import GsplatRenderer
from posefree_ttt_gs.utils import compute_psnr, compute_ssim


def load_folder_images(folder: Path, max_views: int, size: tuple[int, int]) -> torch.Tensor:
    paths = sorted([p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")
    if len(paths) > max_views:
        idx = np.linspace(0, len(paths) - 1, max_views, dtype=int)
        paths = [paths[i] for i in idx]

    h, w = size
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((w, h), Image.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(imgs, dim=0).unsqueeze(0)  # (1, V, 3, H, W)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate-0 AnySplat parity & latency benchmark")
    parser.add_argument("--anysplat-repo", type=Path, default=Path("third_party/AnySplat"))
    parser.add_argument("--image-dir", type=Path, default=Path("third_party/AnySplat/examples/vrnerf/riverview"))
    parser.add_argument("--model-id", type=str, default="lhjiang/anysplat")
    parser.add_argument("--num-views", type=int, default=4)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--num-loops", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Gate-0] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    images_01 = load_folder_images(args.image_dir, args.num_views, (args.height, args.width)).to(device)
    b, v, _, h, w = images_01.shape
    print(f"[Gate-0] Loaded {v} views at {h}x{w} from {args.image_dir}")

    adapter = AnySplatAdapter(args.anysplat_repo, model_id=args.model_id, token_dim=256, device=device)
    bg = adapter.backbone.decoder.background_color.to(device).unsqueeze(0)
    renderer = GsplatRenderer(backgrounds=bg)

    # 1. Native AnySplat render vs Adapter k=0 render parity
    gaussians, pred_pose = adapter.extract_native(images_01)
    with torch.no_grad():
        near = torch.full((b, v), 0.01, device=device)
        far = torch.full((b, v), 100.0, device=device)
        native_out = adapter.backbone.decoder.forward(
            gaussians,
            pred_pose["extrinsic"],
            pred_pose["intrinsic"],
            near,
            far,
            (h, w),
            "depth",
        )
        native_rgb = native_out.color.clamp(0.0, 1.0)  # (B, V, 3, H, W)
        native_depth = native_out.depth.unsqueeze(2) if native_out.depth is not None else None

        state0, c2w0, pix_k0 = adapter.convert_to_state(gaussians, pred_pose, h, w)
        adapt_rgb, adapt_alpha = renderer(state0, c2w0, pix_k0, h, w)
        adapt_rgb = adapt_rgb.clamp(0.0, 1.0)

    parity_psnr = float(compute_psnr(adapt_rgb, native_rgb).item())
    parity_ssim = float(compute_ssim(adapt_rgb.view(b * v, 3, h, w), native_rgb.view(b * v, 3, h, w)).item())
    max_diff = float((adapt_rgb - native_rgb).abs().max().item())
    obs_psnr_native = float(compute_psnr(native_rgb, images_01).item())
    obs_psnr_adapt = float(compute_psnr(adapt_rgb, images_01).item())

    print(f"[Gate-0] Gaussians: {state0.num_gaussians} | SH degree: {state0.sh_degree}")
    print(f"[Gate-0] Parity (Adapter vs Native): PSNR={parity_psnr:.2f} dB | SSIM={parity_ssim:.5f} | MaxAbsDiff={max_diff:.5f}")
    print(f"[Gate-0] Context Fit PSNR: Native={obs_psnr_native:.3f} dB vs Adapter={obs_psnr_adapt:.3f} dB (delta={abs(obs_psnr_adapt - obs_psnr_native):.4f} dB)")

    # 2. Warmed synchronized latency of frozen AnySplat (t0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times_init = []
    for i in range(args.warmup + args.repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            g, p = adapter.extract_native(images_01)
            s0, c0, k0 = adapter.convert_to_state(g, p, h, w)
            _ = renderer(s0, c0, k0, h, w)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= args.warmup:
            times_init.append(dt)
    p95_init = float(np.percentile(times_init, 95))
    peak_init_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
    print(f"[Gate-0] Frozen AnySplat Init+Render p95: {p95_init:.3f}s | Peak VRAM: {peak_init_gb:.2f} GB")

    # 3. Warmed synchronized latency of 6-loop PoseFreeTTTGS refiner (zero diffusion at test time)
    refiner = PoseFreeTTTGS(
        dim=256,
        ttt_depth=6,
        ttt_heads=8,
        num_loops=args.num_loops,
        feedback_stride=16,
        sh_coeffs_count=state0.sh_coeffs.shape[2],
        spawn_per_loop=256,
        max_gaussians=max(state0.num_gaussians + 2048, 65536),
        use_source_excluded_feedback=False,
    ).to(device).eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times_loop = []
    for i in range(args.warmup + args.repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = refiner(
                images=images_01,
                init_c2w=c2w0,
                intrinsics=pix_k0,
                init_state=state0,
                init_depth=native_depth,
                renderer=renderer,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if i >= args.warmup:
            times_loop.append(dt)
    p95_loop = float(np.percentile(times_loop, 95))
    peak_loop_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
    print(f"[Gate-0] {args.num_loops}-Loop TTT Refiner p95: {p95_loop:.3f}s | Total p95: {p95_init + p95_loop:.3f}s | Peak VRAM: {peak_loop_gb:.2f} GB")


if __name__ == "__main__":
    main()
