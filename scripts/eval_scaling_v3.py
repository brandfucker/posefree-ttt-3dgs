#!/usr/bin/env python3
"""Comprehensive Test-Time Scaling (k=0..12), Occlusion-Stratified & Full-Test Evaluator for PoseFreeTTTGSv3."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from posefree_ttt_gs.adapters import AnySplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.models import PoseFreeTTTGSv3
from posefree_ttt_gs.renderers import GsplatRenderer
from posefree_ttt_gs.utils import compute_psnr, compute_ssim


def load_frozen_lpips(device: torch.device):
    import lpips

    orig_load = torch.load
    torch.load = lambda *a, **kw: orig_load(*a, **{**kw, "weights_only": False})
    try:
        fn = lpips.LPIPS(net="alex").to(device).eval()
    finally:
        torch.load = orig_load
    for p in fn.parameters():
        p.requires_grad = False
    return fn


def masked_psnr(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> float:
    m = mask.expand_as(pred).float()
    denom = m.sum().clamp(min=1.0)
    mse = (((pred - gt) ** 2) * m).sum() / denom
    return float((-10.0 * torch.log10(mse.clamp(min=1e-10))).item())


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PoseFreeTTTGSv3 scaling (k=0..max_k) & occlusion stratification")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--anysplat-repo", type=Path, default=Path("third_party/AnySplat"))
    parser.add_argument("--data-root", type=Path, default=Path("data/re10k/test"))
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--height", type=int, default=252)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--num-context", type=int, default=4)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--max-scenes", type=int, default=100)
    parser.add_argument("--eval-ks", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8, 12])
    parser.add_argument("--reset-memory", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    reset_mem = args.reset_memory or str(ckpt.get("arm", "")).startswith("reset_")

    lpips_fn = load_frozen_lpips(device)
    adapter = AnySplatAdapter(args.anysplat_repo, token_dim=32, device=device)
    bg = adapter.backbone.decoder.background_color.to(device).unsqueeze(0)
    renderer = GsplatRenderer(backgrounds=bg)

    ds = RE10KTorchDataset(
        args.data_root,
        image_height=args.height,
        image_width=args.width,
        num_context=args.num_context,
        num_target=args.num_target,
        max_scenes=args.max_scenes,
        deterministic=True,
    )
    sample = ds[0]
    g0, p0, _ = adapter.extract_native_with_features(sample["context_images"].unsqueeze(0).to(device), out_channels=256)
    s0, _, _ = adapter.convert_to_state(g0, p0, args.height, args.width)
    sh_count = s0.sh_coeffs.shape[2]

    max_k = max(args.eval_ks)
    model = PoseFreeTTTGSv3(
        native_feat_dim=256,
        static_embed_dim=768,
        static_depth=9,
        static_heads=12,
        static_out_dim=64,
        dyn_dim=32,
        mem_dim=128,
        mem_heads=8,
        coarse_res=8,
        fine_res=16,
        rec_dim=32,
        sh_coeffs_count=sh_count,
        num_loops=max_k,
        reset_memory=reset_mem,
        enable_pose_refiner=True,
        use_grad_checkpoint=False,
    ).to(device)
    model.load_state_dict(ckpt["refiner"], strict=True)
    model.eval()

    print(
        f"[eval_scaling_v3] ckpt={args.ckpt} (step={ckpt.get('step')}, arm={ckpt.get('arm')}, reset_mem={reset_mem}) "
        f"| scenes={len(ds)} | ks={args.eval_ks}",
        flush=True,
    )

    per_scene = []
    t0 = time.perf_counter()
    for idx in range(len(ds)):
        item = ds[idx]
        scene_key = item["scene_key"]
        ctx_imgs = item["context_images"].unsqueeze(0).to(device)
        tgt_imgs = item["target_images"].unsqueeze(0).to(device)
        ctx_c2w_gt = item["context_c2w_gt"].to(device)
        tgt_c2w_gt = item["target_c2w_gt"].to(device)
        _, vc, _, h, w = ctx_imgs.shape
        vt = tgt_imgs.shape[1]

        gaussians, pred_pose, native_feat = adapter.extract_native_with_features(ctx_imgs, out_channels=256)
        state0, c2w0, pix_k0 = adapter.convert_to_state(gaussians, pred_pose, h, w)
        tgt_c2w_aligned = align_gt_to_pred_sim3(ctx_c2w_gt, c2w0[0], tgt_c2w_gt).unsqueeze(0)
        tgt_k = pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)

        # Render k=0 alpha mask for well-supported vs disoccluded stratification
        rgb0, alpha0 = renderer(state0, tgt_c2w_aligned, tgt_k, h, w, exclude_source_view=False)
        weak_mask = (alpha0.float() <= 0.70)
        strong_mask = ~weak_mask

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                images=ctx_imgs,
                init_c2w=c2w0,
                intrinsics=pix_k0,
                target_c2w=tgt_c2w_aligned,
                target_intrinsics=tgt_k,
                init_state=state0,
                init_depth=None,
                native_feat_map=native_feat,
                renderer=renderer,
                num_loops=max_k,
                inference_final_only=False,
            )

        all_renders = [rgb0] + out.post_target_renders
        gt_c = tgt_imgs.float()
        rec: dict = {"scene": scene_key, "num_gaussians": state0.num_gaussians, "weak_frac": round(float(weak_mask.float().mean().item()), 4)}
        for k in args.eval_ks:
            pred_c = all_renders[k].float().clamp(0.0, 1.0)
            p_val = float(compute_psnr(pred_c, gt_c).item())
            s_val = float(compute_ssim(pred_c.view(vt, 3, h, w), gt_c.view(vt, 3, h, w)).item())
            l_val = float(lpips_fn(pred_c.view(vt, 3, h, w) * 2.0 - 1.0, gt_c.view(vt, 3, h, w) * 2.0 - 1.0).mean().item())
            p_weak = masked_psnr(pred_c, gt_c, weak_mask) if weak_mask.any() else p_val
            p_strong = masked_psnr(pred_c, gt_c, strong_mask) if strong_mask.any() else p_val
            rec[f"k={k}"] = {
                "psnr": round(p_val, 4),
                "ssim": round(s_val, 4),
                "lpips": round(l_val, 4),
                "psnr_weak": round(p_weak, 4),
                "psnr_strong": round(p_strong, 4),
            }
        per_scene.append(rec)
        if (idx + 1) % 20 == 0 or (idx + 1) == len(ds):
            print(f"[eval_scaling_v3] {idx+1}/{len(ds)} scenes ({(time.perf_counter()-t0)/(idx+1):.2f}s/scene)", flush=True)

    summary = {"ckpt": str(args.ckpt), "step": ckpt.get("step"), "arm": ckpt.get("arm"), "n_scenes": len(per_scene), "loops": {}, "per_scene": per_scene}
    for k in args.eval_ks:
        key = f"k={k}"
        p = float(np.mean([r[key]["psnr"] for r in per_scene]))
        s = float(np.mean([r[key]["ssim"] for r in per_scene]))
        l = float(np.mean([r[key]["lpips"] for r in per_scene]))
        pw = float(np.mean([r[key]["psnr_weak"] for r in per_scene]))
        ps = float(np.mean([r[key]["psnr_strong"] for r in per_scene]))
        summary["loops"][key] = {
            "psnr": round(p, 4),
            "ssim": round(s, 4),
            "lpips": round(l, 4),
            "composite": round(p + 10.0 * s - 10.0 * l, 4),
            "psnr_weak": round(pw, 4),
            "psnr_strong": round(ps, 4),
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2))
    print("\n=== TEST-TIME COMPUTE SCALING SUMMARY ===", flush=True)
    for k, v in summary["loops"].items():
        print(
            f"  {k:4s} | PSNR={v['psnr']:.4f}  SSIM={v['ssim']:.4f}  LPIPS={v['lpips']:.4f}  "
            f"Comp={v['composite']:.4f} | Weak={v['psnr_weak']:.4f}  Strong={v['psnr_strong']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
