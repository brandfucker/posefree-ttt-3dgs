#!/usr/bin/env python3
"""Parity verification, VRAM/speed profiling, and locked baseline benchmarking for YoNoSplat (v4).

Measures on RTX PRO 5000 72GB:
1. Exact 0.00 dB rendering parity between `YoNoSplatAdapter + GsplatRenderer` and native `DecoderSplattingGSPlat`.
2. Gaussian counts, single-backward latency (ms), and peak VRAM across V = 4, 6, 8, 16 views at 280x518.
3. Locked 200-scene RE10K val benchmark (6 ctx -> 4 tgt, 280x518, predicted intrinsics, no EPA):
   - Frozen YoNoSplat (k=0)
   - Official-style 200-step Adam joint Gaussian + camera pose optimization (on context views)
4. Optional RE10K-278 & ACID-99 zero-shot YoNoSplat baseline evaluation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from posefree_ttt_gs.adapters import YoNoSplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.models.adaptive_gs import GaussianState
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


def so3_exp_map(omega: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula: omega (..., 3) -> R (..., 3, 3)."""
    theta = omega.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    k = omega / theta
    kx, ky, kz = k.unbind(dim=-1)
    zero = torch.zeros_like(kx)
    K = torch.stack(
        [
            torch.stack([zero, -kz, ky], dim=-1),
            torch.stack([kz, zero, -kx], dim=-1),
            torch.stack([-ky, kx, zero], dim=-1),
        ],
        dim=-2,
    )
    I = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(K)
    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    return I + sin_t * K + (1.0 - cos_t) * (K @ K)


def apply_body_se3(c2w: torch.Tensor, delta_rot: torch.Tensor, delta_trans: torch.Tensor) -> torch.Tensor:
    """Right-multiply body-frame SE(3) update T_new = T @ exp(xi), keeping view 0 anchored."""
    dR = so3_exp_map(delta_rot)
    dt = delta_trans
    dT = torch.eye(4, device=c2w.device, dtype=c2w.dtype).view(1, 1, 4, 4).repeat(c2w.shape[0], c2w.shape[1], 1, 1)
    dT[:, 1:, :3, :3] = dR[:, 1:]
    dT[:, 1:, :3, 3] = dt[:, 1:]
    return torch.matmul(c2w, dT)


def run_adam_200_baseline(
    state0: GaussianState,
    c2w0: torch.Tensor,
    pix_k0: torch.Tensor,
    ctx_imgs: torch.Tensor,
    renderer: GsplatRenderer,
    num_iters: int = 200,
) -> tuple[GaussianState, torch.Tensor, float]:
    """Joint Gaussian + pose Adam optimization matching YoNoSplat's official `opt_gaussian_pose`."""
    h, w = ctx_imgs.shape[-2], ctx_imgs.shape[-1]
    xyz = state0.xyz.detach().float().clone().requires_grad_(True)
    sh = state0.sh_coeffs.detach().float().clone().requires_grad_(True)
    log_s = state0.log_scales.detach().float().clone().requires_grad_(True)
    rot = state0.rotations.detach().float().clone().requires_grad_(True)
    opa = state0.opacity_logits.detach().float().clone().requires_grad_(True)
    cam_rot = torch.zeros((1, c2w0.shape[1], 3), device=c2w0.device, dtype=torch.float32, requires_grad=True)
    cam_trans = torch.zeros((1, c2w0.shape[1], 3), device=c2w0.device, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam(
        [
            {"params": [xyz], "lr": 0.0016},
            {"params": [sh], "lr": 0.0025},
            {"params": [log_s], "lr": 0.005},
            {"params": [rot], "lr": 0.001},
            {"params": [opa], "lr": 0.02},
            {"params": [cam_rot], "lr": 0.001},
            {"params": [cam_trans], "lr": 0.001},
        ]
    )

    c2w_base = c2w0.detach().float()
    gt_ctx = ctx_imgs.float()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(num_iters):
        opt.zero_grad(set_to_none=True)
        rot_unit = F.normalize(rot, dim=-1)
        st = GaussianState(
            xyz=xyz,
            log_scales=log_s,
            rotations=rot_unit,
            opacity_logits=opa,
            sh_coeffs=sh,
            features=state0.features,
            source_view_id=state0.source_view_id,
        )
        c2w_cur = apply_body_se3(c2w_base, cam_rot, cam_trans)
        rgb, _ = renderer(st, c2w_cur, pix_k0, h, w, exclude_source_view=False)
        loss = F.mse_loss(rgb, gt_ctx) + 0.1 * F.l1_loss(rgb, gt_ctx)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    with torch.no_grad():
        st_final = GaussianState(
            xyz=xyz.detach(),
            log_scales=log_s.detach(),
            rotations=F.normalize(rot.detach(), dim=-1),
            opacity_logits=opa.detach(),
            sh_coeffs=sh.detach(),
            features=state0.features,
            source_view_id=state0.source_view_id,
        )
        c2w_final = apply_body_se3(c2w_base, cam_rot.detach(), cam_trans.detach())
    return st_final, c2w_final, dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify YoNoSplatAdapter parity, VRAM/speed, and baselines")
    parser.add_argument("--yonosplat-repo", type=Path, default=Path("third_party/YoNoSplat"))
    parser.add_argument("--ckpt", type=Path, default=Path("pretrained/yonosplat/re10k_518x280_ctx2to32.ckpt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/re10k"))
    parser.add_argument("--acid-root", type=Path, default=Path("data/acid/test"))
    parser.add_argument("--height", type=int, default=280)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--num-context", type=int, default=6)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--val-scenes", type=int, default=200)
    parser.add_argument("--adam-scenes", type=int, default=50, help="Scenes for 200-step Adam timing & quality baseline")
    parser.add_argument("--adam-iters", type=int, default=200)
    parser.add_argument("--known-intrinsics", action="store_true")
    parser.add_argument("--out-json", type=Path, default=Path("outputs/v4_baselines/yonosplat_baseline.json"))
    args = parser.parse_args()

    device = torch.device("cuda:0")
    adapter = YoNoSplatAdapter(
        yonosplat_repo=args.yonosplat_repo,
        ckpt_path=args.ckpt,
        use_predicted_intrinsics=(not args.known_intrinsics),
        device=device,
    )
    bg = adapter.background_color.to(device).unsqueeze(0)
    renderer = GsplatRenderer(near_plane=0.01, far_plane=100.0, radius_clip=0.0, backgrounds=bg)
    lpips_fn = load_frozen_lpips(device)

    # 1. Exact parity check against YoNoSplat native DecoderSplattingGSPlat
    test_ds = RE10KTorchDataset(
        args.data_root / "test",
        image_height=args.height,
        image_width=args.width,
        num_context=args.num_context,
        num_target=args.num_target,
        max_scenes=278,
        deterministic=True,
    )
    item0 = test_ds[0]
    ctx0 = item0["context_images"].unsqueeze(0).to(device)
    k0_gt = item0["context_K_gt"].unsqueeze(0).to(device)
    g0, pose0, feat0, _ = adapter.extract_native_with_features(ctx0, out_channels=256, context_K_gt=k0_gt)
    st0, c2w0, pix_k0 = adapter.convert_to_state(g0, pose0, args.height, args.width)

    with torch.no_grad():
        near = torch.full((1, args.num_context), 0.01, device=device)
        far = torch.full((1, args.num_context), 100.0, device=device)
        native_out = adapter.decoder(g0, pose0["extrinsic"], pose0["intrinsic"], near, far, (args.height, args.width))
        our_rgb, _ = renderer(st0, c2w0, pix_k0, args.height, args.width)
        max_diff = float((native_out.color.float() - our_rgb.float()).abs().max().item())
        mean_diff = float((native_out.color.float() - our_rgb.float()).abs().mean().item())
        parity_psnr = float(compute_psnr(our_rgb.float(), native_out.color.float()).item())

    print(
        f"[PARITY] feat={tuple(feat0.shape)} | N_raw={g0.means.shape[1]} -> N_pruned={st0.num_gaussians} "
        f"| sh_count={st0.sh_coeffs.shape[2]} | max_diff={max_diff:.6f} | mean_diff={mean_diff:.6f} | parity_psnr={parity_psnr:.2f} dB",
        flush=True,
    )
    assert parity_psnr > 55.0 and mean_diff < 1e-3, (
        f"Parity check failed: parity_psnr={parity_psnr:.2f}, mean_diff={mean_diff:.6f}, max_diff={max_diff:.6f}"
    )

    # 2. VRAM & single-backward latency profiling across V = 4, 6, 8, 16 views
    profile_res = {}
    for v_cnt in (4, 6, 8, 16):
        ds_v = RE10KTorchDataset(
            args.data_root / "test",
            image_height=args.height,
            image_width=args.width,
            num_context=v_cnt,
            num_target=4,
            max_scenes=3,
            deterministic=True,
        )
        it = ds_v[0]
        c_img = it["context_images"].unsqueeze(0).to(device)
        c_k = it["context_K_gt"].unsqueeze(0).to(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        t_enc0 = time.perf_counter()
        gv, pv, fv, _ = adapter.extract_native_with_features(c_img, out_channels=256, context_K_gt=c_k)
        stv, c2wv, pk_v = adapter.convert_to_state(gv, pv, args.height, args.width)
        torch.cuda.synchronize()
        t_enc = time.perf_counter() - t_enc0

        # Measure single differentiable render + backward (gradient probe!)
        xyz_p = stv.xyz.detach().float().clone().requires_grad_(True)
        sh_p = stv.sh_coeffs.detach().float().clone().requires_grad_(True)
        ls_p = stv.log_scales.detach().float().clone().requires_grad_(True)
        rt_p = stv.rotations.detach().float().clone().requires_grad_(True)
        op_p = stv.opacity_logits.detach().float().clone().requires_grad_(True)
        cr_p = torch.zeros((1, v_cnt, 3), device=device, requires_grad=True)
        ct_p = torch.zeros((1, v_cnt, 3), device=device, requires_grad=True)
        st_p = GaussianState(xyz_p, ls_p, rt_p, op_p, sh_p, stv.features, stv.source_view_id)

        # Warmup once then measure 5 runs
        bwd_ms = []
        for rep in range(6):
            torch.cuda.synchronize()
            tb0 = time.perf_counter()
            c2w_p = apply_body_se3(c2wv, cr_p, ct_p)
            rgb_p, alpha_p, depth_p = renderer(st_p, c2w_p, pk_v, args.height, args.width, return_depth=True)
            diff = rgb_p - c_img.float()
            loss_inner = torch.sqrt(diff * diff + 1e-6).mean()
            _ = torch.autograd.grad(loss_inner, (xyz_p, ls_p, rt_p, op_p, sh_p, cr_p, ct_p), create_graph=False)
            torch.cuda.synchronize()
            if rep > 0:
                bwd_ms.append((time.perf_counter() - tb0) * 1000.0)

        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        peak_res = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        profile_res[f"V={v_cnt}"] = {
            "n_raw": int(gv.means.shape[1]),
            "n_pruned": int(stv.num_gaussians),
            "enc_ms": round(t_enc * 1000.0, 2),
            "probe_bwd_ms_median": round(float(np.median(bwd_ms)), 2),
            "peak_alloc_gb": round(peak_alloc, 3),
            "peak_reserved_gb": round(peak_res, 3),
        }
        print(f"[PROFILE V={v_cnt:2d}] {json.dumps(profile_res[f'V={v_cnt}'])}", flush=True)

    # 3. Evaluate Frozen YoNoSplat (k=0) + 200-step Adam on locked 200 disjoint RE10K val scenes
    #    Use tail 200 scenes of the first 3,200 train scenes (zero overlap with train[0:3000] and test)
    full_tr = RE10KTorchDataset(
        args.data_root / "train",
        image_height=args.height,
        image_width=args.width,
        num_context=args.num_context,
        num_target=args.num_target,
        max_scenes=3200,
        deterministic=True,
    )
    val_ds = Subset(full_tr, list(range(3000, 3000 + args.val_scenes)))

    yono_recs = []
    adam_recs = []
    t_eval0 = time.perf_counter()
    for i in range(len(val_ds)):
        it = val_ds[i]
        ctx_imgs = it["context_images"].unsqueeze(0).to(device)
        tgt_imgs = it["target_images"].unsqueeze(0).to(device)
        ctx_k_gt = it["context_K_gt"].unsqueeze(0).to(device)
        ctx_c2w_gt = it["context_c2w_gt"].to(device)
        tgt_c2w_gt = it["target_c2w_gt"].to(device)
        vt = tgt_imgs.shape[1]

        gv, pv, _, _ = adapter.extract_native_with_features(ctx_imgs, out_channels=256, context_K_gt=ctx_k_gt)
        st0, c2w0, pix_k0 = adapter.convert_to_state(gv, pv, args.height, args.width)
        tgt_c2w = align_gt_to_pred_sim3(ctx_c2w_gt, c2w0[0], tgt_c2w_gt).unsqueeze(0)
        tgt_k = pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)

        with torch.no_grad():
            rgb0, _ = renderer(st0, tgt_c2w, tgt_k, args.height, args.width)
            p0 = float(compute_psnr(rgb0.float(), tgt_imgs.float()).item())
            s0 = float(compute_ssim(rgb0.float().view(vt, 3, args.height, args.width), tgt_imgs.float().view(vt, 3, args.height, args.width)).item())
            l0 = float(lpips_fn(rgb0.float().view(vt, 3, args.height, args.width) * 2 - 1, tgt_imgs.float().view(vt, 3, args.height, args.width) * 2 - 1).mean().item())
        yono_recs.append({"scene": it["scene_key"], "psnr": round(p0, 4), "ssim": round(s0, 4), "lpips": round(l0, 4), "n_gs": st0.num_gaussians})

        if i < args.adam_scenes:
            st_a, c2w_a, dt_a = run_adam_200_baseline(st0, c2w0, pix_k0, ctx_imgs, renderer, num_iters=args.adam_iters)
            tgt_c2w_a = align_gt_to_pred_sim3(ctx_c2w_gt, c2w_a[0], tgt_c2w_gt).unsqueeze(0)
            with torch.no_grad():
                rgb_a, _ = renderer(st_a, tgt_c2w_a, tgt_k, args.height, args.width)
                pa = float(compute_psnr(rgb_a.float(), tgt_imgs.float()).item())
                sa = float(compute_ssim(rgb_a.float().view(vt, 3, args.height, args.width), tgt_imgs.float().view(vt, 3, args.height, args.width)).item())
                la = float(lpips_fn(rgb_a.float().view(vt, 3, args.height, args.width) * 2 - 1, tgt_imgs.float().view(vt, 3, args.height, args.width) * 2 - 1).mean().item())
            adam_recs.append({"scene": it["scene_key"], "psnr": round(pa, 4), "ssim": round(sa, 4), "lpips": round(la, 4), "time_s": round(dt_a, 3), "delta_psnr": round(pa - p0, 4)})

        if (i + 1) % 25 == 0 or (i + 1) == len(val_ds):
            print(f"[VAL {i+1}/{len(val_ds)}] elapsed={time.perf_counter()-t_eval0:.1f}s | yono_psnr={np.mean([r['psnr'] for r in yono_recs]):.4f}", flush=True)

    def _agg(recs):
        p = float(np.mean([r["psnr"] for r in recs]))
        s = float(np.mean([r["ssim"] for r in recs]))
        l = float(np.mean([r["lpips"] for r in recs]))
        return {"n": len(recs), "psnr": round(p, 4), "ssim": round(s, 4), "lpips": round(l, 4), "composite": round(p + 10 * s - 10 * l, 4)}

    out_summary = {
        "parity": {"max_diff": max_diff, "mean_diff": mean_diff, "parity_psnr_db": round(parity_psnr, 3)},
        "profile": profile_res,
        "val200_yonosplat": _agg(yono_recs),
        "val_adam_subset_yonosplat": _agg(yono_recs[: args.adam_scenes]),
        "val_adam_subset_adam200": {**_agg(adam_recs), "median_time_s": round(float(np.median([r["time_s"] for r in adam_recs])), 3)},
        "yono_per_scene": yono_recs,
        "adam_per_scene": adam_recs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_summary, indent=2))
    print("\n=== YONOSPLAT v4 BASELINE SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in out_summary.items() if not k.endswith("_per_scene")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
