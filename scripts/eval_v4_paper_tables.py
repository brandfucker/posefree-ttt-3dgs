#!/usr/bin/env python3
"""Comprehensive Top-Tier Paper Evaluation Suite for PoseFree-TTT-3DGS v4.

Evaluates a checkpoint (frozen-backbone OR Stage-2 joint-finetuned) across:
1. RE10K-278 Test (`6 ctx -> 4 tgt`, `280x518`):
   - Pred-K (uncalibrated) No-EPA & + EPA (100-step target-pose photometric alignment)
   - Known-K (calibrated)  No-EPA & + EPA
2. ACID-99 Zero-Shot Aerial Test (`6 ctx -> 4 tgt`, `280x518`):
   - Pred-K No-EPA & + EPA
   - Known-K No-EPA & + EPA
3. Test-Time Compute Scaling (`K = 0, 1, 2, 4, 6, 8`) & Multi-View Scaling (`V = 4, 6, 8, 12`)
4. Relative Camera Pose Accuracy (`RRE deg`, `AUC@5 / 10 / 20 deg`)
5. 10,000-Resample Paired Scene Bootstrap 95% CIs vs Frozen YoNoSplat!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from posefree_ttt_gs.adapters import YoNoSplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.models import PoseFreeTTTGSv4
from posefree_ttt_gs.models.adaptive_gs import GaussianState
from posefree_ttt_gs.models.pose_refiner import axis_angle_to_matrix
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


def paired_bootstrap(diffs: np.ndarray, n_resamples: int = 10000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean": round(float(diffs.mean()), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "win_rate_pct": round(float((diffs > 0).mean() * 100.0), 2),
    }


def compute_pose_errors_deg(c2w_pred: torch.Tensor, c2w_gt: torch.Tensor) -> tuple[float, list[float]]:
    R_p = c2w_pred.detach().float()[:, :3, :3]
    R_g = c2w_gt.detach().float().to(R_p.device)[:, :3, :3]
    v = R_p.shape[0]
    errs = []
    for i in range(v):
        for j in range(i + 1, v):
            diff = (R_p[i].T @ R_p[j]).T @ (R_g[i].T @ R_g[j])
            tr = (diff[0, 0] + diff[1, 1] + diff[2, 2]).item()
            cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
            errs.append(math.degrees(math.acos(cos_th)))
    return float(np.mean(errs)) if errs else 0.0, errs


def compute_auc(errors_deg: list[float], thresholds=(5.0, 10.0, 20.0)) -> dict[str, float]:
    if not errors_deg:
        return {f"auc@{int(t)}": 0.0 for t in thresholds}
    errs = np.sort(np.asarray(errors_deg, dtype=np.float64))
    n = len(errs)
    out = {}
    for th in thresholds:
        inliers = errs[errs < th]
        if len(inliers) == 0:
            out[f"auc@{int(th)}"] = 0.0
            continue
        # Standard trapezoidal AUC over cumulative error curve up to threshold (NumPy 1.x & 2.x compatible)
        xs = np.concatenate([[0.0], inliers, [th]])
        ys = np.concatenate([[0.0], np.arange(1, len(inliers) + 1) / float(n), [len(inliers) / float(n)]])
        trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
        out[f"auc@{int(th)}"] = round(float(trapz_fn(ys, xs) / th), 4)
    return out


def optimize_target_poses_epa(
    state: GaussianState,
    tgt_c2w_init: torch.Tensor,  # (1, Vt, 4, 4)
    tgt_k: torch.Tensor,         # (1, Vt, 3, 3)
    tgt_imgs: torch.Tensor,      # (1, Vt, 3, H, W)
    renderer: GsplatRenderer,
    iters: int = 100,
    lr: float = 0.005,
) -> torch.Tensor:
    """Standard YoNoSplat/NoPoSplat/DeltaSplat Evaluation Pose Alignment (EPA) on frozen Gaussians."""
    h, w = tgt_imgs.shape[-2], tgt_imgs.shape[-1]
    vt = tgt_c2w_init.shape[1]
    device = tgt_imgs.device
    c2w_base = tgt_c2w_init.detach().float()
    R0 = c2w_base[..., :3, :3]
    t0 = c2w_base[..., :3, 3]
    gt = tgt_imgs.detach().float()

    # Detach Gaussians strictly (EPA optimizes ONLY target camera poses!)
    st_frozen = GaussianState(
        xyz=state.xyz.detach().float(),
        log_scales=state.log_scales.detach().float(),
        rotations=state.rotations.detach().float(),
        opacity_logits=state.opacity_logits.detach().float(),
        sh_coeffs=state.sh_coeffs.detach().float(),
        features=state.features.detach(),
        source_view_id=state.source_view_id,
    )

    with torch.enable_grad():
        d_rot = torch.zeros((1, vt, 3), device=device, dtype=torch.float32, requires_grad=True)
        d_trans = torch.zeros((1, vt, 3), device=device, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([d_rot, d_trans], lr=lr)
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            dR = axis_angle_to_matrix(d_rot)
            R_p = torch.matmul(R0, dR)
            t_p = t0 + torch.matmul(R0, d_trans.unsqueeze(-1)).squeeze(-1)
            bot = torch.zeros((1, vt, 1, 4), device=device, dtype=torch.float32)
            bot[..., 3] = 1.0
            c2w_p = torch.cat([torch.cat([R_p, t_p.unsqueeze(-1)], dim=-1), bot], dim=-2)
            pred, _ = renderer(st_frozen, c2w_p, tgt_k.float(), h, w, exclude_source_view=False)
            loss = F.mse_loss(pred, gt) + 0.1 * F.l1_loss(pred, gt)
            loss.backward()
            opt.step()

    with torch.no_grad():
        dR = axis_angle_to_matrix(d_rot.detach())
        R_p = torch.matmul(R0, dR)
        t_p = t0 + torch.matmul(R0, d_trans.detach().unsqueeze(-1)).squeeze(-1)
        bot = torch.zeros((1, vt, 1, 4), device=device, dtype=torch.float32)
        bot[..., 3] = 1.0
        return torch.cat([torch.cat([R_p, t_p.unsqueeze(-1)], dim=-1), bot], dim=-2)


def eval_dataset(
    name: str,
    adapter: YoNoSplatAdapter,
    base_adapter: Optional[YoNoSplatAdapter],
    model: PoseFreeTTTGSv4,
    renderer: GsplatRenderer,
    ds,
    device: torch.device,
    lpips_fn,
    eval_ks: tuple[int, ...] = (0, 1, 2, 4),
    use_known_k: bool = False,
    run_epa: bool = False,
    epa_iters: int = 100,
) -> dict:
    adapter.set_use_predicted_intrinsics(not use_known_k)
    if base_adapter is not None:
        base_adapter.set_use_predicted_intrinsics(not use_known_k)
    model.eval()
    max_k = max(eval_ks)

    per_scene = []
    all_rre_errs: dict[int, list[float]] = {k: [] for k in eval_ks}
    base_rre_errs: list[float] = []

    with torch.no_grad():
        for idx in range(len(ds)):
            item = ds[idx]
            ctx_imgs = item["context_images"].unsqueeze(0).to(device)
            tgt_imgs = item["target_images"].unsqueeze(0).to(device)
            ctx_c2w_gt = item["context_c2w_gt"].to(device)
            tgt_c2w_gt = item["target_c2w_gt"].to(device)
            ctx_k_gt = item["context_K_gt"].unsqueeze(0).to(device)
            tgt_k_gt = item["target_K_gt"].unsqueeze(0).to(device)
            _, _, _, h, w = ctx_imgs.shape
            vt = tgt_imgs.shape[1]
            gt_t = tgt_imgs.float()

            rec: dict = {"idx": idx, "scene": item["scene_key"]}

            # Optional original frozen YoNoSplat baseline (when adapter was joint-finetuned!)
            if base_adapter is not None:
                gb, pb, _, _ = base_adapter.extract_native_with_features(
                    ctx_imgs, out_channels=256, context_K_gt=ctx_k_gt if use_known_k else None
                )
                stb, c2wb, pkb = base_adapter.convert_to_state(gb, pb, h, w)
                tkb = tgt_k_gt if use_known_k else pkb.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)
                tc2w_b = align_gt_to_pred_sim3(ctx_c2w_gt, c2wb[0], tgt_c2w_gt).unsqueeze(0)
                if run_epa:
                    tc2w_b = optimize_target_poses_epa(stb, tc2w_b, tkb, tgt_imgs, renderer, iters=epa_iters)
                pr_b, _ = renderer(stb, tc2w_b, tkb, h, w)
                pr_b = pr_b.float().clamp(0.0, 1.0)
                rre_b, errs_b = compute_pose_errors_deg(c2wb[0], ctx_c2w_gt)
                base_rre_errs.extend(errs_b)
                rec["orig_yonosplat"] = {
                    "psnr": round(float(compute_psnr(pr_b, gt_t).item()), 4),
                    "ssim": round(float(compute_ssim(pr_b.view(vt, 3, h, w), gt_t.view(vt, 3, h, w)).item()), 4),
                    "lpips": round(float(lpips_fn(pr_b.view(vt, 3, h, w) * 2 - 1, gt_t.view(vt, 3, h, w) * 2 - 1).mean().item()), 4),
                    "rre_deg": round(rre_b, 4),
                }

            g0, p0, nat, _ = adapter.extract_native_with_features(
                ctx_imgs, out_channels=256, context_K_gt=ctx_k_gt if use_known_k else None
            )
            st0, c2w0, pk0 = adapter.convert_to_state(g0, p0, h, w)
            tgt_k = tgt_k_gt if use_known_k else pk0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)
            rec["num_gaussians"] = st0.num_gaussians

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                static_map = model.encode_static(ctx_imgs, nat)
                carry = model.init_carry(st0, c2w0)
                states_map = {0: st0}
                c2ws_map = {0: c2w0}
                for step_k in range(1, max_k + 1):
                    carry, _ = model.run_window(
                        images=ctx_imgs,
                        intrinsics=pk0,
                        static_map=static_map,
                        carry=carry,
                        num_steps=1,
                        renderer=renderer,
                        inference_final_only=True,
                    )
                    if step_k in eval_ks:
                        states_map[step_k] = carry.state
                        c2ws_map[step_k] = carry.c2w

            for k in eval_ks:
                tc2w_k = align_gt_to_pred_sim3(ctx_c2w_gt, c2ws_map[k][0], tgt_c2w_gt).unsqueeze(0)
                if run_epa:
                    tc2w_k = optimize_target_poses_epa(states_map[k], tc2w_k, tgt_k, tgt_imgs, renderer, iters=epa_iters)
                pr_k, _ = renderer(states_map[k], tc2w_k, tgt_k, h, w)
                pr_k = pr_k.float().clamp(0.0, 1.0)
                rre_k, errs_k = compute_pose_errors_deg(c2ws_map[k][0], ctx_c2w_gt)
                all_rre_errs[k].extend(errs_k)
                rec[f"k={k}"] = {
                    "psnr": round(float(compute_psnr(pr_k, gt_t).item()), 4),
                    "ssim": round(float(compute_ssim(pr_k.view(vt, 3, h, w), gt_t.view(vt, 3, h, w)).item()), 4),
                    "lpips": round(float(lpips_fn(pr_k.view(vt, 3, h, w) * 2 - 1, gt_t.view(vt, 3, h, w) * 2 - 1).mean().item()), 4),
                    "rre_deg": round(rre_k, 4),
                }
            per_scene.append(rec)

    summary = {"dataset": name, "n_scenes": len(per_scene), "known_k": use_known_k, "epa": run_epa, "loops": {}}
    if base_adapter is not None:
        ps_b = np.array([r["orig_yonosplat"]["psnr"] for r in per_scene])
        ss_b = np.array([r["orig_yonosplat"]["ssim"] for r in per_scene])
        ls_b = np.array([r["orig_yonosplat"]["lpips"] for r in per_scene])
        rr_b = np.array([r["orig_yonosplat"]["rre_deg"] for r in per_scene])
        summary["orig_yonosplat"] = {
            "psnr": round(float(ps_b.mean()), 4),
            "ssim": round(float(ss_b.mean()), 4),
            "lpips": round(float(ls_b.mean()), 4),
            "rre_deg": round(float(rr_b.mean()), 4),
            **compute_auc(base_rre_errs),
        }
    for k in eval_ks:
        key = f"k={k}"
        ps = np.array([r[key]["psnr"] for r in per_scene])
        ss = np.array([r[key]["ssim"] for r in per_scene])
        ls = np.array([r[key]["lpips"] for r in per_scene])
        rr = np.array([r[key]["rre_deg"] for r in per_scene])
        summary["loops"][key] = {
            "psnr": round(float(ps.mean()), 4),
            "ssim": round(float(ss.mean()), 4),
            "lpips": round(float(ls.mean()), 4),
            "rre_deg": round(float(rr.mean()), 4),
            **compute_auc(all_rre_errs[k]),
        }

    ref_key = "orig_yonosplat" if base_adapter is not None else "k=0"
    ref_psnr = np.array([r[ref_key]["psnr"] for r in per_scene])
    ref_lpips = np.array([r[ref_key]["lpips"] for r in per_scene])
    k_main = f"k={4 if 4 in eval_ks else max_k}"
    main_psnr = np.array([r[k_main]["psnr"] for r in per_scene])
    main_lpips = np.array([r[k_main]["lpips"] for r in per_scene])
    summary["paired_bootstrap_vs_yonosplat"] = {
        "psnr": paired_bootstrap(main_psnr - ref_psnr),
        "lpips": paired_bootstrap(main_lpips - ref_lpips),
    }
    print(f"[{name} | known_K={use_known_k} | EPA={run_epa}] {json.dumps(summary)}", flush=True)
    return {"summary": summary, "per_scene": per_scene}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True, help="Trained v4 checkpoint (.pt)")
    parser.add_argument("--yonosplat-repo", type=Path, default=Path("third_party/YoNoSplat"))
    parser.add_argument("--yonosplat-ckpt", type=Path, default=Path("pretrained/yonosplat/re10k_518x280_ctx2to32.ckpt"))
    parser.add_argument("--re10k-test", type=Path, default=Path("data/re10k/test"))
    parser.add_argument("--acid-test", type=Path, default=Path("data/acid/test"))
    parser.add_argument("--height", type=int, default=280)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--num-context", type=int, default=6)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--eval-ks", type=int, nargs="+", default=[0, 1, 2, 4, 6, 8])
    parser.add_argument("--eval-views", type=int, nargs="*", default=[], help="Optional multi-view scaling sweep (e.g. 4 6 8 12)")
    parser.add_argument("--mv-scenes", type=int, default=50, help="Number of RE10K-278 scenes for multi-view scaling sweep")
    parser.add_argument("--run-epa", action="store_true")
    parser.add_argument("--epa-iters", type=int, default=100)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    lpips_fn = load_frozen_lpips(device)
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    use_grad_probe = payload.get("arm", "on") == "on"
    has_joint_bb = "adapter_encoder" in payload

    adapter = YoNoSplatAdapter(args.yonosplat_repo, args.yonosplat_ckpt, use_predicted_intrinsics=True, device=device)
    base_adapter = None
    if has_joint_bb:
        adapter.encoder.load_state_dict(payload["adapter_encoder"], strict=True)
        base_adapter = YoNoSplatAdapter(args.yonosplat_repo, args.yonosplat_ckpt, use_predicted_intrinsics=True, device=device)

    bg = adapter.background_color.to(device).unsqueeze(0)
    renderer = GsplatRenderer(near_plane=0.01, far_plane=100.0, radius_clip=0.0, backgrounds=bg)

    model = PoseFreeTTTGSv4(
        sh_coeffs_count=1,
        num_loops=4,
        reset_memory=True,
        use_grad_probe=use_grad_probe,
        compute_probe_when_off=True,
        enable_pose_refiner=True,
        use_grad_checkpoint=False,
    ).to(device)
    model.load_state_dict(payload["refiner"], strict=True)
    model.eval()

    re10k_ds = RE10KTorchDataset(
        args.re10k_test, args.height, args.width, args.num_context, args.num_target, max_scenes=278, deterministic=True
    )
    acid_ds = RE10KTorchDataset(
        args.acid_test, args.height, args.width, args.num_context, args.num_target, max_scenes=99, deterministic=True
    )

    results = {"ckpt": str(args.ckpt), "has_joint_backbone": has_joint_bb, "evals": {}}
    eval_ks = tuple(args.eval_ks)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    for ds_name, ds in (("RE10K-278", re10k_ds), ("ACID-99-ZeroShot", acid_ds)):
        for known_k in (False, True):
            tag = f"{ds_name}_{'knownK' if known_k else 'predK'}_noEPA"
            results["evals"][tag] = eval_dataset(
                ds_name, adapter, base_adapter, model, renderer, ds, device, lpips_fn,
                eval_ks=eval_ks, use_known_k=known_k, run_epa=False,
            )["summary"]
            args.out_json.write_text(json.dumps(results, indent=2))
            if args.run_epa:
                tag_e = f"{ds_name}_{'knownK' if known_k else 'predK'}_EPA"
                results["evals"][tag_e] = eval_dataset(
                    ds_name, adapter, base_adapter, model, renderer, ds, device, lpips_fn,
                    eval_ks=(0, 4), use_known_k=known_k, run_epa=True, epa_iters=args.epa_iters,
                )["summary"]
                args.out_json.write_text(json.dumps(results, indent=2))

    if args.eval_views:
        results["multiview_scaling"] = {}
        for nv in args.eval_views:
            mv_ds = RE10KTorchDataset(
                args.re10k_test, args.height, args.width, nv, args.num_target, max_scenes=args.mv_scenes, deterministic=True
            )
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            mv_res = eval_dataset(
                f"RE10K-MV{nv}", adapter, base_adapter, model, renderer, mv_ds, device, lpips_fn,
                eval_ks=(0, 4), use_known_k=False, run_epa=False,
            )["summary"]
            dt = time.perf_counter() - t0
            mv_res["avg_wall_s_per_scene"] = round(dt / max(1, len(mv_ds)), 4)
            mv_res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
            results["multiview_scaling"][f"V={nv}"] = mv_res
            args.out_json.write_text(json.dumps(results, indent=2))

    args.out_json.write_text(json.dumps(results, indent=2))
    print(f"Saved complete paper evaluation tables to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
