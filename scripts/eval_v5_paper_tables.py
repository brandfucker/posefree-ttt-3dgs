#!/usr/bin/env python3
"""Strict-FP32 Paper Evaluation Suite for PoseFree-TTT-3DGS v5 (all 6 ablation variants + Stage-2)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from posefree_ttt_gs.adapters import YoNoSplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.models import PoseFreeTTTGSv5, build_v5_variant
from posefree_ttt_gs.renderers import GsplatRenderer
from posefree_ttt_gs.utils import compute_psnr, compute_ssim

from eval_v4_paper_tables import (
    compute_auc,
    compute_pose_errors_deg,
    load_frozen_lpips,
    optimize_target_poses_epa,
    paired_bootstrap,
)


def eval_dataset_v5(
    name: str,
    adapter: YoNoSplatAdapter,
    base_adapter: Optional[YoNoSplatAdapter],
    model: PoseFreeTTTGSv5,
    renderer: GsplatRenderer,
    ds,
    device: torch.device,
    lpips_fn,
    eval_ks: tuple[int, ...] = (0, 1, 2, 4, 6, 8),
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
                carry = model.init_carry(st0, c2w0)
                states_map = {0: st0}
                c2ws_map = {0: c2w0}
                for step_k in range(1, max_k + 1):
                    carry, _ = model.run_window(
                        images=ctx_imgs, intrinsics=pk0, native_feat_map=nat,
                        carry=carry, num_steps=1, renderer=renderer, inference_final_only=True,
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
        summary["orig_yonosplat"] = {
            "psnr": round(float(np.mean([r["orig_yonosplat"]["psnr"] for r in per_scene])), 4),
            "ssim": round(float(np.mean([r["orig_yonosplat"]["ssim"] for r in per_scene])), 4),
            "lpips": round(float(np.mean([r["orig_yonosplat"]["lpips"] for r in per_scene])), 4),
            "rre_deg": round(float(np.mean([r["orig_yonosplat"]["rre_deg"] for r in per_scene])), 4),
            **compute_auc(base_rre_errs),
        }
    for k in eval_ks:
        key = f"k={k}"
        summary["loops"][key] = {
            "psnr": round(float(np.mean([r[key]["psnr"] for r in per_scene])), 4),
            "ssim": round(float(np.mean([r[key]["ssim"] for r in per_scene])), 4),
            "lpips": round(float(np.mean([r[key]["lpips"] for r in per_scene])), 4),
            "rre_deg": round(float(np.mean([r[key]["rre_deg"] for r in per_scene])), 4),
            **compute_auc(all_rre_errs[k]),
        }
    ref_key = "orig_yonosplat" if base_adapter is not None else "k=0"
    k_main = f"k={4 if 4 in eval_ks else max_k}"
    summary["paired_bootstrap_vs_yonosplat"] = {
        "psnr": paired_bootstrap(np.array([r[k_main]["psnr"] - r[ref_key]["psnr"] for r in per_scene])),
        "lpips": paired_bootstrap(np.array([r[k_main]["lpips"] - r[ref_key]["lpips"] for r in per_scene])),
    }
    print(f"[{name} | known_K={use_known_k} | EPA={run_epa}] {json.dumps(summary)}", flush=True)
    return {"summary": summary, "per_scene": per_scene}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--yonosplat-repo", type=Path, default=Path("third_party/YoNoSplat"))
    parser.add_argument("--yonosplat-ckpt", type=Path, default=Path("pretrained/yonosplat/re10k_518x280_ctx2to32.ckpt"))
    parser.add_argument("--re10k-test", type=Path, default=Path("data/re10k/test"))
    parser.add_argument("--acid-test", type=Path, default=Path("data/acid/test"))
    parser.add_argument("--height", type=int, default=280)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--num-context", type=int, default=6)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--eval-ks", type=int, nargs="+", default=[0, 1, 2, 4, 6, 8])
    parser.add_argument("--eval-views", type=int, nargs="*", default=[])
    parser.add_argument("--mv-scenes", type=int, default=50)
    parser.add_argument("--run-epa", action="store_true")
    parser.add_argument("--skip-known-k", action="store_true")
    parser.add_argument("--epa-iters", type=int, default=100)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    lpips_fn = load_frozen_lpips(device)
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    variant = payload.get("variant", "full")
    has_joint_bb = "adapter_encoder" in payload

    adapter = YoNoSplatAdapter(args.yonosplat_repo, args.yonosplat_ckpt, use_predicted_intrinsics=True, device=device)
    base_adapter = None
    if has_joint_bb:
        adapter.encoder.load_state_dict(payload["adapter_encoder"], strict=True)
        base_adapter = YoNoSplatAdapter(args.yonosplat_repo, args.yonosplat_ckpt, use_predicted_intrinsics=True, device=device)

    bg = adapter.background_color.to(device).unsqueeze(0)
    renderer = GsplatRenderer(near_plane=0.01, far_plane=100.0, radius_clip=0.0, backgrounds=bg)

    model = build_v5_variant(
        variant, sh_coeffs_count=1, num_loops=4, compute_probe_when_off=False, use_grad_checkpoint=False
    ).to(device)
    model.load_state_dict(payload["refiner"], strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    re10k_ds = RE10KTorchDataset(args.re10k_test, args.height, args.width, args.num_context, args.num_target, max_scenes=278, deterministic=True)
    acid_ds = RE10KTorchDataset(args.acid_test, args.height, args.width, args.num_context, args.num_target, max_scenes=99, deterministic=True)

    results = {"ckpt": str(args.ckpt), "variant": variant, "params": n_params, "has_joint_backbone": has_joint_bb, "evals": {}}
    eval_ks = tuple(args.eval_ks)
    k_modes = (False,) if args.skip_known_k else (False, True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    for ds_name, ds in (("RE10K-278", re10k_ds), ("ACID-99-ZeroShot", acid_ds)):
        for known_k in k_modes:
            tag = f"{ds_name}_{'knownK' if known_k else 'predK'}_noEPA"
            results["evals"][tag] = eval_dataset_v5(
                ds_name, adapter, base_adapter, model, renderer, ds, device, lpips_fn,
                eval_ks=eval_ks, use_known_k=known_k, run_epa=False,
            )["summary"]
            args.out_json.write_text(json.dumps(results, indent=2))
            if args.run_epa:
                tag_e = f"{ds_name}_{'knownK' if known_k else 'predK'}_EPA"
                results["evals"][tag_e] = eval_dataset_v5(
                    ds_name, adapter, base_adapter, model, renderer, ds, device, lpips_fn,
                    eval_ks=(0, 4), use_known_k=known_k, run_epa=True, epa_iters=args.epa_iters,
                )["summary"]
                args.out_json.write_text(json.dumps(results, indent=2))

    if args.eval_views:
        results["multiview_scaling"] = {}
        for nv in args.eval_views:
            mv_ds = RE10KTorchDataset(args.re10k_test, args.height, args.width, nv, args.num_target, max_scenes=args.mv_scenes, deterministic=True)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            mv_res = eval_dataset_v5(
                f"RE10K-MV{nv}", adapter, base_adapter, model, renderer, mv_ds, device, lpips_fn,
                eval_ks=(0, 4), use_known_k=False, run_epa=False,
            )["summary"]
            dt = time.perf_counter() - t0
            mv_res["avg_wall_s_per_scene"] = round(dt / max(1, len(mv_ds)), 4)
            mv_res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
            results["multiview_scaling"][f"V={nv}"] = mv_res
            args.out_json.write_text(json.dumps(results, indent=2))

    args.out_json.write_text(json.dumps(results, indent=2))
    print(f"Saved v5 paper eval tables to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
