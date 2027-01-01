#!/usr/bin/env python3
"""Multi-GPU / Single-GPU Trainer & Evaluator for PoseFree-TTT-3DGS v5 (~1.5M Lightweight Optimizer).

Supports all 6 pre-registered ablation variants:
- `full`:             Full PoseFree-TTT-3DGS v5 (dual-branch mixer + 1st-order grad probe + Adam moments
                      + 3D spatial consensus preconditioner + joint Sim(3) pose & scale/rot updates)
- `deltasplat_repro`: Faithful DeltaSplat reproduction (dual-branch full-res 2D residual + Plucker + depth,
                      frozen pose/scale/rot, zero grad probe, zero 3D preconditioner)
- `no_probe`:         Full v5 with ONLY `use_grad_probe=False` (strict 1-bit causal ablation against
                      full-resolution DeltaSplat-grade 2D residuals!)
- `no_moments`:       w/o short-horizon Adam moments & trust-region descent skip
- `no_3d_precond`:    w/o unified 3D multi-scale Conv3d consensus preconditioner
- `no_pose_cov`:      w/o joint Sim(3) pose refinement & scale/rotation updates

Also supports Stage-2 optimization-aware head adaptation with optional L2-SP anchor on `camera_head`
(`--lambda-pose-l2sp`) so camera pose accuracy (`RRE deg`) strictly improves without drift!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from torch.utils.data import Subset

from posefree_ttt_gs.adapters import YoNoSplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.models import PoseFreeTTTGSv5, build_v5_variant
from posefree_ttt_gs.renderers import GsplatRenderer
from posefree_ttt_gs.utils import compute_psnr, compute_ssim


def init_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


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


def _broadcast_params(model: torch.nn.Module) -> None:
    if not is_dist():
        return
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    for b in model.buffers():
        dist.broadcast(b.data, src=0)


def _allreduce_grads(model: torch.nn.Module) -> None:
    if not is_dist():
        return
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return
    flat = _flatten_dense_tensors(grads)
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
        g.copy_(synced)


def compute_relative_rotation_error_deg(c2w_pred: torch.Tensor, c2w_gt: torch.Tensor) -> float:
    R_p = c2w_pred.detach().float()[:, :3, :3]
    R_g = c2w_gt.detach().float().to(R_p.device)[:, :3, :3]
    v = R_p.shape[0]
    if v < 2:
        return 0.0
    errs = []
    for i in range(v):
        for j in range(i + 1, v):
            diff = (R_p[i].T @ R_p[j]).T @ (R_g[i].T @ R_g[j])
            tr = (diff[0, 0] + diff[1, 1] + diff[2, 2]).item()
            cos_th = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
            errs.append(math.degrees(math.acos(cos_th)))
    return float(np.mean(errs))


def evaluate_distributed(
    adapter: YoNoSplatAdapter,
    model: PoseFreeTTTGSv5,
    renderer: GsplatRenderer,
    val_ds,
    device: torch.device,
    lpips_fn,
    rank: int,
    world_size: int,
    eval_loops: int = 4,
    use_known_intrinsics: bool = False,
) -> dict:
    model.eval()
    my_indices = list(range(rank, len(val_ds), world_size))
    local_records: list[dict] = []

    with torch.no_grad():
        for idx in my_indices:
            item = val_ds[idx]
            scene_key = item["scene_key"]
            ctx_imgs = item["context_images"].unsqueeze(0).to(device)
            tgt_imgs = item["target_images"].unsqueeze(0).to(device)
            ctx_c2w_gt = item["context_c2w_gt"].to(device)
            tgt_c2w_gt = item["target_c2w_gt"].to(device)
            ctx_k_gt = item["context_K_gt"].unsqueeze(0).to(device)
            tgt_k_gt = item["target_K_gt"].unsqueeze(0).to(device)
            _, _, _, h, w = ctx_imgs.shape
            vt = tgt_imgs.shape[1]

            g0, pose0, native_feat, _ = adapter.extract_native_with_features(
                ctx_imgs, out_channels=256, context_K_gt=ctx_k_gt if use_known_intrinsics else None
            )
            state0, c2w0, pix_k0 = adapter.convert_to_state(g0, pose0, h, w)
            tgt_k = tgt_k_gt if use_known_intrinsics else pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)

            tgt_c2w_0 = align_gt_to_pred_sim3(ctx_c2w_gt, c2w0[0], tgt_c2w_gt).unsqueeze(0)
            pred_tgt_0, _ = renderer(state0, tgt_c2w_0, tgt_k, h, w)
            pred_ctx_0, _ = renderer(state0, c2w0, pix_k0, h, w)
            rre_0 = compute_relative_rotation_error_deg(c2w0[0], ctx_c2w_gt)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                carry = model.init_carry(state0, c2w0)
                step_states = [state0]
                step_c2ws = [c2w0]
                for _ in range(eval_loops):
                    carry, _ = model.run_window(
                        images=ctx_imgs, intrinsics=pix_k0, native_feat_map=native_feat,
                        carry=carry, num_steps=1, renderer=renderer, inference_final_only=True,
                    )
                    step_states.append(carry.state)
                    step_c2ws.append(carry.c2w)

            rec: dict = {"idx": idx, "scene": scene_key, "num_gaussians": state0.num_gaussians}
            gt_t = tgt_imgs.float()
            gt_c = ctx_imgs.float()
            for k in range(eval_loops + 1):
                if k == 0:
                    pred_t = pred_tgt_0.float().clamp(0.0, 1.0)
                    pred_c = pred_ctx_0.float().clamp(0.0, 1.0)
                    rre_k = rre_0
                else:
                    tgt_c2w_k = align_gt_to_pred_sim3(ctx_c2w_gt, step_c2ws[k][0], tgt_c2w_gt).unsqueeze(0)
                    pred_t, _ = renderer(step_states[k], tgt_c2w_k, tgt_k, h, w)
                    pred_c, _ = renderer(step_states[k], step_c2ws[k], pix_k0, h, w)
                    pred_t = pred_t.float().clamp(0.0, 1.0)
                    pred_c = pred_c.float().clamp(0.0, 1.0)
                    rre_k = compute_relative_rotation_error_deg(step_c2ws[k][0], ctx_c2w_gt)

                rec[f"k={k}"] = {
                    "psnr": round(float(compute_psnr(pred_t, gt_t).item()), 4),
                    "ssim": round(float(compute_ssim(pred_t.view(vt, 3, h, w), gt_t.view(vt, 3, h, w)).item()), 4),
                    "lpips": round(float(lpips_fn(pred_t.view(vt, 3, h, w) * 2.0 - 1.0, gt_t.view(vt, 3, h, w) * 2.0 - 1.0).mean().item()), 4),
                    "ctx_psnr": round(float(compute_psnr(pred_c, gt_c).item()), 4),
                    "rre_deg": round(rre_k, 4),
                }
            local_records.append(rec)

    if is_dist():
        gathered: list[list[dict]] = [None for _ in range(world_size)]  # type: ignore[misc]
        dist.all_gather_object(gathered, local_records)
        all_recs = [r for sub in gathered for r in sub]
    else:
        all_recs = local_records

    all_recs.sort(key=lambda r: r["idx"])
    summary: dict = {"loops": {}, "per_scene": all_recs}
    for k in range(eval_loops + 1):
        key = f"k={k}"
        summary["loops"][key] = {
            "psnr": round(float(np.mean([r[key]["psnr"] for r in all_recs])), 4),
            "ssim": round(float(np.mean([r[key]["ssim"] for r in all_recs])), 4),
            "lpips": round(float(np.mean([r[key]["lpips"] for r in all_recs])), 4),
            "ctx_psnr": round(float(np.mean([r[key]["ctx_psnr"] for r in all_recs])), 4),
            "rre_deg": round(float(np.mean([r[key]["rre_deg"] for r in all_recs])), 4),
            "mean_gaussians": int(np.mean([r["num_gaussians"] for r in all_recs])),
        }
    return summary


def profile_warm_latency_v5(
    adapter: YoNoSplatAdapter,
    model: PoseFreeTTTGSv5,
    renderer: GsplatRenderer,
    val_ds,
    device: torch.device,
    eval_loops: int = 4,
    warmup: int = 6,
    runs: int = 24,
    use_known_intrinsics: bool = False,
) -> dict:
    model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    t_bb, t_fb, t_ren, t_tot = [], [], [], []
    n_ds = len(val_ds)

    with torch.no_grad():
        for i in range(warmup + runs):
            item = val_ds[i % n_ds]
            ctx_imgs = item["context_images"].unsqueeze(0).to(device)
            ctx_c2w_gt = item["context_c2w_gt"].to(device)
            tgt_c2w_gt = item["target_c2w_gt"].to(device)
            ctx_k_gt = item["context_K_gt"].unsqueeze(0).to(device)
            tgt_k_gt = item["target_K_gt"].unsqueeze(0).to(device)
            _, _, _, h, w = ctx_imgs.shape
            vt = tgt_c2w_gt.shape[0]

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            g0, pose0, native_feat, _ = adapter.extract_native_with_features(
                ctx_imgs, out_channels=256, context_K_gt=ctx_k_gt if use_known_intrinsics else None
            )
            state0, c2w0, pix_k0 = adapter.convert_to_state(g0, pose0, h, w)
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                carry = model.init_carry(state0, c2w0)
                carry, _ = model.run_window(
                    images=ctx_imgs, intrinsics=pix_k0, native_feat_map=native_feat,
                    carry=carry, num_steps=eval_loops, renderer=renderer, inference_final_only=True,
                )
            torch.cuda.synchronize(device)
            t2 = time.perf_counter()

            tgt_c2w_k = align_gt_to_pred_sim3(ctx_c2w_gt, carry.c2w[0], tgt_c2w_gt).unsqueeze(0)
            tgt_k = tgt_k_gt if use_known_intrinsics else pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)
            _, _ = renderer(carry.state, tgt_c2w_k, tgt_k, h, w)
            torch.cuda.synchronize(device)
            t3 = time.perf_counter()

            if i >= warmup:
                t_bb.append(t1 - t0)
                t_fb.append(t2 - t1)
                t_ren.append(t3 - t2)
                t_tot.append(t3 - t0)

    return {
        "backbone_p50_s": round(float(np.percentile(t_bb, 50)), 4),
        "feedback_p50_s": round(float(np.percentile(t_fb, 50)), 4),
        "render_p50_s": round(float(np.percentile(t_ren, 50)), 4),
        "total_p50_s": round(float(np.percentile(t_tot, 50)), 4),
        "total_p95_s": round(float(np.percentile(t_tot, 95)), 4),
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DDP / Single-GPU Trainer for PoseFree-TTT-3DGS v5")
    parser.add_argument(
        "--variant",
        choices=["full", "deltasplat_repro", "no_probe", "no_moments", "no_3d_precond", "no_pose_cov"],
        default="full",
    )
    parser.add_argument("--yonosplat-repo", type=Path, default=Path("third_party/YoNoSplat"))
    parser.add_argument("--ckpt", type=Path, default=Path("pretrained/yonosplat/re10k_518x280_ctx2to32.ckpt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/re10k"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v5_ablation"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--height", type=int, default=280)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--num-context", type=int, default=6)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--train-loops", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=2)
    parser.add_argument("--eval-loops", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--train-scenes", type=int, default=3000, help="0 = use all train scenes except val[3000:3200]")
    parser.add_argument("--val-offset", type=int, default=3000)
    parser.add_argument("--val-scenes", type=int, default=200)
    parser.add_argument("--known-intrinsics", action="store_true")
    parser.add_argument("--random-tuples", action="store_true")
    parser.add_argument("--shard-train-by-rank", action="store_true")
    parser.add_argument("--lambda-lpips", type=float, default=0.08)
    parser.add_argument("--lambda-ctx", type=float, default=0.10)
    parser.add_argument("--finetune-backbone", action="store_true")
    parser.add_argument("--backbone-lr", type=float, default=1.5e-6)
    parser.add_argument("--unfreeze-decoder-blocks", type=int, default=0)
    parser.add_argument("--lambda-proxy-k0", type=float, default=0.50)
    parser.add_argument("--lambda-pose-l2sp", type=float, default=1e-3, help="L2-SP anchor on camera_head during Stage-2")
    parser.add_argument("--profile-latency", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_distributed()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if is_dist():
        dist.barrier()

    if args.shard_train_by_rank:
        val_ds = RE10KTorchDataset(
            args.data_root / "train", image_height=args.height, image_width=args.width,
            num_context=args.num_context, num_target=args.num_target,
            skip_first=args.val_offset, max_scenes=args.val_scenes, deterministic=True,
        )
        val_keys = {ex.get("key") for ex in val_ds.examples if ex.get("key") is not None}
        per_rank_cap = None if args.train_scenes == 0 else max(1, args.train_scenes // max(1, world_size))
        train_ds = RE10KTorchDataset(
            args.data_root / "train", image_height=args.height, image_width=args.width,
            num_context=args.num_context, num_target=args.num_target,
            max_scenes=per_rank_cap, deterministic=(not args.random_tuples),
            chunk_stride=max(1, world_size), chunk_offset=rank, exclude_keys=val_keys,
        )
        rng_local = np.random.default_rng(args.seed + 1009 * rank)
        local_manifest: list[int] = []
        while len(local_manifest) < args.steps:
            local_manifest.extend(rng_local.permutation(len(train_ds)).tolist())
        rank_manifest = np.array(local_manifest[: args.steps], dtype=np.int64)
        manifest_2d = None
    else:
        max_load = None if args.train_scenes == 0 else max(args.train_scenes, args.val_offset + args.val_scenes)
        full_tr = RE10KTorchDataset(
            args.data_root / "train", image_height=args.height, image_width=args.width,
            num_context=args.num_context, num_target=args.num_target,
            max_scenes=max_load, deterministic=(not args.random_tuples),
        )
        full_det = RE10KTorchDataset(
            args.data_root / "train", image_height=args.height, image_width=args.width,
            num_context=args.num_context, num_target=args.num_target,
            max_scenes=args.val_offset + args.val_scenes, deterministic=True,
        )
        val_indices = list(range(args.val_offset, min(args.val_offset + args.val_scenes, len(full_det))))
        val_set = set(val_indices)
        tr_indices = [i for i in range(len(full_tr) if args.train_scenes == 0 else min(args.train_scenes, len(full_tr))) if i not in val_set]
        train_ds = Subset(full_tr, tr_indices)
        val_ds = Subset(full_det, val_indices)

        rng = np.random.default_rng(args.seed)
        manifest: list[int] = []
        total_draws = args.steps * world_size
        while len(manifest) < total_draws:
            manifest.extend(rng.permutation(len(train_ds)).tolist())
        manifest_2d = np.array(manifest[:total_draws], dtype=np.int64).reshape(args.steps, world_size)
        rank_manifest = None

    lpips_fn = load_frozen_lpips(device)
    adapter = YoNoSplatAdapter(
        yonosplat_repo=args.yonosplat_repo, ckpt_path=args.ckpt,
        use_predicted_intrinsics=(not args.known_intrinsics),
        use_checkpoint=args.finetune_backbone, device=device,
    )
    bg = adapter.background_color.to(device).unsqueeze(0)
    renderer = GsplatRenderer(near_plane=0.01, far_plane=100.0, radius_clip=0.0, backgrounds=bg)

    sample0 = val_ds[0]
    g0, p0, _, _ = adapter.extract_native_with_features(sample0["context_images"].unsqueeze(0).to(device), out_channels=256)
    s0, _, _ = adapter.convert_to_state(g0, p0, args.height, args.width)
    sh_count = s0.sh_coeffs.shape[2]

    torch.manual_seed(args.seed)
    model = build_v5_variant(
        args.variant,
        sh_coeffs_count=sh_count,
        num_loops=args.eval_loops,
        compute_probe_when_off=False,
        use_grad_checkpoint=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    bb_params: list[torch.nn.Parameter] = []
    cam_head_init: dict[str, torch.Tensor] = {}
    if args.finetune_backbone:
        bb_params = adapter.unfreeze_for_joint_training(args.unfreeze_decoder_blocks)
        if args.lambda_pose_l2sp > 0.0 and hasattr(adapter.encoder, "camera_head"):
            for k, p in adapter.encoder.camera_head.named_parameters():
                if p.requires_grad:
                    cam_head_init[k] = p.detach().clone()
    n_bb_params = sum(p.numel() for p in bb_params)

    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["refiner"], strict=True)
        if "adapter_encoder" in ck:
            adapter.encoder.load_state_dict(ck["adapter_encoder"], strict=True)
        if rank == 0:
            print(f"[ddp_v5] Resumed from {args.resume} (step={ck.get('step', '?')})", flush=True)

    _broadcast_params(model)
    if args.finetune_backbone:
        _broadcast_params(adapter.encoder)

    if rank == 0:
        print(
            f"[ddp_v5] variant={args.variant} | world_size={world_size} | refiner_params={n_params:,} "
            f"| bb_trainable={n_bb_params:,} (finetune_bb={args.finetune_backbone}, l2sp_pose={args.lambda_pose_l2sp}) "
            f"| train={len(train_ds)} | val={len(val_ds)} | K={args.train_loops} | steps={args.steps}",
            flush=True,
        )

    if args.finetune_backbone and bb_params:
        param_groups = [
            {"params": list(model.parameters()), "lr": args.lr, "weight_decay": 0.01},
            {"params": bb_params, "lr": args.backbone_lr, "weight_decay": 0.0},
        ]
    else:
        param_groups = [{"params": list(model.parameters()), "lr": args.lr, "weight_decay": 0.01}]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    def lr_lambda(step_0: int) -> float:
        if step_0 < args.warmup_steps:
            return float(step_0 + 1) / float(max(1, args.warmup_steps))
        prog = float(step_0 - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        cos_val = 0.5 * (1.0 + float(np.cos(np.pi * prog)))
        min_ratio = args.min_lr / max(args.lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cos_val

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    eval0 = evaluate_distributed(
        adapter, model, renderer, val_ds, device, lpips_fn, rank, world_size,
        args.eval_loops, args.known_intrinsics,
    )
    history = [{"step": 0, "params": n_params, "val_eval": eval0["loops"]}]
    best_psnr = float(eval0["loops"][f"k={args.train_loops}"]["psnr"])
    if rank == 0:
        print(f"[Step 0 Val-{len(val_ds)} {args.variant}] {json.dumps(eval0['loops'])}", flush=True)

    windows: list[int] = []
    rem = args.train_loops
    while rem > 0:
        windows.append(min(args.window_size, rem))
        rem -= windows[-1]

    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    for step_idx in range(1, args.steps + 1):
        ds_idx = int(rank_manifest[step_idx - 1]) if rank_manifest is not None else int(manifest_2d[step_idx - 1, rank])
        item = train_ds[ds_idx]
        model.train()

        ctx_imgs = item["context_images"].unsqueeze(0).to(device)
        tgt_imgs = item["target_images"].unsqueeze(0).to(device)
        ctx_c2w_gt = item["context_c2w_gt"].to(device)
        tgt_c2w_gt = item["target_c2w_gt"].to(device)
        ctx_k_gt = item["context_K_gt"].unsqueeze(0).to(device)
        tgt_k_gt = item["target_K_gt"].unsqueeze(0).to(device)
        _, _, _, h, w = ctx_imgs.shape
        vt = tgt_imgs.shape[1]

        optimizer.zero_grad(set_to_none=True)

        if args.finetune_backbone:
            state0, c2w0, pix_k0, native_feat = adapter.extract_and_convert_differentiable(
                ctx_imgs, out_channels=256, context_K_gt=ctx_k_gt if args.known_intrinsics else None
            )
            tgt_k = tgt_k_gt if args.known_intrinsics else pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)
        else:
            with torch.no_grad():
                g0, pose0, native_feat, _ = adapter.extract_native_with_features(
                    ctx_imgs, out_channels=256, context_K_gt=ctx_k_gt if args.known_intrinsics else None
                )
                state0, c2w0, pix_k0 = adapter.convert_to_state(g0, pose0, h, w)
                tgt_k = tgt_k_gt if args.known_intrinsics else pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)

        carry = model.init_carry(state0, c2w0)
        total_loss_log, mse_log, lp_log = 0.0, 0.0, 0.0

        for w_idx, w_steps in enumerate(windows):
            nat_in = native_feat if (args.finetune_backbone and w_idx == 0) else native_feat.detach()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                carry_next, aux = model.run_window(
                    images=ctx_imgs, intrinsics=pix_k0, native_feat_map=nat_in,
                    carry=carry, num_steps=w_steps, renderer=renderer, inference_final_only=True,
                )

            gt_f = tgt_imgs.float()
            ctx_gt_f = ctx_imgs.float()
            st_list, pose_list = aux["post_states"], aux["post_poses"]
            n_st = len(st_list)
            step_weights = [0.8 ** (n_st - 1 - si) for si in range(n_st)]
            w_sum = sum(step_weights)
            step_weights = [sw / w_sum for sw in step_weights]

            win_mse = torch.zeros((), device=device, dtype=torch.float32)
            pred_last_f = None
            for si, (st_s, pose_s, sw) in enumerate(zip(st_list, pose_list, step_weights)):
                tgt_c2w_s = align_gt_to_pred_sim3(ctx_c2w_gt, pose_s[0], tgt_c2w_gt).unsqueeze(0)
                pred_s, _ = renderer(st_s, tgt_c2w_s, tgt_k, h, w, exclude_source_view=False)
                pred_sf = pred_s.float().clamp(0.0, 1.0)
                win_mse = win_mse + sw * F.mse_loss(pred_sf, gt_f)
                if si == n_st - 1:
                    pred_last_f = pred_sf

            assert pred_last_f is not None
            lp_val = lpips_fn(pred_last_f.view(vt, 3, h, w) * 2.0 - 1.0, gt_f.view(vt, 3, h, w) * 2.0 - 1.0).mean()

            ctx_loss = torch.zeros((), device=device, dtype=torch.float32)
            if args.lambda_ctx > 0.0:
                pred_ctx, _ = renderer(carry_next.state, carry_next.c2w, pix_k0, h, w, exclude_source_view=False)
                ctx_loss = F.mse_loss(pred_ctx.float().clamp(0.0, 1.0), ctx_gt_f)

            k0_loss = torch.zeros((), device=device, dtype=torch.float32)
            l2sp_loss = torch.zeros((), device=device, dtype=torch.float32)
            if args.finetune_backbone and w_idx == 0:
                if args.lambda_proxy_k0 > 0.0:
                    tgt_c2w_0 = align_gt_to_pred_sim3(ctx_c2w_gt, c2w0[0], tgt_c2w_gt).unsqueeze(0)
                    pred_0, _ = renderer(state0, tgt_c2w_0, tgt_k, h, w, exclude_source_view=False)
                    pred_0f = pred_0.float().clamp(0.0, 1.0)
                    k0_mse = F.mse_loss(pred_0f, gt_f)
                    k0_lp = lpips_fn(pred_0f.view(vt, 3, h, w) * 2.0 - 1.0, gt_f.view(vt, 3, h, w) * 2.0 - 1.0).mean()
                    k0_loss = k0_mse + args.lambda_lpips * k0_lp
                if cam_head_init and args.lambda_pose_l2sp > 0.0:
                    l2sp_terms = []
                    for k, p in adapter.encoder.camera_head.named_parameters():
                        if k in cam_head_init:
                            l2sp_terms.append((p.float() - cam_head_init[k].float()).pow(2).mean())
                    if l2sp_terms:
                        l2sp_loss = torch.stack(l2sp_terms).mean()

            win_loss = (
                (1.0 / float(len(windows))) * (win_mse + args.lambda_lpips * lp_val + args.lambda_ctx * ctx_loss)
                + args.lambda_proxy_k0 * k0_loss
                + args.lambda_pose_l2sp * l2sp_loss
            )
            assert torch.isfinite(win_loss), f"[rank {rank}] Non-finite loss at step {step_idx}"
            win_loss.backward()

            total_loss_log += float(win_loss.detach().item())
            mse_log = float(win_mse.detach().item())
            lp_log = float(lp_val.detach().item())

            carry = carry_next.detach()
            if args.finetune_backbone and w_idx == 0:
                native_feat = native_feat.detach()
                del state0, c2w0
            del aux, carry_next, pred_last_f, win_loss, win_mse, lp_val, ctx_loss, k0_loss, l2sp_loss

        _allreduce_grads(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if args.finetune_backbone and bb_params:
            _allreduce_grads(adapter.encoder)
            torch.nn.utils.clip_grad_norm_(bb_params, 1.0)
        optimizer.step()
        scheduler.step()

        if rank == 0 and (step_idx in (5, 25) or step_idx % 100 == 0):
            elapsed = time.perf_counter() - t_start
            vram_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(
                f"[step {step_idx:05d}/{args.steps}] {args.variant} loss={total_loss_log:.5f} "
                f"mse={mse_log:.5f} lpips={lp_log:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                f"({elapsed/step_idx:.2f}s/step, alloc={vram_alloc:.2f}GB)",
                flush=True,
            )

        if step_idx % args.eval_every == 0 or step_idx == args.steps:
            val_ev = evaluate_distributed(
                adapter, model, renderer, val_ds, device, lpips_fn, rank, world_size,
                args.eval_loops, args.known_intrinsics,
            )
            entry: dict = {"step": step_idx, "val_eval": val_ev["loops"]}
            if step_idx == args.steps and args.profile_latency and rank == 0:
                lat = profile_warm_latency_v5(
                    adapter, model, renderer, val_ds, device, args.eval_loops,
                    use_known_intrinsics=args.known_intrinsics,
                )
                entry["latency"] = lat
                print(f"[Warm Latency {args.variant}] {json.dumps(lat)}", flush=True)
            history.append(entry)
            if rank == 0:
                print(f"[Step {step_idx} Val-{len(val_ds)} {args.variant}] {json.dumps(val_ev['loops'])}", flush=True)
                with open(args.out_dir / f"metrics_{args.variant}.json", "w") as f:
                    json.dump(history, f, indent=2)
                with open(args.out_dir / f"val_per_scene_{args.variant}_step{step_idx}.json", "w") as f:
                    json.dump(val_ev, f)
                payload = {
                    "step": step_idx, "version": "v5", "variant": args.variant,
                    "refiner": model.state_dict(), "args": vars(args),
                }
                if args.finetune_backbone:
                    payload["adapter_encoder"] = adapter.encoder.state_dict()
                torch.save(payload, args.out_dir / f"ckpt_{args.variant}.pt")
                cur_psnr = float(val_ev["loops"][f"k={args.train_loops}"]["psnr"])
                if cur_psnr > best_psnr:
                    best_psnr = cur_psnr
                    torch.save(payload, args.out_dir / f"best_ckpt_{args.variant}.pt")
                    print(f"[Step {step_idx}] New best {args.variant} k={args.train_loops} PSNR={best_psnr:.4f}", flush=True)

    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
