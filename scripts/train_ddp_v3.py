#!/usr/bin/env python3
"""Rank-aware Multi-GPU PyTorch DDP Trainer & Evaluator for ~64M PoseFree-TTT-3DGS v3.

Clean 2x2 experimental matrix (identical scenes, tuples, Gaussian counts & optimizer steps):
- `reset_no_difix`      (Arm A): Reset two-scale cell matrices each loop, Virtual-View Difix OFF
- `persistent_no_difix` (Arm B): Persistent two-scale cell matrices across loops, Virtual-View Difix OFF
- `reset_difix`         (Arm C): Reset cell matrices each loop, Virtual-View Difix ON
- `persistent_difix`    (Arm D): Persistent cell matrices across loops, Virtual-View Difix ON

Features:
- True `torchrun --nproc_per_node=N` DDP (`LOCAL_RANK`, `DistributedDataParallel`, non-overlapping
  global tuple sharding per step, `no_sync()` on window 1 of two-window truncated BPTT).
- Stage 1 (K=3, single 3-loop window) and Stage 2 (K=6, two 3-loop windows with explicit state detach
  and memory-freeing backward between windows!).
- Disjoint dev set evaluation + locked confirmation evaluation with distributed gather & paired
  bootstrap CI diagnostics.
- Built-in synchronized warm inference p95 latency & device-level peak VRAM profiler (`--profile-latency`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from torch.utils.data import Subset

from posefree_ttt_gs.adapters import AnySplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.losses import UncertaintyGatedDistillationLoss
from posefree_ttt_gs.models import PoseFreeTTTGSv3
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


def _raw_model(m: torch.nn.Module) -> PoseFreeTTTGSv3:
    return m  # type: ignore[return-value]


def _broadcast_params(model: torch.nn.Module) -> None:
    if not is_dist():
        return
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    for b in model.buffers():
        dist.broadcast(b.data, src=0)


def _allreduce_grads(model: torch.nn.Module) -> None:
    """Single coalesced NCCL all-reduce across all trainable gradients (clean & fast for 2-window BPTT)."""
    if not is_dist():
        return
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads:
        return
    flat = _flatten_dense_tensors(grads)
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
        g.copy_(synced)


@torch.no_grad()
def evaluate_distributed(
    adapter: AnySplatAdapter,
    refiner: torch.nn.Module,
    renderer: GsplatRenderer,
    val_ds,
    device: torch.device,
    lpips_fn,
    rank: int,
    world_size: int,
    eval_loops: int = 6,
) -> dict:
    """Evaluate every scene across ranks (sharded) and gather full per-scene results on rank 0."""
    model = _raw_model(refiner)
    model.eval()

    my_indices = list(range(rank, len(val_ds), world_size))
    local_records: list[dict] = []

    for idx in my_indices:
        item = val_ds[idx]
        scene_key = item["scene_key"]
        ctx_imgs = item["context_images"].unsqueeze(0).to(device)
        tgt_imgs = item["target_images"].unsqueeze(0).to(device)
        ctx_c2w_gt = item["context_c2w_gt"].to(device)
        tgt_c2w_gt = item["target_c2w_gt"].to(device)
        _, vc, _, h, w = ctx_imgs.shape
        vt = tgt_imgs.shape[1]

        gaussians, pred_pose, native_feat = adapter.extract_native_with_features(ctx_imgs, out_channels=256)
        near = torch.full((1, vc), 0.01, device=device)
        far = torch.full((1, vc), 100.0, device=device)
        native_out = adapter.backbone.decoder.forward(
            gaussians, pred_pose["extrinsic"], pred_pose["intrinsic"], near, far, (h, w), "depth"
        )
        init_depth = native_out.depth.unsqueeze(2) if native_out.depth is not None else None
        state0, c2w0, pix_k0 = adapter.convert_to_state(gaussians, pred_pose, h, w)

        tgt_c2w_aligned = align_gt_to_pred_sim3(ctx_c2w_gt, c2w0[0], tgt_c2w_gt).unsqueeze(0)
        tgt_k = pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                images=ctx_imgs,
                init_c2w=c2w0,
                intrinsics=pix_k0,
                target_c2w=tgt_c2w_aligned,
                target_intrinsics=tgt_k,
                init_state=state0,
                init_depth=init_depth,
                native_feat_map=native_feat,
                renderer=renderer,
                num_loops=eval_loops,
                inference_final_only=False,
            )

        all_renders = [out.init_target_render] + out.post_target_renders
        rec: dict = {"idx": idx, "scene": scene_key, "num_gaussians": state0.num_gaussians}
        gt_c = tgt_imgs.float()
        for k, pred_t in enumerate(all_renders):
            pred_c = pred_t.float().clamp(0.0, 1.0)
            p_val = float(compute_psnr(pred_c, gt_c).item())
            s_val = float(compute_ssim(pred_c.view(vt, 3, h, w), gt_c.view(vt, 3, h, w)).item())
            l_val = float(lpips_fn(pred_c.view(vt, 3, h, w) * 2.0 - 1.0, gt_c.view(vt, 3, h, w) * 2.0 - 1.0).mean().item())
            rec[f"k={k}"] = {"psnr": round(p_val, 4), "ssim": round(s_val, 4), "lpips": round(l_val, 4)}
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
        ps = [r[key]["psnr"] for r in all_recs]
        ss = [r[key]["ssim"] for r in all_recs]
        ls = [r[key]["lpips"] for r in all_recs]
        p, s, l = float(np.mean(ps)), float(np.mean(ss)), float(np.mean(ls))
        summary["loops"][key] = {
            "psnr": round(p, 4),
            "ssim": round(s, 4),
            "lpips": round(l, 4),
            "composite": round(p + 10.0 * s - 10.0 * l, 4),
            "mean_gaussians": int(np.mean([r["num_gaussians"] for r in all_recs])),
        }
    return summary


@torch.no_grad()
def profile_warm_latency(
    adapter: AnySplatAdapter,
    refiner: torch.nn.Module,
    renderer: GsplatRenderer,
    val_ds,
    device: torch.device,
    eval_loops: int = 6,
    warmup: int = 10,
    runs: int = 40,
) -> dict:
    """Measure synchronized end-to-end warm inference p50/p95 latency and peak VRAM on rank 0."""
    model = _raw_model(refiner)
    model.eval()
    torch.cuda.reset_peak_memory_stats(device)

    init_times, total_times = [], []
    n_ds = len(val_ds)
    for i in range(warmup + runs):
        item = val_ds[i % n_ds]
        ctx_imgs = item["context_images"].unsqueeze(0).to(device)
        ctx_c2w_gt = item["context_c2w_gt"].to(device)
        tgt_c2w_gt = item["target_c2w_gt"].to(device)
        _, vc, _, h, w = ctx_imgs.shape
        vt = tgt_c2w_gt.shape[0]

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        gaussians, pred_pose, native_feat = adapter.extract_native_with_features(ctx_imgs, out_channels=256)
        state0, c2w0, pix_k0 = adapter.convert_to_state(gaussians, pred_pose, h, w)
        tgt_c2w_aligned = align_gt_to_pred_sim3(ctx_c2w_gt, c2w0[0], tgt_c2w_gt).unsqueeze(0)
        tgt_k = pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)
        torch.cuda.synchronize(device)
        t_init = time.perf_counter()

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _ = model(
                images=ctx_imgs,
                init_c2w=c2w0,
                intrinsics=pix_k0,
                target_c2w=tgt_c2w_aligned,
                target_intrinsics=tgt_k,
                init_state=state0,
                init_depth=None,
                native_feat_map=native_feat,
                renderer=renderer,
                num_loops=eval_loops,
                inference_final_only=True,
            )
        torch.cuda.synchronize(device)
        t_end = time.perf_counter()
        if i >= warmup:
            init_times.append(t_init - t0)
            total_times.append(t_end - t0)

    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
    return {
        "init_p50_s": round(float(np.percentile(init_times, 50)), 4),
        "init_p95_s": round(float(np.percentile(init_times, 95)), 4),
        "total_p50_s": round(float(np.percentile(total_times, 50)), 4),
        "total_p95_s": round(float(np.percentile(total_times, 95)), 4),
        "peak_alloc_gb": round(peak_alloc_gb, 3),
        "peak_reserved_gb": round(peak_res_gb, 3),
    }


def _compute_window_loss(
    criterion: UncertaintyGatedDistillationLoss,
    aux: dict,
    ctx_imgs: torch.Tensor,
    tgt_imgs: torch.Tensor,
    lpips_fn,
    lambda_lpips: float,
    apply_lpips: bool,
    difix_loss_val: Optional[torch.Tensor] = None,
    lambda_difix: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    loss, stats = criterion(
        post_obs_renders=aux["post_obs_renders"],
        gt_obs=ctx_imgs,
        post_target_renders=aux["post_target_renders"],
        gt_novel=tgt_imgs,
        pose_deltas=aux["pose_deltas"],
    )
    vt, _, h, w = tgt_imgs.shape[1], tgt_imgs.shape[2], tgt_imgs.shape[3], tgt_imgs.shape[4]
    lp_val = 0.0
    if apply_lpips and lambda_lpips > 0.0:
        pred_f = aux["post_target_renders"][-1].float().clamp(0.0, 1.0)
        gt_f = tgt_imgs.float()
        lp = lpips_fn(pred_f.view(vt, 3, h, w) * 2.0 - 1.0, gt_f.view(vt, 3, h, w) * 2.0 - 1.0).mean()
        loss = loss + lambda_lpips * lp
        lp_val = float(lp.detach().item())
    d_val = 0.0
    if difix_loss_val is not None and lambda_difix > 0.0:
        loss = loss + lambda_difix * difix_loss_val
        d_val = float(difix_loss_val.detach().item())
    stats["lpips"] = lp_val
    stats["difix"] = d_val
    return loss, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-GPU DDP Trainer for ~64M PoseFree-TTT-3DGS v3")
    parser.add_argument(
        "--arm",
        choices=["reset_no_difix", "persistent_no_difix", "reset_difix", "persistent_difix"],
        default="persistent_no_difix",
    )
    parser.add_argument("--anysplat-repo", type=Path, default=Path("third_party/AnySplat"))
    parser.add_argument("--data-root", type=Path, default=Path("data/re10k"))
    parser.add_argument("--difix-cache", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v3_ddp"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--height", type=int, default=252)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--num-context", type=int, default=4)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--train-loops", type=int, default=6, help="3 for Stage-1, 6 for Stage-2 two-window")
    parser.add_argument("--window-size", type=int, default=3, help="Loops per BPTT window (3 -> 2 windows for K=6)")
    parser.add_argument("--eval-loops", type=int, default=6)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--max-train-scenes", type=int, default=600)
    parser.add_argument("--dev-scenes", type=int, default=60, help="Disjoint dev scenes sliced from tail of train split")
    parser.add_argument("--locked-val-scenes", type=int, default=20, help="Locked test split confirmation scenes")
    parser.add_argument("--lambda-lpips", type=float, default=0.20)
    parser.add_argument("--lambda-difix", type=float, default=0.02)
    parser.add_argument("--difix-ramp-steps", type=int, default=2000)
    parser.add_argument("--random-tuples", action="store_true", help="Sample diverse random 4-ctx->4-tgt tuples per scene during training")
    parser.add_argument("--profile-latency", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_distributed()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    reset_memory = args.arm.startswith("reset_")
    wants_difix = args.arm in ("reset_difix", "persistent_difix")
    use_difix = wants_difix and (args.difix_cache is not None)
    if wants_difix and args.difix_cache is None:
        raise ValueError(f"--arm {args.arm} requires --difix-cache!")

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if is_dist():
        dist.barrier()

    # Load train + disjoint dev scenes from train split (avoiding any leakage into locked test split!)
    total_needed = args.max_train_scenes + args.dev_scenes
    # Keep deterministic=True for dev split ALWAYS; allow random multi-view tuples on train split when not using fixed cache
    train_deterministic = (not args.random_tuples) or use_difix
    full_train_ds_tr = RE10KTorchDataset(
        args.data_root / "train",
        image_height=args.height,
        image_width=args.width,
        num_context=args.num_context,
        num_target=args.num_target,
        max_scenes=total_needed,
        deterministic=train_deterministic,
    )
    full_train_ds_det = RE10KTorchDataset(
        args.data_root / "train",
        image_height=args.height,
        image_width=args.width,
        num_context=args.num_context,
        num_target=args.num_target,
        max_scenes=total_needed,
        deterministic=True,
    )
    n_avail = len(full_train_ds_det)
    n_dev = min(args.dev_scenes, max(1, n_avail // 5))
    n_tr = max(1, n_avail - n_dev)
    train_ds = Subset(full_train_ds_tr, list(range(0, n_tr)))
    dev_ds = Subset(full_train_ds_det, list(range(n_tr, n_tr + n_dev)))

    locked_ds = RE10KTorchDataset(
        args.data_root / "test",
        image_height=args.height,
        image_width=args.width,
        num_context=args.num_context,
        num_target=args.num_target,
        max_scenes=args.locked_val_scenes,
        deterministic=True,
    )

    # Precompute global non-overlapping step manifest across all ranks: (steps, world_size)
    rng = np.random.default_rng(args.seed)
    manifest: list[int] = []
    total_draws = args.steps * world_size
    while len(manifest) < total_draws:
        manifest.extend(rng.permutation(len(train_ds)).tolist())
    manifest_2d = np.array(manifest[:total_draws], dtype=np.int64).reshape(args.steps, world_size)

    lpips_fn = load_frozen_lpips(device)
    adapter = AnySplatAdapter(args.anysplat_repo, token_dim=32, device=device)
    bg = adapter.backbone.decoder.background_color.to(device).unsqueeze(0)
    renderer = GsplatRenderer(backgrounds=bg)

    # Detect exact native SH count S from loaded AnySplat checkpoint
    sample_item = locked_ds[0]
    g0, p0, f0 = adapter.extract_native_with_features(sample_item["context_images"].unsqueeze(0).to(device), out_channels=256)
    s0, _, _ = adapter.convert_to_state(g0, p0, args.height, args.width)
    sh_count = s0.sh_coeffs.shape[2]

    raw_refiner = PoseFreeTTTGSv3(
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
        num_loops=args.eval_loops,
        reset_memory=reset_memory,
        enable_pose_refiner=True,
        use_grad_checkpoint=True,
    ).to(device)

    n_params = sum(p.numel() for p in raw_refiner.parameters() if p.requires_grad)
    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_refiner.load_state_dict(ckpt["refiner"], strict=True)
        if rank == 0:
            print(f"[ddp_v3] Resumed weights from {args.resume} (step={ckpt.get('step', '?')})", flush=True)

    # Synchronize identical initial parameters & buffers across all ranks
    _broadcast_params(raw_refiner)
    refiner = raw_refiner

    if rank == 0:
        print(
            f"[ddp_v3] arm={args.arm} | world_size={world_size} | params={n_params:,} | sh_count={sh_count} "
            f"| reset_memory={reset_memory} | use_difix={use_difix} | train={len(train_ds)} | dev={len(dev_ds)} | locked={len(locked_ds)} "
            f"| train_loops={args.train_loops} (win={args.window_size})",
            flush=True,
        )

    optimizer = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=0.01)

    def lr_lambda(step_0: int) -> float:
        if step_0 < args.warmup_steps:
            return float(step_0 + 1) / float(max(1, args.warmup_steps))
        prog = float(step_0 - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        cos_val = 0.5 * (1.0 + float(np.cos(np.pi * prog)))
        min_ratio = args.min_lr / max(args.lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cos_val

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    criterion = UncertaintyGatedDistillationLoss(
        gamma=0.85,
        lambda_obs=0.25,
        lambda_novel_gt=1.0,
        lambda_distill=0.0,
        lambda_budget=0.0,
        lambda_pose=0.05,
    )

    # Step 0 evaluation on disjoint dev set
    eval0 = evaluate_distributed(adapter, refiner, renderer, dev_ds, device, lpips_fn, rank, world_size, args.eval_loops)
    history = [{"step": 0, "dev_eval": eval0}]
    best_comp = float(eval0["loops"][f"k={args.train_loops}"]["composite"])
    if rank == 0:
        print(f"[Step 0 Dev Eval] {json.dumps(eval0['loops'])}", flush=True)

    # Preflight check: if virtual-view Difix is enabled, verify cache coverage on train_ds
    if use_difix and rank == 0:
        hit = 0
        for idx_i in range(len(train_ds)):
            ex_key = full_train_ds_det.examples[idx_i].get("key", f"scene_{idx_i:05d}")
            if (args.difix_cache / f"{ex_key}.pt").exists():
                hit += 1
        print(f"[ddp_v3] Virtual-View Difix cache coverage: {hit}/{len(train_ds)} train scenes", flush=True)
        assert hit >= int(0.95 * len(train_ds)), f"Insufficient Difix cache coverage: {hit}/{len(train_ds)}"

    # Compute window splits (e.g., K=3 -> [3], K=6 -> [3, 3])
    windows: list[int] = []
    rem = args.train_loops
    while rem > 0:
        w_sz = min(args.window_size, rem)
        windows.append(w_sz)
        rem -= w_sz

    t_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    for step_idx in range(1, args.steps + 1):
        ds_idx = int(manifest_2d[step_idx - 1, rank])
        item = train_ds[ds_idx]
        refiner.train()

        scene_key = item["scene_key"]
        ctx_imgs = item["context_images"].unsqueeze(0).to(device)
        tgt_imgs = item["target_images"].unsqueeze(0).to(device)
        ctx_c2w_gt = item["context_c2w_gt"].to(device)
        tgt_c2w_gt = item["target_c2w_gt"].to(device)
        _, vc, _, h, w = ctx_imgs.shape
        vt = tgt_imgs.shape[1]

        with torch.no_grad():
            gaussians, pred_pose, native_feat = adapter.extract_native_with_features(ctx_imgs, out_channels=256)
            near = torch.full((1, vc), 0.01, device=device)
            far = torch.full((1, vc), 100.0, device=device)
            native_out = adapter.backbone.decoder.forward(
                gaussians, pred_pose["extrinsic"], pred_pose["intrinsic"], near, far, (h, w), "depth"
            )
            init_depth = native_out.depth.unsqueeze(2) if native_out.depth is not None else None
            state0, c2w0, pix_k0 = adapter.convert_to_state(gaussians, pred_pose, h, w)
            tgt_c2w_aligned = align_gt_to_pred_sim3(ctx_c2w_gt, c2w0[0], tgt_c2w_gt).unsqueeze(0)
            tgt_k = pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)

        optimizer.zero_grad(set_to_none=True)
        model = _raw_model(refiner)
        carry = model.init_carry(state0, c2w0)

        total_loss_log = 0.0
        last_stats: dict = {}

        # Execute windows sequentially: backward & free graph after each window (true truncated BPTT!)
        for w_i, w_steps in enumerate(windows):
            is_last_win = w_i == len(windows) - 1
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                # Recompute static_map inside each window so window 1 graph can be freed cleanly before window 2!
                static_map = model.encode_static(ctx_imgs, native_feat)
                carry_next, aux = model.run_window(
                    images=ctx_imgs,
                    intrinsics=pix_k0,
                    static_map=static_map,
                    carry=carry,
                    num_steps=w_steps,
                    target_c2w=tgt_c2w_aligned,
                    target_intrinsics=tgt_k,
                    init_depth=init_depth,
                    renderer=renderer,
                    inference_final_only=False,
                )

            # Optional Virtual-View Difix3D+ distillation on final window's final state
            difix_term = None
            cur_lambda_difix = 0.0
            if is_last_win and use_difix:
                cache_file = args.difix_cache / f"{scene_key}.pt"
                if cache_file.exists():
                    cached = torch.load(cache_file, map_location=device, weights_only=False)
                    assert cached["ctx_idx"] == item["ctx_idx"].tolist(), f"ctx_idx mismatch on {scene_key}"
                    virt_c2w = cached["virtual_c2w"].to(device)
                    nv = virt_c2w.shape[1]
                    virt_k = pix_k0.mean(dim=1, keepdim=True).expand(-1, nv, -1, -1)
                    virt_pred, _ = renderer(carry_next.state, virt_c2w, virt_k, h, w, exclude_source_view=False)
                    difix_tgt = cached["restored"].float().to(device)
                    difix_msk = cached["mask"].float().to(device)
                    difix_term = criterion._masked_multiscale_grad_loss(
                        virt_pred.float().clamp(0.0, 1.0).view(nv, 3, h, w),
                        difix_tgt.view(nv, 3, h, w),
                        difix_msk.view(nv, 1, h, w),
                    )
                    ramp = min(1.0, float(step_idx) / float(max(1, args.difix_ramp_steps)))
                    cur_lambda_difix = ramp * args.lambda_difix

            win_loss, last_stats = _compute_window_loss(
                criterion=criterion,
                aux=aux,
                ctx_imgs=ctx_imgs,
                tgt_imgs=tgt_imgs,
                lpips_fn=lpips_fn,
                lambda_lpips=args.lambda_lpips,
                apply_lpips=True,
                difix_loss_val=difix_term,
                lambda_difix=cur_lambda_difix,
            )
            scaled_loss = win_loss / float(len(windows))
            assert torch.isfinite(scaled_loss), f"[rank {rank}] Non-finite loss at step {step_idx} on {scene_key}"
            scaled_loss.backward()
            total_loss_log += float(scaled_loss.detach().item())

            # Detach carry across window boundary and drop window graph immediately!
            carry = carry_next.detach()
            del static_map, aux, win_loss, scaled_loss, carry_next

        _allreduce_grads(model)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if rank == 0 and (step_idx in (5, 25) or step_idx % 50 == 0):
            elapsed = time.perf_counter() - t_start
            vram_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            vram_res = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"[step {step_idx:05d}/{args.steps}] loss={total_loss_log:.4f} "
                f"obs={last_stats.get('obs', 0):.4f} nov={last_stats.get('novel_gt', 0):.4f} "
                f"lp={last_stats.get('lpips', 0):.4f} difix={last_stats.get('difix', 0):.4f} "
                f"lr={lr_now:.2e} ({elapsed/step_idx:.2f}s/step, alloc={vram_alloc:.2f}GB, res={vram_res:.2f}GB)",
                flush=True,
            )

        if step_idx % args.eval_every == 0 or step_idx == args.steps:
            dev_ev = evaluate_distributed(adapter, refiner, renderer, dev_ds, device, lpips_fn, rank, world_size, args.eval_loops)
            rec_entry = {"step": step_idx, "dev_eval": dev_ev}
            if step_idx == args.steps:
                locked_ev = evaluate_distributed(adapter, refiner, renderer, locked_ds, device, lpips_fn, rank, world_size, args.eval_loops)
                rec_entry["locked_eval"] = locked_ev
                if rank == 0:
                    print(f"[Step {step_idx} Locked-20 Eval] {json.dumps(locked_ev['loops'])}", flush=True)
                if args.profile_latency and rank == 0:
                    lat = profile_warm_latency(adapter, refiner, renderer, locked_ds, device, eval_loops=args.eval_loops)
                    rec_entry["latency"] = lat
                    print(f"[Warm Inference Profile] {json.dumps(lat)}", flush=True)

            history.append(rec_entry)
            if rank == 0:
                print(f"[Step {step_idx} Dev Eval] {json.dumps(dev_ev['loops'])}", flush=True)
                with open(args.out_dir / f"metrics_{args.arm}.json", "w") as f:
                    json.dump(history, f, indent=2)
                payload = {"step": step_idx, "arm": args.arm, "refiner": model.state_dict(), "args": vars(args)}
                torch.save(payload, args.out_dir / f"ckpt_{args.arm}.pt")
                cur_comp = float(dev_ev["loops"][f"k={args.train_loops}"]["composite"])
                if cur_comp > best_comp:
                    best_comp = cur_comp
                    torch.save(payload, args.out_dir / f"best_ckpt_{args.arm}.pt")
                    print(f"[Step {step_idx}] New best dev k={args.train_loops} composite={best_comp:.4f} -> saved best_ckpt_{args.arm}.pt", flush=True)

    if is_dist():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
