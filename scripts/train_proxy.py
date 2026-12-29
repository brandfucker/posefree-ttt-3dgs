#!/usr/bin/env python3
"""Paired proxy trainer & evaluator for PoseFree-TTT-3DGS (supports all 4 ablation arms).

Arms:
- `full`: Frozen AnySplat + Looped TTT + Adaptive Prune/Spawn + Pose Refiner + Offline Difix Teacher
- `no_memory`: Disables TTT fast-weight writes (same MLP + pose head + adaptive GS)
- `fixed_count`: Disables Adaptive Prune/Spawn (fixed initial Gaussian count)
- `no_teacher`: Sets offline Difix3D+ teacher weight to zero

Evaluates identical held-out target views at every loop G_0, G_1, ..., G_K using
strict context-only Sim(3) camera alignment (zero target-image pose optimization).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from posefree_ttt_gs.adapters import AnySplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.losses import UncertaintyGatedDistillationLoss
from posefree_ttt_gs.models import PoseFreeTTTGS
from posefree_ttt_gs.renderers import GsplatRenderer
from posefree_ttt_gs.utils import compute_psnr, compute_ssim


def evaluate_model(
    adapter: AnySplatAdapter,
    refiner: PoseFreeTTTGS,
    renderer: GsplatRenderer,
    val_loader: DataLoader,
    device: torch.device,
    lpips_fn=None,
) -> dict:
    refiner.eval()
    k_loops = refiner.num_loops
    psnr_by_k = [[] for _ in range(k_loops + 1)]
    ssim_by_k = [[] for _ in range(k_loops + 1)]
    lpips_by_k = [[] for _ in range(k_loops + 1)]
    counts_by_k = [[] for _ in range(k_loops + 1)]

    with torch.no_grad():
        for batch in val_loader:
            ctx_imgs = batch["context_images"].to(device)      # (1, Vc, 3, H, W)
            tgt_imgs = batch["target_images"].to(device)       # (1, Vt, 3, H, W)
            ctx_c2w_gt = batch["context_c2w_gt"][0].to(device)
            tgt_c2w_gt = batch["target_c2w_gt"][0].to(device)
            tgt_K_gt = batch["target_K_gt"].to(device)
            _, vc, _, h, w = ctx_imgs.shape
            vt = tgt_imgs.shape[1]

            gaussians, pred_pose = adapter.extract_native(ctx_imgs)
            near = torch.full((1, vc), 0.01, device=device)
            far = torch.full((1, vc), 100.0, device=device)
            native_out = adapter.backbone.decoder.forward(
                gaussians, pred_pose["extrinsic"], pred_pose["intrinsic"], near, far, (h, w), "depth"
            )
            init_depth = native_out.depth.unsqueeze(2) if native_out.depth is not None else None
            state0, c2w0, pix_k0 = adapter.convert_to_state(gaussians, pred_pose, h, w)

            # Strict context-only Sim(3) alignment + predicted context intrinsics (100% uncalibrated)
            tgt_c2w_aligned = align_gt_to_pred_sim3(ctx_c2w_gt, c2w0[0], tgt_c2w_gt).unsqueeze(0)
            tgt_k = pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = refiner(
                    images=ctx_imgs,
                    init_c2w=c2w0,
                    intrinsics=pix_k0,
                    target_c2w=tgt_c2w_aligned,
                    target_intrinsics=tgt_k,
                    init_state=state0,
                    init_depth=init_depth,
                    renderer=renderer,
                )

            all_renders = [out.init_target_render] + out.post_target_renders
            all_states = [out.init_state] + out.post_states
            for k, (pred_t, st) in enumerate(zip(all_renders, all_states)):
                pred_c = pred_t.float().clamp(0.0, 1.0)
                gt_c = tgt_imgs.float()
                psnr_by_k[k].append(float(compute_psnr(pred_c, gt_c).item()))
                ssim_by_k[k].append(float(compute_ssim(pred_c.view(vt, 3, h, w), gt_c.view(vt, 3, h, w)).item()))
                counts_by_k[k].append(st.num_gaussians)
                if lpips_fn is not None:
                    lp = lpips_fn(pred_c.view(vt, 3, h, w) * 2 - 1, gt_c.view(vt, 3, h, w) * 2 - 1).mean()
                    lpips_by_k[k].append(float(lp.item()))

    summary = {"loops": {}}
    for k in range(k_loops + 1):
        p = float(np.mean(psnr_by_k[k]))
        s = float(np.mean(ssim_by_k[k]))
        l = float(np.mean(lpips_by_k[k])) if lpips_by_k[k] else 0.0
        comp = p + 10.0 * s - 10.0 * l
        summary["loops"][f"k={k}"] = {
            "psnr": round(p, 4),
            "ssim": round(s, 4),
            "lpips": round(l, 4),
            "composite": round(comp, 4),
            "mean_gaussians": int(np.mean(counts_by_k[k])),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Proxy training & paired ablation for PoseFree-TTT-3DGS")
    parser.add_argument("--arm", choices=["full", "no_memory", "fixed_count", "no_teacher"], default="full")
    parser.add_argument("--anysplat-repo", type=Path, default=Path("third_party/AnySplat"))
    parser.add_argument("--data-root", type=Path, default=Path("data/re10k"))
    parser.add_argument("--difix-cache", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/proxy_run"))
    parser.add_argument("--height", type=int, default=252)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--ttt-depth", type=int, default=4)
    parser.add_argument("--ttt-heads", type=int, default=4)
    parser.add_argument("--num-context", type=int, default=4)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--num-loops", type=int, default=6)
    parser.add_argument("--spawn-per-loop", type=int, default=256)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val-scenes", type=int, default=20)
    parser.add_argument("--deterministic-train", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = RE10KTorchDataset(
        args.data_root / "train",
        image_height=args.height,
        image_width=args.width,
        num_context=args.num_context,
        num_target=args.num_target,
        deterministic=(args.deterministic_train or args.difix_cache is not None),
    )
    val_ds = RE10KTorchDataset(
        args.data_root / "test",
        image_height=args.height,
        image_width=args.width,
        num_context=args.num_context,
        num_target=args.num_target,
        max_scenes=args.val_scenes,
        deterministic=True,
    )
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
    print(f"[train_proxy] arm={args.arm} | train_scenes={len(train_ds)} | val_scenes={len(val_ds)}")

    adapter = AnySplatAdapter(args.anysplat_repo, token_dim=args.dim, device=device)
    bg = adapter.backbone.decoder.background_color.to(device).unsqueeze(0)
    renderer = GsplatRenderer(backgrounds=bg)

    # Probe SH degree from first batch
    sample = next(iter(val_loader))
    g0, p0 = adapter.extract_native(sample["context_images"].to(device))
    s0, _, _ = adapter.convert_to_state(g0, p0, args.height, args.width)
    sh_count = s0.sh_coeffs.shape[2]

    refiner = PoseFreeTTTGS(
        dim=args.dim,
        ttt_depth=args.ttt_depth,
        ttt_heads=args.ttt_heads,
        mlp_ratio=2.0,
        num_loops=args.num_loops,
        feedback_stride=16,
        sh_coeffs_count=sh_count,
        spawn_per_loop=args.spawn_per_loop,
        max_gaussians=max(s0.num_gaussians + args.spawn_per_loop * args.num_loops + 2048, 480000),
        enable_pose_refiner=True,
        enable_adaptive_gs=(args.arm != "fixed_count"),
        write_ttt_memory=(args.arm != "no_memory"),
        use_source_excluded_feedback=False,
        use_grad_checkpoint=True,
    ).to(device)

    # Trainable params: refiner + adapter's lightweight init_feature_proj (backbone stays frozen!)
    trainable_params = list(refiner.parameters()) + list(adapter.init_feature_proj.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    warmup_steps = min(50, max(5, args.steps // 10))

    def lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        progress = float(cur_step - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + float(np.cos(np.pi * progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = UncertaintyGatedDistillationLoss(
        gamma=0.85,
        lambda_obs=0.5,
        lambda_novel_gt=1.0,
        lambda_distill=0.0 if args.arm == "no_teacher" else 0.25,
        lambda_budget=0.01,
        lambda_pose=0.05,
    )

    try:
        import lpips
        _orig_load = torch.load
        torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})
        try:
            lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        finally:
            torch.load = _orig_load
    except Exception as exc:
        print(f"[warn] LPIPS unavailable: {exc}", flush=True)
        lpips_fn = None

    # Step 0 baseline evaluation
    eval0 = evaluate_model(adapter, refiner, renderer, val_loader, device, lpips_fn)
    print("[Step 0 Eval]", json.dumps(eval0["loops"]))

    step = 0
    t_start = time.perf_counter()
    train_iter = iter(train_loader)
    history = [{"step": 0, "eval": eval0}]

    while step < args.steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        refiner.train()
        ctx_imgs = batch["context_images"].to(device)
        tgt_imgs = batch["target_images"].to(device)
        ctx_c2w_gt = batch["context_c2w_gt"][0].to(device)
        tgt_c2w_gt = batch["target_c2w_gt"][0].to(device)
        tgt_k = batch["target_K_gt"].to(device)
        _, vc, _, h, w = ctx_imgs.shape

        with torch.no_grad():
            gaussians, pred_pose = adapter.extract_native(ctx_imgs)
            near = torch.full((1, vc), 0.01, device=device)
            far = torch.full((1, vc), 100.0, device=device)
            native_out = adapter.backbone.decoder.forward(
                gaussians, pred_pose["extrinsic"], pred_pose["intrinsic"], near, far, (h, w), "depth"
            )
            init_depth = native_out.depth.unsqueeze(2) if native_out.depth is not None else None

        state0, c2w0, pix_k0 = adapter.convert_to_state(gaussians, pred_pose, h, w)
        tgt_c2w_aligned = align_gt_to_pred_sim3(ctx_c2w_gt, c2w0[0], tgt_c2w_gt).unsqueeze(0)
        vt = tgt_imgs.shape[1]
        tgt_k = pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = refiner(
                images=ctx_imgs,
                init_c2w=c2w0,
                intrinsics=pix_k0,
                target_c2w=tgt_c2w_aligned,
                target_intrinsics=tgt_k,
                init_state=state0,
                init_depth=init_depth,
                renderer=renderer,
            )
        # Optional offline Difix3D+ teacher supervision (loaded from precomputed cache, zero test-time cost)
        difix_tgt = None
        teacher_msk = None
        if args.arm == "full" and args.difix_cache is not None:
            scene_key = batch["scene_key"][0]
            cache_file = args.difix_cache / f"{scene_key}.pt"
            if cache_file.exists():
                cached = torch.load(cache_file, map_location=device, weights_only=False)
                # Ensure spatial shape matches current target renders
                if cached["restored"].shape == tgt_imgs.shape:
                    difix_tgt = cached["restored"].to(device)
                    teacher_msk = cached["mask"].to(device)

        # Compute loss strictly in FP32 outside autocast for exact SSIM stability
        loss, stats = criterion(
            post_obs_renders=out.post_obs_renders,
            gt_obs=ctx_imgs,
            post_target_renders=out.post_target_renders,
            gt_novel=tgt_imgs,
            difix_target=difix_tgt,
            teacher_mask=teacher_msk,
            keep_probs=out.keep_probs,
            pose_deltas=out.pose_deltas,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        step += 1

        if step == 5 or step % 25 == 0:
            elapsed = time.perf_counter() - t_start
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            print(f"[step {step:04d}/{args.steps}] loss={stats['loss']:.4f} obs={stats['obs']:.4f} novel={stats['novel_gt']:.4f} ({elapsed/step:.2f}s/step, peak_vram={vram_gb:.2f}GB)", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_model(adapter, refiner, renderer, val_loader, device, lpips_fn)
            print(f"[Step {step} Eval]", json.dumps(ev["loops"]))
            history.append({"step": step, "eval": ev})
            with open(args.out_dir / f"metrics_{args.arm}.json", "w") as f:
                json.dump(history, f, indent=2)
            torch.save(
                {"step": step, "refiner": refiner.state_dict(), "init_proj": adapter.init_feature_proj.state_dict()},
                args.out_dir / f"ckpt_{args.arm}.pt",
            )


if __name__ == "__main__":
    main()
