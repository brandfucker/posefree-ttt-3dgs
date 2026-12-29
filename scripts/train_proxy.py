#!/usr/bin/env python3
"""Paired proxy trainer & evaluator for PoseFree-TTT-3DGS (supports v2 & matched v1).

Six matched ablation arms (identical training scenes, deterministic tuples, training order,
update count, loop exposure, and locked 20-scene evaluation):
- `full`:        v2 full (Direct 3D->2D proj + 8^3 SpatialGridTTT + 1-for-1 Replace + Difix3D+ + GT LPIPS)
- `no_memory`:   v2 with SpatialGridTTT fast-weight writes disabled (identical pooling/queries/teacher!)
- `fixed_count`: v2 with 1-for-1 discrete replacement disabled (identical continuous updates & teacher!)
- `no_teacher`:  v2 with Difix3D+ loss zeroed (retains GT LPIPS & identical architecture!)
- `shuffled`:    v2 with projected residual/feature vectors permuted within each view & depth bin!
- `v1_matched`:  original v1 global refiner trained on identical tuples with identical v2 GT + teacher losses!

Strict preflight guards:
- Fails explicitly if LPIPS evaluator is unavailable (never silently logs 0.0!).
- Verifies exact cached `(ctx_idx, tgt_idx, height, width)` match for teacher arms and casts
  cached targets & masks to FP32 before reductions.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from posefree_ttt_gs.adapters import AnySplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.losses import UncertaintyGatedDistillationLoss
from posefree_ttt_gs.models import PoseFreeTTTGS, PoseFreeTTTGSv2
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


def evaluate_model(
    adapter: AnySplatAdapter,
    refiner: torch.nn.Module,
    renderer: GsplatRenderer,
    val_loader: DataLoader,
    device: torch.device,
    lpips_fn,
) -> dict:
    assert lpips_fn is not None, "LPIPS evaluator must be available (refusing to log 0.0)."
    refiner.eval()
    k_loops = refiner.num_loops
    psnr_by_k = [[] for _ in range(k_loops + 1)]
    ssim_by_k = [[] for _ in range(k_loops + 1)]
    lpips_by_k = [[] for _ in range(k_loops + 1)]
    counts_by_k = [[] for _ in range(k_loops + 1)]
    per_scene: list[dict] = []

    with torch.no_grad():
        for batch in val_loader:
            scene_key = batch["scene_key"][0]
            ctx_imgs = batch["context_images"].to(device)
            tgt_imgs = batch["target_images"].to(device)
            ctx_c2w_gt = batch["context_c2w_gt"][0].to(device)
            tgt_c2w_gt = batch["target_c2w_gt"][0].to(device)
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
            scene_rec = {"scene": scene_key, "replaced": getattr(out, "replaced_counts", [])}
            for k, (pred_t, st) in enumerate(zip(all_renders, all_states)):
                pred_c = pred_t.float().clamp(0.0, 1.0)
                gt_c = tgt_imgs.float()
                p_val = float(compute_psnr(pred_c, gt_c).item())
                s_val = float(compute_ssim(pred_c.view(vt, 3, h, w), gt_c.view(vt, 3, h, w)).item())
                l_val = float(lpips_fn(pred_c.view(vt, 3, h, w) * 2.0 - 1.0, gt_c.view(vt, 3, h, w) * 2.0 - 1.0).mean().item())
                psnr_by_k[k].append(p_val)
                ssim_by_k[k].append(s_val)
                lpips_by_k[k].append(l_val)
                counts_by_k[k].append(st.num_gaussians)
                scene_rec[f"k={k}"] = {"psnr": round(p_val, 4), "ssim": round(s_val, 4), "lpips": round(l_val, 4)}
            per_scene.append(scene_rec)

    summary = {"loops": {}, "per_scene": per_scene}
    for k in range(k_loops + 1):
        p = float(np.mean(psnr_by_k[k]))
        s = float(np.mean(ssim_by_k[k]))
        l = float(np.mean(lpips_by_k[k]))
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
    parser = argparse.ArgumentParser(description="Matched proxy training & 6-arm ablation for PoseFree-TTT-3DGS")
    parser.add_argument(
        "--arm",
        choices=["full", "no_memory", "fixed_count", "no_teacher", "shuffled", "v1_matched"],
        default="full",
    )
    parser.add_argument("--anysplat-repo", type=Path, default=Path("third_party/AnySplat"))
    parser.add_argument("--data-root", type=Path, default=Path("data/re10k"))
    parser.add_argument("--difix-cache", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ablation_v2"))
    parser.add_argument("--height", type=int, default=252)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--num-context", type=int, default=4)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--num-loops", type=int, default=6)
    parser.add_argument("--max-replace", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-train-scenes", type=int, default=100)
    parser.add_argument("--val-scenes", type=int, default=20)
    parser.add_argument("--deterministic-train", action="store_true")
    parser.add_argument("--lambda-lpips", type=float, default=0.05)
    parser.add_argument("--lambda-difix", type=float, default=0.05)
    parser.add_argument("--ramp-start", type=int, default=100)
    parser.add_argument("--ramp-end", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # All teacher-bearing arms MUST share identical teacher supervision; only `no_teacher` zeroes Difix
    use_teacher = (args.arm != "no_teacher") and (args.difix_cache is not None)

    train_ds = RE10KTorchDataset(
        args.data_root / "train",
        image_height=args.height,
        image_width=args.width,
        num_context=args.num_context,
        num_target=args.num_target,
        max_scenes=args.max_train_scenes,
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
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    # Precompute a common training scene order independent of model initialization!
    rng = np.random.default_rng(args.seed)
    order: list[int] = []
    while len(order) < args.steps:
        order.extend(rng.permutation(len(train_ds)).tolist())
    order = order[: args.steps]

    # Preflight: verify teacher cache coverage when teacher is enabled
    if use_teacher:
        missing = 0
        for i in range(len(train_ds)):
            key = train_ds.examples[i].get("key", f"scene_{i:05d}")
            if not (args.difix_cache / f"{key}.pt").exists():
                missing += 1
        print(f"[preflight] arm={args.arm} | difix_cache={args.difix_cache} | missing={missing}/{len(train_ds)}", flush=True)
        assert missing == 0, f"Incomplete Difix3D+ cache: {missing} scenes missing!"

    print(f"[train_proxy] arm={args.arm} | train_scenes={len(train_ds)} | val_scenes={len(val_ds)} | use_teacher={use_teacher}", flush=True)

    lpips_fn = load_frozen_lpips(device)
    token_dim = 128 if args.arm == "v1_matched" else args.dim
    adapter = AnySplatAdapter(args.anysplat_repo, token_dim=token_dim, device=device)
    bg = adapter.backbone.decoder.background_color.to(device).unsqueeze(0)
    renderer = GsplatRenderer(backgrounds=bg)

    sample = next(iter(val_loader))
    g0, p0 = adapter.extract_native(sample["context_images"].to(device))
    s0, _, _ = adapter.convert_to_state(g0, p0, args.height, args.width)
    sh_count = s0.sh_coeffs.shape[2]

    if args.arm == "v1_matched":
        refiner: torch.nn.Module = PoseFreeTTTGS(
            dim=128,
            ttt_depth=4,
            ttt_heads=4,
            mlp_ratio=2.0,
            num_loops=args.num_loops,
            feedback_stride=16,
            sh_coeffs_count=sh_count,
            spawn_per_loop=256,
            max_gaussians=max(s0.num_gaussians + 256 * args.num_loops + 2048, 480000),
            enable_pose_refiner=True,
            enable_adaptive_gs=True,
            write_ttt_memory=True,
            use_source_excluded_feedback=False,
            use_grad_checkpoint=True,
        ).to(device)
    else:
        refiner = PoseFreeTTTGSv2(
            dim=args.dim,
            ttt_depth=2,
            ttt_heads=4,
            grid_res=8,
            num_loops=args.num_loops,
            sh_coeffs_count=sh_count,
            replace_loops=(2, 4),
            max_replace_per_round=args.max_replace,
            enable_pose_refiner=True,
            enable_adaptive_gs=(args.arm != "fixed_count"),
            write_ttt_memory=(args.arm != "no_memory"),
            shuffle_projection=(args.arm == "shuffled"),
            use_grad_checkpoint=True,
        ).to(device)

    trainable_params = list(refiner.parameters()) + list(adapter.init_feature_proj.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    warmup_steps = min(50, max(5, args.steps // 10))

    def lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        progress = float(cur_step - warmup_steps) / float(max(1, args.steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + float(np.cos(np.pi * progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Hard replacement budget permits dropping mean-keep budget penalty across all v2 arms
    criterion = UncertaintyGatedDistillationLoss(
        gamma=0.85,
        lambda_obs=0.25,
        lambda_novel_gt=1.0,
        lambda_distill=0.0,  # handled cleanly on k=6 with ramp below
        lambda_budget=0.0,
        lambda_pose=0.05,
    )

    eval0 = evaluate_model(adapter, refiner, renderer, val_loader, device, lpips_fn)
    print("[Step 0 Eval]", json.dumps(eval0["loops"]), flush=True)
    history = [{"step": 0, "eval": eval0}]

    t_start = time.perf_counter()
    for step_idx, ds_idx in enumerate(order, start=1):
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
            gaussians, pred_pose = adapter.extract_native(ctx_imgs)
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

        # Ramp factor for perceptual LPIPS and Difix teacher over [ramp_start, ramp_end]
        if step_idx < args.ramp_start:
            ramp = 0.0
        elif step_idx >= args.ramp_end:
            ramp = 1.0
        else:
            ramp = float(step_idx - args.ramp_start) / float(max(1, args.ramp_end - args.ramp_start))

        # Core photometric + pose loss strictly in FP32 outside autocast
        loss, stats = criterion(
            post_obs_renders=out.post_obs_renders,
            gt_obs=ctx_imgs,
            post_target_renders=out.post_target_renders,
            gt_novel=tgt_imgs,
            pose_deltas=out.pose_deltas,
        )

        # Add frozen Alex-LPIPS on final loop k=K against real GT targets (ramped)
        pred_final = out.post_target_renders[-1].float().clamp(0.0, 1.0)
        gt_final = tgt_imgs.float()
        lpips_loss_val = 0.0
        if ramp > 0.0 and args.lambda_lpips > 0.0:
            lp_term = lpips_fn(
                pred_final.view(vt, 3, h, w) * 2.0 - 1.0,
                gt_final.view(vt, 3, h, w) * 2.0 - 1.0,
            ).mean()
            loss = loss + (ramp * args.lambda_lpips) * lp_term
            lpips_loss_val = float(lp_term.detach().item())

        # Add masked multiscale Difix3D+ teacher loss on final loop k=K (ramped, strictly FP32)
        difix_loss_val = 0.0
        if use_teacher and ramp > 0.0 and args.lambda_difix > 0.0:
            cache_file = args.difix_cache / f"{scene_key}.pt"
            cached = torch.load(cache_file, map_location=device, weights_only=False)
            assert cached["ctx_idx"] == item["ctx_idx"].tolist(), f"ctx_idx mismatch on {scene_key}"
            assert cached["tgt_idx"] == item["tgt_idx"].tolist(), f"tgt_idx mismatch on {scene_key}"
            assert cached["height"] == h and cached["width"] == w, f"resolution mismatch on {scene_key}"
            difix_tgt = cached["restored"].float().to(device)
            teacher_msk = cached["mask"].float().to(device)
            d_term = criterion._masked_multiscale_grad_loss(
                pred_final.view(vt, 3, h, w),
                difix_tgt.view(vt, 3, h, w),
                teacher_msk.view(vt, 1, h, w),
            )
            loss = loss + (ramp * args.lambda_difix) * d_term
            difix_loss_val = float(d_term.detach().item())

        assert torch.isfinite(loss), f"Non-finite loss at step {step_idx} on {scene_key}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()

        if step_idx in (5, 25) or step_idx % 50 == 0:
            elapsed = time.perf_counter() - t_start
            vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if device.type == "cuda" else 0.0
            rep = getattr(out, "replaced_counts", [])
            print(
                f"[step {step_idx:04d}/{args.steps}] loss={float(loss.detach()):.4f} "
                f"obs={stats['obs']:.4f} nov={stats['novel_gt']:.4f} "
                f"lp={lpips_loss_val:.4f} difix={difix_loss_val:.4f} rep={rep} "
                f"({elapsed/step_idx:.2f}s/step, peak_vram={vram_gb:.2f}GB)",
                flush=True,
            )

        if step_idx % args.eval_every == 0 or step_idx == args.steps:
            ev = evaluate_model(adapter, refiner, renderer, val_loader, device, lpips_fn)
            print(f"[Step {step_idx} Eval] {json.dumps(ev['loops'])}", flush=True)
            history.append({"step": step_idx, "eval": ev})
            with open(args.out_dir / f"metrics_{args.arm}.json", "w") as f:
                json.dump(history, f, indent=2)
            torch.save(
                {"step": step_idx, "refiner": refiner.state_dict(), "init_proj": adapter.init_feature_proj.state_dict()},
                args.out_dir / f"ckpt_{args.arm}.pt",
            )


if __name__ == "__main__":
    main()
