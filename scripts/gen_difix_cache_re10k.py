#!/usr/bin/env python3
"""Offline Difix3D+ teacher cache generator for RE10K training scenes.

For each training scene:
1. Runs frozen AnySplat on sparse context views -> renders coarse novel views & alpha.
2. Runs single-step NVIDIA DifixPipeline (`nvidia/difix_ref`) conditioned on nearest
   context reference view to restore degraded/occluded regions.
3. Computes geometric support mask M_unc = clip((1 - alpha) + 0.5 * |render - difix| * 4, 0, 1)
   and saves detached `{restored, mask}` tensors to `data/difix_re10k/<scene_key>.pt`.
Zero diffusion calls ever occur during evaluation / test-time inference.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from posefree_ttt_gs.adapters import AnySplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.renderers import GsplatRenderer


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(im: Image.Image, size_hw: tuple[int, int]) -> torch.Tensor:
    h, w = size_hw
    im_r = im.convert("RGB").resize((w, h), Image.BICUBIC)
    arr = np.asarray(im_r, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate offline Difix3D+ teacher cache for RE10K")
    parser.add_argument("--anysplat-repo", type=Path, default=Path("third_party/AnySplat"))
    parser.add_argument("--difix-repo", type=Path, default=Path("third_party/Difix3D"))
    parser.add_argument("--data-root", type=Path, default=Path("data/re10k/train"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/difix_re10k"))
    parser.add_argument("--model-id", type=str, default="nvidia/difix_ref")
    parser.add_argument("--height", type=int, default=252)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--num-context", type=int, default=4)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--max-scenes", type=int, default=100)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Compatibility shims for nvidia/difix_ref (written for diffusers==0.25.1) on diffusers==0.27.2 + huggingface_hub>=0.26
    import huggingface_hub
    if not hasattr(huggingface_hub, "cached_download"):
        huggingface_hub.cached_download = huggingface_hub.hf_hub_download
    import diffusers.models.embeddings as _d_emb
    if not hasattr(_d_emb, "PositionNet") and hasattr(_d_emb, "GLIGENTextBoundingboxProjection"):
        _d_emb.PositionNet = _d_emb.GLIGENTextBoundingboxProjection
    from diffusers.loaders import PeftAdapterMixin
    from diffusers.models.modeling_utils import ModelMixin
    if not hasattr(ModelMixin, "_hf_peft_config_loaded"):
        ModelMixin._hf_peft_config_loaded = False
    for _attr in ("add_adapter", "set_adapter", "disable_adapters", "enable_adapters", "active_adapters", "delete_adapters", "set_adapters"):
        if not hasattr(ModelMixin, _attr) and hasattr(PeftAdapterMixin, _attr):
            setattr(ModelMixin, _attr, getattr(PeftAdapterMixin, _attr))

    # Load DifixPipeline from cloned nv-tlabs/Difix3D repo
    difix_src = str((args.difix_repo / "src").resolve())
    if difix_src not in sys.path:
        sys.path.insert(0, difix_src)
    from pipeline_difix import DifixPipeline

    print(f"[gen_difix_cache] Loading {args.model_id} on {device} (shard {args.shard_id}/{args.num_shards})...", flush=True)
    pipe = DifixPipeline.from_pretrained(
        args.model_id,
        local_files_only=args.local_files_only,
        torch_dtype=torch.bfloat16,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    adapter = AnySplatAdapter(args.anysplat_repo, token_dim=128, device=device)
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
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
    print(f"[gen_difix_cache] Generating offline teacher cache for {len(ds)} scenes -> {args.out_dir}", flush=True)

    t0 = time.perf_counter()
    done = 0
    for idx, batch in enumerate(loader):
        if idx % args.num_shards != args.shard_id:
            continue
        scene_key = batch["scene_key"][0]
        out_path = args.out_dir / f"{scene_key}.pt"
        if out_path.exists():
            done += 1
            continue

        ctx_imgs = batch["context_images"].to(device)
        ctx_c2w_gt = batch["context_c2w_gt"][0].to(device)
        tgt_c2w_gt = batch["target_c2w_gt"][0].to(device)
        vt = tgt_c2w_gt.shape[0]

        with torch.no_grad():
            gaussians, pred_pose = adapter.extract_native(ctx_imgs)
            state0, c2w0, pix_k0 = adapter.convert_to_state(gaussians, pred_pose, args.height, args.width)
            tgt_c2w_aligned = align_gt_to_pred_sim3(ctx_c2w_gt, c2w0[0], tgt_c2w_gt).unsqueeze(0)
            tgt_k = pix_k0.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)
            coarse_rgb, coarse_alpha = renderer(state0, tgt_c2w_aligned, tgt_k, args.height, args.width)

        # Pick nearest context reference image per target camera by translation distance
        ctx_pos = c2w0[0, :, :3, 3]         # (Vc, 3)
        tgt_pos = tgt_c2w_aligned[0, :, :3, 3]  # (Vt, 3)
        dists = torch.cdist(tgt_pos, ctx_pos)  # (Vt, Vc)
        nearest_ctx = dists.argmin(dim=-1).tolist()

        restored_list = []
        mask_list = []
        for ti in range(vt):
            r_pil = tensor_to_pil(coarse_rgb[0, ti])
            ref_pil = tensor_to_pil(ctx_imgs[0, nearest_ctx[ti]])
            with torch.inference_mode():
                enh_pil = pipe(
                    "remove degradation",
                    image=r_pil,
                    ref_image=ref_pil,
                    num_inference_steps=1,
                    timesteps=[199],
                    guidance_scale=0.0,
                ).images[0]
            enh_t = pil_to_tensor(enh_pil, (args.height, args.width))
            coarse_cpu = coarse_rgb[0, ti].detach().float().cpu()
            alpha_cpu = coarse_alpha[0, ti].detach().float().cpu()  # (1, H, W)
            # Geometric support + artifact discrepancy mask (detached)
            hole = (1.0 - alpha_cpu.clamp(0.0, 1.0))
            discrepancy = (coarse_cpu - enh_t).abs().mean(dim=0, keepdim=True)
            m_unc = (hole + 0.5 * (discrepancy * 4.0).clamp(0.0, 1.0)).clamp(0.0, 1.0)
            restored_list.append(enh_t)
            mask_list.append(m_unc)

        torch.save(
            {
                "scene_key": scene_key,
                "ctx_idx": batch["ctx_idx"][0].cpu().tolist(),
                "tgt_idx": batch["tgt_idx"][0].cpu().tolist(),
                "height": args.height,
                "width": args.width,
                "restored": torch.stack(restored_list, dim=0).unsqueeze(0).to(torch.float16),
                "mask": torch.stack(mask_list, dim=0).unsqueeze(0).to(torch.float16),
            },
            out_path,
        )
        done += 1
        if done % 10 == 0 or done == len(ds):
            elapsed = time.perf_counter() - t0
            print(f"[gen_difix_cache] {done}/{len(ds)} scenes done ({elapsed/done:.2f}s/scene)", flush=True)


if __name__ == "__main__":
    main()
