#!/usr/bin/env python3
"""Offline Virtual-View Difix3D+ Teacher Cache Generator (zero conflict with real GT pixels!).

Instead of applying Difix3D+ to real ground-truth target pixels (where Difix hallucinations
could fight exact GT supervision), this script synthesizes **training-only virtual cameras**
along and slightly perturbed off the observed context camera trajectory (wider baseline /
mid-span disoccluded viewpoints where no GT frames exist).

For each scene & virtual camera:
1. Runs frozen AnySplat on sparse context views -> renders coarse virtual RGB & alpha.
2. Runs single-step NVIDIA DifixPipeline (`nvidia/difix_ref`) conditioned on nearest context view.
3. Computes geometric hole + discrepancy mask `M_unc` and saves detached FP16
   `{virtual_c2w, restored, mask, ctx_idx, height, width, scene_key}` to disk.

Supports multi-GPU sharding via `--shard-id` / `--num-shards` (~12 scenes/sec across 6 GPUs!).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from posefree_ttt_gs.adapters import AnySplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset
from posefree_ttt_gs.renderers import GsplatRenderer


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(im: Image.Image, size_hw: tuple[int, int]) -> torch.Tensor:
    h, w = size_hw
    im_r = im.convert("RGB").resize((w, h), Image.BICUBIC)
    arr = np.asarray(im_r, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _project_so3(m: torch.Tensor) -> torch.Tensor:
    u, _, vt = torch.linalg.svd(m.float())
    r = u @ vt
    if torch.linalg.det(r) < 0:
        u = u.clone()
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def synthesize_virtual_cameras(c2w_ctx: torch.Tensor, num_virtual: int = 2, seed: int = 0) -> torch.Tensor:
    """Create `num_virtual` training-only virtual cameras (mid-trajectory + lateral baseline shift).

    Args:
        c2w_ctx: (Vc, 4, 4) predicted context c2w poses in AnySplat coordinate frame.
    Returns:
        virt_c2w: (num_virtual, 4, 4) SE(3) camera-to-world matrices.
    """
    vc = c2w_ctx.shape[0]
    device = c2w_ctx.device
    gen = torch.Generator(device="cpu").manual_seed(seed)
    positions = c2w_ctx[:, :3, 3].float()
    span = (positions.max(dim=0).values - positions.min(dim=0).values).norm().clamp(min=0.05)

    virt_list = []
    for k in range(num_virtual):
        # Interpolate between two distinct context views and add a small lateral baseline perturbation
        i0 = k % max(1, vc - 1)
        i1 = min(vc - 1, i0 + 1)
        alpha = 0.35 + 0.3 * (k % 2)
        t_mid = (1.0 - alpha) * c2w_ctx[i0, :3, 3].float() + alpha * c2w_ctx[i1, :3, 3].float()
        r_mid = _project_so3((1.0 - alpha) * c2w_ctx[i0, :3, :3].float() + alpha * c2w_ctx[i1, :3, :3].float())

        # Lateral offset perpendicular to viewing axis to expose occluded boundaries
        jitter = torch.randn(3, generator=gen).to(device)
        jitter[2] *= 0.25  # keep mostly lateral/vertical, modest forward-back shift
        offset_cam = F.normalize(jitter, dim=0) * (0.12 * span)
        t_virt = t_mid + r_mid @ offset_cam

        mat = torch.eye(4, device=device, dtype=torch.float32)
        mat[:3, :3] = r_mid
        mat[:3, 3] = t_virt
        virt_list.append(mat)
    return torch.stack(virt_list, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate offline Virtual-View Difix3D+ teacher cache")
    parser.add_argument("--anysplat-repo", type=Path, default=Path("third_party/AnySplat"))
    parser.add_argument("--difix-repo", type=Path, default=Path("third_party/Difix3D"))
    parser.add_argument("--data-root", type=Path, default=Path("data/re10k/train"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/difix_virtual_re10k"))
    parser.add_argument("--model-id", type=str, default="nvidia/difix_ref")
    parser.add_argument("--height", type=int, default=252)
    parser.add_argument("--width", type=int, default=448)
    parser.add_argument("--num-context", type=int, default=4)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--num-virtual", type=int, default=2)
    parser.add_argument("--max-scenes", type=int, default=4000)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Compatibility shims for nvidia/difix_ref on diffusers 0.27.2 + huggingface_hub >= 0.26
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

    difix_src = str((args.difix_repo / "src").resolve())
    if difix_src not in sys.path:
        sys.path.insert(0, difix_src)
    from pipeline_difix import DifixPipeline

    print(f"[gen_difix_virtual] Loading {args.model_id} on {device} (shard {args.shard_id}/{args.num_shards})...", flush=True)
    pipe = DifixPipeline.from_pretrained(
        args.model_id,
        local_files_only=args.local_files_only,
        torch_dtype=torch.bfloat16,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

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
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
    print(f"[gen_difix_virtual] Total scenes={len(ds)} | shard={args.shard_id}/{args.num_shards} -> {args.out_dir}", flush=True)

    t0 = time.perf_counter()
    fresh_done = 0
    for idx, batch in enumerate(loader):
        if idx % args.num_shards != args.shard_id:
            continue
        scene_key = batch["scene_key"][0]
        out_path = args.out_dir / f"{scene_key}.pt"
        if out_path.exists():
            continue

        ctx_imgs = batch["context_images"].to(device)
        with torch.no_grad():
            gaussians, pred_pose = adapter.extract_native(ctx_imgs)
            state0, c2w0, pix_k0 = adapter.convert_to_state(gaussians, pred_pose, args.height, args.width)
            virt_c2w = synthesize_virtual_cameras(c2w0[0], num_virtual=args.num_virtual, seed=idx + 1337).unsqueeze(0)
            virt_k = pix_k0.mean(dim=1, keepdim=True).expand(-1, args.num_virtual, -1, -1)
            coarse_rgb, coarse_alpha = renderer(state0, virt_c2w, virt_k, args.height, args.width)

        ctx_pos = c2w0[0, :, :3, 3]
        virt_pos = virt_c2w[0, :, :3, 3]
        nearest_ctx = torch.cdist(virt_pos, ctx_pos).argmin(dim=-1).tolist()

        restored_list = []
        mask_list = []
        for vi in range(args.num_virtual):
            r_pil = tensor_to_pil(coarse_rgb[0, vi])
            ref_pil = tensor_to_pil(ctx_imgs[0, nearest_ctx[vi]])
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
            coarse_cpu = coarse_rgb[0, vi].detach().float().cpu()
            alpha_cpu = coarse_alpha[0, vi].detach().float().cpu()
            hole = 1.0 - alpha_cpu.clamp(0.0, 1.0)
            discrepancy = (coarse_cpu - enh_t).abs().mean(dim=0, keepdim=True)
            m_unc = (hole + 0.5 * (discrepancy * 4.0).clamp(0.0, 1.0)).clamp(0.0, 1.0)
            restored_list.append(enh_t)
            mask_list.append(m_unc)

        torch.save(
            {
                "scene_key": scene_key,
                "ctx_idx": batch["ctx_idx"][0].cpu().tolist(),
                "height": args.height,
                "width": args.width,
                "virtual_c2w": virt_c2w.cpu().float(),
                "restored": torch.stack(restored_list, dim=0).unsqueeze(0).to(torch.float16),
                "mask": torch.stack(mask_list, dim=0).unsqueeze(0).to(torch.float16),
            },
            out_path,
        )
        fresh_done += 1
        if fresh_done % 25 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"[shard {args.shard_id}] {fresh_done} fresh scenes done ({elapsed / fresh_done:.2f}s/scene)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    print(f"[shard {args.shard_id}] Finished! fresh={fresh_done} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
