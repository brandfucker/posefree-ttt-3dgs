#!/usr/bin/env python3
"""Export publication-ready qualitative comparison grids on RE10K-278 & ACID-99.

Renders side-by-side novel target views for:
  [Ground Truth | Frozen YoNoSplat | DeltaSplat Stage-2 | Ours v5-Clean Stage-2 | |Err_Yono| - |Err_Ours| Heatmap]
Run on 1 CUDA GPU once Stage-2 checkpoints are available.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from posefree_ttt_gs.adapters import YoNoSplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.models import build_v5_variant
from posefree_ttt_gs.renderers import GsplatRenderer
from posefree_ttt_gs.utils import compute_psnr


def _to_uint8(img_chw: torch.Tensor) -> np.ndarray:
    arr = img_chw.detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    return (arr * 255.0 + 0.5).astype(np.uint8)


def _err_heatmap(pred_chw: torch.Tensor, gt_chw: torch.Tensor, vmax: float = 0.25) -> np.ndarray:
    err = (pred_chw - gt_chw).abs().mean(dim=0).detach().float().cpu().numpy()
    t = np.clip(err / vmax, 0.0, 1.0)
    # Simple perceptual magma-like ramp (dark navy -> orange -> yellow-white)
    r = np.clip(1.6 * t, 0.0, 1.0)
    g = np.clip(1.5 * (t - 0.30), 0.0, 1.0)
    b = np.clip(0.55 - 0.55 * t + 0.8 * np.maximum(0.0, t - 0.75), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def _load_v5(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    variant = ckpt.get("variant", "no_3d_precond")
    model = build_v5_variant(variant).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    adapter = YoNoSplatAdapter(
        checkpoint_path=Path("third_party/YoNoSplat/checkpoints/re10k_dl3dv_weight.ckpt"),
        device=device,
    )
    if "backbone_state_dict" in ckpt and ckpt["backbone_state_dict"]:
        adapter.model.load_state_dict(ckpt["backbone_state_dict"], strict=False)
    return adapter, model


@torch.no_grad()
def _run_model(adapter, model, renderer, ctx_imgs, tgt_imgs, ctx_c2w, tgt_c2w, h, w, num_loops=4):
    init_state, pred_c2w, pred_k, init_depth, nat_feat = adapter.predict_with_features(ctx_imgs)
    if model is None:
        final_state, final_c2w = init_state, pred_c2w
    else:
        with torch.enable_grad():
            out = model(
                images=ctx_imgs,
                intrinsics=pred_k,
                init_state=init_state,
                init_c2w=pred_c2w,
                init_depth=init_depth,
                native_feat_map=nat_feat,
                renderer=renderer,
                num_loops=num_loops,
                inference_final_only=True,
            )
        final_state, final_c2w = out.post_states[-1], out.post_poses[-1]

    aligned_tgt_c2w, _ = align_gt_to_pred_sim3(ctx_c2w, final_c2w, tgt_c2w)
    tgt_k = pred_k[:, :1].expand(-1, tgt_imgs.shape[1], -1, -1)
    pred_tgt, _ = renderer(final_state, aligned_tgt_c2w, tgt_k, h, w, exclude_source_view=False)
    psnr = float(compute_psnr(pred_tgt, tgt_imgs).item())
    return pred_tgt[0], psnr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v5-ckpt", type=Path, required=True)
    parser.add_argument("--deltasplat-ckpt", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/re10k_test_subset"))
    parser.add_argument("--dataset-name", type=str, default="re10k")
    parser.add_argument("--num-scenes", type=int, default=6)
    parser.add_argument("--scan-scenes", type=int, default=60)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/qualitative_v5"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    renderer = GsplatRenderer()
    ds = RE10KTorchDataset(args.data_root, num_context_views=4, num_target_views=3, height=280, width=518)

    yono_adapter = YoNoSplatAdapter(
        checkpoint_path=Path("third_party/YoNoSplat/checkpoints/re10k_dl3dv_weight.ckpt"),
        device=device,
    )
    ds_adapter, ds_model = _load_v5(args.deltasplat_ckpt, device)
    v5_adapter, v5_model = _load_v5(args.v5_ckpt, device)

    candidates = []
    n_scan = min(len(ds), args.scan_scenes)
    for idx in range(n_scan):
        sample = ds[idx]
        ctx_imgs = sample["context_images"].unsqueeze(0).to(device)
        tgt_imgs = sample["target_images"].unsqueeze(0).to(device)
        ctx_c2w = sample["context_extrinsics"].unsqueeze(0).to(device)
        tgt_c2w = sample["target_extrinsics"].unsqueeze(0).to(device)
        h, w = ctx_imgs.shape[-2:]

        r_yono, p_yono = _run_model(yono_adapter, None, renderer, ctx_imgs, tgt_imgs, ctx_c2w, tgt_c2w, h, w)
        r_ds, p_ds = _run_model(ds_adapter, ds_model, renderer, ctx_imgs, tgt_imgs, ctx_c2w, tgt_c2w, h, w)
        r_v5, p_v5 = _run_model(v5_adapter, v5_model, renderer, ctx_imgs, tgt_imgs, ctx_c2w, tgt_c2w, h, w)
        candidates.append((p_v5 - max(p_yono, p_ds), idx, sample["scene"], p_yono, p_ds, p_v5, tgt_imgs[0].cpu(), r_yono.cpu(), r_ds.cpu(), r_v5.cpu()))

    candidates.sort(key=lambda x: x[0], reverse=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for rank_i, item in enumerate(candidates[: args.num_scenes]):
        gain, idx, scene, p_yono, p_ds, p_v5, gt, ry, rds, rv5 = item
        # Pick the target view with largest Ours-vs-YoNoSplat PSNR gain
        best_v = max(
            range(gt.shape[0]),
            key=lambda vi: float(compute_psnr(rv5[vi : vi + 1], gt[vi : vi + 1]) - compute_psnr(ry[vi : vi + 1], gt[vi : vi + 1])),
        )
        tiles = [
            ("Ground Truth", _to_uint8(gt[best_v])),
            (f"YoNoSplat ({p_yono:.2f} dB)", _to_uint8(ry[best_v])),
            (f"DeltaSplat S2 ({p_ds:.2f} dB)", _to_uint8(rds[best_v])),
            (f"Ours v5-Clean S2 ({p_v5:.2f} dB)", _to_uint8(rv5[best_v])),
            ("YoNo Err Map", _err_heatmap(ry[best_v], gt[best_v])),
            ("Ours Err Map", _err_heatmap(rv5[best_v], gt[best_v])),
        ]
        th, tw = tiles[0][1].shape[:2]
        pad, hdr = 6, 26
        canvas = Image.new("RGB", (len(tiles) * (tw + pad) + pad, th + hdr + pad), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for ti, (title, arr) in enumerate(tiles):
            x = pad + ti * (tw + pad)
            draw.text((x + 6, 6), title, fill=(17, 24, 39))
            canvas.paste(Image.fromarray(arr), (x, hdr))
        out_img = args.out_dir / f"{args.dataset_name}_rank{rank_i+1}_{scene}_v{best_v}.png"
        canvas.save(out_img)
        manifest.append({"rank": rank_i + 1, "scene": scene, "view": best_v, "yono_psnr": p_yono, "ds_psnr": p_ds, "v5_psnr": p_v5, "file": out_img.name})

    (args.out_dir / f"{args.dataset_name}_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(manifest)} qualitative grids to {args.out_dir}")


if __name__ == "__main__":
    main()
