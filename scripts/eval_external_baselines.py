#!/usr/bin/env python3
"""Head-to-head Apples-to-Apples Evaluator for Open-Source Pose-Free 3DGS Baselines
(AnySplat, Depth Anything 3 Giant, WorldMirror) on the EXACT same RE10K-278 & ACID-99
test splits (6 ctx -> 4 tgt, 280x518, Pred-K, both No-EPA & +EPA, Alex-LPIPS, Sim(3) align).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from posefree_ttt_gs.adapters import AnySplatAdapter
from posefree_ttt_gs.data import RE10KTorchDataset, align_gt_to_pred_sim3
from posefree_ttt_gs.models.adaptive_gs import GaussianState
from posefree_ttt_gs.renderers import GsplatRenderer
from posefree_ttt_gs.utils import compute_psnr, compute_ssim

from eval_v4_paper_tables import (
    compute_auc,
    compute_pose_errors_deg,
    load_frozen_lpips,
    optimize_target_poses_epa,
)


def _eval_loop(name: str, infer_fn, renderer: GsplatRenderer, ds, device: torch.device, lpips_fn, run_epa: bool = True, epa_iters: int = 100) -> dict:
    rec_no, rec_epa = [], []
    errs_all = []
    times = []
    with torch.no_grad():
        for idx in range(len(ds)):
            item = ds[idx]
            ctx_imgs = item["context_images"].unsqueeze(0).to(device)
            tgt_imgs = item["target_images"].unsqueeze(0).to(device)
            ctx_c2w_gt = item["context_c2w_gt"].to(device)
            tgt_c2w_gt = item["target_c2w_gt"].to(device)
            _, _, _, h, w = ctx_imgs.shape
            vt = tgt_imgs.shape[1]
            gt_t = tgt_imgs.float()

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            state, c2w, pix_k = infer_fn(ctx_imgs, h, w)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)

            tgt_k = pix_k.mean(dim=1, keepdim=True).expand(-1, vt, -1, -1)
            tc2w = align_gt_to_pred_sim3(ctx_c2w_gt, c2w[0], tgt_c2w_gt).unsqueeze(0)
            pr, _ = renderer(state, tc2w, tgt_k, h, w)
            pr = pr.float().clamp(0.0, 1.0)
            rre, errs = compute_pose_errors_deg(c2w[0], ctx_c2w_gt)
            errs_all.extend(errs)
            rec_no.append({
                "psnr": float(compute_psnr(pr, gt_t).item()),
                "ssim": float(compute_ssim(pr.view(vt, 3, h, w), gt_t.view(vt, 3, h, w)).item()),
                "lpips": float(lpips_fn(pr.view(vt, 3, h, w) * 2 - 1, gt_t.view(vt, 3, h, w) * 2 - 1).mean().item()),
                "rre_deg": rre,
                "num_gaussians": state.num_gaussians,
            })

            if run_epa:
                tc2w_e = optimize_target_poses_epa(state, tc2w, tgt_k, tgt_imgs, renderer, iters=epa_iters)
                pr_e, _ = renderer(state, tc2w_e, tgt_k, h, w)
                pr_e = pr_e.float().clamp(0.0, 1.0)
                rec_epa.append({
                    "psnr": float(compute_psnr(pr_e, gt_t).item()),
                    "ssim": float(compute_ssim(pr_e.view(vt, 3, h, w), gt_t.view(vt, 3, h, w)).item()),
                    "lpips": float(lpips_fn(pr_e.view(vt, 3, h, w) * 2 - 1, gt_t.view(vt, 3, h, w) * 2 - 1).mean().item()),
                })

    def _agg(recs, include_pose=False):
        out = {
            "n_scenes": len(recs),
            "psnr": round(float(np.mean([r["psnr"] for r in recs])), 4),
            "ssim": round(float(np.mean([r["ssim"] for r in recs])), 4),
            "lpips": round(float(np.mean([r["lpips"] for r in recs])), 4),
        }
        if include_pose:
            out["rre_deg"] = round(float(np.mean([r["rre_deg"] for r in recs])), 4)
            out["mean_gaussians"] = int(np.mean([r["num_gaussians"] for r in recs]))
            out["median_time_s"] = round(float(np.median(times)), 4)
            out.update(compute_auc(errs_all))
        return out

    res = {"noEPA": _agg(rec_no, include_pose=True)}
    if run_epa:
        res["EPA"] = _agg(rec_epa, include_pose=False)
    print(f"[{name}] {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["anysplat", "da3_giant", "worldmirror"], required=True)
    parser.add_argument("--re10k-test", type=Path, default=Path("data/re10k/test"))
    parser.add_argument("--acid-test", type=Path, default=Path("data/acid/test"))
    parser.add_argument("--height", type=int, default=280)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--num-context", type=int, default=6)
    parser.add_argument("--num-target", type=int, default=4)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    lpips_fn = load_frozen_lpips(device)
    re10k_ds = RE10KTorchDataset(args.re10k_test, args.height, args.width, args.num_context, args.num_target, max_scenes=278, deterministic=True)
    acid_ds = RE10KTorchDataset(args.acid_test, args.height, args.width, args.num_context, args.num_target, max_scenes=99, deterministic=True)

    bg = torch.zeros((1, 3), device=device, dtype=torch.float32)
    renderer = GsplatRenderer(near_plane=0.01, far_plane=100.0, radius_clip=0.0, backgrounds=bg)

    if args.method == "anysplat":
        adapter = AnySplatAdapter(Path("third_party/AnySplat"), model_id="lhjiang/anysplat", device=device)
        def infer_fn(ctx_imgs, h, w):
            # AnySplat natively handles multiples of 14 (280x518 = 20x37 patches!)
            g, p = adapter.extract_native(ctx_imgs)
            return adapter.convert_to_state(g, p, h, w)
    elif args.method == "da3_giant":
        import types
        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda fn, *a, **kw: fn
        if "addict" not in sys.modules:
            try:
                import addict  # noqa: F401
            except ImportError:
                class _AttrDict(dict):
                    def __getattr__(self, k):
                        try:
                            return self[k]
                        except KeyError as e:
                            raise AttributeError(k) from e
                    def __setattr__(self, k, v):
                        self[k] = v
                    def __delattr__(self, k):
                        self.pop(k, None)
                ad = types.ModuleType("addict")
                ad.Dict = _AttrDict
                sys.modules["addict"] = ad
        # Stub unused export & pose_align packages (avoids moviepy/pycolmap/plyfile/trimesh/evo deps)
        exp_mod = types.ModuleType("depth_anything_3.utils.export")
        exp_mod.export = lambda *a, **kw: None
        sys.modules["depth_anything_3.utils.export"] = exp_mod
        pa_mod = types.ModuleType("depth_anything_3.utils.pose_align")
        pa_mod.align_poses_umeyama = lambda *a, **kw: None
        pa_mod.batch_align_poses_umeyama = lambda *a, **kw: None
        sys.modules["depth_anything_3.utils.pose_align"] = pa_mod
        sys.path.insert(0, str(Path("third_party/Depth-Anything-3/src").resolve()))
        from depth_anything_3.api import DepthAnything3
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        da3 = DepthAnything3(model_name="da3-giant")
        wt_path = hf_hub_download(repo_id="depth-anything/DA3-GIANT", filename="model.safetensors")
        da3.load_state_dict(load_file(wt_path), strict=False)
        da3 = da3.to(device).eval()

        def infer_fn(ctx_imgs, h, w):
            # Convert (1, V, 3, H, W) [0,1] -> list of numpy uint8 RGB images for official DA3 API
            imgs_np = (ctx_imgs[0].permute(0, 2, 3, 1).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            img_list = [imgs_np[i] for i in range(imgs_np.shape[0])]
            pred = da3.inference(img_list, process_res=max(h, w), infer_gs=True)
            gs = pred.gaussians  # Gaussians dataclass from DA3
            # Extract extrinsics (w2c -> c2w) and intrinsics
            ext = torch.as_tensor(pred.extrinsics, device=device, dtype=torch.float32)  # (V, 3, 4) or (V, 4, 4) w2c
            if ext.shape[-2:] == (3, 4):
                bot = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).view(1, 1, 4).expand(ext.shape[0], 1, 4)
                ext = torch.cat([ext, bot], dim=-2)
            c2w = torch.linalg.inv(ext).unsqueeze(0).clone()  # (1, V, 4, 4)
            intr = torch.as_tensor(pred.intrinsics, device=device, dtype=torch.float32).unsqueeze(0).clone()  # (1, V, 3, 3)
            # Scale intrinsics if DA3 resized internally
            ph, pw = pred.processed_images.shape[1], pred.processed_images.shape[2]
            if (ph, pw) != (h, w):
                intr[..., 0, :] *= float(w) / float(pw)
                intr[..., 1, :] *= float(h) / float(ph)

            xyz = gs.means.to(device).float().clone()
            scales = gs.scales.to(device).float().clamp(min=1e-8, max=50.0).clone()
            rot = gs.rotations.to(device).float().clone()
            # DA3 natively passes gs.rotations directly to gsplat.rasterization (strictly wxyz)
            rot = F.normalize(rot, dim=-1, eps=1e-6)
            opa = gs.opacities.to(device).float().clamp(1e-6, 1.0 - 1e-6).clone()
            if opa.ndim == 2:
                opa = opa.unsqueeze(-1)
            sh = gs.harmonics.to(device).float().clone()
            if sh.ndim == 4 and sh.shape[2] == 3 and sh.shape[3] != 3:
                sh = sh.permute(0, 1, 3, 2).contiguous()
            state = GaussianState(
                xyz=xyz, log_scales=torch.log(scales), rotations=rot,
                opacity_logits=torch.logit(opa), sh_coeffs=sh,
                features=torch.zeros((1, xyz.shape[1], 1), device=device),
            )
            return state, c2w, intr
    elif args.method == "worldmirror":
        wm_repo = str(Path("third_party/HunyuanWorld-Mirror").resolve())
        if wm_repo not in sys.path:
            sys.path.insert(0, wm_repo)
        from src.models.models.worldmirror import WorldMirror
        wm = WorldMirror.from_pretrained("tencent/HunyuanWorld-Mirror").to(device).eval()

        def infer_fn(ctx_imgs, h, w):
            views = {"img": ctx_imgs.float()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = wm(views=views, cond_flags=[0, 0, 0])
            sp = preds["splats"]
            xyz = sp["means"].float().clone()
            scales = sp["scales"].float().clamp(min=1e-8, max=50.0).clone()
            rot = F.normalize(sp["quats"].float().clone(), dim=-1, eps=1e-6)
            opa = sp["opacities"].float().clamp(1e-6, 1.0 - 1e-6).clone()
            if opa.ndim == 2:
                opa = opa.unsqueeze(-1)
            if "sh" in sp and sp["sh"] is not None:
                sh = sp["sh"].float().clone()
                if sh.ndim == 3:
                    sh = sh.unsqueeze(2)
            else:
                # RGB color in [0,1] -> DC SH0 = (rgb - 0.5) / 0.28209479177387814
                rgb = sp["colors"].float().clone()
                sh = ((rgb - 0.5) / 0.28209479177387814).unsqueeze(2)
            c2w = preds["camera_poses"].float().clone()  # (1, V, 4, 4)
            intr = preds["camera_intrs"].float().clone()  # (1, V, 3, 3)
            state = GaussianState(
                xyz=xyz, log_scales=torch.log(scales), rotations=rot,
                opacity_logits=torch.logit(opa), sh_coeffs=sh,
                features=torch.zeros((1, xyz.shape[1], 1), device=device),
            )
            return state, c2w, intr

    out = {"method": args.method, "resolution": [args.height, args.width], "evals": {}}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    for ds_name, ds in (("RE10K-278", re10k_ds), ("ACID-99-ZeroShot", acid_ds)):
        out["evals"][ds_name] = _eval_loop(f"{args.method}_{ds_name}", infer_fn, renderer, ds, device, lpips_fn, run_epa=True)
        args.out_json.write_text(json.dumps(out, indent=2))
    print(f"Saved {args.method} baseline eval to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
