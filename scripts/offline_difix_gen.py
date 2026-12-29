#!/usr/bin/env python3
"""Offline single-step diffusion restoration (Difix3D+) & uncertainty mask generator.

Designed to run offline on idle Ascend 910B NPUs (via torch_npu) or CUDA GPUs
to precompute restored novel-view supervision pairs for PoseFree-TTT-3DGS so
test-time inference requires ZERO diffusion forward passes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def select_device(preferred: str) -> torch.device:
    if preferred == "npu":
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            return torch.device("npu:0")
    if preferred in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda:0")
    if preferred == "auto":
        try:
            import torch_npu  # noqa: F401
            if torch.npu.is_available():
                return torch.device("npu:0")
        except ImportError:
            pass
    return torch.device("cpu")


def build_uncertainty_mask(rendered: np.ndarray, restored: np.ndarray, opacity: np.ndarray | None = None) -> np.ndarray:
    """Compute M_unc in [0, 1] highlighting holes and high-discrepancy artifact regions."""
    diff = np.abs(rendered.astype(np.float32) - restored.astype(np.float32)).mean(axis=-1) / 255.0
    if opacity is not None:
        hole = 1.0 - np.clip(opacity.astype(np.float32) / 255.0, 0.0, 1.0)
        unc = np.clip(0.5 * hole + 0.5 * np.clip(diff * 4.0, 0.0, 1.0), 0.0, 1.0)
    else:
        unc = np.clip(diff * 4.0, 0.0, 1.0)
    return (unc * 255.0).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Difix3D+ pseudo-view & uncertainty generator")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of coarse rendered novel views")
    parser.add_argument("--ref-dir", type=Path, default=None, help="Optional directory of nearest reference views")
    parser.add_argument("--opacity-dir", type=Path, default=None, help="Optional directory of opacity maps")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for restored images & M_unc")
    parser.add_argument("--model-id", type=str, default="nvidia/difix_ref", help="HuggingFace Difix model ID")
    parser.add_argument("--device", choices=["auto", "cuda", "npu", "cpu"], default="auto")
    parser.add_argument("--prompt", type=str, default="remove degradation")
    parser.add_argument("--num-steps", type=int, default=1)
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"[offline_difix_gen] Using device: {device}, model: {args.model_id}")

    from diffusers import AutoPipelineForImage2Image

    dtype = torch.bfloat16 if device.type in ("cuda", "npu") else torch.float32
    pipe = AutoPipelineForImage2Image.from_pretrained(args.model_id, torch_dtype=dtype, trust_remote_code=True)
    pipe = pipe.to(device)

    restored_dir = args.output_dir / "restored"
    mask_dir = args.output_dir / "uncertainty"
    restored_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(list(args.input_dir.glob("*.png")) + list(args.input_dir.glob("*.jpg")))
    print(f"[offline_difix_gen] Found {len(img_paths)} images to process.")

    for p in img_paths:
        out_img_path = restored_dir / f"{p.stem}.png"
        out_mask_path = mask_dir / f"{p.stem}.png"
        if out_img_path.exists() and out_mask_path.exists():
            continue

        img = Image.open(p).convert("RGB")
        kwargs = {
            "prompt": args.prompt,
            "image": img,
            "num_inference_steps": args.num_steps,
            "guidance_scale": 0.0,
        }
        if args.ref_dir is not None and (args.ref_dir / p.name).exists():
            kwargs["ref_image"] = Image.open(args.ref_dir / p.name).convert("RGB")

        with torch.inference_mode():
            res = pipe(**kwargs).images[0]

        res.save(out_img_path)
        op_arr = None
        if args.opacity_dir is not None and (args.opacity_dir / p.name).exists():
            op_arr = np.array(Image.open(args.opacity_dir / p.name).convert("L"))
        unc = build_uncertainty_mask(np.array(img), np.array(res.resize(img.size)), op_arr)
        Image.fromarray(unc).save(out_mask_path)

    print(f"[offline_difix_gen] Done. Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
