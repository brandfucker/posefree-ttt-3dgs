"""Frozen AnySplat pose-free initializer adapter.

Preserves exact native AnySplat conventions discovered in
`third_party/AnySplat/src/model/decoder/decoder_splatting_cuda.py`:
- `gaussians.harmonics` has shape (B, N, 3, K_sh) -> transposed to (B, N, K_sh, 3).
- `pred_context_pose['extrinsic']` is camera-to-world (c2w) of shape (B, V, 4, 4).
- `pred_context_pose['intrinsic']` is normalized (row 0 scaled by W, row 1 by H).
- `gaussians.scales` are positive physical scales -> stored as `log_scales`.
- `gaussians.opacities` are post-sigmoid in (0, 1) -> stored as `opacity_logits`.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.adaptive_gs import GaussianState


def _install_blackwell_shims() -> None:
    """Provide pure-PyTorch 2.x shims for `xformers.ops` and `torch_scatter` if not installed.

    Allows frozen AnySplat to run natively on CUDA 12.8/13.0 Blackwell GPUs (sm_120)
    using PyTorch's built-in Flash SDPA and scatter_reduce without legacy C++ wheels.
    """
    if "xformers" not in sys.modules:
        try:
            import xformers  # noqa: F401
        except ImportError:
            xf = types.ModuleType("xformers")
            xops = types.ModuleType("xformers.ops")
            fmha = types.SimpleNamespace(flash=types.SimpleNamespace(FwOp=None, BwOp=None))

            def memory_efficient_attention(q, k, v, attn_bias=None, p=0.0, scale=None, op=None):
                # xformers uses (B, M, H, K); PyTorch SDPA uses (B, H, M, K)
                q_t = q.transpose(1, 2)
                k_t = k.transpose(1, 2)
                v_t = v.transpose(1, 2)
                out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_bias, dropout_p=p, scale=scale)
                return out.transpose(1, 2)

            xops.memory_efficient_attention = memory_efficient_attention
            xops.fmha = fmha
            xf.ops = xops
            sys.modules["xformers"] = xf
            sys.modules["xformers.ops"] = xops

    if "torch_scatter" not in sys.modules:
        try:
            import torch_scatter  # noqa: F401
        except ImportError:
            ts = types.ModuleType("torch_scatter")

            def _broadcast_index(index: torch.Tensor, src: torch.Tensor, dim: int) -> torch.Tensor:
                dim = dim if dim >= 0 else src.ndim + dim
                if index.ndim == 1:
                    view_shape = [1] * src.ndim
                    view_shape[dim] = index.shape[0]
                    index = index.view(view_shape)
                return index.expand_as(src)

            def scatter_add(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None, dim_size=None):
                dim = dim if dim >= 0 else src.ndim + dim
                idx = _broadcast_index(index.long(), src, dim)
                if out is None:
                    size = list(src.shape)
                    size[dim] = int(dim_size) if dim_size is not None else (int(index.max().item()) + 1 if index.numel() > 0 else 0)
                    out = torch.zeros(size, dtype=src.dtype, device=src.device)
                return out.scatter_add(dim, idx, src)

            def scatter_max(src: torch.Tensor, index: torch.Tensor, dim: int = -1, out=None, dim_size=None):
                dim = dim if dim >= 0 else src.ndim + dim
                idx = _broadcast_index(index.long(), src, dim)
                if out is None:
                    size = list(src.shape)
                    size[dim] = int(dim_size) if dim_size is not None else (int(index.max().item()) + 1 if index.numel() > 0 else 0)
                    out = torch.zeros(size, dtype=src.dtype, device=src.device)
                    res = out.scatter_reduce(dim, idx, src, reduce="amax", include_self=False)
                else:
                    res = out.scatter_reduce(dim, idx, src, reduce="amax", include_self=True)
                # Return dummy argmax tensor matching torch_scatter signature (values, argmax)
                argmax = torch.zeros_like(res, dtype=torch.long)
                return res, argmax

            ts.scatter_add = scatter_add
            ts.scatter_max = scatter_max
            sys.modules["torch_scatter"] = ts


def denormalize_intrinsics(norm_k: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Convert AnySplat normalized intrinsics (B, V, 3, 3) to pixel-space K."""
    pix_k = norm_k.clone()
    pix_k[..., 0, :] = pix_k[..., 0, :] * float(width)
    pix_k[..., 1, :] = pix_k[..., 1, :] * float(height)
    return pix_k


class AnySplatAdapter(nn.Module):
    """Frozen AnySplat wrapper emitting lossless `GaussianState`, `c2w`, and pixel-space `K`."""

    def __init__(
        self,
        anysplat_repo: Path | str,
        model_id: str = "lhjiang/anysplat",
        token_dim: int = 256,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        _install_blackwell_shims()
        repo_path = str(Path(anysplat_repo).resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

        from src.model.model.anysplat import AnySplat

        self.backbone = AnySplat.from_pretrained(model_id)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.token_dim = token_dim
        # Lightweight projection from 14D Gaussian geometry+DC attributes to initial token features
        self.init_feature_proj = nn.Linear(14, token_dim)

        if device is not None:
            self.to(device)

    @torch.no_grad()
    def extract_native(
        self,
        images_01: torch.Tensor,  # (B, V, 3, H, W) in [0, 1]
    ):
        """Run frozen AnySplat inference and return raw (gaussians, pred_context_pose)."""
        self.backbone.eval()
        return self.backbone.inference(images_01)

    @torch.no_grad()
    def extract_native_with_features(
        self,
        images_01: torch.Tensor,  # (B, V, 3, H, W) in [0, 1]
        out_channels: int = 256,
    ):
        """Run frozen AnySplat inference and capture spatially-registered stride-14 aggregator features.

        Returns `(gaussians, pred_context_pose, native_feat_map)` where `native_feat_map`
        has shape `(B, V, out_channels, H // 14, W // 14)` in FP32, deterministically
        channel-group-averaged from `backbone.encoder.aggregator`'s final patch tokens.
        """
        self.backbone.eval()
        b, v, _, h, w = images_01.shape
        hp, wp = h // 14, w // 14
        captured: dict[str, torch.Tensor | int] = {}

        def _hook(_mod, _inp, out):
            toks_list, patch_start_idx = out
            captured["tokens"] = toks_list[-1].detach()
            captured["start_idx"] = int(patch_start_idx)

        handle = self.backbone.encoder.aggregator.register_forward_hook(_hook)
        try:
            gaussians, pred_pose = self.backbone.inference(images_01)
        finally:
            handle.remove()

        toks = captured["tokens"]
        start_idx = int(captured["start_idx"])
        patch_toks = toks[:, :, start_idx:, :].float()  # (B, V, Hp*Wp, C_agg)
        assert patch_toks.shape[2] == hp * wp, (
            f"Spatial token mismatch: expected {hp}*{wp}={hp*wp}, got {patch_toks.shape[2]}"
        )
        c_agg = patch_toks.shape[-1]
        assert c_agg % out_channels == 0, f"Aggregator dim {c_agg} not divisible by {out_channels}"
        group = c_agg // out_channels
        # Deterministic channel-group mean reduction: (B, V, Hp*Wp, out_channels)
        reduced = patch_toks.view(b, v, hp, wp, out_channels, group).mean(dim=-1)
        feat_map = reduced.permute(0, 1, 4, 2, 3).contiguous()  # (B, V, out_channels, Hp, Wp)
        return gaussians, pred_pose, feat_map

    def convert_to_state(
        self,
        gaussians,
        pred_context_pose: dict[str, torch.Tensor],
        height: int,
        width: int,
    ) -> tuple[GaussianState, torch.Tensor, torch.Tensor]:
        """Losslessly convert native AnySplat output to (GaussianState, c2w, pixel_K)."""
        xyz = gaussians.means.detach()                                       # (B, N, 3)
        scales = gaussians.scales.detach().clamp(min=1e-8, max=50.0)         # (B, N, 3)
        log_scales = torch.log(scales)
        # CRITICAL: AnySplat stores quaternions in scipy xyzw order; gsplat expects wxyz!
        rot_xyzw = gaussians.rotations.detach()
        rotations = torch.cat([rot_xyzw[..., 3:4], rot_xyzw[..., 0:3]], dim=-1)  # (B, N, 4) wxyz
        opacities = gaussians.opacities.detach().clamp(1e-6, 1.0 - 1e-6)     # (B, N) or (B, N, 1)
        if opacities.ndim == 2:
            opacities = opacities.unsqueeze(-1)
        opacity_logits = torch.logit(opacities)

        # AnySplat stores harmonics as (B, N, 3, K_sh); gsplat expects (B, N, K_sh, 3)
        sh_coeffs = gaussians.harmonics.detach().permute(0, 1, 3, 2).contiguous()

        c2w = pred_context_pose["extrinsic"].detach()                        # (B, V, 4, 4)
        pixel_k = denormalize_intrinsics(pred_context_pose["intrinsic"].detach(), height, width)

        # Build initial latent token features from Gaussian attributes
        attr = torch.cat([xyz, log_scales, rotations, opacity_logits, sh_coeffs[:, :, 0, :]], dim=-1)
        features = self.init_feature_proj(attr.to(self.init_feature_proj.weight.dtype))

        state = GaussianState(
            xyz=xyz,
            log_scales=log_scales,
            rotations=rotations,
            opacity_logits=opacity_logits,
            sh_coeffs=sh_coeffs,
            features=features,
            source_view_id=None,
        )
        return state, c2w, pixel_k

    def forward(self, images_01: torch.Tensor) -> tuple[GaussianState, torch.Tensor, torch.Tensor]:
        _, _, _, h, w = images_01.shape
        gaussians, pred_context_pose = self.extract_native(images_01)
        return self.convert_to_state(gaussians, pred_context_pose, height=h, width=w)
