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
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from ..models.adaptive_gs import GaussianState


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

    def convert_to_state(
        self,
        gaussians,
        pred_context_pose: dict[str, torch.Tensor],
        height: int,
        width: int,
    ) -> tuple[GaussianState, torch.Tensor, torch.Tensor]:
        """Losslessly convert native AnySplat output to (GaussianState, c2w, pixel_K)."""
        xyz = gaussians.means.detach()                                       # (B, N, 3)
        scales = gaussians.scales.detach().clamp(min=1e-6, max=50.0)         # (B, N, 3)
        log_scales = torch.log(scales)
        rotations = gaussians.rotations.detach()                             # (B, N, 4)
        opacities = gaussians.opacities.detach().clamp(1e-5, 1.0 - 1e-5)     # (B, N) or (B, N, 1)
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
