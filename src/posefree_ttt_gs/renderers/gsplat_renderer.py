"""Native gsplat rasterization adapter for PoseFree-TTT-3DGS.

Preserves exact native Gaussian attributes (physical scales, unit wxyz quaternions,
sigmoid opacities, arbitrary SH degree, pixel-space intrinsics K, and world-to-camera
viewmats). Supports `return_depth=True` via `render_mode="RGB+ED"` (expected camera-z
depth) for depth-checked 3D->2D Gaussian feedback projection.
"""

from __future__ import annotations

from typing import Optional

import torch

from ..models.adaptive_gs import GaussianState


class GsplatRenderer:
    """Wrapper around `gsplat.rasterization` matching PoseFreeTTTGS's renderer contract."""

    def __init__(
        self,
        near_plane: float = 1e-10,
        far_plane: float = 1e4,
        radius_clip: float = 0.1,
        packed: bool = False,
        rasterize_mode: str = "classic",
        backgrounds: Optional[torch.Tensor] = None,
    ) -> None:
        self.near_plane = near_plane
        self.far_plane = far_plane
        self.radius_clip = radius_clip
        self.packed = packed
        self.rasterize_mode = rasterize_mode
        self.backgrounds = backgrounds

    def __call__(
        self,
        state: GaussianState,
        c2w: torch.Tensor,         # (B, V, 4, 4)
        intrinsics: torch.Tensor,  # (B, V, 3, 3) pixel-space K
        height: int,
        width: int,
        exclude_source_view: bool = False,
        return_depth: bool = False,
    ):
        """Render RGB (B, V, 3, H, W), alpha (B, V, 1, H, W), and optionally expected camera-z depth."""
        from gsplat import rasterization

        b, v = c2w.shape[:2]
        w2c = torch.linalg.inv(c2w.float())  # (B, V, 4, 4)
        sh_deg = state.sh_degree
        mode = "RGB+ED" if return_depth else "RGB"

        rgbs_b = []
        alphas_b = []
        depths_b = []

        for bi in range(b):
            means = state.xyz[bi].float()
            quats = state.rotations[bi].float()
            scales = state.scales[bi].float()
            opacities = state.opacities[bi].squeeze(-1).float()
            colors = state.sh_coeffs[bi].float()  # (N, K_sh, 3)

            if exclude_source_view and state.source_view_id is not None:
                src_ids = state.source_view_id[bi]
                v_rgbs, v_alphas, v_depths = [], [], []
                for vi in range(v):
                    keep_mask = src_ids != vi
                    if keep_mask.sum() == 0:
                        keep_mask = torch.ones_like(keep_mask)
                    bg = self.backgrounds
                    if bg is not None and return_depth and bg.shape[-1] == 3:
                        bg = torch.cat([bg, torch.zeros_like(bg[..., :1])], dim=-1)
                    render_out, render_alphas, _ = rasterization(
                        means=means[keep_mask],
                        quats=quats[keep_mask],
                        scales=scales[keep_mask],
                        opacities=opacities[keep_mask],
                        colors=colors[keep_mask],
                        viewmats=w2c[bi, vi : vi + 1],
                        Ks=intrinsics[bi, vi : vi + 1].float(),
                        width=width,
                        height=height,
                        sh_degree=sh_deg,
                        render_mode=mode,
                        near_plane=self.near_plane,
                        far_plane=self.far_plane,
                        radius_clip=self.radius_clip,
                        packed=self.packed,
                        rasterize_mode=self.rasterize_mode,
                        backgrounds=bg,
                    )
                    if return_depth:
                        v_rgbs.append(render_out[..., :3].permute(0, 3, 1, 2))
                        v_depths.append(render_out[..., 3:4].permute(0, 3, 1, 2))
                    else:
                        v_rgbs.append(render_out.permute(0, 3, 1, 2))
                    v_alphas.append(render_alphas.permute(0, 3, 1, 2))
                rgbs_b.append(torch.cat(v_rgbs, dim=0))
                alphas_b.append(torch.cat(v_alphas, dim=0))
                if return_depth:
                    depths_b.append(torch.cat(v_depths, dim=0))
            else:
                bg = self.backgrounds
                if bg is not None:
                    if return_depth and bg.shape[-1] == 3:
                        bg = torch.cat([bg, torch.zeros_like(bg[..., :1])], dim=-1)
                    if bg.shape[0] == 1 and v > 1:
                        bg = bg.expand(v, -1)
                render_out, render_alphas, _ = rasterization(
                    means=means,
                    quats=quats,
                    scales=scales,
                    opacities=opacities,
                    colors=colors,
                    viewmats=w2c[bi],
                    Ks=intrinsics[bi].float(),
                    width=width,
                    height=height,
                    sh_degree=sh_deg,
                    render_mode=mode,
                    near_plane=self.near_plane,
                    far_plane=self.far_plane,
                    radius_clip=self.radius_clip,
                    packed=self.packed,
                    rasterize_mode=self.rasterize_mode,
                    backgrounds=bg,
                )
                if return_depth:
                    rgbs_b.append(render_out[..., :3].permute(0, 3, 1, 2))
                    depths_b.append(render_out[..., 3:4].permute(0, 3, 1, 2))
                else:
                    rgbs_b.append(render_out.permute(0, 3, 1, 2))
                alphas_b.append(render_alphas.permute(0, 3, 1, 2))

        rgb = torch.stack(rgbs_b, dim=0).clamp(0.0, 1.0).to(state.xyz.dtype)
        alpha = torch.stack(alphas_b, dim=0).clamp(0.0, 1.0).to(state.xyz.dtype)
        if return_depth:
            depth = torch.stack(depths_b, dim=0).to(state.xyz.dtype)
            return rgb, alpha, depth
        return rgb, alpha
