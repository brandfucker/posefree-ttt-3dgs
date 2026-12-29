"""Native gsplat rasterization adapter for PoseFree-TTT-3DGS.

Preserves exact native Gaussian attributes (physical scales, unit wxyz quaternions,
sigmoid opacities, arbitrary SH degree, pixel-space intrinsics K, and world-to-camera
viewmats). Processes one scene per call to cleanly handle variable Gaussian counts
and optional source-excluded per-view masks.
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Render RGB (B, V, 3, H, W) and alpha (B, V, 1, H, W) via gsplat."""
        from gsplat import rasterization

        b, v = c2w.shape[:2]
        w2c = torch.linalg.inv(c2w.float())  # (B, V, 4, 4)
        sh_deg = state.sh_degree

        rgbs_b = []
        alphas_b = []
        for bi in range(b):
            means = state.xyz[bi].float()
            quats = state.rotations[bi].float()
            scales = state.scales[bi].float()
            opacities = state.opacities[bi].squeeze(-1).float()
            colors = state.sh_coeffs[bi].float()  # (N, K_sh, 3)

            if exclude_source_view and state.source_view_id is not None:
                # Source-excluded cross-view feedback: suppress splats supported ONLY by view vi
                src_ids = state.source_view_id[bi]
                v_rgbs = []
                v_alphas = []
                for vi in range(v):
                    keep_mask = src_ids != vi
                    if keep_mask.sum() == 0:
                        keep_mask = torch.ones_like(keep_mask)
                    render_colors, render_alphas, _ = rasterization(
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
                        near_plane=self.near_plane,
                        far_plane=self.far_plane,
                        radius_clip=self.radius_clip,
                        packed=self.packed,
                        rasterize_mode=self.rasterize_mode,
                        backgrounds=self.backgrounds,
                    )
                    # Channel-last (1, H, W, 3/1) -> channel-first (1, 3/1, H, W)
                    v_rgbs.append(render_colors.permute(0, 3, 1, 2))
                    v_alphas.append(render_alphas.permute(0, 3, 1, 2))
                rgbs_b.append(torch.cat(v_rgbs, dim=0))
                alphas_b.append(torch.cat(v_alphas, dim=0))
            else:
                bg = self.backgrounds
                if bg is not None and bg.shape[0] == 1 and v > 1:
                    bg = bg.expand(v, -1)
                render_colors, render_alphas, _ = rasterization(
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
                    near_plane=self.near_plane,
                    far_plane=self.far_plane,
                    radius_clip=self.radius_clip,
                    packed=self.packed,
                    rasterize_mode=self.rasterize_mode,
                    backgrounds=bg,
                )
                rgbs_b.append(render_colors.permute(0, 3, 1, 2))
                alphas_b.append(render_alphas.permute(0, 3, 1, 2))

        rgb = torch.stack(rgbs_b, dim=0).clamp(0.0, 1.0).to(state.xyz.dtype)
        alpha = torch.stack(alphas_b, dim=0).clamp(0.0, 1.0).to(state.xyz.dtype)
        return rgb, alpha
