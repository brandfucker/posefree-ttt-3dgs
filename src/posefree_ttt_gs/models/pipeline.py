"""End-to-end PoseFree-TTT-3DGS pipeline.

Pipeline stages:
1. Pose-free compact initialization (plug-in adapter for AnySplat / DA3 / ReSplat init).
2. K-loop linear-time TTT neural optimization:
   - Render current Gaussians at input views (supports gsplat on CUDA + lightweight
     differentiable projection fallback for CPU tests).
   - Compute photometric residual, accumulated opacity, and uncertainty feedback.
   - Update TTT fast weights and refine Gaussian attributes + SE(3) camera poses.
   - Trigger residual & uncertainty-driven Adaptive Prune + Spawn.
3. Return intermediate Gaussian states G^(0)..G^(K) and refined poses for deep supervision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaptive_gs import AdaptivePruneSpawn, GaussianState
from .pose_refiner import PoseResidualRefiner
from .ttt_block import LoopedTTTOptimizer


def compute_camera_rays(
    c2w: torch.Tensor,         # (B, V, 4, 4)
    intrinsics: torch.Tensor,  # (B, V, 3, 3) normalized or pixel K
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate world-space ray origins and unit ray directions of shape (B, V, 3, H, W)."""
    b, v = c2w.shape[:2]
    device, dtype = c2w.device, c2w.dtype

    ys = torch.arange(height, device=device, dtype=dtype) + 0.5
    xs = torch.arange(width, device=device, dtype=dtype) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)
    ones = torch.ones_like(grid_x)
    pix = torch.stack([grid_x, grid_y, ones], dim=-1)  # (H, W, 3)
    pix = pix.view(1, 1, height * width, 3).expand(b, v, -1, -1)

    k_inv = torch.linalg.inv(intrinsics.float()).to(dtype)  # (B, V, 3, 3)
    cam_dirs = torch.matmul(pix, k_inv.transpose(-1, -2))  # (B, V, HW, 3)
    R = c2w[..., :3, :3]
    t = c2w[..., :3, 3]
    world_dirs = F.normalize(torch.matmul(cam_dirs, R.transpose(-1, -2)), dim=-1)
    world_o = t.unsqueeze(2).expand_as(world_dirs)

    ray_o = world_o.view(b, v, height, width, 3).permute(0, 1, 4, 2, 3).contiguous()
    ray_d = world_dirs.view(b, v, height, width, 3).permute(0, 1, 4, 2, 3).contiguous()
    return ray_o, ray_d


def render_gaussians_fallback(
    state: GaussianState,
    c2w: torch.Tensor,         # (B, V, 4, 4)
    intrinsics: torch.Tensor,  # (B, V, 3, 3)
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lightweight differentiable pinhole splat renderer for CPU/unit tests.

    On CUDA machines with `gsplat` installed, pass a `gsplat` renderer callback
    to `PoseFreeTTTGS.forward(..., renderer=...)` for full 3DGS rasterization.
    """
    b, v = c2w.shape[:2]
    device, dtype = state.xyz.device, state.xyz.dtype
    w2c = torch.linalg.inv(c2w.float()).to(dtype)  # (B, V, 4, 4)

    R = w2c[..., :3, :3]  # (B, V, 3, 3)
    t = w2c[..., :3, 3]   # (B, V, 3)
    pts = state.xyz.unsqueeze(1)  # (B, 1, N, 3)
    cam_pts = torch.matmul(pts, R.transpose(-1, -2)) + t.unsqueeze(2)  # (B, V, N, 3)

    z = cam_pts[..., 2].clamp(min=0.05)
    proj = torch.matmul(cam_pts, intrinsics.transpose(-1, -2))  # (B, V, N, 3)
    u = proj[..., 0] / z
    v_coord = proj[..., 1] / z

    in_bounds = (cam_pts[..., 2] > 0.05) & (u >= 0) & (u < width) & (v_coord >= 0) & (v_coord < height)
    ui = u.long().clamp(0, width - 1)
    vi = v_coord.long().clamp(0, height - 1)
    flat_idx = vi * width + ui  # (B, V, N)

    weights = state.opacities.unsqueeze(1) * in_bounds.unsqueeze(-1).to(dtype)  # (B, V, N, 1)
    cols = state.colors.unsqueeze(1) * weights  # (B, V, N, 3)

    rgb_acc = torch.zeros((b, v, height * width, 3), device=device, dtype=dtype)
    w_acc = torch.zeros((b, v, height * width, 1), device=device, dtype=dtype)

    rgb_acc.scatter_add_(2, flat_idx.unsqueeze(-1).expand(-1, -1, -1, 3), cols)
    w_acc.scatter_add_(2, flat_idx.unsqueeze(-1), weights)

    rgb = (rgb_acc / w_acc.clamp(min=1e-4)).clamp(0.0, 1.0)
    alpha = (1.0 - torch.exp(-w_acc)).clamp(0.0, 1.0)

    rgb = rgb.view(b, v, height, width, 3).permute(0, 1, 4, 2, 3).contiguous()
    alpha = alpha.view(b, v, height, width, 1).permute(0, 1, 4, 2, 3).contiguous()
    return rgb, alpha


@dataclass
class PipelineOutput:
    states: list[GaussianState]
    poses: list[torch.Tensor]
    pose_deltas: list[torch.Tensor]
    rendered_obs: list[torch.Tensor]
    opacity_obs: list[torch.Tensor]
    uncertainty_maps: list[torch.Tensor]
    keep_gates: list[torch.Tensor]


class PoseFreeTTTGS(nn.Module):
    """Pose-Free Sparse-View 3DGS with Looped TTT, Pose Refinement & Adaptive Spawn/Prune."""

    def __init__(
        self,
        dim: int = 256,
        ttt_depth: int = 6,
        ttt_heads: int = 8,
        num_loops: int = 4,
        subsample_stride: int = 4,
        spawn_per_loop: int = 128,
        max_gaussians: int = 65536,
        enable_pose_refiner: bool = True,
        enable_adaptive_gs: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_loops = num_loops
        self.subsample_stride = subsample_stride
        self.enable_pose_refiner = enable_pose_refiner
        self.enable_adaptive_gs = enable_adaptive_gs

        # Lightweight image encoder (can be replaced/augmented by frozen AnySplat/DA3 features)
        self.img_stem = nn.Sequential(
            nn.Conv2d(3, dim // 2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=3, stride=max(subsample_stride // 2, 1), padding=1),
            nn.GELU(),
        )
        # Encodes per-Gaussian attributes (xyz 3 + scale 3 + rot 4 + opacity 1 + color 3 = 14)
        self.gs_attr_enc = nn.Linear(14, dim)
        # Encodes per-view feedback (residual 3 + opacity 1 + uncertainty 1 = 5)
        self.feedback_enc = nn.Sequential(
            nn.Conv2d(5, dim // 2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=3, stride=max(subsample_stride // 2, 1), padding=1),
            nn.GELU(),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # Initial Gaussian head from subsampled image features (used when external backbone init is not provided)
        self.init_gs_head = nn.Linear(dim, 15)  # depth(1) + xyz_off(3) + scale(3) + quat(4) + op(1) + rgb(3)

        self.ttt_optimizer = LoopedTTTOptimizer(dim=dim, depth=ttt_depth, num_heads=ttt_heads)

        # Residual Gaussian attribute head (zero-init for smooth residual updates)
        self.gs_delta_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 14),
        )
        nn.init.zeros_(self.gs_delta_head[-1].weight)
        nn.init.zeros_(self.gs_delta_head[-1].bias)

        self.pose_refiner = PoseResidualRefiner(dim=dim) if enable_pose_refiner else None
        self.adaptive_gs = (
            AdaptivePruneSpawn(dim=dim, spawn_per_loop=spawn_per_loop, max_gaussians=max_gaussians)
            if enable_adaptive_gs
            else None
        )

    def _build_initial_state(
        self,
        images: torch.Tensor,      # (B, V, 3, H, W)
        c2w: torch.Tensor,         # (B, V, 4, 4)
        intrinsics: torch.Tensor,  # (B, V, 3, 3)
        init_depth: Optional[torch.Tensor] = None,  # (B, V, 1, H, W)
    ) -> tuple[GaussianState, torch.Tensor]:
        b, v, _, h, w = images.shape
        feat_2d = self.img_stem(images.view(b * v, 3, h, w))  # (BV, D, Hs, Ws)
        _, d, hs, ws = feat_2d.shape

        ray_o, ray_d = compute_camera_rays(c2w, intrinsics, h, w)
        ray_o_s = F.interpolate(ray_o.view(b * v, 3, h, w), size=(hs, ws), mode="bilinear", align_corners=False)
        ray_d_s = F.normalize(
            F.interpolate(ray_d.view(b * v, 3, h, w), size=(hs, ws), mode="bilinear", align_corners=False),
            dim=1,
        )

        tokens = feat_2d.view(b, v, d, hs * ws).permute(0, 1, 3, 2).reshape(b, v * hs * ws, d)
        raw = self.init_gs_head(tokens)

        if init_depth is not None:
            z_s = F.interpolate(init_depth.view(b * v, 1, h, w), size=(hs, ws), mode="bilinear", align_corners=False)
            z_flat = z_s.view(b, v, 1, hs * ws).permute(0, 1, 3, 2).reshape(b, v * hs * ws, 1)
            depth_map = init_depth
        else:
            z_flat = F.softplus(raw[..., 0:1]) + 0.5
            z_grid = z_flat.view(b, v, hs, ws, 1).permute(0, 1, 4, 2, 3).reshape(b * v, 1, hs, ws)
            depth_map = F.interpolate(z_grid, size=(h, w), mode="bilinear", align_corners=False).view(b, v, 1, h, w)

        o_flat = ray_o_s.view(b, v, 3, hs * ws).permute(0, 1, 3, 2).reshape(b, v * hs * ws, 3)
        d_flat = ray_d_s.view(b, v, 3, hs * ws).permute(0, 1, 3, 2).reshape(b, v * hs * ws, 3)

        xyz = o_flat + d_flat * z_flat + torch.tanh(raw[..., 1:4]) * 0.1
        scales = F.softplus(raw[..., 4:7]) * 0.02 + 1e-4
        rotations = F.normalize(raw[..., 7:11] + torch.tensor([1.0, 0.0, 0.0, 0.0], device=images.device), dim=-1)
        opacities = torch.sigmoid(raw[..., 11:12])
        colors = torch.sigmoid(raw[..., 12:15])

        state = GaussianState(
            xyz=xyz,
            scales=scales,
            rotations=rotations,
            opacities=opacities,
            colors=colors,
            features=tokens,
        )
        return state, depth_map

    def forward(
        self,
        images: torch.Tensor,                              # (B, V, 3, H, W) in [0, 1]
        init_c2w: torch.Tensor,                            # (B, V, 4, 4) from AnySplat / DA3
        intrinsics: torch.Tensor,                          # (B, V, 3, 3)
        init_state: Optional[GaussianState] = None,
        init_depth: Optional[torch.Tensor] = None,
        renderer: Optional[Callable] = None,
    ) -> PipelineOutput:
        b, v, _, h, w = images.shape
        render_fn = renderer if renderer is not None else render_gaussians_fallback

        if init_state is None:
            state, depth_map = self._build_initial_state(images, init_c2w, intrinsics, init_depth=init_depth)
        else:
            state = init_state
            depth_map = (
                init_depth
                if init_depth is not None
                else torch.ones((b, v, 1, h, w), device=images.device, dtype=images.dtype) * 2.0
            )

        c2w = init_c2w
        fast_weights: Optional[list[torch.Tensor]] = None

        states: list[GaussianState] = [state]
        poses: list[torch.Tensor] = [c2w]
        pose_deltas: list[torch.Tensor] = []
        rendered_obs: list[torch.Tensor] = []
        opacity_obs: list[torch.Tensor] = []
        uncertainty_maps: list[torch.Tensor] = []
        keep_gates: list[torch.Tensor] = []

        for _ in range(self.num_loops):
            rgb_hat, alpha_hat = render_fn(state, c2w, intrinsics, h, w)
            residual = images - rgb_hat  # (B, V, 3, H, W)
            unc_in = torch.cat([residual.abs(), alpha_hat], dim=2).view(b * v, 4, h, w)
            uncertainty = torch.sigmoid(self.uncertainty_head(unc_in)).view(b, v, 1, h, w)

            rendered_obs.append(rgb_hat)
            opacity_obs.append(alpha_hat)
            uncertainty_maps.append(uncertainty)

            # Encode view feedback tokens + Gaussian tokens into one TTT sequence
            fb_in = torch.cat([residual, alpha_hat, uncertainty], dim=2).view(b * v, 5, h, w)
            fb_feat = self.feedback_enc(fb_in)  # (BV, D, Hs, Ws)
            _, d, hs, ws = fb_feat.shape
            view_fb_tokens = fb_feat.view(b, v, d, hs * ws).permute(0, 1, 3, 2).reshape(b, v * hs * ws, d)

            gs_attr = torch.cat([state.xyz, state.scales, state.rotations, state.opacities, state.colors], dim=-1)
            gs_tokens = state.features + self.gs_attr_enc(gs_attr)

            n_fb = view_fb_tokens.shape[1]
            joint_tokens = torch.cat([view_fb_tokens, gs_tokens], dim=1)
            updated_joint, fast_weights = self.ttt_optimizer(joint_tokens, fast_weights)

            updated_fb = updated_joint[:, :n_fb, :]
            updated_gs_tokens = updated_joint[:, n_fb:, :]

            # Residual update to existing Gaussians
            delta = self.gs_delta_head(updated_gs_tokens)
            state = GaussianState(
                xyz=state.xyz + torch.tanh(delta[..., 0:3]) * 0.15,
                scales=(state.scales * torch.exp(delta[..., 3:6].clamp(-1.0, 1.0))).clamp(1e-4, 2.0),
                rotations=F.normalize(state.rotations + delta[..., 6:10] * 0.1, dim=-1, eps=1e-6),
                opacities=(state.opacities + torch.tanh(delta[..., 10:11]) * 0.25).clamp(1e-4, 0.9999),
                colors=(state.colors + torch.tanh(delta[..., 11:14]) * 0.25).clamp(0.0, 1.0),
                features=updated_gs_tokens,
            )

            # Optional SE(3) pose residual refinement from pooled per-view feedback tokens
            if self.pose_refiner is not None:
                pooled_view = updated_fb.view(b, v, hs * ws, d).mean(dim=2)
                c2w, d_pose = self.pose_refiner(pooled_view, c2w, anchor_first_view=True)
                pose_deltas.append(d_pose)

            # Optional Adaptive Prune + Residual-Driven Spawn
            if self.adaptive_gs is not None:
                state, gate = self.adaptive_gs.soft_prune(state)
                keep_gates.append(gate)
                ray_o, ray_d = compute_camera_rays(c2w, intrinsics, h, w)
                state = self.adaptive_gs.spawn_from_feedback(
                    state=state,
                    residual_map=residual,
                    opacity_map=alpha_hat,
                    uncertainty_map=uncertainty,
                    ray_origins=ray_o,
                    ray_dirs=ray_d,
                    depth_est=depth_map,
                    ttt_optimizer=self.ttt_optimizer,
                    fast_weights=fast_weights,
                )

            states.append(state)
            poses.append(c2w)

        return PipelineOutput(
            states=states,
            poses=poses,
            pose_deltas=pose_deltas,
            rendered_obs=rendered_obs,
            opacity_obs=opacity_obs,
            uncertainty_maps=uncertainty_maps,
            keep_gates=keep_gates,
        )
