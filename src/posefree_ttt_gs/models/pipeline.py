"""End-to-end PoseFree-TTT-3DGS pipeline (audited & hardened).

Key invariants enforced:
1. Explicit state indexing: G_0 is initial (frozen backbone / adapter output);
   post-update states G_1..G_K are explicitly rendered at held-out target views
   AND post-update context views so the final loop G_K is ALWAYS supervised.
2. Explicit geometric coordinates in feedback: Plucker rays (o, d, o x d) +
   normalized pixel coordinates (u, v) are concatenated into the feedback encoder.
3. Source-excluded cross-view feedback breaks the self-render shortcut without
   re-running the backbone encoder V times.
4. Geometry-aware feedback downsampling (`feedback_stride=16` default) keeps
   token counts tractable even at 512x960 multi-view training.
5. Spawn unprojection uses the exact same pose snapshot as the residual cues.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaptive_gs import AdaptivePruneSpawn, GaussianState, SH_C0
from .pose_refiner import PoseResidualRefiner
from .ttt_block import LoopedTTTOptimizer


def compute_camera_rays(
    c2w: torch.Tensor,         # (B, V, 4, 4)
    intrinsics: torch.Tensor,  # (B, V, 3, 3) pixel-space K
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return world ray origins, unit ray directions, and normalized pixel coords (B, V, C, H, W)."""
    b, v = c2w.shape[:2]
    device, dtype = c2w.device, c2w.dtype

    ys = torch.arange(height, device=device, dtype=dtype) + 0.5
    xs = torch.arange(width, device=device, dtype=dtype) + 0.5
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(grid_x)
    pix = torch.stack([grid_x, grid_y, ones], dim=-1)  # (H, W, 3)
    pix = pix.view(1, 1, height * width, 3).expand(b, v, -1, -1)

    uv_norm = torch.stack(
        [grid_x / max(width, 1) * 2.0 - 1.0, grid_y / max(height, 1) * 2.0 - 1.0],
        dim=0,
    ).view(1, 1, 2, height, width).expand(b, v, -1, -1, -1)

    k_inv = torch.linalg.inv(intrinsics.float()).to(dtype)
    cam_dirs = torch.matmul(pix, k_inv.transpose(-1, -2))
    R = c2w[..., :3, :3]
    t = c2w[..., :3, 3]
    world_dirs = F.normalize(torch.matmul(cam_dirs, R.transpose(-1, -2)), dim=-1)
    world_o = t.unsqueeze(2).expand_as(world_dirs)

    ray_o = world_o.view(b, v, height, width, 3).permute(0, 1, 4, 2, 3).contiguous()
    ray_d = world_dirs.view(b, v, height, width, 3).permute(0, 1, 4, 2, 3).contiguous()
    return ray_o, ray_d, uv_norm


def render_gaussians_cpu_test(
    state: GaussianState,
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    height: int,
    width: int,
    exclude_source_view: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable soft-bilinear pinhole renderer ONLY for CPU unit tests.

    WARNING: Never use this fallback for real training or timing benchmarks.
    Always pass `GsplatRenderer()` on CUDA for real 3DGS rasterization.
    Uses continuous bilinear splatting so xyz, opacity, SH color, and camera poses
    all receive smooth nonzero gradients during CPU unit tests.
    """
    b, v = c2w.shape[:2]
    device, dtype = state.xyz.device, state.xyz.dtype
    w2c = torch.linalg.inv(c2w.float()).to(dtype)

    R = w2c[..., :3, :3]
    t = w2c[..., :3, 3]
    pts = state.xyz.unsqueeze(1)  # (B, 1, N, 3)
    cam_pts = torch.matmul(pts, R.transpose(-1, -2)) + t.unsqueeze(2)

    z = cam_pts[..., 2].clamp(min=0.05)
    proj = torch.matmul(cam_pts, intrinsics.transpose(-1, -2))
    u = proj[..., 0] / z
    v_coord = proj[..., 1] / z

    in_bounds = (cam_pts[..., 2] > 0.05) & (u >= 0.0) & (u < width - 1) & (v_coord >= 0.0) & (v_coord < height - 1)
    u_safe = u.clamp(0.0, max(width - 1.001, 0.0))
    v_safe = v_coord.clamp(0.0, max(height - 1.001, 0.0))
    u0 = u_safe.floor().long()
    v0 = v_safe.floor().long()
    du = (u_safe - u0.to(dtype)).unsqueeze(-1)
    dv = (v_safe - v0.to(dtype)).unsqueeze(-1)

    base_w = state.opacities.unsqueeze(1) * in_bounds.unsqueeze(-1).to(dtype)
    if exclude_source_view and state.source_view_id is not None:
        view_ids = torch.arange(v, device=device).view(1, v, 1)
        src_mask = (state.source_view_id.unsqueeze(1) != view_ids).unsqueeze(-1).to(dtype)
        base_w = base_w * src_mask

    rgb_dc = state.rgb_dc.unsqueeze(1)  # (B, 1, N, 3)
    rgb_acc = torch.zeros((b, v, height * width, 3), device=device, dtype=dtype)
    w_acc = torch.zeros((b, v, height * width, 1), device=device, dtype=dtype)

    corners = [
        (u0, v0, (1.0 - du) * (1.0 - dv)),
        ((u0 + 1).clamp(max=width - 1), v0, du * (1.0 - dv)),
        (u0, (v0 + 1).clamp(max=height - 1), (1.0 - du) * dv),
        ((u0 + 1).clamp(max=width - 1), (v0 + 1).clamp(max=height - 1), du * dv),
    ]
    for uc, vc, bilinear_w in corners:
        flat_idx = vc * width + uc
        wc = base_w * bilinear_w
        rgb_acc.scatter_add_(2, flat_idx.unsqueeze(-1).expand(-1, -1, -1, 3), rgb_dc * wc)
        w_acc.scatter_add_(2, flat_idx.unsqueeze(-1), wc)

    # Preserve opacity sensitivity: blend with black background via alpha = 1 - exp(-w_acc)
    alpha = (1.0 - torch.exp(-w_acc)).clamp(0.0, 1.0)
    rgb = (rgb_acc / (w_acc + 1e-4)) * alpha

    rgb = rgb.view(b, v, height, width, 3).permute(0, 1, 4, 2, 3).contiguous()
    alpha = alpha.view(b, v, height, width, 1).permute(0, 1, 4, 2, 3).contiguous()
    return rgb, alpha


@dataclass
class PipelineOutput:
    """Explicitly indexed states and renders: G_0 separate from post-update G_1..G_K."""

    init_state: GaussianState
    init_pose: torch.Tensor
    post_states: list[GaussianState]              # [G_1, ..., G_K]
    post_poses: list[torch.Tensor]                # [P_1, ..., P_K]
    pose_deltas: list[torch.Tensor]               # [dP_1, ..., dP_K]
    post_obs_renders: list[torch.Tensor]          # context renders of [G_1, ..., G_K] at [P_1, ..., P_K]
    post_obs_alphas: list[torch.Tensor]
    post_target_renders: Optional[list[torch.Tensor]]  # held-out target renders of [G_1, ..., G_K]
    post_target_alphas: Optional[list[torch.Tensor]]
    init_target_render: Optional[torch.Tensor]    # held-out target render of G_0 (for parity/loop-0 eval)
    uncertainty_maps: list[torch.Tensor]
    keep_probs: list[torch.Tensor]


class PoseFreeTTTGS(nn.Module):
    """Pose-Free Sparse-View 3DGS with Looped TTT, Pose Refinement & Adaptive Spawn/Prune."""

    def __init__(
        self,
        dim: int = 256,
        ttt_depth: int = 6,
        ttt_heads: int = 8,
        mlp_ratio: float = 2.0,
        num_loops: int = 4,
        subsample_stride: int = 4,
        feedback_stride: int = 16,
        sh_coeffs_count: int = 1,
        spawn_per_loop: int = 128,
        max_gaussians: int = 65536,
        enable_pose_refiner: bool = True,
        enable_adaptive_gs: bool = True,
        write_ttt_memory: bool = True,
        use_source_excluded_feedback: bool = True,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_loops = num_loops
        self.subsample_stride = subsample_stride
        self.feedback_stride = feedback_stride
        self.sh_coeffs_count = sh_coeffs_count
        self.enable_pose_refiner = enable_pose_refiner
        self.enable_adaptive_gs = enable_adaptive_gs
        self.write_ttt_memory = write_ttt_memory
        self.use_source_excluded_feedback = use_source_excluded_feedback

        # Built-in fallback stem (used only when no frozen AnySplat/DA3 init_state is passed)
        self.img_stem = nn.Sequential(
            nn.Conv2d(3, dim // 2, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=3, stride=max(subsample_stride // 2, 1), padding=1),
            nn.GELU(),
        )
        self.init_gs_head = nn.Linear(dim, 15)

        # Per-Gaussian attribute encoder: xyz(3) + log_scale(3) + rot(4) + op_logit(1) + sh_dc(3) = 14
        self.gs_attr_enc = nn.Linear(14, dim)

        # Feedback encoder takes explicit geometric rays + pixel coords!
        # Channels: rgb_res(3) + alpha(1) + unc(1) + ray_o(3) + ray_d(3) + plucker_m(3) + uv(2) = 16
        self.feedback_enc = self._build_feedback_encoder(in_ch=16, dim=dim, stride=feedback_stride)

        self.uncertainty_head = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        self.ttt_optimizer = LoopedTTTOptimizer(
            dim=dim,
            depth=ttt_depth,
            num_heads=ttt_heads,
            mlp_ratio=mlp_ratio,
            use_checkpoint=use_grad_checkpoint,
        )

        # Residual Gaussian attribute head (zero-init for exact k=0 parity when delta=0)
        self.gs_delta_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 14),  # d_xyz(3) + d_log_scale(3) + d_quat(4) + d_op_logit(1) + d_sh_dc(3)
        )
        nn.init.zeros_(self.gs_delta_head[-1].weight)
        nn.init.zeros_(self.gs_delta_head[-1].bias)

        self.pose_refiner = PoseResidualRefiner(dim=dim) if enable_pose_refiner else None
        self.adaptive_gs = (
            AdaptivePruneSpawn(
                dim=dim,
                sh_coeffs_count=sh_coeffs_count,
                spawn_per_loop=spawn_per_loop,
                max_gaussians=max_gaussians,
            )
            if enable_adaptive_gs
            else None
        )

    @staticmethod
    def _build_feedback_encoder(in_ch: int, dim: int, stride: int) -> nn.Sequential:
        """Downsampling conv pyramid matching exact feedback_stride (4, 8, or 16)."""
        layers: list[nn.Module] = []
        cur_ch = in_ch
        rem = max(stride, 1)
        while rem > 1:
            step = 2
            next_ch = dim if rem <= 2 else max(dim // 2, 32)
            layers.append(nn.Conv2d(cur_ch, next_ch, kernel_size=3, stride=step, padding=1))
            layers.append(nn.GELU())
            cur_ch = next_ch
            rem //= 2
        if cur_ch != dim:
            layers.append(nn.Conv2d(cur_ch, dim, kernel_size=1))
        return nn.Sequential(*layers)

    def _build_fallback_initial_state(
        self,
        images: torch.Tensor,
        c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        init_depth: Optional[torch.Tensor] = None,
    ) -> tuple[GaussianState, torch.Tensor]:
        b, v, _, h, w = images.shape
        device, dtype = images.device, images.dtype
        feat_2d = self.img_stem(images.view(b * v, 3, h, w))
        _, d, hs, ws = feat_2d.shape

        tokens = feat_2d.view(b, v, d, hs * ws).permute(0, 1, 3, 2).reshape(b, v * hs * ws, d)
        raw = self.init_gs_head(tokens)

        if init_depth is not None:
            z_s = F.interpolate(init_depth.view(b * v, 1, h, w), size=(hs, ws), mode="bilinear", align_corners=False)
            z_flat = z_s.view(b, v, 1, hs * ws).permute(0, 1, 3, 2).reshape(b, v * hs * ws, 1)
            depth_z = init_depth
        else:
            z_flat = F.softplus(raw[..., 0:1]) + 0.5
            z_grid = z_flat.view(b, v, hs, ws, 1).permute(0, 1, 4, 2, 3).reshape(b * v, 1, hs, ws)
            depth_z = F.interpolate(z_grid, size=(h, w), mode="bilinear", align_corners=False).view(b, v, 1, h, w)

        # Exact camera-z unprojection at subsampled pixel centers
        ys = (torch.arange(hs, device=device, dtype=dtype) + 0.5) * (h / hs)
        xs = (torch.arange(ws, device=device, dtype=dtype) + 0.5) * (w / ws)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        pix = torch.stack([gx, gy, torch.ones_like(gx)], dim=-1).view(1, 1, hs * ws, 3).expand(b, v, -1, -1)
        k_inv = torch.linalg.inv(intrinsics.float()).to(dtype)
        cam_ray = torch.matmul(pix, k_inv.transpose(-1, -2))  # z_cam = 1
        cam_pts = cam_ray * z_flat.view(b, v, hs * ws, 1)

        R = c2w[..., :3, :3]
        t = c2w[..., :3, 3]
        world_pts = (torch.matmul(cam_pts, R.transpose(-1, -2)) + t.unsqueeze(2)).reshape(b, v * hs * ws, 3)

        xyz = world_pts + torch.tanh(raw[..., 1:4]) * 0.1
        log_scales = raw[..., 4:7].clamp(-6.0, 0.0) - 3.0
        eye_q = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=dtype)
        rotations = F.normalize(raw[..., 7:11] + eye_q, dim=-1, eps=1e-6)
        opacity_logits = raw[..., 11:12].clamp(-6.0, 6.0)

        sh_coeffs = torch.zeros((b, v * hs * ws, self.sh_coeffs_count, 3), device=device, dtype=dtype)
        sh_coeffs[:, :, 0, :] = (torch.sigmoid(raw[..., 12:15]) - 0.5) / SH_C0

        src_ids = torch.arange(v, device=device).view(1, v, 1).expand(b, v, hs * ws).reshape(b, v * hs * ws)
        state = GaussianState(
            xyz=xyz,
            log_scales=log_scales,
            rotations=rotations,
            opacity_logits=opacity_logits,
            sh_coeffs=sh_coeffs,
            features=tokens,
            source_view_id=src_ids,
        )
        return state, depth_z

    def forward(
        self,
        images: torch.Tensor,                                   # (B, V, 3, H, W)
        init_c2w: torch.Tensor,                                 # (B, V, 4, 4)
        intrinsics: torch.Tensor,                               # (B, V, 3, 3) pixel-space K
        target_c2w: Optional[torch.Tensor] = None,              # (B, Vt, 4, 4) held-out targets
        target_intrinsics: Optional[torch.Tensor] = None,       # (B, Vt, 3, 3)
        init_state: Optional[GaussianState] = None,             # From frozen AnySplat / DA3 adapter
        init_depth: Optional[torch.Tensor] = None,              # (B, V, 1, H, W) camera-z depth
        renderer: Optional[Callable] = None,
    ) -> PipelineOutput:
        b, v, _, h, w = images.shape
        render_fn = renderer if renderer is not None else render_gaussians_cpu_test

        if init_state is None:
            state, depth_z = self._build_fallback_initial_state(images, init_c2w, intrinsics, init_depth=init_depth)
        else:
            state = init_state
            depth_z = init_depth

        init_state_snap = state
        c2w = init_c2w
        init_pose_snap = c2w

        init_target_render = None
        if target_c2w is not None and target_intrinsics is not None:
            init_target_render, _ = render_fn(state, target_c2w, target_intrinsics, h, w, exclude_source_view=False)

        fast_weights: Optional[list[torch.Tensor]] = None
        post_states: list[GaussianState] = []
        post_poses: list[torch.Tensor] = []
        pose_deltas: list[torch.Tensor] = []
        post_obs_renders: list[torch.Tensor] = []
        post_obs_alphas: list[torch.Tensor] = []
        post_target_renders: Optional[list[torch.Tensor]] = [] if target_c2w is not None else None
        post_target_alphas: Optional[list[torch.Tensor]] = [] if target_c2w is not None else None
        uncertainty_maps: list[torch.Tensor] = []
        keep_probs: list[torch.Tensor] = []

        for _ in range(self.num_loops):
            # Snapshot pose for consistent feedback + spawn geometry
            pose_snap = c2w
            fb_rgb, fb_alpha = render_fn(
                state,
                pose_snap,
                intrinsics,
                h,
                w,
                exclude_source_view=self.use_source_excluded_feedback,
            )
            residual = images - fb_rgb
            unc_in = torch.cat([residual.abs(), fb_alpha], dim=2).view(b * v, 4, h, w)
            uncertainty = torch.sigmoid(self.uncertainty_head(unc_in)).view(b, v, 1, h, w)
            uncertainty_maps.append(uncertainty)

            # Attach explicit Plucker rays (o, d, o x d) and normalized pixel coordinates (u, v)
            ray_o, ray_d, uv_norm = compute_camera_rays(pose_snap, intrinsics, h, w)
            plucker_m = torch.cross(ray_o, ray_d, dim=2)
            fb_in = torch.cat([residual, fb_alpha, uncertainty, ray_o, ray_d, plucker_m, uv_norm], dim=2)
            fb_feat = self.feedback_enc(fb_in.view(b * v, 16, h, w))
            _, d, hs, ws = fb_feat.shape
            view_fb_tokens = fb_feat.view(b, v, d, hs * ws).permute(0, 1, 3, 2).reshape(b, v * hs * ws, d)

            gs_attr = torch.cat(
                [state.xyz, state.log_scales, state.rotations, state.opacity_logits, state.sh_coeffs[:, :, 0, :]],
                dim=-1,
            )
            gs_tokens = state.features + self.gs_attr_enc(gs_attr)

            n_fb = view_fb_tokens.shape[1]
            joint_tokens = torch.cat([view_fb_tokens, gs_tokens], dim=1)
            updated_joint, fast_weights = self.ttt_optimizer(
                joint_tokens,
                fast_weights,
                write_memory=self.write_ttt_memory,
            )

            updated_fb = updated_joint[:, :n_fb, :]
            updated_gs_tokens = updated_joint[:, n_fb:, :]

            # Residual update scaled to physical scene/Gaussian magnitudes (prevents early overshoot)
            delta = self.gs_delta_head(updated_gs_tokens)
            new_sh = state.sh_coeffs.clone()
            new_sh[:, :, 0, :] = new_sh[:, :, 0, :] + torch.tanh(delta[..., 11:14]) * 0.25
            state = GaussianState(
                xyz=state.xyz + torch.tanh(delta[..., 0:3]) * 0.02,
                log_scales=(state.log_scales + torch.tanh(delta[..., 3:6]) * 0.25).clamp(-20.0, 4.0),
                rotations=F.normalize(state.rotations + delta[..., 6:10] * 0.05, dim=-1, eps=1e-6),
                opacity_logits=(state.opacity_logits + torch.tanh(delta[..., 10:11]) * 0.5).clamp(-8.0, 8.0),
                sh_coeffs=new_sh,
                features=updated_gs_tokens,
                keep_prob=state.keep_prob,
                source_view_id=state.source_view_id,
                is_newborn=state.is_newborn,
            )

            # Adaptive Prune + Residual-Driven Spawn using the SAME pose_snap as residual cues
            if self.adaptive_gs is not None and depth_z is not None:
                state, kp = self.adaptive_gs.score_and_compact(state, reserve_slots=0)
                keep_probs.append(kp)
                state = self.adaptive_gs.spawn_from_feedback(
                    state=state,
                    residual_map=residual,
                    opacity_map=fb_alpha,
                    uncertainty_map=uncertainty,
                    c2w_snapshot=pose_snap,
                    intrinsics=intrinsics,
                    depth_z=depth_z,
                    ttt_optimizer=self.ttt_optimizer,
                    fast_weights=fast_weights,
                )

            # Optional SE(3) body-frame pose residual refinement
            if self.pose_refiner is not None:
                pooled_view = updated_fb.view(b, v, hs * ws, d).mean(dim=2)
                c2w, d_pose = self.pose_refiner(pooled_view, pose_snap, anchor_first_view=True)
                pose_deltas.append(d_pose)

            # Render POST-UPDATE state G_{k+1} at updated context poses P_{k+1} AND held-out target poses
            obs_rgb_post, obs_alpha_post = render_fn(state, c2w, intrinsics, h, w, exclude_source_view=False)
            post_obs_renders.append(obs_rgb_post)
            post_obs_alphas.append(obs_alpha_post)

            if target_c2w is not None and target_intrinsics is not None:
                t_rgb, t_alpha = render_fn(state, target_c2w, target_intrinsics, h, w, exclude_source_view=False)
                post_target_renders.append(t_rgb)
                post_target_alphas.append(t_alpha)

            post_states.append(state)
            post_poses.append(c2w)

        return PipelineOutput(
            init_state=init_state_snap,
            init_pose=init_pose_snap,
            post_states=post_states,
            post_poses=post_poses,
            pose_deltas=pose_deltas,
            post_obs_renders=post_obs_renders,
            post_obs_alphas=post_obs_alphas,
            post_target_renders=post_target_renders,
            post_target_alphas=post_target_alphas,
            init_target_render=init_target_render,
            uncertainty_maps=uncertainty_maps,
            keep_probs=keep_probs,
        )
