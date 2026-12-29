"""PoseFree-TTT-3DGS v2: Direct Depth-Checked 3D->2D Residual Routing + 8^3 Spatial-Grid TTT
+ Equal-Count 1-for-1 Replacement.

Addresses every v1 bottleneck uncovered by our 500-step 4-arm proxy ablation:
1. Direct per-Gaussian 3D->2D projection (`F.grid_sample`, align_corners=False) with
   behind-camera, out-of-frame, and camera-z surface-depth occlusion rejection.
2. Chunked streaming (1 view x 32,768 Gaussians) with gradient checkpointing to stay
   comfortably under 55 GB peak VRAM during 6-loop training.
3. Spatially-localized 8^3 = 512-cell TTT memory (4 heads x 16 width, 2 layers, ~4 MiB FP32)
   written exclusively by pooled per-view cell observations (zero 0.46% Gaussian dilution).
4. Equal-count 1-for-1 replacement (up to 4,096 splats at loops 2 & 4) with 2D spatial NMS
   and observed-color DC initialization (zero capacity confound vs `fixed_count`).
5. Built-in `shuffle_projection` control arm permuting valid sampled features within each
   view and depth bin to directly falsify/confirm 3D->2D correspondence routing.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .adaptive_gs import AdaptivePruneSpawn, GaussianState
from .pipeline import PipelineOutput, compute_camera_rays, render_gaussians_cpu_test
from .pose_refiner import PoseResidualRefiner
from .ttt_block import SpatialGridTTTOptimizer


def _render_with_optional_depth(
    render_fn: Callable,
    state: GaussianState,
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    height: int,
    width: int,
    exclude_source_view: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Call renderer with `return_depth=True` when supported (GsplatRenderer), else fallback."""
    try:
        res = render_fn(
            state,
            c2w,
            intrinsics,
            height,
            width,
            exclude_source_view=exclude_source_view,
            return_depth=True,
        )
        if len(res) == 3:
            return res[0], res[1], res[2]
        return res[0], res[1], None
    except TypeError:
        rgb, alpha = render_fn(state, c2w, intrinsics, height, width, exclude_source_view=exclude_source_view)
        return rgb, alpha, None


class PoseFreeTTTGSv2(nn.Module):
    """v2 Refiner: Direct depth-checked context projection + 8^3 Spatial-Grid TTT + 1-for-1 Replace."""

    def __init__(
        self,
        dim: int = 64,
        ttt_depth: int = 2,
        ttt_heads: int = 4,
        grid_res: int = 8,
        num_loops: int = 6,
        sh_coeffs_count: int = 1,
        replace_loops: tuple[int, ...] = (2, 4),
        max_replace_per_round: int = 4096,
        depth_rel_tol: float = 0.15,
        chunk_size: int = 32768,
        enable_pose_refiner: bool = True,
        enable_adaptive_gs: bool = True,
        write_ttt_memory: bool = True,
        shuffle_projection: bool = False,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.grid_res = grid_res
        self.num_cells = grid_res ** 3
        self.num_loops = num_loops
        self.sh_coeffs_count = sh_coeffs_count
        self.replace_loops = set(replace_loops)
        self.max_replace_per_round = max_replace_per_round
        self.depth_rel_tol = depth_rel_tol
        self.chunk_size = chunk_size
        self.enable_pose_refiner = enable_pose_refiner
        self.enable_adaptive_gs = enable_adaptive_gs
        self.write_ttt_memory = write_ttt_memory
        self.shuffle_projection = shuffle_projection
        self.use_grad_checkpoint = use_grad_checkpoint

        # Stride-4, 12-channel learned image+residual feature map (keeps gradients flowing into image encoder)
        # Input: context RGB (3) + signed residual (3) + alpha (1) = 7 channels
        self.img_feat_enc = nn.Sequential(
            nn.Conv2d(7, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 12, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

        # Per-Gaussian projected sample dim = 3 (signed rgb res) + 1 (alpha) + 12 (learned feat) = 16
        self.sample_dim = 16
        # Aggregated direct obs per Gaussian = mean(16) + var(16) + valid_frac(1) + zero_support(1) = 34
        self.direct_obs_dim = 34

        # Spatial-grid TTT encoders (keys: view_dir 3 + cell_center 3 = 6; values: pooled obs 16 + count 1 = 17)
        self.cell_key_enc = nn.Sequential(nn.Linear(6, dim), nn.GELU(), nn.Linear(dim, dim))
        self.cell_val_enc = nn.Sequential(nn.Linear(17, dim), nn.GELU(), nn.Linear(dim, dim))
        self.grid_ttt = SpatialGridTTTOptimizer(
            dim=dim,
            depth=ttt_depth,
            num_heads=ttt_heads,
            grid_res=grid_res,
            beta=0.5,
            mlp_ratio=2.0,
        )

        # Query encoder for Gaussians reading their cell memory:
        # gs_attr(14) + local_cell_xyz(3) + direct_obs(34) = 51 -> dim
        self.gs_query_enc = nn.Sequential(
            nn.LayerNorm(14 + 3 + self.direct_obs_dim),
            nn.Linear(14 + 3 + self.direct_obs_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # Per-Gaussian recurrent fusion & delta head:
        # [recurrent_feat(dim) + ttt_mem(dim) + direct_obs(34)] -> delta(14) + next_feat(dim)
        in_fuse = dim * 2 + self.direct_obs_dim
        self.gs_fuse = nn.Sequential(
            nn.LayerNorm(in_fuse),
            nn.Linear(in_fuse, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.gs_delta_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 14),
        )
        nn.init.zeros_(self.gs_delta_head[-1].weight)
        nn.init.zeros_(self.gs_delta_head[-1].bias)

        # Uncertainty head for candidate nomination
        self.uncertainty_head = nn.Sequential(
            nn.Conv2d(4, 24, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 1, kernel_size=1),
        )

        # Pose refiner takes pooled cell-level residual features per view
        self.pose_pool_proj = nn.Linear(17, dim)
        self.pose_refiner = PoseResidualRefiner(dim=dim) if enable_pose_refiner else None

        # Adaptive 1-for-1 replacer
        self.adaptive_gs = (
            AdaptivePruneSpawn(
                dim=dim,
                sh_coeffs_count=sh_coeffs_count,
                spawn_per_loop=max_replace_per_round,
            )
            if enable_adaptive_gs
            else None
        )

        # Precompute normalized cell centers in [-1, 1]^3 for 8^3 grid
        coords = (torch.arange(grid_res, dtype=torch.float32) + 0.5) / grid_res * 2.0 - 1.0
        gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
        self.register_buffer("cell_centers", torch.stack([gx, gy, gz], dim=-1).reshape(self.num_cells, 3))

    @staticmethod
    def _compute_scene_bounds(xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Robust quantile-based scene bounds (B, 1, 3) from initial G_0 positions."""
        with torch.no_grad():
            b = xyz.shape[0]
            mins, scales = [], []
            for bi in range(b):
                pts = xyz[bi].float()
                if pts.shape[0] > 65536:
                    stride = max(1, pts.shape[0] // 65536)
                    pts = pts[::stride]
                q_lo = torch.quantile(pts, 0.02, dim=0)
                q_hi = torch.quantile(pts, 0.98, dim=0)
                span = (q_hi - q_lo).clamp(min=0.1)
                mins.append(q_lo - 0.05 * span)
                scales.append(span * 1.1)
            return (
                torch.stack(mins, dim=0).unsqueeze(1).to(xyz.dtype),
                torch.stack(scales, dim=0).unsqueeze(1).to(xyz.dtype),
            )

    def _assign_cells(
        self,
        xyz: torch.Tensor,
        scene_min: torch.Tensor,
        scene_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return integer cell_idx (B, N) in [0, C-1] and local cell offset (B, N, 3) in [-1, 1]."""
        norm = ((xyz - scene_min) / scene_scale.clamp(min=1e-4)).clamp(0.0, 0.9999)
        scaled = norm * self.grid_res
        g_idx = scaled.long().clamp(0, self.grid_res - 1)
        local = (scaled - g_idx.to(xyz.dtype)) * 2.0 - 1.0  # [-1, 1] inside cell
        cell_idx = g_idx[..., 0] * (self.grid_res * self.grid_res) + g_idx[..., 1] * self.grid_res + g_idx[..., 2]
        return cell_idx, local

    def _project_and_aggregate(
        self,
        xyz: torch.Tensor,            # (B, N, 3) detached
        c2w: torch.Tensor,            # (B, V, 4, 4) detached
        intrinsics: torch.Tensor,     # (B, V, 3, 3) pixel-space K
        residual: torch.Tensor,       # (B, V, 3, H, W) detached
        alpha: torch.Tensor,          # (B, V, 1, H, W) detached
        depth_z: Optional[torch.Tensor],  # (B, V, 1, H, W) detached camera-z surface depth
        feat_s4: torch.Tensor,        # (B, V, 12, H/4, W/4) WITH gradients!
        cell_idx: torch.Tensor,       # (B, N) int64
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stream one view & 32,768 Gaussians at a time to aggregate direct per-Gaussian
        observations AND per-view cell-pooled observations for SpatialGridTTT."""
        b, v, _, h, w = residual.shape
        n = xyz.shape[1]
        device = xyz.device
        dtype = feat_s4.dtype

        w2c = torch.linalg.inv(c2w.float())  # (B, V, 4, 4)
        cam_centers = c2w.float()[..., :3, 3]  # (B, V, 3)

        # Accumulators for direct per-Gaussian stats (FP32 for numerical stability)
        sum_x = torch.zeros((b, n, self.sample_dim), device=device, dtype=torch.float32)
        sum_x2 = torch.zeros((b, n, self.sample_dim), device=device, dtype=torch.float32)
        sum_w = torch.zeros((b, n, 1), device=device, dtype=torch.float32)
        valid_cnt = torch.zeros((b, n, 1), device=device, dtype=torch.float32)

        # Per-view spatial cell accumulators for SpatialGridTTT
        cell_sum = torch.zeros((b, v, self.num_cells, self.sample_dim), device=device, dtype=torch.float32)
        cell_cnt = torch.zeros((b, v, self.num_cells, 1), device=device, dtype=torch.float32)
        cell_vdir = torch.zeros((b, v, self.num_cells, 3), device=device, dtype=torch.float32)

        full_map = torch.cat([residual.detach(), alpha.detach()], dim=2)  # (B, V, 4, H, W)

        for vi in range(v):
            R_v = w2c[:, vi, :3, :3]  # (B, 3, 3)
            t_v = w2c[:, vi, :3, 3]   # (B, 3)
            K_v = intrinsics[:, vi].float()  # (B, 3, 3)
            cam_o_v = cam_centers[:, vi]     # (B, 3)

            fmap_full_v = full_map[:, vi].float()    # (B, 4, H, W)
            fmap_s4_v = feat_s4[:, vi].float()       # (B, 12, H/4, W/4) - keeps grad!
            dmap_v = None if depth_z is None else depth_z[:, vi].detach().float()  # (B, 1, H, W)

            for start in range(0, n, self.chunk_size):
                end = min(start + self.chunk_size, n)
                pts = xyz[:, start:end, :].detach().float()  # (B, M, 3)
                cidx = cell_idx[:, start:end]                # (B, M)

                # Camera-space coordinates
                cam_pts = torch.matmul(pts, R_v.transpose(-1, -2)) + t_v.unsqueeze(1)  # (B, M, 3)
                z_g = cam_pts[..., 2]  # (B, M)
                proj = torch.matmul(cam_pts, K_v.transpose(-1, -2))
                u = proj[..., 0] / z_g.clamp(min=1e-4)
                v_pix = proj[..., 1] / z_g.clamp(min=1e-4)

                # Pixel-center convention i+0.5 with align_corners=False: gx = 2*u/W - 1
                gx = 2.0 * u / float(w) - 1.0
                gy = 2.0 * v_pix / float(h) - 1.0
                in_frame = (z_g > 0.05) & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)

                grid = torch.stack([gx.clamp(-1.5, 1.5), gy.clamp(-1.5, 1.5)], dim=-1).unsqueeze(2)  # (B, M, 1, 2)

                # Sample full-res residual + alpha (detached) and stride-4 learned features (grad-enabled)
                samp_full = F.grid_sample(fmap_full_v, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).transpose(1, 2)  # (B, M, 4)
                samp_feat = F.grid_sample(fmap_s4_v, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).transpose(1, 2)    # (B, M, 12)

                # Depth consistency check against rendered camera-z surface depth
                if dmap_v is not None:
                    z_surf = F.grid_sample(dmap_v, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).squeeze(1)  # (B, M)
                    has_surf = z_surf > 0.05
                    rel_err = (z_g - z_surf).abs() / z_surf.clamp(min=0.1)
                    depth_ok = (~has_surf) | (rel_err <= self.depth_rel_tol)
                else:
                    depth_ok = torch.ones_like(in_frame)

                valid = in_frame & depth_ok  # (B, M)
                w_m = valid.float().unsqueeze(-1)  # (B, M, 1)

                samp = torch.cat([samp_full, samp_feat], dim=-1)  # (B, M, 16)

                # Shuffled-projection control arm: permute valid samples within each view & depth bin
                if self.shuffle_projection:
                    samp = samp.clone()
                    for bi in range(b):
                        v_idx = torch.nonzero(valid[bi], as_tuple=False).squeeze(-1)
                        if v_idx.numel() > 4:
                            # 4 coarse depth bins to preserve depth marginals while breaking 2D correspondence
                            z_valid = z_g[bi, v_idx]
                            q_edges = torch.quantile(z_valid, torch.tensor([0.25, 0.5, 0.75], device=device))
                            bins = torch.bucketize(z_valid, q_edges)
                            for b_id in range(4):
                                in_bin = v_idx[bins == b_id]
                                if in_bin.numel() > 1:
                                    perm = in_bin[torch.randperm(in_bin.numel(), device=device)]
                                    samp[bi, in_bin] = samp[bi, perm]

                samp_masked = samp * w_m
                sum_x[:, start:end, :] = sum_x[:, start:end, :] + samp_masked
                sum_x2[:, start:end, :] = sum_x2[:, start:end, :] + (samp_masked * samp_masked)
                sum_w[:, start:end, :] = sum_w[:, start:end, :] + w_m
                valid_cnt[:, start:end, :] = valid_cnt[:, start:end, :] + w_m

                # Scatter-add into per-view spatial cells
                vdir = F.normalize(pts - cam_o_v.unsqueeze(1), dim=-1, eps=1e-6) * w_m  # (B, M, 3)
                cell_sum[:, vi].scatter_add_(1, cidx.unsqueeze(-1).expand(-1, -1, self.sample_dim), samp_masked)
                cell_cnt[:, vi].scatter_add_(1, cidx.unsqueeze(-1), w_m)
                cell_vdir[:, vi].scatter_add_(1, cidx.unsqueeze(-1).expand(-1, -1, 3), vdir)

        # Direct per-Gaussian aggregated statistics
        has_sup = (sum_w > 0.5).float()
        denom = sum_w.clamp(min=1.0)
        mean_x = (sum_x / denom) * has_sup
        var_x = ((sum_x2 / denom) - mean_x * mean_x).clamp(min=0.0) * has_sup
        valid_frac = valid_cnt / float(max(v, 1))
        zero_sup = 1.0 - has_sup
        direct_obs = torch.cat([mean_x, var_x, valid_frac, zero_sup], dim=-1).to(dtype)  # (B, N, 34)

        # Per-view spatial cell observations
        cell_valid = (cell_cnt > 0.5).float()  # (B, V, C, 1)
        cell_mean = (cell_sum / cell_cnt.clamp(min=1.0)) * cell_valid  # (B, V, C, 16)
        cell_log_cnt = torch.log1p(cell_cnt) * 0.1 * cell_valid        # (B, V, C, 1)
        cell_obs = torch.cat([cell_mean, cell_log_cnt], dim=-1).to(dtype)  # (B, V, C, 17)
        cell_dir = F.normalize(cell_vdir / cell_cnt.clamp(min=1.0), dim=-1, eps=1e-6) * cell_valid  # (B, V, C, 3)

        return direct_obs, valid_cnt.to(dtype), cell_obs, cell_dir.to(dtype), cell_valid.to(dtype)

    def forward(
        self,
        images: torch.Tensor,                                   # (B, V, 3, H, W)
        init_c2w: torch.Tensor,                                 # (B, V, 4, 4)
        intrinsics: torch.Tensor,                               # (B, V, 3, 3) pixel-space K
        target_c2w: Optional[torch.Tensor] = None,              # (B, Vt, 4, 4)
        target_intrinsics: Optional[torch.Tensor] = None,       # (B, Vt, 3, 3)
        init_state: Optional[GaussianState] = None,             # From frozen AnySplat adapter
        init_depth: Optional[torch.Tensor] = None,              # (B, V, 1, H, W) camera-z depth
        renderer: Optional[Callable] = None,
    ) -> PipelineOutput:
        assert init_state is not None, "PoseFreeTTTGSv2 requires an initial GaussianState (e.g. from AnySplatAdapter)."
        b, v, _, h, w = images.shape
        render_fn = renderer if renderer is not None else render_gaussians_cpu_test

        state = init_state
        c2w = init_c2w
        init_state_snap = state
        init_pose_snap = c2w

        scene_min, scene_scale = self._compute_scene_bounds(state.xyz)
        cell_centers = self.cell_centers.to(device=images.device, dtype=images.dtype).view(1, 1, self.num_cells, 3).expand(b, v, -1, -1)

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
        replaced_counts: list[int] = []

        for loop_idx in range(1, self.num_loops + 1):
            pose_snap = c2w
            # Detached feedback render with exact camera-z surface depth
            with torch.no_grad():
                fb_rgb, fb_alpha, fb_depth = _render_with_optional_depth(
                    render_fn, state, pose_snap, intrinsics, h, w, exclude_source_view=False
                )
            if fb_depth is None:
                fb_depth = init_depth

            residual = (images - fb_rgb).detach()
            fb_alpha_d = fb_alpha.detach()

            # Learned stride-4 image+residual feature map (retains grad!)
            enc_in = torch.cat([images, residual, fb_alpha_d], dim=2).view(b * v, 7, h, w)
            feat_s4 = self.img_feat_enc(enc_in)
            _, c_f, hs, ws = feat_s4.shape
            feat_s4 = feat_s4.view(b, v, c_f, hs, ws)

            unc_in = torch.cat([residual.abs(), fb_alpha_d], dim=2).view(b * v, 4, h, w)
            uncertainty = torch.sigmoid(self.uncertainty_head(unc_in)).view(b, v, 1, h, w)
            uncertainty_maps.append(uncertainty)

            # Assign Gaussians to 8^3 spatial cells
            cell_idx, local_xyz = self._assign_cells(state.xyz.detach(), scene_min, scene_scale)

            # Direct depth-checked 3D->2D projection & cell pooling (checkpointed to bound VRAM)
            # Pass all loop tensors explicitly as args (never capture loop vars in a lambda!)
            if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                direct_obs, valid_cnt, cell_obs, cell_dir, cell_valid = checkpoint(
                    self._project_and_aggregate,
                    state.xyz.detach(),
                    pose_snap.detach(),
                    intrinsics,
                    residual,
                    fb_alpha_d,
                    fb_depth,
                    feat_s4,
                    cell_idx,
                    use_reentrant=False,
                )
            else:
                direct_obs, valid_cnt, cell_obs, cell_dir, cell_valid = self._project_and_aggregate(
                    state.xyz, pose_snap, intrinsics, residual, fb_alpha_d, fb_depth, feat_s4, cell_idx
                )

            # Write ONLY pure per-view cell observations into 8^3 Spatial-Grid TTT memory
            cell_k_in = self.cell_key_enc(torch.cat([cell_dir, cell_centers], dim=-1))
            cell_v_in = self.cell_val_enc(cell_obs)
            fast_weights = self.grid_ttt.write(
                cell_k_in,
                cell_v_in,
                cell_valid,
                fast_weights=fast_weights,
                write_memory=self.write_ttt_memory,
            )

            # Query per-cell fast weights for all Gaussians (chunked)
            gs_attr = torch.cat(
                [state.xyz, state.log_scales, state.rotations, state.opacity_logits, state.sh_coeffs[:, :, 0, :]],
                dim=-1,
            )
            q_in = self.gs_query_enc(torch.cat([gs_attr, local_xyz, direct_obs], dim=-1))
            if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                ttt_read = checkpoint(
                    self.grid_ttt.read,
                    q_in,
                    cell_idx,
                    fast_weights,
                    self.chunk_size,
                    use_reentrant=False,
                )
            else:
                ttt_read = self.grid_ttt.read(q_in, cell_idx, fast_weights, chunk_size=self.chunk_size)

            # Fuse recurrent Gaussian feature + cell TTT readout + direct local observation
            next_feat = state.features + self.gs_fuse(torch.cat([state.features, ttt_read, direct_obs], dim=-1))
            delta = self.gs_delta_head(next_feat)

            # Preserve native higher-order SH; update DC + geometry in unconstrained spaces
            new_sh = state.sh_coeffs.clone()
            new_sh[:, :, 0, :] = new_sh[:, :, 0, :] + torch.tanh(delta[..., 11:14]) * 0.25
            state = GaussianState(
                xyz=state.xyz + torch.tanh(delta[..., 0:3]) * 0.02,
                log_scales=(state.log_scales + torch.tanh(delta[..., 3:6]) * 0.25).clamp(-20.0, 4.0),
                rotations=F.normalize(state.rotations + delta[..., 6:10] * 0.05, dim=-1, eps=1e-6),
                opacity_logits=(state.opacity_logits + torch.tanh(delta[..., 10:11]) * 0.5).clamp(-8.0, 8.0),
                sh_coeffs=new_sh,
                features=next_feat,
                keep_prob=None,
                source_view_id=state.source_view_id,
                is_newborn=state.is_newborn,
            )

            # Equal-count 1-for-1 replacement ONLY at scheduled loops (e.g. loops 2 & 4)
            if self.adaptive_gs is not None and loop_idx in self.replace_loops:
                depth_anchor = fb_depth if fb_depth is not None else init_depth
                if depth_anchor is not None:
                    state, n_rep = self.adaptive_gs.replace_one_for_one(
                        state=state,
                        context_images=images,
                        residual_map=residual,
                        opacity_map=fb_alpha_d,
                        uncertainty_map=uncertainty,
                        c2w_snapshot=pose_snap,
                        intrinsics=intrinsics,
                        depth_z=depth_anchor,
                        valid_view_count=valid_cnt,
                        max_replace=self.max_replace_per_round,
                        grid_ttt=self.grid_ttt,
                        fast_weights=fast_weights,
                        scene_min=scene_min,
                        scene_scale=scene_scale,
                    )
                    replaced_counts.append(n_rep)

            # Body-frame SE(3) pose residual refiner from cell-pooled per-view observations
            if self.pose_refiner is not None:
                v_sup = cell_valid.sum(dim=2).clamp(min=1.0)  # (B, V, 1)
                pooled_view = self.pose_pool_proj((cell_obs * cell_valid).sum(dim=2) / v_sup)  # (B, V, D)
                c2w, d_pose = self.pose_refiner(pooled_view, pose_snap, anchor_first_view=True)
                pose_deltas.append(d_pose)

            # Render POST-UPDATE state G_{loop_idx} at updated context poses AND held-out target poses
            obs_rgb_post, obs_alpha_post = render_fn(state, c2w, intrinsics, h, w, exclude_source_view=False)
            post_obs_renders.append(obs_rgb_post)
            post_obs_alphas.append(obs_alpha_post)

            if target_c2w is not None and target_intrinsics is not None:
                t_rgb, t_alpha = render_fn(state, target_c2w, target_intrinsics, h, w, exclude_source_view=False)
                post_target_renders.append(t_rgb)
                post_target_alphas.append(t_alpha)

            post_states.append(state)
            post_poses.append(c2w)

        out = PipelineOutput(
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
            keep_probs=[],
        )
        out.replaced_counts = replaced_counts  # type: ignore[attr-defined]
        return out
