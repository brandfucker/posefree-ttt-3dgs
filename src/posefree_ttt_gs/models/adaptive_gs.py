"""Residual & uncertainty-driven Adaptive Prune + Spawn module for 3DGS loops.

Fixes addressed per architecture audit:
1. Preserves native SH coefficients (arbitrary degree), log-scales, logit opacities,
   unit quaternions (wxyz), and optional per-Gaussian source_view_id for
   source-excluded cross-view feedback.
2. Separates physical opacity_logits from learnable keep_prob (no progressive dimming!).
3. Uses exact camera-z pinhole unprojection X = t + R (z K^{-1}[u,v,1]^T) from the
   same pose snapshot as the residuals, skips invalid depths, and scales offsets &
   footprints by projected pixel footprint (z / fx).
4. Reserves replacement slots for newly spawned Gaussians so newborns survive through
   at least one supervised render before facing compaction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


SH_C0 = 0.28209479177387814


@dataclass
class GaussianState:
    """Explicit 3D Gaussian representation parameterized in unconstrained spaces."""

    xyz: torch.Tensor                        # (B, N, 3) world positions
    log_scales: torch.Tensor                 # (B, N, 3) log physical scales
    rotations: torch.Tensor                  # (B, N, 4) unit quaternion (wxyz)
    opacity_logits: torch.Tensor             # (B, N, 1) pre-sigmoid opacity logits
    sh_coeffs: torch.Tensor                  # (B, N, K_sh, 3) spherical harmonics (DC at index 0)
    features: torch.Tensor                   # (B, N, D) latent per-Gaussian token state
    keep_prob: Optional[torch.Tensor] = None       # (B, N, 1) separate keep probability in (0, 1)
    source_view_id: Optional[torch.Tensor] = None  # (B, N) int64 view index (-1 for multi-view/spawned)
    is_newborn: Optional[torch.Tensor] = None      # (B, N) bool protected through 1 supervised render

    @property
    def num_gaussians(self) -> int:
        return self.xyz.shape[1]

    @property
    def scales(self) -> torch.Tensor:
        return torch.exp(self.log_scales.clamp(-20.0, 4.0))

    @property
    def opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.opacity_logits)

    @property
    def sh_degree(self) -> int:
        k = self.sh_coeffs.shape[2]
        return int(round(math.sqrt(k))) - 1

    @property
    def rgb_dc(self) -> torch.Tensor:
        return (self.sh_coeffs[:, :, 0, :] * SH_C0 + 0.5).clamp(0.0, 1.0)


class AdaptivePruneSpawn(nn.Module):
    """Separate keep-prob compaction + exact pinhole camera-z Gaussian spawning."""

    def __init__(
        self,
        dim: int = 256,
        sh_coeffs_count: int = 1,
        spawn_per_loop: int = 128,
        max_gaussians: int = 65536,
        min_valid_depth: float = 0.05,
        max_valid_depth: float = 100.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.sh_coeffs_count = sh_coeffs_count
        self.spawn_per_loop = spawn_per_loop
        self.max_gaussians = max_gaussians
        self.min_valid_depth = min_valid_depth
        self.max_valid_depth = max_valid_depth

        # Predicts separate keep probability (does NOT decay opacity_logits)
        self.prune_scorer = nn.Sequential(
            nn.LayerNorm(dim + 1),
            nn.Linear(dim + 1, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        nn.init.constant_(self.prune_scorer[-1].bias, 1.5)

        # Encodes pixel-level feedback: rgb_res(3) + opacity(1) + unc(1) + ray_o(3) + ray_d(3) + uv_norm(2) = 13
        self.spawn_cue_encoder = nn.Sequential(
            nn.Linear(13, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.spawn_token_base = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        # Decodes queried spawn tokens into:
        # xyz_off(3) + log_scale_off(3) + quat(4) + opacity_logit_off(1) + sh_dc(3) = 14
        self.spawn_decoder = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 14),
        )
        nn.init.zeros_(self.spawn_decoder[-1].weight)
        nn.init.zeros_(self.spawn_decoder[-1].bias)
        with torch.no_grad():
            self.spawn_decoder[-1].bias[6] = 1.0    # quaternion w=1
            self.spawn_decoder[-1].bias[10] = -1.5  # sigmoid(-1.5) ~ 0.18 initial opacity

    @staticmethod
    def _gather_state(state: GaussianState, idx: torch.Tensor) -> GaussianState:
        def gather_3d(t: torch.Tensor) -> torch.Tensor:
            return torch.gather(t, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))

        def gather_4d(t: torch.Tensor) -> torch.Tensor:
            return torch.gather(t, dim=1, index=idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, t.shape[2], t.shape[3]))

        return GaussianState(
            xyz=gather_3d(state.xyz),
            log_scales=gather_3d(state.log_scales),
            rotations=gather_3d(state.rotations),
            opacity_logits=gather_3d(state.opacity_logits),
            sh_coeffs=gather_4d(state.sh_coeffs),
            features=gather_3d(state.features),
            keep_prob=None if state.keep_prob is None else gather_3d(state.keep_prob),
            source_view_id=None if state.source_view_id is None else torch.gather(state.source_view_id, dim=1, index=idx),
            is_newborn=None if state.is_newborn is None else torch.gather(state.is_newborn, dim=1, index=idx),
        )

    def score_and_compact(self, state: GaussianState, reserve_slots: int = 0) -> tuple[GaussianState, torch.Tensor]:
        """Compute keep_prob separately from physical opacity and compact to leave room for spawns."""
        inp = torch.cat([state.features, state.opacities], dim=-1)
        keep_prob = torch.sigmoid(self.prune_scorer(inp))  # (B, N, 1)

        out = GaussianState(
            xyz=state.xyz,
            log_scales=state.log_scales,
            rotations=state.rotations,
            opacity_logits=state.opacity_logits,
            sh_coeffs=state.sh_coeffs,
            features=state.features,
            keep_prob=keep_prob,
            source_view_id=state.source_view_id,
            is_newborn=state.is_newborn,
        )

        target_cap = max(1, self.max_gaussians - max(0, reserve_slots))
        if out.num_gaussians > target_cap:
            # Rank by combined physical opacity and keep_prob; protect newborns from immediate culling
            score = (out.opacities * keep_prob).squeeze(-1)
            if out.is_newborn is not None:
                score = torch.where(out.is_newborn, score + 10.0, score)
            _, idx = torch.topk(score, k=target_cap, dim=1)
            out = self._gather_state(out, idx)
            keep_prob = out.keep_prob
        return out, keep_prob

    def spawn_from_feedback(
        self,
        state: GaussianState,
        residual_map: torch.Tensor,     # (B, V, 3, H, W)
        opacity_map: torch.Tensor,      # (B, V, 1, H, W)
        uncertainty_map: torch.Tensor,  # (B, V, 1, H, W)
        c2w_snapshot: torch.Tensor,     # (B, V, 4, 4) SAME snapshot as residual_map
        intrinsics: torch.Tensor,       # (B, V, 3, 3) pixel-space K
        depth_z: torch.Tensor,          # (B, V, 1, H, W) camera-z depth (NOT ray distance!)
        ttt_optimizer: Optional[nn.Module] = None,
        fast_weights: Optional[list[torch.Tensor]] = None,
    ) -> GaussianState:
        """Select valid top-M high-priority pixels and unproject via exact camera-z pinhole geometry."""
        b, v, _, h, w = residual_map.shape
        device, dtype = residual_map.device, residual_map.dtype
        total_pix = v * h * w
        m = min(self.spawn_per_loop, total_pix)
        if m <= 0:
            return state

        # Compact existing Gaussians BEFORE spawning to reserve M slots so newborns survive
        state, _ = self.score_and_compact(state, reserve_slots=m)

        # Valid depth mask: never clamp invalid depth into a false foreground sheet
        valid_z = torch.isfinite(depth_z) & (depth_z > self.min_valid_depth) & (depth_z < self.max_valid_depth)
        res_mag = residual_map.abs().mean(dim=2, keepdim=True)
        priority = res_mag + (1.0 - opacity_map.clamp(0.0, 1.0)) + uncertainty_map
        priority = torch.where(valid_z, priority, torch.full_like(priority, -1e4)).view(b, total_pix)

        # Skip spawning if no valid depths exist anywhere
        if (valid_z.view(b, total_pix).sum(dim=1) == 0).any():
            return state

        _, top_idx = torch.topk(priority, k=m, dim=1)  # (B, M)

        # Build pixel coordinates and normalized uv
        ys = torch.arange(h, device=device, dtype=dtype) + 0.5
        xs = torch.arange(w, device=device, dtype=dtype) + 0.5
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        uv_pix = torch.stack([gx, gy, torch.ones_like(gx)], dim=0)  # (3, H, W)
        uv_pix = uv_pix.view(1, 1, 3, h, w).expand(b, v, -1, -1, -1)
        uv_norm = torch.stack([gx / max(w, 1) * 2.0 - 1.0, gy / max(h, 1) * 2.0 - 1.0], dim=0)
        uv_norm = uv_norm.view(1, 1, 2, h, w).expand(b, v, -1, -1, -1)

        # Exact camera-z unprojection: X_cam = z * K^{-1} [u, v, 1]^T, X_world = t + R X_cam
        k_inv = torch.linalg.inv(intrinsics.float()).to(dtype)  # (B, V, 3, 3)
        pix_flat = uv_pix.permute(0, 1, 3, 4, 2).reshape(b, v, h * w, 3)
        cam_ray = torch.matmul(pix_flat, k_inv.transpose(-1, -2))  # (B, V, HW, 3), z_cam = 1
        z_flat = depth_z.clamp(self.min_valid_depth, self.max_valid_depth).permute(0, 1, 3, 4, 2).reshape(b, v, h * w, 1)
        cam_pts = cam_ray * z_flat  # exact camera-z 3D point

        R = c2w_snapshot[..., :3, :3]  # (B, V, 3, 3)
        t = c2w_snapshot[..., :3, 3]   # (B, V, 3)
        world_pts = torch.matmul(cam_pts, R.transpose(-1, -2)) + t.unsqueeze(2)
        world_dirs = F.normalize(torch.matmul(cam_ray, R.transpose(-1, -2)), dim=-1)
        world_o = t.unsqueeze(2).expand_as(world_dirs)

        # Projected pixel footprint: z / focal_length
        fx = intrinsics[..., 0, 0].clamp(min=1.0).view(b, v, 1, 1)
        footprint = (z_flat / fx).clamp(min=1e-4, max=2.0)  # (B, V, HW, 1)

        def gather_bvhw(x: torch.Tensor) -> torch.Tensor:
            c = x.shape[-1]
            return torch.gather(x.reshape(b, total_pix, c), dim=1, index=top_idx.unsqueeze(-1).expand(-1, -1, c))

        def gather_bvc(x: torch.Tensor) -> torch.Tensor:
            c = x.shape[2]
            flat = x.permute(0, 1, 3, 4, 2).reshape(b, total_pix, c)
            return torch.gather(flat, dim=1, index=top_idx.unsqueeze(-1).expand(-1, -1, c))

        r_sel = gather_bvc(residual_map)
        a_sel = gather_bvc(opacity_map)
        u_sel = gather_bvc(uncertainty_map)
        uv_sel = gather_bvc(uv_norm)
        o_sel = gather_bvhw(world_o)
        d_sel = gather_bvhw(world_dirs)
        anchor_xyz = gather_bvhw(world_pts)
        fp_sel = gather_bvhw(footprint)  # (B, M, 1)

        cue = torch.cat([r_sel, a_sel, u_sel, o_sel, d_sel, uv_sel], dim=-1)  # (B, M, 13)
        spawn_tokens = self.spawn_token_base + self.spawn_cue_encoder(cue)

        if ttt_optimizer is not None and fast_weights is not None:
            spawn_tokens = ttt_optimizer.query_last_memory(spawn_tokens, fast_weights)

        raw = self.spawn_decoder(spawn_tokens)  # (B, M, 14)
        # Scale spatial offset & initial physical footprint by projected pixel footprint
        xyz = anchor_xyz + torch.tanh(raw[..., 0:3]) * (fp_sel * 4.0)
        log_scales = torch.log(fp_sel.expand(-1, -1, 3).clamp(min=1e-4)) + torch.tanh(raw[..., 3:6]) * 1.5
        rotations = F.normalize(raw[..., 6:10], dim=-1, eps=1e-6)
        opacity_logits = raw[..., 10:11].clamp(-6.0, 6.0)

        # Build SH coefficients matching existing state's SH degree
        k_sh = state.sh_coeffs.shape[2]
        sh_new = torch.zeros((b, m, k_sh, 3), device=device, dtype=dtype)
        dc_rgb = torch.sigmoid(raw[..., 11:14])
        sh_new[:, :, 0, :] = (dc_rgb - 0.5) / SH_C0

        # Mark existing Gaussians as no longer newborns; mark newly spawned cohort as newborns
        old_nb = torch.zeros((b, state.num_gaussians), device=device, dtype=torch.bool)
        new_nb = torch.ones((b, m), device=device, dtype=torch.bool)
        new_kp = torch.ones((b, m, 1), device=device, dtype=dtype)
        old_kp = state.keep_prob if state.keep_prob is not None else torch.ones((b, state.num_gaussians, 1), device=device, dtype=dtype)

        src_ids = None
        if state.source_view_id is not None:
            src_ids = torch.cat([state.source_view_id, torch.full((b, m), -1, device=device, dtype=torch.long)], dim=1)

        return GaussianState(
            xyz=torch.cat([state.xyz, xyz], dim=1),
            log_scales=torch.cat([state.log_scales, log_scales], dim=1),
            rotations=torch.cat([state.rotations, rotations], dim=1),
            opacity_logits=torch.cat([state.opacity_logits, opacity_logits], dim=1),
            sh_coeffs=torch.cat([state.sh_coeffs, sh_new], dim=1),
            features=torch.cat([state.features, spawn_tokens], dim=1),
            keep_prob=torch.cat([old_kp, new_kp], dim=1),
            source_view_id=src_ids,
            is_newborn=torch.cat([old_nb, new_nb], dim=1),
        )

    def replace_one_for_one(
        self,
        state: GaussianState,
        context_images: torch.Tensor,   # (B, V, 3, H, W) observed RGB for direct DC init
        residual_map: torch.Tensor,     # (B, V, 3, H, W)
        opacity_map: torch.Tensor,      # (B, V, 1, H, W)
        uncertainty_map: torch.Tensor,  # (B, V, 1, H, W)
        c2w_snapshot: torch.Tensor,     # (B, V, 4, 4)
        intrinsics: torch.Tensor,       # (B, V, 3, 3) pixel-space K
        depth_z: torch.Tensor,          # (B, V, 1, H, W) camera-z depth
        valid_view_count: torch.Tensor, # (B, N, 1) projected visibility count per incumbent
        max_replace: int = 4096,
        nms_kernel: int = 5,
        grid_ttt: Optional[nn.Module] = None,
        fast_weights: Optional[list[torch.Tensor]] = None,
        scene_min: Optional[torch.Tensor] = None,
        scene_scale: Optional[torch.Tensor] = None,
    ) -> tuple[GaussianState, int]:
        """Equal-count 1-for-1 replacement: relocate up to `max_replace` redundant splats
        to spatially-separated high-residual / low-alpha context pixels.

        Key properties:
        - Preserves exact scene Gaussian count N (zero capacity confound vs `fixed_count`).
        - Applies 2D max-pool NMS so candidates are spatially separated across holes/edges.
        - Initializes newborn DC color directly from observed RGB (never gray!) + pixel footprint scale.
        - Ranks incumbents by low opacity * low visibility contribution; protects prior newborns.
        """
        b, v, _, h, w = residual_map.shape
        device, dtype = residual_map.device, residual_map.dtype
        n_cur = state.num_gaussians

        # Valid depth mask: require finite positive camera-z
        valid_z = torch.isfinite(depth_z) & (depth_z > self.min_valid_depth) & (depth_z < self.max_valid_depth)
        res_mag = residual_map.abs().mean(dim=2, keepdim=True)
        hole_prio = (1.0 - opacity_map.clamp(0.0, 1.0)) * 2.0
        prio_2d = (res_mag + hole_prio + 0.5 * uncertainty_map).view(b * v, 1, h, w)
        prio_2d = torch.where(valid_z.view(b * v, 1, h, w), prio_2d, torch.full_like(prio_2d, -1e4))

        # 2D spatial NMS suppression so candidates cover distinct locations rather than one clump
        pad = nms_kernel // 2
        local_max = F.max_pool2d(prio_2d, kernel_size=nms_kernel, stride=1, padding=pad)
        is_peak = (prio_2d >= local_max - 1e-6) & (prio_2d > 0.05) & valid_z.view(b * v, 1, h, w)
        prio_nms = torch.where(is_peak, prio_2d, torch.full_like(prio_2d, -1e4)).view(b, v * h * w)

        # Determine how many valid peaks exist across batch (take min across B for dense tensor ops)
        valid_counts = (prio_nms > 0.0).sum(dim=1)
        m = int(min(max_replace, n_cur // 4, int(valid_counts.min().item())))
        if m <= 0:
            return state, 0

        _, top_idx = torch.topk(prio_nms, k=m, dim=1)  # (B, M)

        # Exact camera-z unprojection at selected pixels
        ys = torch.arange(h, device=device, dtype=dtype) + 0.5
        xs = torch.arange(w, device=device, dtype=dtype) + 0.5
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        uv_pix = torch.stack([gx, gy, torch.ones_like(gx)], dim=0).view(1, 1, 3, h, w).expand(b, v, -1, -1, -1)
        uv_norm = torch.stack([gx / max(w, 1) * 2.0 - 1.0, gy / max(h, 1) * 2.0 - 1.0], dim=0).view(1, 1, 2, h, w).expand(b, v, -1, -1, -1)

        k_inv = torch.linalg.inv(intrinsics.float()).to(dtype)
        pix_flat = uv_pix.permute(0, 1, 3, 4, 2).reshape(b, v, h * w, 3)
        cam_ray = torch.matmul(pix_flat, k_inv.transpose(-1, -2))
        z_flat = depth_z.clamp(self.min_valid_depth, self.max_valid_depth).permute(0, 1, 3, 4, 2).reshape(b, v, h * w, 1)
        cam_pts = cam_ray * z_flat

        R = c2w_snapshot[..., :3, :3]
        t = c2w_snapshot[..., :3, 3]
        world_pts = torch.matmul(cam_pts, R.transpose(-1, -2)) + t.unsqueeze(2)
        world_dirs = F.normalize(torch.matmul(cam_ray, R.transpose(-1, -2)), dim=-1)
        world_o = t.unsqueeze(2).expand_as(world_dirs)
        fx = intrinsics[..., 0, 0].clamp(min=1.0).view(b, v, 1, 1)
        footprint = (z_flat / fx).clamp(min=1e-4, max=0.5)

        total_pix = v * h * w

        def gather_bvhw(x: torch.Tensor) -> torch.Tensor:
            c = x.shape[-1]
            return torch.gather(x.reshape(b, total_pix, c), dim=1, index=top_idx.unsqueeze(-1).expand(-1, -1, c))

        def gather_bvc(x: torch.Tensor) -> torch.Tensor:
            c = x.shape[2]
            flat = x.permute(0, 1, 3, 4, 2).reshape(b, total_pix, c)
            return torch.gather(flat, dim=1, index=top_idx.unsqueeze(-1).expand(-1, -1, c))

        obs_rgb = gather_bvc(context_images)
        r_sel = gather_bvc(residual_map)
        a_sel = gather_bvc(opacity_map)
        u_sel = gather_bvc(uncertainty_map)
        uv_sel = gather_bvc(uv_norm)
        o_sel = gather_bvhw(world_o)
        d_sel = gather_bvhw(world_dirs)
        anchor_xyz = gather_bvhw(world_pts)
        fp_sel = gather_bvhw(footprint)

        cue = torch.cat([r_sel, a_sel, u_sel, o_sel, d_sel, uv_sel], dim=-1)  # (B, M, 13)
        spawn_tokens = self.spawn_token_base + self.spawn_cue_encoder(cue)

        if grid_ttt is not None and fast_weights is not None and scene_min is not None and scene_scale is not None:
            g_res = grid_ttt.grid_res
            norm_xyz = ((anchor_xyz - scene_min) / scene_scale.clamp(min=1e-4)).clamp(0.0, 0.9999)
            g_idx = (norm_xyz * g_res).long().clamp(0, g_res - 1)
            cell_idx = g_idx[..., 0] * (g_res * g_res) + g_idx[..., 1] * g_res + g_idx[..., 2]
            spawn_tokens = grid_ttt.read(spawn_tokens, cell_idx, fast_weights)

        raw = self.spawn_decoder(spawn_tokens)  # (B, M, 14)
        xyz_new = anchor_xyz + torch.tanh(raw[..., 0:3]) * (fp_sel * 2.0)
        log_scales_new = torch.log((fp_sel * 1.2).expand(-1, -1, 3).clamp(min=1e-4)) + torch.tanh(raw[..., 3:6]) * 0.8
        rot_new = F.normalize(raw[..., 6:10], dim=-1, eps=1e-6)
        op_logits_new = raw[..., 10:11].clamp(-6.0, 6.0)

        # Initialize newborn DC directly from observed RGB + small residual delta (never gray!)
        k_sh = state.sh_coeffs.shape[2]
        sh_new = torch.zeros((b, m, k_sh, 3), device=device, dtype=dtype)
        dc_rgb = (obs_rgb + torch.tanh(raw[..., 11:14]) * 0.15).clamp(0.0, 1.0)
        sh_new[:, :, 0, :] = (dc_rgb - 0.5) / SH_C0

        # Rank incumbents: keep top (N - M) highest contribution splats; protect previous newborns
        with torch.no_grad():
            vis_factor = (valid_view_count.squeeze(-1).clamp(min=0.0) + 0.25)
            contrib = state.opacities.squeeze(-1) * vis_factor
            if state.is_newborn is not None:
                contrib = torch.where(state.is_newborn, contrib + 10.0, contrib)
            _, keep_idx = torch.topk(contrib, k=n_cur - m, dim=1, sorted=False)

        kept = self._gather_state(state, keep_idx)
        old_nb = torch.zeros((b, n_cur - m), device=device, dtype=torch.bool)
        new_nb = torch.ones((b, m), device=device, dtype=torch.bool)
        src_ids = None
        if kept.source_view_id is not None:
            src_ids = torch.cat([kept.source_view_id, torch.full((b, m), -1, device=device, dtype=torch.long)], dim=1)

        replaced = GaussianState(
            xyz=torch.cat([kept.xyz, xyz_new], dim=1),
            log_scales=torch.cat([kept.log_scales, log_scales_new], dim=1),
            rotations=torch.cat([kept.rotations, rot_new], dim=1),
            opacity_logits=torch.cat([kept.opacity_logits, op_logits_new], dim=1),
            sh_coeffs=torch.cat([kept.sh_coeffs, sh_new], dim=1),
            features=torch.cat([kept.features, spawn_tokens], dim=1),
            keep_prob=None,
            source_view_id=src_ids,
            is_newborn=torch.cat([old_nb, new_nb], dim=1),
        )
        return replaced, m
