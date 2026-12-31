"""PoseFree-TTT-3DGS v4: Joint First-Order Learned Optimizer on YoNoSplat.

Key architectural breakthrough over v3 (and ECCV 2024 G3R / Oct 2026 DeltaSplat):
- Extracts BOTH camera pose gradients dL/d(xi_cam) AND all 3D Gaussian parameter gradients
  dL/d(mu/E, log s, delta_theta, logit alpha, SH) from a SINGLE differentiable context-view
  rendering backward pass (`create_graph=False`), reusing that exact render's detached
  RGB, alpha, and depth for the residual pathway.
- Feeds per-block RMS-normalized gradients through an OpenEvolve-isolated 3D spatial
  preconditioner (point-wise direct skip + 8^3 & 16^3 trilinear grids with 3x3x3 Conv3d)
  and injects per-view camera-gradient embeddings into BOTH the pose update head AND the
  3D spatial grid writes so geometry & pose heads jointly disambiguate camera motion vs
  scene geometry.
- Exact 1-bit ON/OFF switch (`use_grad_probe`) multiplies all gradient & RMS-derived
  channels by 1.0 or 0.0 right before gradient encoding, keeping identical capacity,
  initial weights, visibility inputs, bounded update caps, and loss across arms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .adaptive_gs import GaussianState
from .pipeline import PipelineOutput, render_gaussians_cpu_test
from .pipeline_v3 import (
    HierarchicalTrilinearSpatialTTT,
    JointViewStaticEncoder,
    _render_with_optional_depth,
)
from .pose_refiner import axis_angle_to_matrix
from .v4_optimizer_core import (
    DecoupledAttributeDeltaHead,
    JointPoseUpdateHead,
    OptimizerMomentState,
    RawFirstOrderGrads,
    SpatialGradPreconditioner,
    apply_bounded_gaussian_update,
    axis_angle_to_quat_wxyz,
    init_moment_state,
    normalize_and_accumulate_grads,
    quat_mul_wxyz,
    trilinear_indices_and_weights,
)


def _compute_plucker_rays(
    c2w: torch.Tensor,         # (B, V, 4, 4)
    intrinsics: torch.Tensor,  # (B, V, 3, 3) pixel-space K
    height: int,
    width: int,
) -> torch.Tensor:
    """Compute per-pixel Plucker ray maps `(B, V, 6, H, W)` = `[d, o x d]` in FP32."""
    b, v = c2w.shape[:2]
    device = c2w.device
    with torch.no_grad():
        ys = torch.arange(height, device=device, dtype=torch.float32) + 0.5
        xs = torch.arange(width, device=device, dtype=torch.float32) + 0.5
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)
        ones = torch.ones_like(xx)
        pix = torch.stack([xx, yy, ones], dim=-1).view(1, 1, height * width, 3)  # (1, 1, HW, 3)

        K_inv = torch.linalg.inv(intrinsics.float())  # (B, V, 3, 3)
        rays_cam = torch.matmul(pix, K_inv.transpose(-1, -2))  # (B, V, HW, 3)
        R = c2w.float()[..., :3, :3]
        o = c2w.float()[..., :3, 3]  # (B, V, 3)
        d = F.normalize(torch.matmul(rays_cam, R.transpose(-1, -2)), dim=-1, eps=1e-6)  # (B, V, HW, 3)
        o_exp = o.unsqueeze(2).expand_as(d)
        m = torch.linalg.cross(o_exp, d, dim=-1)
        plucker = torch.cat([d, m], dim=-1).view(b, v, height, width, 6).permute(0, 1, 4, 2, 3).contiguous()
    return plucker


def _render_for_probe(
    render_fn: Callable,
    state: GaussianState,
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Differentiable render call returning UNCLAMPED RGB (when supported) + alpha + optional depth."""
    try:
        res = render_fn(
            state, c2w, intrinsics, height, width,
            exclude_source_view=False, return_depth=True, clamp_output=False,
        )
        if len(res) == 3:
            return res[0], res[1], res[2]
        return res[0], res[1], None
    except TypeError:
        return _render_with_optional_depth(render_fn, state, c2w, intrinsics, height, width)


@dataclass
class LoopCarryStateV4:
    """Explicit state carried across loop windows for two-window truncated BPTT in v4."""

    state: GaussianState
    c2w: torch.Tensor
    fast_weights: tuple[torch.Tensor, torch.Tensor]
    moments: OptimizerMomentState
    scene_min: torch.Tensor
    scene_scale: torch.Tensor
    scene_extent: torch.Tensor
    init_max_cam_dist: torch.Tensor

    def detach(self) -> "LoopCarryStateV4":
        st = self.state
        return LoopCarryStateV4(
            state=GaussianState(
                xyz=st.xyz.detach(),
                log_scales=st.log_scales.detach(),
                rotations=st.rotations.detach(),
                opacity_logits=st.opacity_logits.detach(),
                sh_coeffs=st.sh_coeffs.detach(),
                features=st.features.detach(),
                keep_prob=None,
                source_view_id=st.source_view_id,
                is_newborn=None,
            ),
            c2w=self.c2w.detach(),
            fast_weights=(self.fast_weights[0].detach(), self.fast_weights[1].detach()),
            moments=self.moments.detach(),
            scene_min=self.scene_min.detach(),
            scene_scale=self.scene_scale.detach(),
            scene_extent=self.scene_extent.detach(),
            init_max_cam_dist=self.init_max_cam_dist.detach(),
        )


class PoseFreeTTTGSv4(nn.Module):
    """Joint First-Order Learned Optimizer for Pose-Free 3DGS (~64.4M Trainable Params)."""

    def __init__(
        self,
        native_feat_dim: int = 256,
        static_embed_dim: int = 768,
        static_depth: int = 9,
        static_heads: int = 12,
        static_out_dim: int = 64,
        dyn_dim: int = 32,
        mem_dim: int = 128,
        mem_heads: int = 8,
        coarse_res: int = 8,
        fine_res: int = 16,
        grad_dim: int = 32,
        cam_grad_dim: int = 32,
        rec_dim: int = 32,
        sh_coeffs_count: int = 1,
        num_loops: int = 4,
        depth_rel_tol: float = 0.15,
        chunk_size: int = 65536,
        reset_memory: bool = True,
        use_grad_probe: bool = True,
        compute_probe_when_off: bool = True,
        probe_charbonnier_eps: float = 1e-3,
        enable_pose_refiner: bool = True,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.static_out_dim = static_out_dim
        self.dyn_dim = dyn_dim
        self.mem_dim = mem_dim
        self.grad_dim = grad_dim
        self.cam_grad_dim = cam_grad_dim
        self.rec_dim = rec_dim
        self.sh_coeffs_count = sh_coeffs_count
        self.num_loops = num_loops
        self.depth_rel_tol = depth_rel_tol
        self.chunk_size = chunk_size
        self.reset_memory = reset_memory
        self.use_grad_probe = use_grad_probe
        self.compute_probe_when_off = compute_probe_when_off
        self.probe_charbonnier_eps = float(probe_charbonnier_eps)
        self.enable_pose_refiner = enable_pose_refiner
        self.use_grad_checkpoint = use_grad_checkpoint

        # 1. Once-per-scene ~64.0M Joint-View Correspondence Transformer
        self.static_encoder = JointViewStaticEncoder(
            native_dim=native_feat_dim,
            embed_dim=static_embed_dim,
            depth=static_depth,
            num_heads=static_heads,
            mlp_ratio=4.0,
            out_dim=static_out_dim,
            use_grad_checkpoint=use_grad_checkpoint,
        )

        # 2. Per-loop dynamic residual encoder: [obs_rgb(3), signed_res(3), alpha(1), log_depth(1), plucker(6)] = 14 -> 32
        self.dyn_encoder = nn.Sequential(
            nn.Conv2d(14, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(32, dyn_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
        )
        self.sample_dim = static_out_dim + dyn_dim + 4  # 100

        # 3. Two-scale (8^3 + 16^3) spatial grid (with per-view camera gradient conditioning!)
        # Grid input per view-cell: sample(100) + cam_grad_emb(32) + dir(3) + pos(3) + log_sup(1) = 139
        self.grid_ttt = HierarchicalTrilinearSpatialTTT(
            in_dim=self.sample_dim + cam_grad_dim + 7,
            mem_dim=mem_dim,
            num_heads=mem_heads,
            coarse_res=coarse_res,
            fine_res=fine_res,
            beta=0.5,
        )

        # 4. OpenEvolve-isolated 3D spatial gradient preconditioner (direct + 8^3 & 16^3 Conv3d)
        self.grad_precond = SpatialGradPreconditioner(
            gs_grad_in_dim=34,
            cam_grad_in_dim=14,
            grad_dim=grad_dim,
            cam_grad_dim=cam_grad_dim,
            coarse_res=coarse_res,
            fine_res=fine_res,
        )

        # 5. Per-Gaussian fusion & zero-initialized decoupled per-attribute tangent delta heads
        # Input: rec(32) + coarse_mem(128) + fine_mem(128) + direct_obs(102) + attr(14)
        #        + gs_grad_direct(32) + coarse_grad_gs(32) + fine_grad_gs(32) + grad_disagree(32) + step_code(2) = 534
        in_fuse = rec_dim + mem_dim * 2 + (self.sample_dim + 2) + 14 + grad_dim * 4 + 2
        self.gs_norm = nn.LayerNorm(in_fuse, elementwise_affine=False)
        self.gs_fuse = nn.Sequential(
            nn.Linear(in_fuse, 96, bias=False),
            nn.GELU(),
            nn.Linear(96, 96, bias=False),
            nn.GELU(),
        )
        self.gs_rec_head = nn.Linear(96, rec_dim, bias=False)
        # Decoupled per-attribute zero-init MLP heads with direct trust-region descent skips
        self.delta_dim = 10 + 3 * sh_coeffs_count
        self.gs_delta_head = DecoupledAttributeDeltaHead(
            feat_dim=96, hidden_dim=48, sh_coeffs_count=sh_coeffs_count
        )

        # 6. Joint pose update head (takes [v_sum_c(128), cam_grad_emb(32), step_code(2)] = 162)
        self.pose_refiner = (
            JointPoseUpdateHead(in_dim=mem_dim + cam_grad_dim + 2, max_rot_rad=0.01, max_trans_rel=0.005)
            if enable_pose_refiner
            else None
        )

    @staticmethod
    def _compute_scene_bounds(xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            b = xyz.shape[0]
            mins, scales, extents = [], [], []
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
                extents.append(span.norm().clamp(min=0.1))
            return (
                torch.stack(mins, dim=0).unsqueeze(1).to(xyz.dtype),
                torch.stack(scales, dim=0).unsqueeze(1).to(xyz.dtype),
                torch.stack(extents, dim=0).view(b, 1, 1).to(xyz.dtype),
            )

    @staticmethod
    def _compute_init_max_cam_dist(c2w: torch.Tensor) -> torch.Tensor:
        """Initial distance from anchor view 0 to farthest context camera `(B, 1)` in FP32."""
        with torch.no_grad():
            b, v = c2w.shape[:2]
            if v < 2:
                return torch.zeros((b, 1), device=c2w.device, dtype=torch.float32)
            t = c2w.float()[..., :3, 3]
            dists = torch.linalg.norm(t[:, 1:, :] - t[:, 0:1, :], dim=-1)  # (B, V-1)
            return dists.amax(dim=-1, keepdim=True)

    def encode_static(
        self,
        images: torch.Tensor,
        native_feat_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.static_encoder(images, native_feat_map)

    def init_carry(self, init_state: GaussianState, init_c2w: torch.Tensor) -> LoopCarryStateV4:
        b, n, _ = init_state.xyz.shape
        device, dtype = init_state.xyz.device, init_state.xyz.dtype
        rec0 = torch.zeros((b, n, self.rec_dim), device=device, dtype=dtype)
        st0 = GaussianState(
            xyz=init_state.xyz,
            log_scales=init_state.log_scales,
            rotations=init_state.rotations,
            opacity_logits=init_state.opacity_logits,
            sh_coeffs=init_state.sh_coeffs,
            features=rec0,
            keep_prob=None,
            source_view_id=init_state.source_view_id,
            is_newborn=None,
        )
        scene_min, scene_scale, scene_extent = self._compute_scene_bounds(st0.xyz)
        init_max_cam_dist = self._compute_init_max_cam_dist(init_c2w)
        fw0 = self.grid_ttt.init_state(b, device)
        mom0 = init_moment_state(b, n, init_c2w.shape[1], device)
        return LoopCarryStateV4(
            state=st0,
            c2w=init_c2w,
            fast_weights=fw0,
            moments=mom0,
            scene_min=scene_min,
            scene_scale=scene_scale,
            scene_extent=scene_extent,
            init_max_cam_dist=init_max_cam_dist,
        )

    def compute_first_order_grads(
        self,
        state: GaussianState,
        c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        images: torch.Tensor,
        scene_extent: torch.Tensor,
        render_fn: Callable,
        anchor_first_view: bool = True,
    ) -> tuple[RawFirstOrderGrads, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Single differentiable context render + backward pass (`create_graph=False`) in FP32.

        Local tangent coordinates around detached FP32 state:
          - Gaussians: (mu / E, log s, delta_theta [rad], logit alpha, SH)
          - Cameras:   T_i @ exp(xi_i) with trans in units of E, rot in radians, view 0 anchored
        Inner loss: mean Charbonnier RGB loss (eps = self.probe_charbonnier_eps) on context views.
        Returns `(raw_grads, fb_rgb_clamped, fb_alpha_clamped, fb_depth)` reusing the SAME render!
        """
        b, v, _, h, w = images.shape
        n = state.xyz.shape[1]
        device = state.xyz.device
        E = scene_extent.detach().float()  # (B, 1, 1)

        xyz0 = state.xyz.detach().float()
        ls0 = state.log_scales.detach().float()
        rot0 = F.normalize(state.rotations.detach().float(), dim=-1, eps=1e-6)
        op0 = state.opacity_logits.detach().float()
        sh0 = state.sh_coeffs.detach().float()
        c2w0 = c2w.detach().float()
        R0 = c2w0[..., :3, :3]
        t0 = c2w0[..., :3, 3]
        K_f = intrinsics.detach().float()
        imgs_f = images.detach().float()

        # Run probe strictly in FP32 with local autograd enabled (works inside torch.no_grad() inference!)
        with torch.enable_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            d_xyz_norm = torch.zeros_like(xyz0, requires_grad=True)
            d_log_s = torch.zeros_like(ls0, requires_grad=True)
            d_rot = torch.zeros((b, n, 3), device=device, dtype=torch.float32, requires_grad=True)
            d_opa = torch.zeros_like(op0, requires_grad=True)
            d_sh = torch.zeros_like(sh0, requires_grad=True)
            d_cam_rot = torch.zeros((b, v, 3), device=device, dtype=torch.float32, requires_grad=True)
            d_cam_trans = torch.zeros((b, v, 3), device=device, dtype=torch.float32, requires_grad=True)

            xyz_p = xyz0 + E * d_xyz_norm
            ls_p = ls0 + d_log_s
            rot_p = quat_mul_wxyz(rot0, axis_angle_to_quat_wxyz(d_rot))
            op_p = op0 + d_opa
            sh_p = sh0 + d_sh

            if anchor_first_view and v > 0:
                cam_mask = torch.ones((b, v, 1), device=device, dtype=torch.float32)
                cam_mask[:, 0, :] = 0.0
                cr_eff = d_cam_rot * cam_mask
                ct_eff = d_cam_trans * cam_mask
            else:
                cr_eff = d_cam_rot
                ct_eff = d_cam_trans

            dR = axis_angle_to_matrix(cr_eff)  # (B, V, 3, 3)
            R_p = torch.matmul(R0, dR)
            t_p = t0 + torch.matmul(R0, (E * ct_eff).unsqueeze(-1)).squeeze(-1)

            bottom = torch.zeros((b, v, 1, 4), device=device, dtype=torch.float32)
            bottom[..., 3] = 1.0
            top = torch.cat([R_p, t_p.unsqueeze(-1)], dim=-1)  # (B, V, 3, 4)
            c2w_p = torch.cat([top, bottom], dim=-2)           # (B, V, 4, 4)

            st_p = GaussianState(
                xyz=xyz_p,
                log_scales=ls_p,
                rotations=rot_p,
                opacity_logits=op_p,
                sh_coeffs=sh_p,
                features=state.features.detach(),
                source_view_id=state.source_view_id,
            )

            fb_rgb_raw, fb_alpha_raw, fb_depth = _render_for_probe(render_fn, st_p, c2w_p, K_f, h, w)
            diff = fb_rgb_raw.float() - imgs_f
            eps = self.probe_charbonnier_eps
            loss_inner = torch.sqrt(diff * diff + eps * eps).mean()

            leaves = (d_xyz_norm, d_log_s, d_rot, d_opa, d_sh, d_cam_rot, d_cam_trans)
            grads = torch.autograd.grad(
                loss_inner, leaves, create_graph=False, retain_graph=False, allow_unused=True
            )

        g_xyz, g_ls, g_rot, g_op, g_sh, g_cr, g_ct = [
            torch.zeros_like(leaf) if g is None else g.detach().float()
            for g, leaf in zip(grads, leaves)
        ]
        if anchor_first_view and v > 0:
            g_cr[:, 0, :] = 0.0
            g_ct[:, 0, :] = 0.0

        gs_energy = (
            (g_xyz * g_xyz).sum(dim=-1, keepdim=True)
            + (g_ls * g_ls).sum(dim=-1, keepdim=True)
            + (g_rot * g_rot).sum(dim=-1, keepdim=True)
            + (g_op * g_op)
            + (g_sh * g_sh).sum(dim=(-2, -1)).unsqueeze(-1)
        )
        active_gs_mask = (gs_energy > 1e-24).float()

        raw = RawFirstOrderGrads(
            g_xyz=g_xyz,
            g_log_scales=g_ls,
            g_rot=g_rot,
            g_opacity=g_op,
            g_sh=g_sh,
            g_cam_rot=g_cr,
            g_cam_trans=g_ct,
            active_gs_mask=active_gs_mask,
        )
        fb_rgb_d = fb_rgb_raw.detach().clamp(0.0, 1.0).to(images.dtype)
        fb_alpha_d = fb_alpha_raw.detach().clamp(0.0, 1.0).to(images.dtype)
        fb_depth_d = None if fb_depth is None else fb_depth.detach().to(images.dtype)
        return raw, fb_rgb_d, fb_alpha_d, fb_depth_d

    def _project_and_splat(
        self,
        xyz: torch.Tensor,               # (B, N, 3) detached
        c2w: torch.Tensor,               # (B, V, 4, 4) detached
        intrinsics: torch.Tensor,        # (B, V, 3, 3)
        residual: torch.Tensor,          # (B, V, 3, H, W) detached
        alpha: torch.Tensor,             # (B, V, 1, H, W) detached
        depth_z: Optional[torch.Tensor], # (B, V, 1, H, W) detached
        static_map: torch.Tensor,        # (B, V, 64, Hp, Wp) WITH grad
        dyn_map: torch.Tensor,           # (B, V, 32, H/4, W/4) WITH grad
        scene_min: torch.Tensor,
        scene_scale: torch.Tensor,
    ):
        """Depth-checked 3D->2D sampling + trilinear splatting into both 8^3 and 16^3 grids."""
        b, v, _, h, w = residual.shape
        n = xyz.shape[1]
        device = xyz.device
        dtype = static_map.dtype
        sd = self.sample_dim
        c_coarse = self.grid_ttt.coarse_res ** 3
        c_fine = self.grid_ttt.fine_res ** 3

        w2c = torch.linalg.inv(c2w.float())
        cam_o = c2w.float()[..., :3, 3]
        full_map = torch.cat([residual.detach(), alpha.detach()], dim=2)

        sum_x = torch.zeros((b, n, sd), device=device, dtype=torch.float32)
        sum_w = torch.zeros((b, n, 1), device=device, dtype=torch.float32)

        coarse_sum = torch.zeros((b, v, c_coarse, sd), device=device, dtype=torch.float32)
        coarse_dir = torch.zeros((b, v, c_coarse, 3), device=device, dtype=torch.float32)
        coarse_sup = torch.zeros((b, v, c_coarse, 1), device=device, dtype=torch.float32)

        fine_sum = torch.zeros((b, v, c_fine, sd), device=device, dtype=torch.float32)
        fine_dir = torch.zeros((b, v, c_fine, 3), device=device, dtype=torch.float32)
        fine_sup = torch.zeros((b, v, c_fine, 1), device=device, dtype=torch.float32)

        smin_f = scene_min.float()
        sscale_f = scene_scale.float()

        for vi in range(v):
            R_v = w2c[:, vi, :3, :3]
            t_v = w2c[:, vi, :3, 3]
            K_v = intrinsics[:, vi].float()
            o_v = cam_o[:, vi]

            f_full = full_map[:, vi].float()
            f_stat = static_map[:, vi].float()
            f_dyn = dyn_map[:, vi].float()
            d_v = None if depth_z is None else depth_z[:, vi].detach().float()

            for start in range(0, n, self.chunk_size):
                end = min(start + self.chunk_size, n)
                pts = xyz[:, start:end, :].detach().float()

                cam_pts = torch.matmul(pts, R_v.transpose(-1, -2)) + t_v.unsqueeze(1)
                z_g = cam_pts[..., 2]
                proj = torch.matmul(cam_pts, K_v.transpose(-1, -2))
                u = proj[..., 0] / z_g.clamp(min=1e-4)
                v_pix = proj[..., 1] / z_g.clamp(min=1e-4)

                gx = 2.0 * u / float(w) - 1.0
                gy = 2.0 * v_pix / float(h) - 1.0
                in_frame = (z_g > 0.05) & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)
                grid = torch.stack([gx.clamp(-1.5, 1.5), gy.clamp(-1.5, 1.5)], dim=-1).unsqueeze(2)

                s_full = F.grid_sample(f_full, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).transpose(1, 2)
                s_stat = F.grid_sample(f_stat, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).transpose(1, 2)
                s_dyn = F.grid_sample(f_dyn, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).transpose(1, 2)

                if d_v is not None:
                    z_surf = F.grid_sample(d_v, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).squeeze(1)
                    has_surf = z_surf > 0.05
                    rel_err = (z_g - z_surf).abs() / z_surf.clamp(min=0.1)
                    depth_ok = (~has_surf) | (rel_err <= self.depth_rel_tol)
                else:
                    depth_ok = torch.ones_like(in_frame)

                w_m = (in_frame & depth_ok).float().unsqueeze(-1)
                samp = torch.cat([s_stat, s_dyn, s_full], dim=-1)
                samp_m = samp * w_m

                sum_x[:, start:end, :] = sum_x[:, start:end, :] + samp_m
                sum_w[:, start:end, :] = sum_w[:, start:end, :] + w_m

                vdir_m = F.normalize(pts - o_v.unsqueeze(1), dim=-1, eps=1e-6) * w_m

                for grid_res, g_sum, g_dir, g_sup in (
                    (self.grid_ttt.coarse_res, coarse_sum, coarse_dir, coarse_sup),
                    (self.grid_ttt.fine_res, fine_sum, fine_dir, fine_sup),
                ):
                    c_idx, c_wts = trilinear_indices_and_weights(pts, smin_f, sscale_f, grid_res)
                    for corner in range(8):
                        ci = c_idx[:, :, corner]
                        cw = c_wts[:, :, corner : corner + 1]
                        g_sum[:, vi].scatter_add_(1, ci.unsqueeze(-1).expand(-1, -1, sd), samp_m * cw)
                        g_dir[:, vi].scatter_add_(1, ci.unsqueeze(-1).expand(-1, -1, 3), vdir_m * cw)
                        g_sup[:, vi].scatter_add_(1, ci.unsqueeze(-1), w_m * cw)

        has_sup = (sum_w > 0.5).float()
        mean_x = (sum_x / sum_w.clamp(min=1.0)) * has_sup
        valid_frac = sum_w / float(max(v, 1))
        zero_sup = 1.0 - has_sup
        direct_obs = torch.cat([mean_x, valid_frac, zero_sup], dim=-1).to(dtype)

        def _finalize_grid(g_sum, g_dir, g_sup):
            valid = (g_sup > 1e-4).float()
            denom = g_sup.clamp(min=1e-4)
            feat = (g_sum / denom) * valid
            vdir = F.normalize(g_dir / denom, dim=-1, eps=1e-6) * valid
            return feat.to(dtype), vdir.to(dtype), g_sup.to(dtype)

        c_feat, c_dir, c_sup = _finalize_grid(coarse_sum, coarse_dir, coarse_sup)
        f_feat, f_dir, f_sup = _finalize_grid(fine_sum, fine_dir, fine_sup)
        return direct_obs, c_feat, c_dir, c_sup, f_feat, f_dir, f_sup

    def _update_gaussians_chunked(
        self,
        state: GaussianState,
        coarse_read: torch.Tensor,       # (B, C_c, 128)
        fine_read: torch.Tensor,         # (B, C_f, 128)
        coarse_grad_grid: torch.Tensor,  # (B, C_c, 32)
        fine_grad_grid: torch.Tensor,    # (B, C_f, 32)
        gs_grad_direct: torch.Tensor,    # (B, N, 32)
        gs_grad_feat: torch.Tensor,      # (B, N, 34)
        gs_adam_dir: torch.Tensor,       # (B, N, 14)
        direct_obs: torch.Tensor,        # (B, N, 102)
        step_code: torch.Tensor,         # (B, 1, 2) [step_frac, 1 - step_frac]
        scene_min: torch.Tensor,
        scene_scale: torch.Tensor,
        scene_extent: torch.Tensor,
    ) -> GaussianState:
        coarse_cat = torch.cat([coarse_read, coarse_grad_grid], dim=-1)
        fine_cat = torch.cat([fine_read, fine_grad_grid], dim=-1)

        coarse_gs = self.grid_ttt.interpolate_to_gaussians(
            coarse_cat, state.xyz, scene_min, scene_scale, self.grid_ttt.coarse_res, self.chunk_size
        )
        fine_gs = self.grid_ttt.interpolate_to_gaussians(
            fine_cat, state.xyz, scene_min, scene_scale, self.grid_ttt.fine_res, self.chunk_size
        )

        b, n, _ = state.xyz.shape
        next_rec_chunks = []
        delta_chunks = []
        for start in range(0, n, self.chunk_size):
            end = min(start + self.chunk_size, n)
            m = end - start
            attr = torch.cat(
                [
                    state.xyz[:, start:end],
                    state.log_scales[:, start:end],
                    state.rotations[:, start:end],
                    state.opacity_logits[:, start:end],
                    state.sh_coeffs[:, start:end, 0, :],
                ],
                dim=-1,
            )  # (B, M, 14)
            g_dir_m = gs_grad_direct[:, start:end]
            g_fine_m = fine_gs[:, start:end, self.mem_dim:]
            g_disagree_m = g_dir_m - g_fine_m
            sc_m = step_code.expand(b, m, 2)
            inp = torch.cat(
                [
                    state.features[:, start:end],
                    coarse_gs[:, start:end],
                    fine_gs[:, start:end],
                    g_dir_m,
                    g_disagree_m,
                    direct_obs[:, start:end],
                    attr,
                    sc_m,
                ],
                dim=-1,
            )  # (B, M, 534)
            h = self.gs_fuse(self.gs_norm(inp))
            next_rec_chunks.append(state.features[:, start:end] + self.gs_rec_head(h))
            delta_chunks.append(
                self.gs_delta_head(h, gs_grad_feat[:, start:end], gs_adam_dir[:, start:end])
            )

        next_rec = torch.cat(next_rec_chunks, dim=1)
        delta = torch.cat(delta_chunks, dim=1)
        return apply_bounded_gaussian_update(
            state=state,
            delta=delta,
            next_rec=next_rec,
            scene_extent=scene_extent,
            sh_coeffs_count=self.sh_coeffs_count,
        )

    def run_window(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor,
        static_map: torch.Tensor,
        carry: LoopCarryStateV4,
        num_steps: int,
        target_c2w: Optional[torch.Tensor] = None,
        target_intrinsics: Optional[torch.Tensor] = None,
        init_depth: Optional[torch.Tensor] = None,
        renderer: Optional[Callable] = None,
        inference_final_only: bool = False,
    ) -> tuple[LoopCarryStateV4, dict]:
        """Execute `num_steps` joint first-order learned optimizer loops starting from `carry`."""
        b, v, _, h, w = images.shape
        render_fn = renderer if renderer is not None else render_gaussians_cpu_test
        dtype = static_map.dtype

        state = carry.state
        c2w = carry.c2w
        fw_c, fw_f = carry.fast_weights
        moments = carry.moments
        scene_min = carry.scene_min
        scene_scale = carry.scene_scale
        scene_extent = carry.scene_extent
        init_max_cam_dist = carry.init_max_cam_dist

        post_obs_renders: list[torch.Tensor] = []
        post_target_renders: list[torch.Tensor] = []
        post_states: list[GaussianState] = []
        post_poses: list[torch.Tensor] = []
        pose_deltas: list[torch.Tensor] = []

        for step_i in range(1, num_steps + 1):
            pose_snap = c2w

            # 1. Single differentiable context render + joint (Gaussian + Camera) first-order gradient probe
            if self.use_grad_probe or self.compute_probe_when_off:
                raw_grads, fb_rgb, fb_alpha, fb_depth = self.compute_first_order_grads(
                    state=state,
                    c2w=pose_snap,
                    intrinsics=intrinsics,
                    images=images,
                    scene_extent=scene_extent,
                    render_fn=render_fn,
                    anchor_first_view=True,
                )
            else:
                with torch.no_grad():
                    fb_rgb, fb_alpha, fb_depth = _render_with_optional_depth(
                        render_fn, state, pose_snap, intrinsics, h, w
                    )
                n = state.xyz.shape[1]
                dev = state.xyz.device
                raw_grads = RawFirstOrderGrads(
                    g_xyz=torch.zeros((b, n, 3), device=dev, dtype=torch.float32),
                    g_log_scales=torch.zeros((b, n, 3), device=dev, dtype=torch.float32),
                    g_rot=torch.zeros((b, n, 3), device=dev, dtype=torch.float32),
                    g_opacity=torch.zeros((b, n, 1), device=dev, dtype=torch.float32),
                    g_sh=torch.zeros((b, n, self.sh_coeffs_count, 3), device=dev, dtype=torch.float32),
                    g_cam_rot=torch.zeros((b, v, 3), device=dev, dtype=torch.float32),
                    g_cam_trans=torch.zeros((b, v, 3), device=dev, dtype=torch.float32),
                    active_gs_mask=torch.zeros((b, n, 1), device=dev, dtype=torch.float32),
                )

            if fb_depth is None:
                fb_depth = init_depth if init_depth is not None else torch.zeros_like(fb_alpha)

            # 2. Per-block RMS normalization + Adam moments + 1-bit ON/OFF switch
            (
                gs_grad_feat,
                gs_adam_dir,
                cam_grad_feat,
                cam_adam_dir,
                gs_active,
                moments,
            ) = normalize_and_accumulate_grads(
                raw_grads, moments, use_grad_probe=self.use_grad_probe, out_dtype=dtype
            )
            cam_grad_emb = self.grad_precond.encode_camera_grads(cam_grad_feat)  # (B, V, 32)
            step_frac = min(1.0, float(moments.step) / float(max(1, self.num_loops)))
            step_code = torch.tensor(
                [[[step_frac, 1.0 - step_frac]]], device=images.device, dtype=dtype
            ).expand(b, 1, 2)

            # 3. Dynamic residual features (with Plucker rays + depth) + 3D->2D sampling & two-scale trilinear grid splat
            residual = (images - fb_rgb).detach()
            fb_alpha_d = fb_alpha.detach()
            log_depth = torch.log1p(fb_depth.detach().clamp(min=0.0, max=100.0))
            plucker = _compute_plucker_rays(pose_snap.detach(), intrinsics, h, w).to(images.dtype)
            dyn_in = torch.cat([images, residual, fb_alpha_d, log_depth, plucker], dim=2).view(b * v, 14, h, w)
            dyn_map = self.dyn_encoder(dyn_in)
            _, c_d, hd, wd = dyn_map.shape
            dyn_map = dyn_map.view(b, v, c_d, hd, wd)

            if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                direct_obs, c_feat, c_dir, c_sup, f_feat, f_dir, f_sup = checkpoint(
                    self._project_and_splat,
                    state.xyz.detach(),
                    pose_snap.detach(),
                    intrinsics,
                    residual,
                    fb_alpha_d,
                    fb_depth,
                    static_map,
                    dyn_map,
                    scene_min,
                    scene_scale,
                    use_reentrant=False,
                )
            else:
                direct_obs, c_feat, c_dir, c_sup, f_feat, f_dir, f_sup = self._project_and_splat(
                    state.xyz, pose_snap, intrinsics, residual, fb_alpha_d, fb_depth,
                    static_map, dyn_map, scene_min, scene_scale,
                )

            # 4. Inject per-view camera gradient embedding into BOTH 8^3 and 16^3 view-cell writes!
            c_cam = cam_grad_emb.unsqueeze(2).expand(b, v, c_feat.shape[2], self.cam_grad_dim)
            f_cam = cam_grad_emb.unsqueeze(2).expand(b, v, f_feat.shape[2], self.cam_grad_dim)
            c_read, v_sum_c, fw_c = self.grid_ttt.write_and_read_grid(
                torch.cat([c_feat, c_cam], dim=-1),
                c_dir, c_sup, self.grid_ttt.coarse_centers, fw_c, reset_memory=self.reset_memory,
            )
            f_read, _, fw_f = self.grid_ttt.write_and_read_grid(
                torch.cat([f_feat, f_cam], dim=-1),
                f_dir, f_sup, self.grid_ttt.fine_centers, fw_f, reset_memory=self.reset_memory,
            )

            # 5. 3D spatial gradient preconditioning (point-wise direct skip + 3x3x3 Conv3d on 8^3 & 16^3)
            if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                gs_grad_direct, c_grad_grid, f_grad_grid = checkpoint(
                    self.grad_precond.forward_gaussian_grads,
                    gs_grad_feat,
                    gs_active,
                    state.xyz.detach(),
                    scene_min,
                    scene_scale,
                    self.chunk_size,
                    use_reentrant=False,
                )
            else:
                gs_grad_direct, c_grad_grid, f_grad_grid = self.grad_precond.forward_gaussian_grads(
                    gs_grad_feat, gs_active, state.xyz, scene_min, scene_scale, self.chunk_size
                )

            # 6. Joint simultaneous updates of Gaussians AND Camera Poses
            if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                state = checkpoint(
                    self._update_gaussians_chunked,
                    state,
                    c_read,
                    f_read,
                    c_grad_grid,
                    f_grad_grid,
                    gs_grad_direct,
                    gs_grad_feat,
                    gs_adam_dir,
                    direct_obs,
                    step_code,
                    scene_min,
                    scene_scale,
                    scene_extent,
                    use_reentrant=False,
                )
            else:
                state = self._update_gaussians_chunked(
                    state, c_read, f_read, c_grad_grid, f_grad_grid,
                    gs_grad_direct, gs_grad_feat, gs_adam_dir, direct_obs, step_code,
                    scene_min, scene_scale, scene_extent,
                )

            if self.pose_refiner is not None:
                sc_v = step_code.expand(b, v, 2)
                pose_tokens = torch.cat([v_sum_c, cam_grad_emb, sc_v], dim=-1)  # (B, V, 162)
                c2w, d_pose = self.pose_refiner(
                    pose_tokens, cam_adam_dir, pose_snap, scene_extent, init_max_cam_dist, anchor_first_view=True
                )
                pose_deltas.append(d_pose)

            post_states.append(state)
            post_poses.append(c2w)

            # 7. Post-update renders (only final step if `inference_final_only=True`)
            is_last = step_i == num_steps
            if not inference_final_only:
                obs_rgb_post, _ = render_fn(state, c2w, intrinsics, h, w, exclude_source_view=False)
                post_obs_renders.append(obs_rgb_post)
                if target_c2w is not None and target_intrinsics is not None:
                    t_rgb, _ = render_fn(state, target_c2w, target_intrinsics, h, w, exclude_source_view=False)
                    post_target_renders.append(t_rgb)
            elif is_last and target_c2w is not None and target_intrinsics is not None:
                t_rgb, _ = render_fn(state, target_c2w, target_intrinsics, h, w, exclude_source_view=False)
                post_target_renders.append(t_rgb)

        next_carry = LoopCarryStateV4(
            state=state,
            c2w=c2w,
            fast_weights=(fw_c, fw_f),
            moments=moments,
            scene_min=scene_min,
            scene_scale=scene_scale,
            scene_extent=scene_extent,
            init_max_cam_dist=init_max_cam_dist,
        )
        aux = {
            "post_obs_renders": post_obs_renders,
            "post_target_renders": post_target_renders,
            "post_states": post_states,
            "post_poses": post_poses,
            "pose_deltas": pose_deltas,
        }
        return next_carry, aux

    def forward(
        self,
        images: torch.Tensor,
        init_c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        target_c2w: Optional[torch.Tensor] = None,
        target_intrinsics: Optional[torch.Tensor] = None,
        init_state: Optional[GaussianState] = None,
        init_depth: Optional[torch.Tensor] = None,
        native_feat_map: Optional[torch.Tensor] = None,
        renderer: Optional[Callable] = None,
        num_loops: Optional[int] = None,
        inference_final_only: bool = False,
    ) -> PipelineOutput:
        assert init_state is not None, "PoseFreeTTTGSv4 requires init_state from YoNoSplatAdapter."
        _, _, _, h, w = images.shape
        render_fn = renderer if renderer is not None else render_gaussians_cpu_test
        k_steps = self.num_loops if num_loops is None else num_loops

        init_target_render = None
        if (not inference_final_only) and target_c2w is not None and target_intrinsics is not None:
            init_target_render, _ = render_fn(init_state, target_c2w, target_intrinsics, h, w, exclude_source_view=False)

        static_map = self.encode_static(images, native_feat_map)
        carry = self.init_carry(init_state, init_c2w)
        carry, aux = self.run_window(
            images=images,
            intrinsics=intrinsics,
            static_map=static_map,
            carry=carry,
            num_steps=k_steps,
            target_c2w=target_c2w,
            target_intrinsics=target_intrinsics,
            init_depth=init_depth,
            renderer=render_fn,
            inference_final_only=inference_final_only,
        )

        return PipelineOutput(
            init_state=init_state,
            init_pose=init_c2w,
            post_states=[carry.state],
            post_poses=[carry.c2w],
            pose_deltas=aux["pose_deltas"],
            post_obs_renders=aux["post_obs_renders"],
            post_obs_alphas=[],
            post_target_renders=aux["post_target_renders"] if target_c2w is not None else None,
            post_target_alphas=None,
            init_target_render=init_target_render,
            uncertainty_maps=[],
            keep_probs=[],
        )
