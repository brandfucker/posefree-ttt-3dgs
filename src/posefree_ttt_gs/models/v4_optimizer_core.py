"""OpenEvolve-Ready Core Algorithm for PoseFree-TTT-3DGS v4 (Gen 1 — v4.1):
Joint First-Order Learned Spatially-Preconditioned Trust-Region Optimizer.

All evolutionary mutations are strictly isolated inside the
`# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` region below, while preserving:
- Exact 1-bit `use_grad_probe` ON/OFF ablation switch (same capacity, weights, caps, loss).
- Exact per-block active-support RMS normalization & empty-support zeroing.
- Exact Step-0 FP32 identity (`0.0000 dB` change before training) and bounded update caps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaptive_gs import GaussianState
from .pose_refiner import axis_angle_to_matrix


def axis_angle_to_quat_wxyz(rotvec: torch.Tensor) -> torch.Tensor:
    """Smooth Rodrigues map from axis-angle `(..., 3)` (radians) to unit `wxyz` quaternion `(..., 4)`.

    Uses exact Taylor series near `||rotvec|| == 0` so analytical derivatives at zero are
    strictly finite and exact: d/d(rotvec)|_0 = [0, 0.5 * I_3].
    """
    theta2 = (rotvec * rotvec).sum(dim=-1, keepdim=True)
    small = theta2 < 1e-8
    safe_theta = torch.sqrt(torch.where(small, torch.ones_like(theta2), theta2))
    half_theta = 0.5 * safe_theta
    w = torch.where(small, 1.0 - 0.125 * theta2, torch.cos(half_theta))
    s = torch.where(small, 0.5 - theta2 / 48.0, torch.sin(half_theta) / safe_theta)
    return torch.cat([w, rotvec * s], dim=-1)


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of `wxyz` quaternions `(..., 4) x (..., 4) -> (..., 4)`."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def bound_vector_norm(vec: torch.Tensor, max_norm: torch.Tensor | float) -> torch.Tensor:
    """Smoothly map O(1) raw vector `vec` to L2 norm `< max_norm` with slope `max_norm` at 0.

    v4.1 fix: `max_norm * tanh(||vec||) * (vec / ||vec||)` keeps raw MLP outputs O(1) across
    all parameter blocks (fixes v4.0's 100x slope mismatch on `head_xyz` and `pose_refiner`!).
    """
    norm = torch.linalg.norm(vec, dim=-1, keepdim=True)
    if not torch.is_tensor(max_norm):
        max_norm_t = torch.tensor(float(max_norm), device=vec.device, dtype=vec.dtype)
    else:
        max_norm_t = max_norm.to(device=vec.device, dtype=vec.dtype)
    # Near zero: tanh(n) / n ~ 1 - n^2/3, so output = max_norm * vec (exact slope = max_norm!)
    small = norm < 1e-4
    safe_norm = torch.where(small, torch.ones_like(norm), norm)
    factor = torch.where(small, 1.0 - (norm * norm) / 3.0, torch.tanh(safe_norm) / safe_norm)
    return vec * (max_norm_t * factor)


@dataclass
class RawFirstOrderGrads:
    """Analytical first-order context rendering gradients in local tangent coordinates (FP32)."""

    g_xyz: torch.Tensor          # (B, N, 3)  dL / d(mu / E)
    g_log_scales: torch.Tensor   # (B, N, 3)  dL / d(log s)
    g_rot: torch.Tensor          # (B, N, 3)  dL / d(delta_theta)
    g_opacity: torch.Tensor      # (B, N, 1)  dL / d(logit alpha)
    g_sh: torch.Tensor           # (B, N, S, 3) dL / d(SH)
    g_cam_rot: torch.Tensor      # (B, V, 3)  dL / d(xi_rot)  (view 0 == 0)
    g_cam_trans: torch.Tensor    # (B, V, 3)  dL / d(xi_trans / E)  (view 0 == 0)
    active_gs_mask: torch.Tensor # (B, N, 1)  1.0 if Gaussian received non-zero render gradient


@dataclass
class OptimizerMomentState:
    """Short-horizon Adam-style running first & second moments over normalized gradients (FP32)."""

    gs_m: torch.Tensor      # (B, N, 14) [xyz(3), log_s(3), rot(3), opa(1), sh_dc(3), sh_hi(1)]
    gs_v: torch.Tensor      # (B, N, 14)
    cam_m: torch.Tensor     # (B, V, 6)  [cam_rot(3), cam_trans(3)]
    cam_v: torch.Tensor     # (B, V, 6)
    step: int = 0

    def detach(self) -> "OptimizerMomentState":
        return OptimizerMomentState(
            gs_m=self.gs_m.detach(),
            gs_v=self.gs_v.detach(),
            cam_m=self.cam_m.detach(),
            cam_v=self.cam_v.detach(),
            step=self.step,
        )


def init_moment_state(b: int, n: int, v: int, device: torch.device) -> OptimizerMomentState:
    return OptimizerMomentState(
        gs_m=torch.zeros((b, n, 14), device=device, dtype=torch.float32),
        gs_v=torch.zeros((b, n, 14), device=device, dtype=torch.float32),
        cam_m=torch.zeros((b, v, 6), device=device, dtype=torch.float32),
        cam_v=torch.zeros((b, v, 6), device=device, dtype=torch.float32),
        step=0,
    )


def trilinear_indices_and_weights(
    xyz: torch.Tensor,          # (B, M, 3)
    scene_min: torch.Tensor,    # (B, 1, 3)
    scene_scale: torch.Tensor,  # (B, 1, 3)
    grid_res: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return 8 corner flat cell indices `(B, M, 8)` and trilinear weights `(B, M, 8)`."""
    u = ((xyz - scene_min) / scene_scale.clamp(min=1e-4)).clamp(0.0, 1.0) * float(grid_res - 1)
    u = u.clamp(0.0, float(grid_res - 1) - 1e-4)
    i0 = torch.floor(u).long()
    i1 = (i0 + 1).clamp(max=grid_res - 1)
    f = u - i0.to(u.dtype)
    o = 1.0 - f

    r2 = grid_res * grid_res
    r1 = grid_res
    x0, y0, z0 = i0[..., 0] * r2, i0[..., 1] * r1, i0[..., 2]
    x1, y1, z1 = i1[..., 0] * r2, i1[..., 1] * r1, i1[..., 2]

    idx = torch.stack(
        [
            x0 + y0 + z0,
            x0 + y0 + z1,
            x0 + y1 + z0,
            x0 + y1 + z1,
            x1 + y0 + z0,
            x1 + y0 + z1,
            x1 + y1 + z0,
            x1 + y1 + z1,
        ],
        dim=-1,
    )
    ox, oy, oz = o[..., 0], o[..., 1], o[..., 2]
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    wts = torch.stack(
        [
            ox * oy * oz,
            ox * oy * fz,
            ox * fy * oz,
            ox * fy * fz,
            fx * oy * oz,
            fx * oy * fz,
            fx * fy * oz,
            fx * fy * fz,
        ],
        dim=-1,
    )
    return idx, wts


# EVOLVE-BLOCK-START
def _rms_normalize_block(
    g: torch.Tensor,             # (B, K, ...)
    support_mask: torch.Tensor,  # (B, K, 1, ...) broadcastable to g
    eps: float = 1e-12,
    clip_val: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-scene active-support RMS normalization."""
    b = g.shape[0]
    g_f = torch.nan_to_num(g.float(), nan=0.0, posinf=0.0, neginf=0.0)
    mask_f = support_mask.float().expand_as(g_f)
    g_masked = g_f * mask_f
    denom = mask_f.reshape(b, -1).sum(dim=-1)
    has_sup = (denom > 0.5).float()
    mean_sq = (g_masked * g_masked).reshape(b, -1).sum(dim=-1) / denom.clamp(min=1.0)
    s_b = torch.sqrt(mean_sq.clamp(min=0.0))

    view_shape = [b] + [1] * (g_f.ndim - 1)
    s_b_v = s_b.view(*view_shape)
    has_v = has_sup.view(*view_shape)

    g_norm = (g_masked / (s_b_v + eps)).clamp(-clip_val, clip_val) * has_v
    log_rms = (torch.log(s_b + eps) * has_sup).view(b, 1)
    return g_norm, log_rms


def normalize_and_accumulate_grads(
    raw: RawFirstOrderGrads,
    moments: OptimizerMomentState,
    use_grad_probe: bool,
    out_dtype: torch.dtype,
    beta1: float = 0.60,
    beta2: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, OptimizerMomentState]:
    """Normalize per-block first-order gradients, update Adam-style moments, and apply 1-bit ON/OFF gate.

    Returns:
      - `gs_grad_feat`:  `(B, N, 34)` [g_norm(14), adam_dir(14), log_rms_blocks(6)]
      - `gs_adam_dir`:   `(B, N, 14)` bias-corrected Adam-preconditioned descent direction
      - `cam_grad_feat`: `(B, V, 14)` [cam_g_norm(6), cam_adam_dir(6), log_rms_cam(2)]
      - `cam_adam_dir`:  `(B, V, 6)`  bias-corrected camera Adam-preconditioned direction
      - `gs_active`:     `(B, N, 1)`  active Gaussian render-contribution mask (gated)
      - `next_moments`:  updated FP32 `OptimizerMomentState`
    """
    b, n, _ = raw.g_xyz.shape
    v = raw.g_cam_rot.shape[1]
    gate = 1.0 if use_grad_probe else 0.0

    gs_sup = raw.active_gs_mask.float()
    g_xyz_n, lr_xyz = _rms_normalize_block(raw.g_xyz, gs_sup)
    g_s_n, lr_s = _rms_normalize_block(raw.g_log_scales, gs_sup)
    g_r_n, lr_r = _rms_normalize_block(raw.g_rot, gs_sup)
    g_o_n, lr_o = _rms_normalize_block(raw.g_opacity, gs_sup)

    g_sh_dc = raw.g_sh[:, :, 0, :]
    g_dc_n, lr_dc = _rms_normalize_block(g_sh_dc, gs_sup)

    if raw.g_sh.shape[2] > 1:
        g_sh_hi = raw.g_sh[:, :, 1:, :].reshape(b, n, -1)
        g_hi_n, lr_hi = _rms_normalize_block(g_sh_hi, gs_sup)
        g_hi_mag = torch.linalg.norm(g_hi_n, dim=-1, keepdim=True).clamp(0.0, 5.0)
    else:
        g_hi_mag = torch.zeros((b, n, 1), device=raw.g_xyz.device, dtype=torch.float32)
        lr_hi = torch.zeros((b, 1), device=raw.g_xyz.device, dtype=torch.float32)

    gs_g_raw = torch.cat([g_xyz_n, g_s_n, g_r_n, g_o_n, g_dc_n, g_hi_mag], dim=-1)  # (B, N, 14)

    cam_sup = torch.ones((b, v, 1), device=raw.g_cam_rot.device, dtype=torch.float32)
    if v > 0:
        cam_sup[:, 0, :] = 0.0
    g_cr_n, lr_cr = _rms_normalize_block(raw.g_cam_rot, cam_sup)
    g_ct_n, lr_ct = _rms_normalize_block(raw.g_cam_trans, cam_sup)
    cam_g_raw = torch.cat([g_cr_n, g_ct_n], dim=-1) * cam_sup  # (B, V, 6)

    # Update short-horizon FP32 Adam moments (bias-corrected for K=4)
    t_next = moments.step + 1
    bc1 = 1.0 - (beta1 ** t_next)
    bc2 = 1.0 - (beta2 ** t_next)

    gs_m_new = beta1 * moments.gs_m + (1.0 - beta1) * gs_g_raw
    gs_v_new = beta2 * moments.gs_v + (1.0 - beta2) * (gs_g_raw * gs_g_raw)
    gs_dir = ((gs_m_new / bc1) / (torch.sqrt((gs_v_new / bc2).clamp(min=0.0)) + 1e-4)).clamp(-3.0, 3.0) * gs_sup

    cam_m_new = beta1 * moments.cam_m + (1.0 - beta1) * cam_g_raw
    cam_v_new = beta2 * moments.cam_v + (1.0 - beta2) * (cam_g_raw * cam_g_raw)
    cam_dir = ((cam_m_new / bc1) / (torch.sqrt((cam_v_new / bc2).clamp(min=0.0)) + 1e-4)).clamp(-3.0, 3.0) * cam_sup

    gs_log_rms = (torch.cat([lr_xyz, lr_s, lr_r, lr_o, lr_dc, lr_hi], dim=-1) * 0.1).unsqueeze(1).expand(b, n, 6)
    cam_log_rms = (torch.cat([lr_cr, lr_ct], dim=-1) * 0.1).unsqueeze(1).expand(b, v, 2) * cam_sup

    gs_grad_feat = torch.cat([gs_g_raw, gs_dir, gs_log_rms], dim=-1)      # (B, N, 34)
    cam_grad_feat = torch.cat([cam_g_raw, cam_dir, cam_log_rms], dim=-1)  # (B, V, 14)

    # Single 1-bit ablation switch right before gradient encoding!
    gs_grad_feat = (gs_grad_feat * gate).to(out_dtype)
    gs_adam_dir = (gs_dir * gate).to(out_dtype)
    cam_grad_feat = (cam_grad_feat * gate).to(out_dtype)
    cam_adam_dir = (cam_dir * gate).to(out_dtype)
    gs_active = (gs_sup * gate).to(out_dtype)

    next_moments = OptimizerMomentState(
        gs_m=gs_m_new * gate,
        gs_v=gs_v_new * gate,
        cam_m=cam_m_new * gate,
        cam_v=cam_v_new * gate,
        step=t_next,
    )
    return gs_grad_feat, gs_adam_dir, cam_grad_feat, cam_adam_dir, gs_active, next_moments


class SpatialGradPreconditioner(nn.Module):
    """Joint First-Order 3D Spatial Preconditioner (v4.1).

    Encodes current + Adam-moment gradients for both Gaussians and cameras, splats Gaussian
    gradient features into 8^3 and 16^3 3D grids, applies 3x3x3 neighborhood Conv3d residual
    blocks, and returns point-wise direct skip + spatially-preconditioned 3D gradient grids.
    """

    def __init__(
        self,
        gs_grad_in_dim: int = 34,
        cam_grad_in_dim: int = 14,
        grad_dim: int = 32,
        cam_grad_dim: int = 32,
        coarse_res: int = 8,
        fine_res: int = 16,
    ) -> None:
        super().__init__()
        self.grad_dim = grad_dim
        self.cam_grad_dim = cam_grad_dim
        self.coarse_res = coarse_res
        self.fine_res = fine_res

        self.gs_grad_enc = nn.Sequential(
            nn.Linear(gs_grad_in_dim, grad_dim, bias=False),
            nn.GELU(),
            nn.Linear(grad_dim, grad_dim, bias=False),
            nn.GELU(),
        )
        self.cam_grad_enc = nn.Sequential(
            nn.Linear(cam_grad_in_dim, cam_grad_dim, bias=False),
            nn.GELU(),
            nn.Linear(cam_grad_dim, cam_grad_dim, bias=False),
            nn.GELU(),
        )
        self.coarse_conv3d = nn.Sequential(
            nn.Conv3d(grad_dim, grad_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv3d(grad_dim, grad_dim, kernel_size=3, padding=1, bias=False),
        )
        self.fine_conv3d = nn.Sequential(
            nn.Conv3d(grad_dim, grad_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv3d(grad_dim, grad_dim, kernel_size=3, padding=1, bias=False),
        )
        nn.init.zeros_(self.coarse_conv3d[-1].weight)
        nn.init.zeros_(self.fine_conv3d[-1].weight)

    def encode_camera_grads(self, cam_grad_feat: torch.Tensor) -> torch.Tensor:
        return self.cam_grad_enc(cam_grad_feat)

    def forward_gaussian_grads(
        self,
        gs_grad_feat: torch.Tensor,  # (B, N, 34)
        gs_active: torch.Tensor,     # (B, N, 1)
        xyz: torch.Tensor,           # (B, N, 3) detached
        scene_min: torch.Tensor,     # (B, 1, 3)
        scene_scale: torch.Tensor,   # (B, 1, 3)
        chunk_size: int = 65536,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = xyz.shape
        device = xyz.device
        orig_dtype = gs_grad_feat.dtype
        d = self.grad_dim
        c_coarse = self.coarse_res ** 3
        c_fine = self.fine_res ** 3

        coarse_sum = torch.zeros((b, c_coarse, d), device=device, dtype=torch.float32)
        coarse_sup = torch.zeros((b, c_coarse, 1), device=device, dtype=torch.float32)
        fine_sum = torch.zeros((b, c_fine, d), device=device, dtype=torch.float32)
        fine_sup = torch.zeros((b, c_fine, 1), device=device, dtype=torch.float32)

        smin_f = scene_min.float()
        sscale_f = scene_scale.float()

        direct_chunks = []
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            g_enc = self.gs_grad_enc(gs_grad_feat[:, start:end])
            direct_chunks.append(g_enc)

            pts = xyz[:, start:end].detach().float()
            w_act = gs_active[:, start:end].float()
            g_f = g_enc.float() * w_act

            for grid_res, g_sum, g_sup in (
                (self.coarse_res, coarse_sum, coarse_sup),
                (self.fine_res, fine_sum, fine_sup),
            ):
                c_idx, c_wts = trilinear_indices_and_weights(pts, smin_f, sscale_f, grid_res)
                for corner in range(8):
                    ci = c_idx[:, :, corner]
                    cw = c_wts[:, :, corner : corner + 1]
                    g_sum.scatter_add_(1, ci.unsqueeze(-1).expand(-1, -1, d), g_f * cw)
                    g_sup.scatter_add_(1, ci.unsqueeze(-1), w_act * cw)

        gs_grad_direct = torch.cat(direct_chunks, dim=1)

        def _conv_grid(g_sum, g_sup, res: int, conv: nn.Module) -> torch.Tensor:
            valid = (g_sup > 1e-4).float()
            cell = ((g_sum / g_sup.clamp(min=1e-4)) * valid).to(orig_dtype)
            vol = cell.transpose(1, 2).reshape(b, d, res, res, res)
            vol_out = vol + conv(vol)
            return vol_out.reshape(b, d, res ** 3).transpose(1, 2).contiguous()

        coarse_grid_flat = _conv_grid(coarse_sum, coarse_sup, self.coarse_res, self.coarse_conv3d)
        fine_grid_flat = _conv_grid(fine_sum, fine_sup, self.fine_res, self.fine_conv3d)
        return gs_grad_direct, coarse_grid_flat, fine_grid_flat


class DecoupledAttributeDeltaHead(nn.Module):
    """Per-attribute decoupled update heads with Explicit Learned Trust-Region Descent Skip (v4.1).

    For each attribute block b in {xyz, scale, rot, opacity, sh}:
      delta_b = -alpha_b(h) * d_adam_b + Head_b(h, g_b, d_adam_b)
    where `alpha_b(h) = tanh(step_gate_b(h))` is zero-initialized (exact Step-0 identity!),
    so each Gaussian immediately learns an adaptive per-attribute trust-region step size along
    the Adam-preconditioned descent direction PLUS a 3D spatial prior residual correction!
    When `use_grad_probe=False`, `d_adam_b == 0` identically (exact 1-bit ON/OFF parity).
    """

    def __init__(self, feat_dim: int = 96, hidden_dim: int = 48, sh_coeffs_count: int = 1) -> None:
        super().__init__()
        self.sh_coeffs_count = sh_coeffs_count
        # Residual correction heads taking [h, g_norm_b, d_adam_b]
        self.head_xyz = self._make_head(feat_dim + 6, hidden_dim, 3)
        self.head_scale = self._make_head(feat_dim + 6, hidden_dim, 3)
        self.head_rot = self._make_head(feat_dim + 6, hidden_dim, 3)
        self.head_opa = self._make_head(feat_dim + 2, hidden_dim, 1)
        self.head_sh = self._make_head(feat_dim + 8, hidden_dim, 3 * sh_coeffs_count)

        # Learned per-Gaussian, per-attribute trust-region step-size gates (zero-init -> exact Step-0 identity!)
        self.trust_gates = nn.Linear(feat_dim, 5, bias=False)
        nn.init.zeros_(self.trust_gates.weight)

    @staticmethod
    def _make_head(in_d: int, hid_d: int, out_d: int) -> nn.Sequential:
        net = nn.Sequential(
            nn.Linear(in_d, hid_d, bias=False),
            nn.GELU(),
            nn.Linear(hid_d, out_d, bias=False),
        )
        nn.init.zeros_(net[-1].weight)
        return net

    def forward(
        self,
        h: torch.Tensor,            # (B, M, feat_dim)
        gs_grad_feat: torch.Tensor, # (B, M, 34) [g_norm(0:14), adam_dir(14:28), log_rms(28:34)]
        gs_adam_dir: torch.Tensor,  # (B, M, 14)
    ) -> torch.Tensor:
        # Adaptive trust-region step size in (-1, 1), starts at exact 0.0 -> learns positive descent step immediately!
        gates = torch.tanh(self.trust_gates(h))  # (B, M, 5)
        a_xyz = gates[..., 0:1]
        a_scl = gates[..., 1:2]
        a_rot = gates[..., 2:3]
        a_opa = gates[..., 3:4]
        a_sh = gates[..., 4:5]

        d_xyz = -a_xyz * gs_adam_dir[..., 0:3] + self.head_xyz(
            torch.cat([h, gs_grad_feat[..., 0:3], gs_adam_dir[..., 0:3]], dim=-1)
        )
        d_scale = -a_scl * gs_adam_dir[..., 3:6] + self.head_scale(
            torch.cat([h, gs_grad_feat[..., 3:6], gs_adam_dir[..., 3:6]], dim=-1)
        )
        d_rot = -a_rot * gs_adam_dir[..., 6:9] + self.head_rot(
            torch.cat([h, gs_grad_feat[..., 6:9], gs_adam_dir[..., 6:9]], dim=-1)
        )
        d_opa = -a_opa * gs_adam_dir[..., 9:10] + self.head_opa(
            torch.cat([h, gs_grad_feat[..., 9:10], gs_adam_dir[..., 9:10]], dim=-1)
        )
        sh_res = self.head_sh(
            torch.cat([h, gs_grad_feat[..., 10:14], gs_adam_dir[..., 10:14]], dim=-1)
        )
        # Apply direct trust-region descent skip on DC SH channels (0:3)
        if self.sh_coeffs_count == 1:
            d_sh = -a_sh * gs_adam_dir[..., 10:13] + sh_res
        else:
            dc_skip = -a_sh * gs_adam_dir[..., 10:13]
            d_sh = torch.cat([dc_skip + sh_res[..., :3], sh_res[..., 3:]], dim=-1)

        return torch.cat([d_xyz, d_scale, d_rot, d_opa, d_sh], dim=-1)


def apply_bounded_gaussian_update(
    state: GaussianState,
    delta: torch.Tensor,          # (B, N, 10 + 3*S): O(1) raw tangent deltas
    next_rec: torch.Tensor,       # (B, N, rec_dim)
    scene_extent: torch.Tensor,   # (B, 1, 1)
    sh_coeffs_count: int,
) -> GaussianState:
    """Apply pre-registered bounded updates strictly in FP32 with well-conditioned O(1) slopes."""
    b, n, _ = state.xyz.shape
    with torch.amp.autocast(device_type=state.xyz.device.type, enabled=False):
        delta_f = delta.float()
        ext_f = scene_extent.float()
        d_xyz = bound_vector_norm(delta_f[..., 0:3], 0.02 * ext_f)
        d_log_s = torch.tanh(delta_f[..., 3:6]) * 0.25
        d_rotvec = bound_vector_norm(delta_f[..., 6:9], 0.05)
        d_opa = torch.tanh(delta_f[..., 9:10]) * 0.50

        d_q = axis_angle_to_quat_wxyz(d_rotvec)
        new_q = F.normalize(quat_mul_wxyz(state.rotations.float(), d_q), dim=-1, eps=1e-6)

        sh_delta = delta_f[..., 10:].view(b, n, sh_coeffs_count, 3)
        sh_scale = torch.full((1, 1, sh_coeffs_count, 1), 0.10, device=delta.device, dtype=torch.float32)
        sh_scale[:, :, 0, :] = 0.25
        new_sh = state.sh_coeffs.float() + torch.tanh(sh_delta) * sh_scale

        new_xyz = state.xyz.float() + d_xyz
        new_ls = (state.log_scales.float() + d_log_s).clamp(-20.0, 4.0)
        new_op = (state.opacity_logits.float() + d_opa).clamp(-8.0, 8.0)

    return GaussianState(
        xyz=new_xyz.to(state.xyz.dtype),
        log_scales=new_ls.to(state.log_scales.dtype),
        rotations=new_q.to(state.rotations.dtype),
        opacity_logits=new_op.to(state.opacity_logits.dtype),
        sh_coeffs=new_sh.to(state.sh_coeffs.dtype),
        features=next_rec,
        keep_prob=None,
        source_view_id=state.source_view_id,
        is_newborn=None,
    )


class JointPoseUpdateHead(nn.Module):
    """First-camera-anchored body-frame SE(3) pose head with trust-region descent skip (v4.1).

    Pre-registered bounds per step:
      - rotation angle L2 norm:       <= 0.01 rad
      - body-frame translation norm:  <= 0.005 * E
    Fixed O(1) slope via updated `bound_vector_norm` + direct `-alpha_cam * cam_adam_dir` highway!
    """

    def __init__(
        self,
        in_dim: int,
        max_rot_rad: float = 0.01,
        max_trans_rel: float = 0.005,
    ) -> None:
        super().__init__()
        self.max_rot_rad = max_rot_rad
        self.max_trans_rel = max_trans_rel
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim // 2),
            nn.GELU(),
            nn.Linear(in_dim // 2, 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.cam_trust_gate = nn.Linear(in_dim, 2, bias=False)
        nn.init.zeros_(self.cam_trust_gate.weight)

    def forward(
        self,
        view_tokens: torch.Tensor,         # (B, V, in_dim)
        cam_adam_dir: torch.Tensor,        # (B, V, 6) [rot(3), trans(3)] (zero when OFF)
        c2w: torch.Tensor,                 # (B, V, 4, 4)
        scene_extent: torch.Tensor,        # (B, 1, 1)
        init_max_cam_dist: torch.Tensor,   # (B, 1)
        anchor_first_view: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=c2w.device.type, enabled=False):
            vt_f = view_tokens.float()
            cd_f = cam_adam_dir.float()
            raw = self.net(vt_f)
            c_gate = torch.tanh(self.cam_trust_gate(vt_f))  # (B, V, 2), zero-init
            raw_rot = -c_gate[..., 0:1] * cd_f[..., 0:3] + raw[..., 0:3]
            raw_trans = -c_gate[..., 1:2] * cd_f[..., 3:6] + raw[..., 3:6]

            ext_f = scene_extent.float()
            d_rot = bound_vector_norm(raw_rot, self.max_rot_rad)
            d_trans = bound_vector_norm(raw_trans, self.max_trans_rel * ext_f)

            if anchor_first_view and c2w.shape[1] > 0:
                mask = torch.ones_like(d_rot[..., :1])
                mask[:, 0, :] = 0.0
                d_rot = d_rot * mask
                d_trans = d_trans * mask

            dR = axis_angle_to_matrix(d_rot)
            R_cur = c2w.float()[..., :3, :3]
            t_cur = c2w.float()[..., :3, 3]

            R_new = torch.matmul(R_cur, dR)
            t_new = t_cur + torch.matmul(R_cur, d_trans.unsqueeze(-1)).squeeze(-1)

            if anchor_first_view and c2w.shape[1] >= 2:
                t0 = t_new[:, 0:1, :]
                rel = t_new - t0
                dists = torch.linalg.norm(rel[:, 1:, :], dim=-1)
                cur_max = dists.amax(dim=-1, keepdim=True)
                valid_scale = (init_max_cam_dist > 1e-4) & (cur_max > 1e-6)
                scale = torch.where(
                    valid_scale,
                    init_max_cam_dist / cur_max.clamp(min=1e-6),
                    torch.ones_like(cur_max),
                )
                t_new = t0 + rel * scale.unsqueeze(-1)

            updated = c2w.float().clone()
            updated[..., :3, :3] = R_new
            updated[..., :3, 3] = t_new
            delta_raw = torch.cat([d_rot, d_trans], dim=-1)
        return updated.to(c2w.dtype), delta_raw
# EVOLVE-BLOCK-END
