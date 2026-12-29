"""Lightweight SE(3) camera pose residual refiner for pose-free 3DGS loops.

Uses consistent right-multiplied (body-frame) SE(3) increments:
    T' = T @ Delta_T  =>  R' = R @ dR,  t' = t + R @ dt
with an axis-angle (Rodrigues) rotation vector whose Euclidean angle norm is
explicitly bounded by max_rot_rad, initialized strictly to zero (exact identity).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def axis_angle_to_matrix(rotvec: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle vectors (..., 3) to SO(3) rotation matrices (..., 3, 3) via Rodrigues."""
    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True)  # (..., 1)
    small = theta < 1e-4
    safe_theta = torch.where(small, torch.ones_like(theta), theta)

    # Taylor series near 0: sin(t)/t ~ 1 - t^2/6, (1 - cos(t))/t^2 ~ 1/2 - t^2/24
    t2 = theta * theta
    a = torch.where(small, 1.0 - t2 / 6.0, torch.sin(safe_theta) / safe_theta)
    b = torch.where(small, 0.5 - t2 / 24.0, (1.0 - torch.cos(safe_theta)) / (safe_theta * safe_theta))

    wx, wy, wz = rotvec[..., 0], rotvec[..., 1], rotvec[..., 2]
    zero = torch.zeros_like(wx)
    K = torch.stack(
        [
            torch.stack([zero, -wz, wy], dim=-1),
            torch.stack([wz, zero, -wx], dim=-1),
            torch.stack([-wy, wx, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand_as(K)
    return eye + a.unsqueeze(-1) * K + b.unsqueeze(-1) * torch.matmul(K, K)


class PoseResidualRefiner(nn.Module):
    """Predicts per-view body-frame SE(3) delta poses from pooled view feedback tokens."""

    def __init__(
        self,
        dim: int = 256,
        max_rot_rad: float = 0.05,
        max_trans_step: float = 0.05,
    ) -> None:
        super().__init__()
        self.max_rot_rad = max_rot_rad
        self.max_trans_step = max_trans_step
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 6),  # axis-angle rotvec(3) + body-frame translation(3)
        )
        # Zero-init final layer so initial delta is exact SE(3) identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def _bound_norm(vec: torch.Tensor, max_norm: float) -> torch.Tensor:
        norm = torch.linalg.norm(vec, dim=-1, keepdim=True)
        scale = torch.where(
            norm > 1e-6,
            (max_norm * torch.tanh(norm / max(max_norm, 1e-6))) / norm.clamp(min=1e-6),
            torch.ones_like(norm),
        )
        return vec * scale

    def forward(
        self,
        view_tokens: torch.Tensor,
        c2w: torch.Tensor,
        anchor_first_view: bool = True,
        scene_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply bounded right-multiplied SE(3) increment: T' = T @ Delta_T.

        Args:
            view_tokens: (B, V, D) per-view pooled tokens.
            c2w: (B, V, 4, 4) current camera-to-world matrices.
            anchor_first_view: Keep view 0 fixed as canonical frame.
            scene_scale: Normalization scale factor for translation step.

        Returns:
            updated_c2w: (B, V, 4, 4)
            delta_raw: (B, V, 6) bounded [rotvec, trans_body] for L2 anchoring.
        """
        raw = self.net(view_tokens)
        d_rotvec = self._bound_norm(raw[..., :3], self.max_rot_rad)
        d_trans_body = self._bound_norm(raw[..., 3:6], self.max_trans_step * scene_scale)

        if anchor_first_view and c2w.shape[1] > 0:
            mask = torch.ones_like(d_rotvec[..., :1])
            mask[:, 0, :] = 0.0
            d_rotvec = d_rotvec * mask
            d_trans_body = d_trans_body * mask

        dR = axis_angle_to_matrix(d_rotvec)  # (B, V, 3, 3)
        R_cur = c2w[..., :3, :3]
        t_cur = c2w[..., :3, 3]

        # Consistent body-frame SE(3) right composition: T' = T @ Delta_T
        R_new = torch.matmul(R_cur, dR)
        t_new = t_cur + torch.matmul(R_cur, d_trans_body.unsqueeze(-1)).squeeze(-1)

        updated = c2w.clone()
        updated[..., :3, :3] = R_new
        updated[..., :3, 3] = t_new
        delta_raw = torch.cat([d_rotvec, d_trans_body], dim=-1)
        return updated, delta_raw
