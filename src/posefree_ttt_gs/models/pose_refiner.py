"""Lightweight SE(3) camera pose residual refiner for pose-free 3DGS loops.

Uses continuous 6D rotation representation (Zhou et al.) initialized to exact
identity so pretrained pose estimates from AnySplat / DA3 start unperturbed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation (..., 6) to orthonormal (..., 3, 3) matrices."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-6)
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2 - proj, dim=-1, eps=1e-6)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # columns [b1, b2, b3]


class PoseResidualRefiner(nn.Module):
    """Predicts per-view SE(3) delta poses from pooled view residual tokens."""

    def __init__(self, dim: int = 256, max_rot_step: float = 0.05, max_trans_step: float = 0.05) -> None:
        super().__init__()
        self.max_rot_step = max_rot_step
        self.max_trans_step = max_trans_step
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 9),  # 6D rotation delta + 3D translation delta
        )
        # Zero-init final layer so initial delta is exact identity SE(3)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("eye6d", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def forward(
        self,
        view_tokens: torch.Tensor,
        c2w: torch.Tensor,
        anchor_first_view: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply bounded SE(3) residual update to camera-to-world matrices.

        Args:
            view_tokens: (B, V, D) per-view pooled tokens from TTT optimizer.
            c2w: (B, V, 4, 4) current camera-to-world extrinsics.
            anchor_first_view: Keep view 0 fixed as canonical frame (NoPoSplat style).

        Returns:
            updated_c2w: (B, V, 4, 4)
            delta_raw: (B, V, 9) raw bounded deltas for L2 anchoring regularization.
        """
        raw = self.net(view_tokens)
        d_rot = torch.tanh(raw[..., :6]) * self.max_rot_step
        d_trans = torch.tanh(raw[..., 6:9]) * self.max_trans_step

        if anchor_first_view and c2w.shape[1] > 0:
            mask = torch.ones_like(d_rot[..., :1])
            mask[:, 0, :] = 0.0
            d_rot = d_rot * mask
            d_trans = d_trans * mask

        rot6d = self.eye6d.to(dtype=d_rot.dtype, device=d_rot.device) + d_rot
        dR = rot6d_to_matrix(rot6d)  # (B, V, 3, 3)

        R_cur = c2w[..., :3, :3]
        t_cur = c2w[..., :3, 3]
        R_new = torch.matmul(R_cur, dR)
        t_new = t_cur + d_trans

        updated = c2w.clone()
        updated[..., :3, :3] = R_new
        updated[..., :3, 3] = t_new
        delta_raw = torch.cat([d_rot, d_trans], dim=-1)
        return updated, delta_raw
