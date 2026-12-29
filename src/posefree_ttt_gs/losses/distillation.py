"""Uncertainty-gated offline diffusion distillation and multi-loop 3DGS losses.

Visible regions are strictly supervised by ground-truth observations (preserving PSNR),
while offline Difix3D+ / diffusion restorations supervise only high-uncertainty /
occluded regions via gating mask M_unc to prevent diffusion hallucinations from
degrading photometric fidelity.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.metrics import compute_ssim


class UncertaintyGatedDistillationLoss(nn.Module):
    """Multi-loop composite training loss for PoseFree-TTT-3DGS."""

    def __init__(
        self,
        gamma: float = 0.8,
        lambda_ssim: float = 0.2,
        lambda_novel_gt: float = 1.0,
        lambda_distill: float = 0.25,
        lambda_budget: float = 0.01,
        lambda_pose: float = 0.05,
        target_density: float = 0.6,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.lambda_ssim = lambda_ssim
        self.lambda_novel_gt = lambda_novel_gt
        self.lambda_distill = lambda_distill
        self.lambda_budget = lambda_budget
        self.lambda_pose = lambda_pose
        self.target_density = target_density

    def _photometric(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred, target: (B, V, 3, H, W)
        l1 = F.l1_loss(pred, target)
        b, v, c, h, w = pred.shape
        ssim_val = compute_ssim(pred.view(b * v, c, h, w), target.view(b * v, c, h, w))
        return (1.0 - self.lambda_ssim) * l1 + self.lambda_ssim * (1.0 - ssim_val)

    @staticmethod
    def _multiscale_grad_loss(
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Perceptual proxy (multi-scale RGB + spatial gradient L1) gated by M_unc."""
        loss = pred.new_tensor(0.0)
        p, t, m = pred, target, mask
        for scale in range(3):
            if scale > 0 and min(p.shape[-2], p.shape[-1]) >= 8:
                p = F.avg_pool2d(p, 2)
                t = F.avg_pool2d(t, 2)
                m = F.avg_pool2d(m, 2)
            denom = m.sum().clamp(min=1.0) * p.shape[1]
            rgb_l1 = (m * (p - t).abs()).sum() / denom
            # Edge/gradient preservation for sharpness
            gx_p = p[..., :, 1:] - p[..., :, :-1]
            gx_t = t[..., :, 1:] - t[..., :, :-1]
            mx = m[..., :, 1:]
            grad_l1 = (mx * (gx_p - gx_t).abs()).sum() / (mx.sum().clamp(min=1.0) * p.shape[1])
            loss = loss + rgb_l1 + 0.5 * grad_l1
        return loss / 3.0

    def forward(
        self,
        rendered_obs_list: list[torch.Tensor],
        gt_obs: torch.Tensor,
        rendered_novel_list: Optional[list[torch.Tensor]] = None,
        gt_novel: Optional[torch.Tensor] = None,
        difix_novel: Optional[torch.Tensor] = None,
        uncertainty_novel: Optional[torch.Tensor] = None,
        keep_gates: Optional[list[torch.Tensor]] = None,
        pose_deltas: Optional[list[torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        num_steps = len(rendered_obs_list)
        total_obs = gt_obs.new_tensor(0.0)
        total_novel = gt_obs.new_tensor(0.0)
        total_distill = gt_obs.new_tensor(0.0)

        for k in range(num_steps):
            w_k = self.gamma ** (num_steps - 1 - k)
            total_obs = total_obs + w_k * self._photometric(rendered_obs_list[k], gt_obs)

            if rendered_novel_list is not None and gt_novel is not None:
                pred_nov = rendered_novel_list[k]
                total_novel = total_novel + w_k * self._photometric(pred_nov, gt_novel)

                if difix_novel is not None and uncertainty_novel is not None:
                    b, v, c, h, w = pred_nov.shape
                    total_distill = total_distill + w_k * self._multiscale_grad_loss(
                        pred_nov.view(b * v, c, h, w),
                        difix_novel.view(b * v, c, h, w),
                        uncertainty_novel.view(b * v, 1, h, w).clamp(0.0, 1.0),
                    )

        total_budget = gt_obs.new_tensor(0.0)
        if keep_gates:
            mean_density = torch.stack([g.mean() for g in keep_gates]).mean()
            total_budget = F.relu(mean_density - self.target_density) ** 2

        total_pose = gt_obs.new_tensor(0.0)
        if pose_deltas:
            total_pose = torch.stack([(d ** 2).mean() for d in pose_deltas]).mean()

        loss = (
            total_obs
            + self.lambda_novel_gt * total_novel
            + self.lambda_distill * total_distill
            + self.lambda_budget * total_budget
            + self.lambda_pose * total_pose
        )
        stats = {
            "loss": float(loss.detach().item()),
            "obs": float(total_obs.detach().item()),
            "novel_gt": float(total_novel.detach().item()),
            "distill": float(total_distill.detach().item()),
            "budget": float(total_budget.detach().item()),
            "pose": float(total_pose.detach().item()),
        }
        return loss, stats
