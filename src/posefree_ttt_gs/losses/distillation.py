"""Uncertainty-gated offline diffusion distillation and multi-loop 3DGS losses.

Audit fixes applied:
1. Normalized deep-supervision weights across post-update states G_1..G_K.
2. Independent real-target and teacher distillation branches (pseudo-only targets
   work even when gt_novel is None).
3. Detached teacher support mask (no gradients leak into teacher gate).
4. Separate pooling of masked sums and support weights at coarse scales, and
   both horizontal + vertical masked spatial gradients (masking both endpoints).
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
        lambda_obs: float = 0.5,
        lambda_ssim: float = 0.2,
        lambda_novel_gt: float = 1.0,
        lambda_distill: float = 0.25,
        lambda_budget: float = 0.01,
        lambda_pose: float = 0.05,
        target_density: float = 0.6,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.lambda_obs = lambda_obs
        self.lambda_ssim = lambda_ssim
        self.lambda_novel_gt = lambda_novel_gt
        self.lambda_distill = lambda_distill
        self.lambda_budget = lambda_budget
        self.lambda_pose = lambda_pose
        self.target_density = target_density

    def _photometric(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_c = pred.float().clamp(0.0, 1.0)
        tgt_c = target.float().clamp(0.0, 1.0)
        l1 = F.l1_loss(pred_c, tgt_c)
        b, v, c, h, w = pred_c.shape
        ssim_val = compute_ssim(pred_c.view(b * v, c, h, w), tgt_c.view(b * v, c, h, w))
        return (1.0 - self.lambda_ssim) * l1 + self.lambda_ssim * (1.0 - ssim_val)

    @staticmethod
    def _masked_multiscale_grad_loss(
        pred: torch.Tensor,    # (N, 3, H, W)
        target: torch.Tensor,  # (N, 3, H, W)
        mask: torch.Tensor,    # (N, 1, H, W) in [0, 1], detached
    ) -> torch.Tensor:
        """Masked multi-scale RGB + H/V gradient L1 with exact support-normalized pooling."""
        m = mask.detach().clamp(0.0, 1.0)
        if m.sum() < 1e-6:
            return pred.sum() * 0.0

        total = pred.new_tensor(0.0)
        valid_scales = 0
        p_cur, t_cur, m_cur = pred, target, m

        for scale in range(3):
            if scale > 0:
                if min(p_cur.shape[-2], p_cur.shape[-1]) < 4:
                    break
                # Pool masked numerator and support mask separately to prevent cross-boundary bleed
                m_next = F.avg_pool2d(m_cur, 2)
                p_cur = F.avg_pool2d(p_cur * m_cur, 2) / m_next.clamp(min=1e-6)
                t_cur = F.avg_pool2d(t_cur * m_cur, 2) / m_next.clamp(min=1e-6)
                m_cur = m_next

            sup = m_cur.sum()
            if sup < 1e-6:
                continue

            rgb_l1 = (m_cur * (p_cur - t_cur).abs()).sum() / (sup * p_cur.shape[1])

            # Mask BOTH endpoints of horizontal and vertical differences
            mx = m_cur[..., :, 1:] * m_cur[..., :, :-1]
            my = m_cur[..., 1:, :] * m_cur[..., :-1, :]

            grad_term = pred.new_tensor(0.0)
            if mx.sum() > 1e-6:
                gx_p = p_cur[..., :, 1:] - p_cur[..., :, :-1]
                gx_t = t_cur[..., :, 1:] - t_cur[..., :, :-1]
                grad_term = grad_term + (mx * (gx_p - gx_t).abs()).sum() / (mx.sum() * p_cur.shape[1])
            if my.sum() > 1e-6:
                gy_p = p_cur[..., 1:, :] - p_cur[..., :-1, :]
                gy_t = t_cur[..., 1:, :] - t_cur[..., :-1, :]
                grad_term = grad_term + (my * (gy_p - gy_t).abs()).sum() / (my.sum() * p_cur.shape[1])

            total = total + rgb_l1 + 0.5 * grad_term
            valid_scales += 1

        return total / max(valid_scales, 1)

    def _normalized_weights(self, n: int) -> list[float]:
        raw = [self.gamma ** (n - 1 - k) for k in range(n)]
        s = sum(raw)
        return [w / s for w in raw]

    def forward(
        self,
        post_obs_renders: Optional[list[torch.Tensor]] = None,
        gt_obs: Optional[torch.Tensor] = None,
        post_target_renders: Optional[list[torch.Tensor]] = None,
        gt_novel: Optional[torch.Tensor] = None,
        teacher_renders: Optional[list[torch.Tensor]] = None,
        difix_target: Optional[torch.Tensor] = None,
        teacher_mask: Optional[torch.Tensor] = None,
        keep_probs: Optional[list[torch.Tensor]] = None,
        pose_deltas: Optional[list[torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        ref = None
        for candidate in (gt_obs, gt_novel, difix_target):
            if candidate is not None:
                ref = candidate
                break
        assert ref is not None, "At least one supervision target must be provided."

        total_obs = ref.new_tensor(0.0)
        if post_obs_renders is not None and gt_obs is not None and len(post_obs_renders) > 0:
            ws = self._normalized_weights(len(post_obs_renders))
            for w_k, pred in zip(ws, post_obs_renders):
                total_obs = total_obs + w_k * self._photometric(pred, gt_obs)

        total_novel = ref.new_tensor(0.0)
        if post_target_renders is not None and gt_novel is not None and len(post_target_renders) > 0:
            ws = self._normalized_weights(len(post_target_renders))
            for w_k, pred in zip(ws, post_target_renders):
                total_novel = total_novel + w_k * self._photometric(pred, gt_novel)

        # Independent teacher branch: supports pseudo-only cameras even when gt_novel is None
        total_distill = ref.new_tensor(0.0)
        t_preds = teacher_renders if teacher_renders is not None else post_target_renders
        if t_preds is not None and difix_target is not None and teacher_mask is not None and len(t_preds) > 0:
            ws = self._normalized_weights(len(t_preds))
            b, v, c, h, w = difix_target.shape
            t_tgt = difix_target.detach().view(b * v, c, h, w)
            t_msk = teacher_mask.detach().view(b * v, 1, h, w)
            for w_k, pred in zip(ws, t_preds):
                total_distill = total_distill + w_k * self._masked_multiscale_grad_loss(
                    pred.view(b * v, c, h, w),
                    t_tgt,
                    t_msk,
                )

        total_budget = ref.new_tensor(0.0)
        if keep_probs:
            mean_keep = torch.stack([kp.mean() for kp in keep_probs]).mean()
            total_budget = F.relu(mean_keep - self.target_density) ** 2

        total_pose = ref.new_tensor(0.0)
        if pose_deltas:
            total_pose = torch.stack([(d ** 2).mean() for d in pose_deltas]).mean()

        loss = (
            self.lambda_obs * total_obs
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
