"""Standard NVS evaluation metrics (PSNR, pure-PyTorch SSIM)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mse = F.mse_loss(pred, target)
    return -10.0 * torch.log10(mse.clamp(min=eps))


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] * g[None, :]
    return window_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Compute mean SSIM over images of shape (N, C, H, W) in [0, 1] strictly in FP32."""
    with torch.amp.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float().clamp(0.0, 1.0)
        t = target.float().clamp(0.0, 1.0)
        c = p.shape[1]
        ws = min(window_size, p.shape[-2], p.shape[-1])
        if ws % 2 == 0:
            ws = max(1, ws - 1)
        window = _gaussian_window(ws, sigma, c, p.device, torch.float32)
        pad = ws // 2

        mu1 = F.conv2d(p, window, padding=pad, groups=c)
        mu2 = F.conv2d(t, window, padding=pad, groups=c)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

        sigma1_sq = (F.conv2d(p * p, window, padding=pad, groups=c) - mu1_sq).clamp(min=0.0)
        sigma2_sq = (F.conv2d(t * t, window, padding=pad, groups=c) - mu2_sq).clamp(min=0.0)
        sigma12 = F.conv2d(p * t, window, padding=pad, groups=c) - mu1_mu2

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        return (num / den.clamp(min=1e-8)).clamp(-1.0, 1.0).mean()
