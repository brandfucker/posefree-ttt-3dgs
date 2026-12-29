"""Residual & uncertainty-driven Adaptive Prune + Spawn module for 3DGS loops.

Breaks ReSplat's fixed-Gaussian-count limitation by:
1. Softly pruning redundant overlapping / low-contribution primitives.
2. Dynamically spawning new non-pixel-aligned Gaussians in high-residual,
   low-opacity (hole/occlusion), and high-uncertainty regions via Spawn Tokens
   queried against the TTT scene fast weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GaussianState:
    """Explicit 3D Gaussian representation for a batch of scenes."""

    xyz: torch.Tensor        # (B, N, 3)
    scales: torch.Tensor     # (B, N, 3) positive
    rotations: torch.Tensor  # (B, N, 4) unit quaternion
    opacities: torch.Tensor  # (B, N, 1) in (0, 1)
    colors: torch.Tensor     # (B, N, 3) RGB / DC SH in (0, 1)
    features: torch.Tensor   # (B, N, D) latent per-Gaussian token state

    @property
    def num_gaussians(self) -> int:
        return self.xyz.shape[1]


class AdaptivePruneSpawn(nn.Module):
    """Differentiable soft pruning + residual-guided Gaussian spawning."""

    def __init__(
        self,
        dim: int = 256,
        spawn_per_loop: int = 128,
        max_gaussians: int = 65536,
        prune_threshold: float = 0.05,
        init_spawn_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.spawn_per_loop = spawn_per_loop
        self.max_gaussians = max_gaussians
        self.prune_threshold = prune_threshold
        self.init_spawn_scale = init_spawn_scale

        # Predicts soft keep gate g in (0, 1) from Gaussian latent + opacity
        self.prune_scorer = nn.Sequential(
            nn.LayerNorm(dim + 1),
            nn.Linear(dim + 1, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        # Positive bias so Gaussians are kept by default at step 0
        nn.init.constant_(self.prune_scorer[-1].bias, 2.0)

        # Encodes pixel-level feedback (rgb residual 3 + opacity 1 + uncertainty 1 + ray_o 3 + ray_d 3 = 11)
        self.spawn_cue_encoder = nn.Sequential(
            nn.Linear(11, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.spawn_token_base = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        # Decodes queried spawn tokens into new Gaussian attributes:
        # xyz_offset(3) + log_scale(3) + quat(4) + opacity_logit(1) + color_logit(3) = 14
        self.spawn_decoder = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 14),
        )
        # Initialize spawned opacities low (~0.1) so newly added Gaussians blend smoothly
        nn.init.zeros_(self.spawn_decoder[-1].weight)
        nn.init.zeros_(self.spawn_decoder[-1].bias)
        with torch.no_grad():
            self.spawn_decoder[-1].bias[6] = 1.0    # quaternion w=1
            self.spawn_decoder[-1].bias[10] = -2.2  # sigmoid(-2.2) ~ 0.1 opacity

    def soft_prune(self, state: GaussianState) -> tuple[GaussianState, torch.Tensor]:
        """Apply differentiable opacity gating; hard-prune excess Gaussians if over budget."""
        inp = torch.cat([state.features, state.opacities], dim=-1)
        keep_gate = torch.sigmoid(self.prune_scorer(inp))  # (B, N, 1)
        gated_opacities = state.opacities * keep_gate

        pruned = GaussianState(
            xyz=state.xyz,
            scales=state.scales,
            rotations=state.rotations,
            opacities=gated_opacities,
            colors=state.colors,
            features=state.features,
        )

        # Enforce hard budget cap if needed (especially at inference or late loops)
        if pruned.num_gaussians > self.max_gaussians:
            _, idx = torch.topk(pruned.opacities.squeeze(-1), k=self.max_gaussians, dim=1)
            pruned = self._gather_state(pruned, idx)
        return pruned, keep_gate

    @staticmethod
    def _gather_state(state: GaussianState, idx: torch.Tensor) -> GaussianState:
        def gather_tensor(t: torch.Tensor) -> torch.Tensor:
            expand_idx = idx.unsqueeze(-1).expand(-1, -1, t.shape[-1])
            return torch.gather(t, dim=1, index=expand_idx)

        return GaussianState(
            xyz=gather_tensor(state.xyz),
            scales=gather_tensor(state.scales),
            rotations=gather_tensor(state.rotations),
            opacities=gather_tensor(state.opacities),
            colors=gather_tensor(state.colors),
            features=gather_tensor(state.features),
        )

    def spawn_from_feedback(
        self,
        state: GaussianState,
        residual_map: torch.Tensor,     # (B, V, 3, H, W)
        opacity_map: torch.Tensor,      # (B, V, 1, H, W)
        uncertainty_map: torch.Tensor,  # (B, V, 1, H, W)
        ray_origins: torch.Tensor,      # (B, V, 3, H, W)
        ray_dirs: torch.Tensor,         # (B, V, 3, H, W)
        depth_est: torch.Tensor,        # (B, V, 1, H, W)
        ttt_optimizer: Optional[nn.Module] = None,
        fast_weights: Optional[list[torch.Tensor]] = None,
    ) -> GaussianState:
        """Select top-M high-priority pixels (high residual + hole + uncertainty) and spawn Gaussians."""
        b, v, _, h, w = residual_map.shape
        total_pix = v * h * w
        m = min(self.spawn_per_loop, total_pix)
        if m <= 0:
            return state

        # Priority score: residual magnitude + hole (1 - opacity) + uncertainty
        res_mag = residual_map.abs().mean(dim=2, keepdim=True)
        priority = (res_mag + (1.0 - opacity_map.clamp(0.0, 1.0)) + uncertainty_map).view(b, total_pix)
        _, top_idx = torch.topk(priority, k=m, dim=1)  # (B, M)

        def gather_pix(x: torch.Tensor) -> torch.Tensor:
            c = x.shape[2]
            flat = x.permute(0, 1, 3, 4, 2).reshape(b, total_pix, c)
            return torch.gather(flat, dim=1, index=top_idx.unsqueeze(-1).expand(-1, -1, c))

        r_sel = gather_pix(residual_map)
        a_sel = gather_pix(opacity_map)
        u_sel = gather_pix(uncertainty_map)
        o_sel = gather_pix(ray_origins)
        d_sel = F.normalize(gather_pix(ray_dirs), dim=-1)
        z_sel = gather_pix(depth_est).clamp(min=0.1, max=100.0)

        cue = torch.cat([r_sel, a_sel, u_sel, o_sel, d_sel], dim=-1)  # (B, M, 11)
        spawn_tokens = self.spawn_token_base + self.spawn_cue_encoder(cue)  # (B, M, D)

        if ttt_optimizer is not None and fast_weights is not None:
            spawn_tokens = ttt_optimizer.query_last_memory(spawn_tokens, fast_weights)

        raw = self.spawn_decoder(spawn_tokens)  # (B, M, 14)
        anchor_xyz = o_sel + d_sel * z_sel
        xyz = anchor_xyz + torch.tanh(raw[..., 0:3]) * 0.25
        scales = F.softplus(raw[..., 3:6]) * self.init_spawn_scale + 1e-4
        rotations = F.normalize(raw[..., 6:10], dim=-1, eps=1e-6)
        opacities = torch.sigmoid(raw[..., 10:11])
        colors = torch.sigmoid(raw[..., 11:14])

        merged = GaussianState(
            xyz=torch.cat([state.xyz, xyz], dim=1),
            scales=torch.cat([state.scales, scales], dim=1),
            rotations=torch.cat([state.rotations, rotations], dim=1),
            opacities=torch.cat([state.opacities, opacities], dim=1),
            colors=torch.cat([state.colors, colors], dim=1),
            features=torch.cat([state.features, spawn_tokens], dim=1),
        )
        if merged.num_gaussians > self.max_gaussians:
            _, keep_idx = torch.topk(merged.opacities.squeeze(-1), k=self.max_gaussians, dim=1)
            merged = self._gather_state(merged, keep_idx)
        return merged
