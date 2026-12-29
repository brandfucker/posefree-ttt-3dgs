"""Large-Chunk Test-Time Training (LaCT / TTT) neural optimizer layers.

Implements a duplication-invariant, FP32-stabilized online delta-rule fast-weight
update with O(T * D^2) linear complexity:
    dW = beta * sum_i eta_i * (v_i - W k_i) k_i^T / (eps + sum_i eta_i)
with unit-normalized keys k_i (spectral norm of normalized key covariance <= 1)
and normalization on the read path only (exact identity carry for zero writes).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class LargeChunkTTTLayer(nn.Module):
    """Single Large-Chunk TTT layer with duplication-invariant FP32 fast weights."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        beta: float = 0.5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        assert 0.0 < beta <= 1.0, f"beta must be in (0, 1], got {beta}"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.beta = beta

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.lr_proj = nn.Linear(dim, num_heads)
        self.read_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        # Learnable initial fast weight W0 per head (FP32 master parameter)
        w0 = torch.eye(self.head_dim).unsqueeze(0).repeat(num_heads, 1, 1) * 0.1
        self.w0 = nn.Parameter(w0)

        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def init_fast_weight(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.w0.float().unsqueeze(0).expand(batch_size, -1, -1, -1).to(device=device).clone()

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, h, t, d = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, h * d)

    def forward(
        self,
        x: torch.Tensor,
        fast_weight: Optional[torch.Tensor] = None,
        write_memory: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, _ = x.shape
        orig_dtype = x.dtype
        if fast_weight is None:
            fast_weight = self.init_fast_weight(b, x.device)

        h_in = self.norm1(x)
        qkv = self.qkv(h_in)
        q, k, v = qkv.chunk(3, dim=-1)

        # Compute fast-weight update and readout strictly in FP32 outside autocast
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q_f = F.normalize(self._split_heads(q.float()), p=2, dim=-1, eps=1e-6)
            k_f = F.normalize(self._split_heads(k.float()), p=2, dim=-1, eps=1e-6)
            v_f = self._split_heads(v.float())
            fw = fast_weight.float()

            if write_memory:
                eta = torch.sigmoid(self.lr_proj(h_in.float())).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
                pred_v = torch.matmul(k_f, fw.transpose(-1, -2))  # (B, H, T, Dh)
                err = v_f - pred_v
                eta_sum = eta.sum(dim=2, keepdim=True).clamp(min=1e-6)  # (B, H, 1, 1)
                # Duplication-invariant normalized delta rule: spectral norm of key cov <= 1
                delta_w = self.beta * torch.matmul((eta * err).transpose(-1, -2), k_f) / eta_sum
                new_fast_weight = fw + delta_w
            else:
                new_fast_weight = fw

            readout = torch.matmul(q_f, new_fast_weight.transpose(-1, -2))  # (B, H, T, Dh)

        readout = self.read_norm(readout.to(orig_dtype))
        out = self.out_proj(self._merge_heads(readout))
        x = x + self.dropout(out)
        x = x + self.mlp(self.norm2(x))
        return x, new_fast_weight

    def query_memory(self, query_tokens: torch.Tensor, fast_weight: torch.Tensor) -> torch.Tensor:
        """Query scene fast weights without modifying them (for Spawn Tokens)."""
        orig_dtype = query_tokens.dtype
        h_q = self.norm1(query_tokens)
        qkv = self.qkv(h_q)
        q, _, _ = qkv.chunk(3, dim=-1)
        with torch.amp.autocast(device_type=query_tokens.device.type, enabled=False):
            q_f = F.normalize(self._split_heads(q.float()), p=2, dim=-1, eps=1e-6)
            readout = torch.matmul(q_f, fast_weight.float().transpose(-1, -2))
        readout = self.read_norm(readout.to(orig_dtype))
        out = self.out_proj(self._merge_heads(readout))
        y = query_tokens + out
        y = y + self.mlp(self.norm2(y))
        return y


class LoopedTTTOptimizer(nn.Module):
    """Stack of LargeChunkTTT layers acting as a recurrent neural optimizer."""

    def __init__(
        self,
        dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        beta: float = 0.5,
        dropout: float = 0.0,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.layers = nn.ModuleList(
            [
                LargeChunkTTTLayer(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    beta=beta,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(
        self,
        tokens: torch.Tensor,
        fast_weights: Optional[list[torch.Tensor]] = None,
        write_memory: bool = True,
    ) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        next_weights: list[torch.Tensor] = []
        x = tokens
        for idx, layer in enumerate(self.layers):
            fw = layer.init_fast_weight(tokens.shape[0], tokens.device) if fast_weights is None else fast_weights[idx]
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                x, new_fw = checkpoint(
                    lambda _x, _fw, _l=layer: _l(_x, _fw, write_memory=write_memory),
                    x,
                    fw,
                    use_reentrant=False,
                )
            else:
                x, new_fw = layer(x, fw, write_memory=write_memory)
            next_weights.append(new_fw)
        return self.final_norm(x), next_weights

    def query_last_memory(self, query_tokens: torch.Tensor, fast_weights: list[torch.Tensor]) -> torch.Tensor:
        return self.final_norm(self.layers[-1].query_memory(query_tokens, fast_weights[-1]))
