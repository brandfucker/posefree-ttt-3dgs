"""Large-Chunk Test-Time Training (LaCT / TTT) neural optimizer layers.

Provides O(T * D^2) linear-time cross-view memory compression and retrieval
so multi-view looped refinement scales smoothly without O(N^2) attention OOM.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LargeChunkTTTLayer(nn.Module):
    """Single Large-Chunk TTT layer with online delta-rule fast-weight updates.

    Given unordered multi-view tokens X of shape (B, T, D), projects keys K,
    values V, queries Q, and per-token learning rates eta. Updates a per-scene
    fast weight matrix W in R^{B x H x Dh x Dh} using a single large-chunk
    delta-rule step:
        W_new = Norm(W_prev + ((V - K @ W_prev^T)^T @ (eta * K)) / sqrt(T))
    Then queries read scene-wide cross-view context via Q @ W_new^T.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        lr_max: float = 0.25,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) must be divisible by num_heads ({num_heads})"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.lr_max = lr_max

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.lr_proj = nn.Linear(dim, num_heads)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        # Learnable initial fast weight W0 per head (initialized near identity)
        w0 = torch.eye(self.head_dim).unsqueeze(0).repeat(num_heads, 1, 1) * 0.1
        self.w0 = nn.Parameter(w0)
        self.fast_norm = nn.LayerNorm(self.head_dim)

        # Feed-forward SwiGLU-style block
        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def init_fast_weight(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.w0.unsqueeze(0).expand(batch_size, -1, -1, -1).to(device=device, dtype=dtype).clone()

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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        if fast_weight is None:
            fast_weight = self.init_fast_weight(b, x.device, x.dtype)

        h_in = self.norm1(x)
        qkv = self.qkv(h_in)
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.normalize(self._split_heads(q), p=2, dim=-1)
        k = F.normalize(self._split_heads(k), p=2, dim=-1)
        v = self._split_heads(v)

        # Per-token step size eta in (0, lr_max)
        eta = torch.sigmoid(self.lr_proj(h_in)).transpose(1, 2).unsqueeze(-1) * self.lr_max  # (B, H, T, 1)

        # Online delta-rule fast-weight update over the full chunk: O(B * H * T * Dh^2)
        pred_v = torch.matmul(k, fast_weight.transpose(-1, -2))  # (B, H, T, Dh)
        err = v - pred_v
        scale = 1.0 / math.sqrt(max(t, 1))
        delta_w = torch.matmul((eta * err).transpose(-1, -2), k) * scale  # (B, H, Dh, Dh)
        new_fast_weight = self.fast_norm(fast_weight + delta_w)

        # Read cross-view memory
        readout = torch.matmul(q, new_fast_weight.transpose(-1, -2))  # (B, H, T, Dh)
        out = self.out_proj(self._merge_heads(readout))
        x = x + self.dropout(out)
        x = x + self.mlp(self.norm2(x))
        return x, new_fast_weight

    def query_memory(self, query_tokens: torch.Tensor, fast_weight: torch.Tensor) -> torch.Tensor:
        """Query existing scene fast weights without modifying them (for Spawn Tokens)."""
        h_q = self.norm1(query_tokens)
        qkv = self.qkv(h_q)
        q, _, _ = qkv.chunk(3, dim=-1)
        q = F.normalize(self._split_heads(q), p=2, dim=-1)
        readout = torch.matmul(q, fast_weight.transpose(-1, -2))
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
        lr_max: float = 0.25,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.layers = nn.ModuleList(
            [
                LargeChunkTTTLayer(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    lr_max=lr_max,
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
    ) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        next_weights: list[torch.Tensor] = []
        x = tokens
        for idx, layer in enumerate(self.layers):
            fw = None if fast_weights is None else fast_weights[idx]
            x, new_fw = layer(x, fw)
            next_weights.append(new_fw)
        return self.final_norm(x), next_weights

    def query_last_memory(self, query_tokens: torch.Tensor, fast_weights: list[torch.Tensor]) -> torch.Tensor:
        """Query the top TTT layer's fast weights to enrich newly spawned Gaussian tokens."""
        return self.final_norm(self.layers[-1].query_memory(query_tokens, fast_weights[-1]))
