"""Large-Chunk Test-Time Training (LaCT / TTT) neural optimizer layers.

Includes:
1. `LargeChunkTTTLayer` & `LoopedTTTOptimizer`: global linear delta-rule TTT (v1).
2. `SpatialGridTTTLayer` & `SpatialGridTTTOptimizer` (v2):
   Partitions normalized 3D scene space into an 8^3 = 512-cell spatial grid
   (4 heads x 16 head_dim, 2 layers = only ~4 MiB FP32 per scene).
   - Writes ONLY pure pooled per-view cell observations (no 0.46% dilution by
     390k Gaussian tokens!), normalized within each supported cell.
   - Carries each cell's fast weights across all K loops.
   - Queries cells with Gaussian attributes + local cell coordinates.
   - Supports `write_memory=False` for strictly matched `no_memory` attribution.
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
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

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

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q_f = F.normalize(self._split_heads(q.float()), p=2, dim=-1, eps=1e-6)
            k_f = F.normalize(self._split_heads(k.float()), p=2, dim=-1, eps=1e-6)
            v_f = self._split_heads(v.float())
            fw = fast_weight.float()

            if write_memory:
                eta = torch.sigmoid(self.lr_proj(h_in.float())).transpose(1, 2).unsqueeze(-1)
                pred_v = torch.matmul(k_f, fw.transpose(-1, -2))
                err = v_f - pred_v
                eta_sum = eta.sum(dim=2, keepdim=True).clamp(min=1e-6)
                delta_w = self.beta * torch.matmul((eta * err).transpose(-1, -2), k_f) / eta_sum
                new_fast_weight = fw + delta_w
            else:
                new_fast_weight = fw

            readout = torch.matmul(q_f, new_fast_weight.transpose(-1, -2))

        readout = self.read_norm(readout.to(orig_dtype))
        out = self.out_proj(self._merge_heads(readout))
        x = x + self.dropout(out)
        x = x + self.mlp(self.norm2(x))
        return x, new_fast_weight

    def query_memory(self, query_tokens: torch.Tensor, fast_weight: torch.Tensor) -> torch.Tensor:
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
    """Stack of LargeChunkTTT layers (v1 global memory)."""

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


class SpatialGridTTTLayer(nn.Module):
    """Spatially localized 8^3 = 512-cell TTT layer (4 heads x 16 width).

    Each cell c in {0..C-1} maintains its own FP32 fast weight W[b, c, h, dh, dh].
    - `write_cells(...)` accepts per-view pooled cell observations of shape (B, V, C, D)
      and a validity mask (B, V, C, 1), performing cell-normalized delta-rule updates
      with ZERO dilution from Gaussian token counts.
    - `read_gaussians(...)` queries each Gaussian's assigned cell index `cell_idx (B, N)`
      in O(N * H * Dh^2) using chunked streaming to stay well under VRAM budgets.
    """

    def __init__(
        self,
        dim: int = 64,
        num_heads: int = 4,
        grid_res: int = 8,
        beta: float = 0.5,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.grid_res = grid_res
        self.num_cells = grid_res ** 3
        self.beta = beta

        self.key_norm = nn.LayerNorm(dim)
        self.val_norm = nn.LayerNorm(dim)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.eta_proj = nn.Linear(dim, num_heads)

        self.q_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.read_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

        # Shared learnable initial fast weight per head (broadcast across 512 cells)
        w0 = torch.eye(self.head_dim).unsqueeze(0).repeat(num_heads, 1, 1) * 0.1
        self.w0 = nn.Parameter(w0)  # (H, Dh, Dh)

    def init_fast_weight(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return (
            self.w0.float()
            .view(1, 1, self.num_heads, self.head_dim, self.head_dim)
            .expand(batch_size, self.num_cells, -1, -1, -1)
            .to(device=device)
            .clone()
        )

    def write_cells(
        self,
        cell_keys_in: torch.Tensor,   # (B, V, C, D) view direction + cell geometry
        cell_vals_in: torch.Tensor,   # (B, V, C, D) pooled residual + image features
        cell_valid: torch.Tensor,     # (B, V, C, 1) float in {0, 1}
        fast_weight: Optional[torch.Tensor] = None,
        write_memory: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update per-cell fast weights from per-view cell observations in FP32."""
        b, v, c, _ = cell_keys_in.shape
        orig_dtype = cell_vals_in.dtype
        if fast_weight is None:
            fast_weight = self.init_fast_weight(b, cell_keys_in.device)

        h_k = self.key_norm(cell_keys_in)
        h_v = self.val_norm(cell_vals_in)
        k_raw = self.k_proj(h_k)
        v_raw = self.v_proj(h_v)

        with torch.amp.autocast(device_type=cell_keys_in.device.type, enabled=False):
            # Reshape to (B, C, H, V, Dh)
            k_f = k_raw.float().view(b, v, c, self.num_heads, self.head_dim).permute(0, 2, 3, 1, 4)
            k_f = F.normalize(k_f, p=2, dim=-1, eps=1e-6)
            v_f = v_raw.float().view(b, v, c, self.num_heads, self.head_dim).permute(0, 2, 3, 1, 4)
            valid_f = cell_valid.float().view(b, v, c, 1, 1).permute(0, 2, 3, 1, 4)  # (B, C, 1, V, 1)
            fw = fast_weight.float()  # (B, C, H, Dh, Dh)

            if write_memory:
                eta = torch.sigmoid(self.eta_proj(h_k.float())).view(b, v, c, self.num_heads, 1).permute(0, 2, 3, 1, 4)
                eta = eta * valid_f  # zero out unsupported view-cell pairs
                pred_v = torch.matmul(k_f, fw.transpose(-1, -2))  # (B, C, H, V, Dh)
                err = v_f - pred_v
                eta_sum = eta.sum(dim=3, keepdim=True)  # (B, C, H, 1, 1)
                has_write = (eta_sum > 1e-6).to(fw.dtype)
                delta_w = self.beta * torch.matmul((eta * err).transpose(-1, -2), k_f) / eta_sum.clamp(min=1e-6)
                new_fw = fw + delta_w * has_write
            else:
                new_fw = fw

            # Also read back cell-level updated representation for stacked layers
            cell_read = torch.matmul(k_f, new_fw.transpose(-1, -2))  # (B, C, H, V, Dh)

        cell_read = self.read_norm(cell_read.to(orig_dtype))
        cell_read = cell_read.permute(0, 3, 1, 2, 4).contiguous().view(b, v, c, self.dim)
        updated_vals = cell_vals_in + self.out_proj(cell_read)
        updated_vals = updated_vals + self.mlp(self.norm2(updated_vals))
        return updated_vals, new_fw

    def read_gaussians(
        self,
        query_tokens: torch.Tensor,  # (B, N, D)
        cell_idx: torch.Tensor,      # (B, N) int64 in [0, C-1]
        fast_weight: torch.Tensor,   # (B, C, H, Dh, Dh) FP32
        chunk_size: int = 32768,
    ) -> torch.Tensor:
        """Query per-cell fast weights for N Gaussians in memory-bounded chunks."""
        b, n, d = query_tokens.shape
        orig_dtype = query_tokens.dtype
        out_chunks = []

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            q_chunk = query_tokens[:, start:end, :]
            idx_chunk = cell_idx[:, start:end]  # (B, M)

            q_raw = self.q_proj(self.q_norm(q_chunk))
            m = q_chunk.shape[1]
            with torch.amp.autocast(device_type=query_tokens.device.type, enabled=False):
                q_f = F.normalize(
                    q_raw.float().view(b, m, self.num_heads, self.head_dim),
                    p=2,
                    dim=-1,
                    eps=1e-6,
                )  # (B, M, H, Dh)
                # Gather cell fast weights per Gaussian: (B, M, H, Dh, Dh)
                # Use flat batch indexing to stay fast & differentiable
                fw_sel = []
                for bi in range(b):
                    w_m = fast_weight[bi, idx_chunk[bi]]  # (M, H, Dh, Dh)
                    r_m = torch.einsum("mhd,mhed->mhe", q_f[bi], w_m)  # (M, H, Dh)
                    fw_sel.append(r_m)
                readout = torch.stack(fw_sel, dim=0)  # (B, M, H, Dh)

            readout = self.read_norm(readout.to(orig_dtype)).reshape(b, m, d)
            y = q_chunk + self.out_proj(readout)
            y = y + self.mlp(self.norm2(y))
            out_chunks.append(y)

        return torch.cat(out_chunks, dim=1)


class SpatialGridTTTOptimizer(nn.Module):
    """2-layer 8^3-cell Spatial Grid TTT Memory (only ~4 MiB FP32 per scene)."""

    def __init__(
        self,
        dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        grid_res: int = 8,
        beta: float = 0.5,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.grid_res = grid_res
        self.num_cells = grid_res ** 3
        self.layers = nn.ModuleList(
            [
                SpatialGridTTTLayer(
                    dim=dim,
                    num_heads=num_heads,
                    grid_res=grid_res,
                    beta=beta,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(depth)
            ]
        )
        self.final_norm = nn.LayerNorm(dim)

    def write(
        self,
        cell_keys_in: torch.Tensor,
        cell_vals_in: torch.Tensor,
        cell_valid: torch.Tensor,
        fast_weights: Optional[list[torch.Tensor]] = None,
        write_memory: bool = True,
    ) -> list[torch.Tensor]:
        next_weights: list[torch.Tensor] = []
        v_cur = cell_vals_in
        for idx, layer in enumerate(self.layers):
            fw = None if fast_weights is None else fast_weights[idx]
            v_cur, new_fw = layer.write_cells(cell_keys_in, v_cur, cell_valid, fw, write_memory=write_memory)
            next_weights.append(new_fw)
        return next_weights

    def read(
        self,
        query_tokens: torch.Tensor,
        cell_idx: torch.Tensor,
        fast_weights: list[torch.Tensor],
        chunk_size: int = 32768,
    ) -> torch.Tensor:
        x = query_tokens
        for idx, layer in enumerate(self.layers):
            x = layer.read_gaussians(x, cell_idx, fast_weights[idx], chunk_size=chunk_size)
        return self.final_norm(x)
