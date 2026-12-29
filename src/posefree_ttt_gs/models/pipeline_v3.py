"""PoseFree-TTT-3DGS v3 (~64M Trainable Params):
Once-Per-Scene Joint-View Correspondence Transformer + Persistent Two-Scale Trilinear 3D Spatial-Grid TTT.

Clean two-pillar design (zero discrete prune/spawn heuristics):
1. `JointViewStaticEncoder` (~64.0M params): runs ONCE per scene on spatially-registered
   native AnySplat stride-14 VGGT/DINOv2 features + pooled RGB through 9 width-768
   joint-view attention blocks (Flash SDPA), caching a 64-ch cross-view feature map for all K loops.
2. `HierarchicalTrilinearSpatialTTT` (~80k params, 36 MiB live FP32 state):
   maintains persistent FP32 delta-rule fast-weight matrices (8 heads x 16 width) on BOTH
   a coarse 8^3 (512 cells) and fine 16^3 (4,096 cells) 3D grid. Uses exact trilinear splatting
   for per-view support-normalized writes, cell-level read ONCE per cell (4,608 matmuls vs 389k),
   and trilinear interpolation smoothly back to every Gaussian.
3. Full native SH (all 25 bands for AnySplat degree-4) + scene-scale-relative geometry updates
   + first-camera-anchored body-frame SE(3) pose refinement + two-window BPTT & final-only inference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .adaptive_gs import GaussianState
from .pipeline import PipelineOutput, render_gaussians_cpu_test
from .pose_refiner import PoseResidualRefiner


def _render_with_optional_depth(
    render_fn: Callable,
    state: GaussianState,
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    try:
        res = render_fn(state, c2w, intrinsics, height, width, exclude_source_view=False, return_depth=True)
        if len(res) == 3:
            return res[0], res[1], res[2]
        return res[0], res[1], None
    except TypeError:
        rgb, alpha = render_fn(state, c2w, intrinsics, height, width, exclude_source_view=False)
        return rgb, alpha, None


def _build_sinusoidal_3d_pe(v: int, hp: int, wp: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Fixed sinusoidal positional encoding over (view_idx, y, x) of shape (1, V*Hp*Wp, dim)."""
    d_each = dim // 3
    d_rem = dim - 2 * d_each

    def _pe_1d(length: int, d_c: int) -> torch.Tensor:
        pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
        half = d_c // 2
        freq = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(half, 1)))
        ang = pos * freq.unsqueeze(0)
        out = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        if out.shape[-1] < d_c:
            out = F.pad(out, (0, d_c - out.shape[-1]))
        return out

    pe_v = _pe_1d(v, d_each).view(v, 1, 1, d_each).expand(v, hp, wp, d_each)
    pe_y = _pe_1d(hp, d_each).view(1, hp, 1, d_each).expand(v, hp, wp, d_each)
    pe_x = _pe_1d(wp, d_rem).view(1, 1, wp, d_rem).expand(v, hp, wp, d_rem)
    pe = torch.cat([pe_v, pe_y, pe_x], dim=-1).reshape(1, v * hp * wp, dim)
    return pe.to(dtype)


class _JointViewBlock(nn.Module):
    """Pre-LN Transformer block with Flash SDPA across all V * Hp * Wp view tokens."""

    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class JointViewStaticEncoder(nn.Module):
    """Once-per-scene ~64.0M Joint-View Correspondence Transformer.

    Takes spatially-registered stride-14 native AnySplat descriptors (256-ch) + pooled RGB (3-ch),
    runs 9 width-768 joint-view Transformer blocks across all views simultaneously, and emits
    a cached 64-ch correspondence feature map `(B, V, 64, Hp, Wp)` reused across all K loops.
    """

    def __init__(
        self,
        native_dim: int = 256,
        embed_dim: int = 768,
        depth: int = 9,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        out_dim: int = 64,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.native_dim = native_dim
        self.embed_dim = embed_dim
        self.out_dim = out_dim
        self.use_grad_checkpoint = use_grad_checkpoint

        self.in_norm = nn.LayerNorm(native_dim + 3, elementwise_affine=False)
        self.in_proj = nn.Linear(native_dim + 3, embed_dim, bias=False)
        self.blocks = nn.ModuleList([_JointViewBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.out_proj = nn.Linear(embed_dim, out_dim, bias=False)
        # Pixel-aligned stride-4 RGB refinement so static correspondence features align sharply with edges
        self.rgb_s4 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
        )
        self.fuse_s4 = nn.Sequential(
            nn.Conv2d(out_dim + 32, out_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
        )

    def forward(
        self,
        images: torch.Tensor,               # (B, V, 3, H, W)
        native_feat_map: Optional[torch.Tensor] = None,  # (B, V, 256, Hp, Wp)
    ) -> torch.Tensor:
        b, v, _, h, w = images.shape
        if native_feat_map is not None:
            hp, wp = native_feat_map.shape[-2], native_feat_map.shape[-1]
            nat = native_feat_map.to(device=images.device, dtype=images.dtype)
        else:
            # Fallback for synthetic CPU tests without AnySplat backbone
            hp, wp = max(1, h // 14), max(1, w // 14)
            nat = torch.zeros((b, v, self.native_dim, hp, wp), device=images.device, dtype=images.dtype)

        img_bv = images.view(b * v, 3, h, w)
        rgb_p = F.adaptive_avg_pool2d(img_bv, (hp, wp)).view(b, v, 3, hp, wp)
        x = torch.cat([nat, rgb_p], dim=2)  # (B, V, 259, Hp, Wp)
        x = x.permute(0, 1, 3, 4, 2).reshape(b, v * hp * wp, self.native_dim + 3)

        pe = _build_sinusoidal_3d_pe(v, hp, wp, self.embed_dim, x.device, x.dtype)
        x = self.in_proj(self.in_norm(x)) + pe

        for blk in self.blocks:
            if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)

        coarse_s14 = self.out_proj(self.out_norm(x)).view(b * v, hp, wp, self.out_dim).permute(0, 3, 1, 2).contiguous()
        rgb_f4 = self.rgb_s4(img_bv)
        up_s4 = F.interpolate(coarse_s14, size=rgb_f4.shape[-2:], mode="bilinear", align_corners=False)
        fused_s4 = up_s4 + self.fuse_s4(torch.cat([up_s4, rgb_f4], dim=1))
        return fused_s4.view(b, v, self.out_dim, rgb_f4.shape[-2], rgb_f4.shape[-1])


def _trilinear_indices_and_weights(
    xyz: torch.Tensor,          # (B, M, 3)
    scene_min: torch.Tensor,    # (B, 1, 3)
    scene_scale: torch.Tensor,  # (B, 1, 3)
    grid_res: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return 8 corner flat cell indices `(B, M, 8)` and trilinear weights `(B, M, 8)`."""
    # Map normalized [0, 1] to cell-center coordinates [0, grid_res - 1]
    u = ((xyz - scene_min) / scene_scale.clamp(min=1e-4)).clamp(0.0, 1.0) * float(grid_res - 1)
    u = u.clamp(0.0, float(grid_res - 1) - 1e-4)
    i0 = torch.floor(u).long()  # (B, M, 3) in [0, R-2]
    i1 = (i0 + 1).clamp(max=grid_res - 1)
    f = u - i0.to(u.dtype)      # fractional part in [0, 1)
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
    )  # (B, M, 8)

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
    )  # (B, M, 8)
    return idx, wts


class HierarchicalTrilinearSpatialTTT(nn.Module):
    """Shared two-scale (8^3 + 16^3) FP32 delta-rule fast-weight memory.

    Total live FP32 fast-weight state per scene:
        (512 + 4096) * 8 heads * 16 * 16 * 4 bytes = 36.0 MiB!
    Reads each cell matrix ONCE per cell (4,608 matmuls), then trilinearly interpolates
    the resulting 128-d memory vectors smoothly to every Gaussian.
    """

    def __init__(
        self,
        in_dim: int = 107,       # static(64) + dyn(32) + raw(4) + dir(3) + pos(3) + log_sup(1)
        mem_dim: int = 128,
        num_heads: int = 8,
        coarse_res: int = 8,
        fine_res: int = 16,
        beta: float = 0.5,
    ) -> None:
        super().__init__()
        assert mem_dim % num_heads == 0
        self.mem_dim = mem_dim
        self.num_heads = num_heads
        self.head_dim = mem_dim // num_heads
        self.coarse_res = coarse_res
        self.fine_res = fine_res
        self.beta = beta

        # Shared writer and reader across scales and loops (bias-free, non-affine norms)
        self.in_norm = nn.LayerNorm(in_dim, elementwise_affine=False)
        self.cell_enc = nn.Linear(in_dim, mem_dim, bias=False)
        self.k_proj = nn.Linear(mem_dim, mem_dim, bias=False)
        self.v_proj = nn.Linear(mem_dim, mem_dim, bias=False)
        self.q_proj = nn.Linear(mem_dim, mem_dim, bias=False)
        self.eta_proj = nn.Linear(mem_dim, num_heads, bias=False)
        # Per-cell, per-head Gated Delta-Rule retention gate alpha in (0, 1)
        # Strictly generalizes Reset (alpha -> 0) while allowing occluded cells to accumulate memory (alpha -> 1)
        self.alpha_proj = nn.Linear(mem_dim, num_heads)
        nn.init.zeros_(self.alpha_proj.weight)
        nn.init.constant_(self.alpha_proj.bias, -0.5)
        self.read_norm = nn.LayerNorm(self.head_dim, elementwise_affine=False)
        self.out_proj = nn.Linear(mem_dim, mem_dim, bias=False)

        # Precompute cell centers in [-1, 1]^3 for both grids
        for name, res in (("coarse_centers", coarse_res), ("fine_centers", fine_res)):
            c = torch.linspace(-1.0, 1.0, res, dtype=torch.float32)
            gx, gy, gz = torch.meshgrid(c, c, c, indexing="ij")
            self.register_buffer(name, torch.stack([gx, gy, gz], dim=-1).reshape(res ** 3, 3))

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-initialized FP32 fast-weight matrices for coarse (8^3) and fine (16^3) grids."""
        w_c = torch.zeros(
            (batch_size, self.coarse_res ** 3, self.num_heads, self.head_dim, self.head_dim),
            device=device,
            dtype=torch.float32,
        )
        w_f = torch.zeros(
            (batch_size, self.fine_res ** 3, self.num_heads, self.head_dim, self.head_dim),
            device=device,
            dtype=torch.float32,
        )
        return w_c, w_f

    def write_and_read_grid(
        self,
        cell_feat: torch.Tensor,   # (B, V, C, 100) per-view pooled (static 64 + dyn 32 + raw 4)
        cell_dir: torch.Tensor,    # (B, V, C, 3) unit view direction
        cell_sup: torch.Tensor,    # (B, V, C, 1) trilinear support mass
        centers: torch.Tensor,     # (C, 3)
        fast_weight: torch.Tensor, # (B, C, H, Dh, Dh) FP32
        reset_memory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update per-cell FP32 delta-rule memory from all V views and read ONCE per cell.

        Returns:
            - `cell_readout`: (B, C, mem_dim) cell-level memory readout for trilinear Gaussian interp
            - `view_summary`: (B, V, mem_dim) per-view pooled cell evidence for pose head
            - `new_fw`: (B, C, H, Dh, Dh) updated FP32 fast weight
        """
        b, v, c, _ = cell_feat.shape
        orig_dtype = cell_feat.dtype
        w_prev = torch.zeros_like(fast_weight) if reset_memory else fast_weight.float()

        valid = (cell_sup > 1e-4).to(orig_dtype)  # (B, V, C, 1)
        log_sup = torch.log1p(cell_sup.clamp(min=0.0)) * 0.1 * valid
        pos = centers.to(device=cell_feat.device, dtype=orig_dtype).view(1, 1, c, 3).expand(b, v, -1, -1)

        inp = torch.cat([cell_feat, cell_dir, pos, log_sup], dim=-1)  # (B, V, C, 107)
        h = F.gelu(self.cell_enc(self.in_norm(inp))) * valid           # (B, V, C, mem_dim)

        # Per-view pooled summary for pose head
        v_denom = valid.sum(dim=2).clamp(min=1.0)
        view_summary = (h * valid).sum(dim=2) / v_denom                # (B, V, mem_dim)

        # Cell-aggregated evidence for retention gate & read query
        c_denom = valid.sum(dim=1).clamp(min=1.0)                      # (B, C, 1)
        h_cell = (h * valid).sum(dim=1) / c_denom                      # (B, C, mem_dim)

        # Gated Delta-Rule write strictly in FP32 with per-cell retention gate alpha in (0, 1)
        alpha = torch.sigmoid(self.alpha_proj(h_cell).float()).view(b, c, self.num_heads, 1, 1)
        w_decayed = torch.zeros_like(w_prev) if reset_memory else (w_prev * alpha)

        k = F.normalize(self.k_proj(h).view(b, v, c, self.num_heads, self.head_dim).float(), dim=-1, eps=1e-6)
        val = self.v_proj(h).view(b, v, c, self.num_heads, self.head_dim).float()
        eta = torch.sigmoid(self.eta_proj(h).float()) * self.beta * valid.float()  # (B, V, C, H)

        # Transpose to (B, C, H, V, Dh)
        k_t = k.permute(0, 2, 3, 1, 4)
        v_t = val.permute(0, 2, 3, 1, 4)
        e_t = eta.permute(0, 2, 3, 1).unsqueeze(-1)  # (B, C, H, V, 1)

        pred = torch.matmul(k_t, w_decayed)          # (B, C, H, V, Dh)
        err = v_t - pred
        eta_sum = e_t.sum(dim=-2, keepdim=True)      # (B, C, H, 1, 1)
        has_upd = (eta_sum > 1e-6).float()
        delta_w = torch.matmul(k_t.transpose(-1, -2), err * e_t) / eta_sum.clamp(min=1e-6)
        w_new = w_decayed + delta_w * has_upd

        # Read ONCE per cell using view-aggregated cell evidence
        q = F.normalize(self.q_proj(h_cell).view(b, c, self.num_heads, self.head_dim).float(), dim=-1, eps=1e-6)
        # (B, C, H, 1, Dh) @ (B, C, H, Dh, Dh) -> (B, C, H, Dh)
        read = torch.matmul(q.unsqueeze(-2), w_new).squeeze(-2)
        read = self.read_norm(read.to(orig_dtype)).reshape(b, c, self.mem_dim)
        cell_readout = self.out_proj(read)                             # (B, C, mem_dim)
        return cell_readout, view_summary, w_new

    def interpolate_to_gaussians(
        self,
        cell_readout: torch.Tensor,  # (B, C, mem_dim)
        xyz: torch.Tensor,           # (B, N, 3)
        scene_min: torch.Tensor,
        scene_scale: torch.Tensor,
        grid_res: int,
        chunk_size: int = 65536,
    ) -> torch.Tensor:
        """Trilinearly interpolate `(B, C, mem_dim)` cell readouts smoothly to all N Gaussians."""
        b, n, _ = xyz.shape
        d = cell_readout.shape[-1]
        out_chunks = []
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            pts = xyz[:, start:end, :].detach().float()
            idx, wts = _trilinear_indices_and_weights(pts, scene_min.float(), scene_scale.float(), grid_res)
            # idx: (B, M, 8), wts: (B, M, 8)
            m = end - start
            flat_idx = idx.reshape(b, m * 8)
            gathered = torch.gather(
                cell_readout, dim=1, index=flat_idx.unsqueeze(-1).expand(-1, -1, d)
            ).view(b, m, 8, d)
            interp = (gathered * wts.to(cell_readout.dtype).unsqueeze(-1)).sum(dim=2)  # (B, M, d)
            out_chunks.append(interp)
        return torch.cat(out_chunks, dim=1)


@dataclass
class LoopCarryState:
    """Explicit state carried across loop windows for clean two-window truncated BPTT."""

    state: GaussianState
    c2w: torch.Tensor
    fast_weights: tuple[torch.Tensor, torch.Tensor]
    scene_min: torch.Tensor
    scene_scale: torch.Tensor
    scene_extent: torch.Tensor

    def detach(self) -> "LoopCarryState":
        st = self.state
        return LoopCarryState(
            state=GaussianState(
                xyz=st.xyz.detach(),
                log_scales=st.log_scales.detach(),
                rotations=st.rotations.detach(),
                opacity_logits=st.opacity_logits.detach(),
                sh_coeffs=st.sh_coeffs.detach(),
                features=st.features.detach(),
                keep_prob=None,
                source_view_id=st.source_view_id,
                is_newborn=None,
            ),
            c2w=self.c2w.detach(),
            fast_weights=(self.fast_weights[0].detach(), self.fast_weights[1].detach()),
            scene_min=self.scene_min.detach(),
            scene_scale=self.scene_scale.detach(),
            scene_extent=self.scene_extent.detach(),
        )


class PoseFreeTTTGSv3(nn.Module):
    """~64M PoseFree-TTT-3DGS v3: Once-per-scene Joint-View Transformer + Persistent Two-Scale Spatial TTT."""

    def __init__(
        self,
        native_feat_dim: int = 256,
        static_embed_dim: int = 768,
        static_depth: int = 9,
        static_heads: int = 12,
        static_out_dim: int = 64,
        dyn_dim: int = 32,
        mem_dim: int = 128,
        mem_heads: int = 8,
        coarse_res: int = 8,
        fine_res: int = 16,
        rec_dim: int = 32,
        sh_coeffs_count: int = 25,
        num_loops: int = 6,
        depth_rel_tol: float = 0.15,
        chunk_size: int = 65536,
        reset_memory: bool = False,
        enable_pose_refiner: bool = True,
        use_grad_checkpoint: bool = True,
    ) -> None:
        super().__init__()
        self.static_out_dim = static_out_dim
        self.dyn_dim = dyn_dim
        self.mem_dim = mem_dim
        self.rec_dim = rec_dim
        self.sh_coeffs_count = sh_coeffs_count
        self.num_loops = num_loops
        self.depth_rel_tol = depth_rel_tol
        self.chunk_size = chunk_size
        self.reset_memory = reset_memory
        self.enable_pose_refiner = enable_pose_refiner
        self.use_grad_checkpoint = use_grad_checkpoint

        # 1. Once-per-scene ~64.0M Joint-View Correspondence Transformer
        self.static_encoder = JointViewStaticEncoder(
            native_dim=native_feat_dim,
            embed_dim=static_embed_dim,
            depth=static_depth,
            num_heads=static_heads,
            mlp_ratio=4.0,
            out_dim=static_out_dim,
            use_grad_checkpoint=use_grad_checkpoint,
        )

        # 2. Lightweight per-loop dynamic encoder: [obs_rgb(3), signed_res(3), alpha(1), log_depth(1)] = 8 -> 32 -> 32
        self.dyn_encoder = nn.Sequential(
            nn.Conv2d(8, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(32, dyn_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
        )

        # Sample dim per projected Gaussian = static(64) + dyn(32) + raw_res_alpha(4) = 100
        self.sample_dim = static_out_dim + dyn_dim + 4

        # 3. Persistent two-scale (8^3 + 16^3) trilinear FP32 spatial-grid TTT
        self.grid_ttt = HierarchicalTrilinearSpatialTTT(
            in_dim=self.sample_dim + 7,  # + view_dir(3) + cell_pos(3) + log_sup(1)
            mem_dim=mem_dim,
            num_heads=mem_heads,
            coarse_res=coarse_res,
            fine_res=fine_res,
            beta=0.5,
        )

        # 4. Narrow per-Gaussian fusion & zero-initialized full-SH delta head
        # Input: rec(32) + coarse_mem(128) + fine_mem(128) + direct_sample(100) + valid_frac(1) + zero_sup(1) + attr(14) = 404
        in_fuse = rec_dim + mem_dim * 2 + self.sample_dim + 2 + 14
        self.gs_norm = nn.LayerNorm(in_fuse, elementwise_affine=False)
        self.gs_fuse = nn.Sequential(
            nn.Linear(in_fuse, 64, bias=False),
            nn.GELU(),
            nn.Linear(64, 64, bias=False),
            nn.GELU(),
        )
        self.gs_rec_head = nn.Linear(64, rec_dim, bias=False)
        self.delta_dim = 11 + 3 * sh_coeffs_count  # xyz(3)+scale(3)+rot(4)+op(1)+SH(3*S)
        self.gs_delta_head = nn.Linear(64, self.delta_dim, bias=False)
        nn.init.zeros_(self.gs_delta_head.weight)

        # 5. First-camera-anchored body-frame SE(3) pose head (takes coarse view_summary: mem_dim -> 6)
        self.pose_refiner = PoseResidualRefiner(dim=mem_dim) if enable_pose_refiner else None

    @staticmethod
    def _compute_scene_bounds(xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Robust quantile bounds `(scene_min, scene_scale, scene_extent)` from G_0."""
        with torch.no_grad():
            b = xyz.shape[0]
            mins, scales, extents = [], [], []
            for bi in range(b):
                pts = xyz[bi].float()
                if pts.shape[0] > 65536:
                    stride = max(1, pts.shape[0] // 65536)
                    pts = pts[::stride]
                q_lo = torch.quantile(pts, 0.02, dim=0)
                q_hi = torch.quantile(pts, 0.98, dim=0)
                span = (q_hi - q_lo).clamp(min=0.1)
                mins.append(q_lo - 0.05 * span)
                scales.append(span * 1.1)
                extents.append(span.norm().clamp(min=0.1))
            return (
                torch.stack(mins, dim=0).unsqueeze(1).to(xyz.dtype),
                torch.stack(scales, dim=0).unsqueeze(1).to(xyz.dtype),
                torch.stack(extents, dim=0).view(b, 1, 1).to(xyz.dtype),
            )

    def encode_static(
        self,
        images: torch.Tensor,
        native_feat_map: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run once-per-scene ~64M Joint-View Transformer."""
        return self.static_encoder(images, native_feat_map)

    def init_carry(self, init_state: GaussianState, init_c2w: torch.Tensor) -> LoopCarryState:
        """Prepare initial Gaussian state (with zeroed 32-ch recurrent state) and empty 36 MiB fast weights."""
        b, n, _ = init_state.xyz.shape
        device, dtype = init_state.xyz.device, init_state.xyz.dtype
        rec0 = torch.zeros((b, n, self.rec_dim), device=device, dtype=dtype)
        st0 = GaussianState(
            xyz=init_state.xyz,
            log_scales=init_state.log_scales,
            rotations=init_state.rotations,
            opacity_logits=init_state.opacity_logits,
            sh_coeffs=init_state.sh_coeffs,
            features=rec0,
            keep_prob=None,
            source_view_id=init_state.source_view_id,
            is_newborn=None,
        )
        scene_min, scene_scale, scene_extent = self._compute_scene_bounds(st0.xyz)
        fw0 = self.grid_ttt.init_state(b, device)
        return LoopCarryState(
            state=st0,
            c2w=init_c2w,
            fast_weights=fw0,
            scene_min=scene_min,
            scene_scale=scene_scale,
            scene_extent=scene_extent,
        )

    def _project_and_splat(
        self,
        xyz: torch.Tensor,               # (B, N, 3) detached
        c2w: torch.Tensor,               # (B, V, 4, 4) detached
        intrinsics: torch.Tensor,        # (B, V, 3, 3)
        residual: torch.Tensor,          # (B, V, 3, H, W) detached
        alpha: torch.Tensor,             # (B, V, 1, H, W) detached
        depth_z: Optional[torch.Tensor], # (B, V, 1, H, W) detached
        static_map: torch.Tensor,        # (B, V, 64, Hp, Wp) WITH grad!
        dyn_map: torch.Tensor,           # (B, V, 32, H/4, W/4) WITH grad!
        scene_min: torch.Tensor,
        scene_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Depth-checked 3D->2D sampling + trilinear splatting into both 8^3 and 16^3 grids."""
        b, v, _, h, w = residual.shape
        n = xyz.shape[1]
        device = xyz.device
        dtype = static_map.dtype
        sd = self.sample_dim
        c_coarse = self.grid_ttt.coarse_res ** 3
        c_fine = self.grid_ttt.fine_res ** 3

        w2c = torch.linalg.inv(c2w.float())
        cam_o = c2w.float()[..., :3, 3]
        full_map = torch.cat([residual.detach(), alpha.detach()], dim=2)  # (B, V, 4, H, W)

        sum_x = torch.zeros((b, n, sd), device=device, dtype=torch.float32)
        sum_w = torch.zeros((b, n, 1), device=device, dtype=torch.float32)

        coarse_sum = torch.zeros((b, v, c_coarse, sd), device=device, dtype=torch.float32)
        coarse_dir = torch.zeros((b, v, c_coarse, 3), device=device, dtype=torch.float32)
        coarse_sup = torch.zeros((b, v, c_coarse, 1), device=device, dtype=torch.float32)

        fine_sum = torch.zeros((b, v, c_fine, sd), device=device, dtype=torch.float32)
        fine_dir = torch.zeros((b, v, c_fine, 3), device=device, dtype=torch.float32)
        fine_sup = torch.zeros((b, v, c_fine, 1), device=device, dtype=torch.float32)

        smin_f = scene_min.float()
        sscale_f = scene_scale.float()

        for vi in range(v):
            R_v = w2c[:, vi, :3, :3]
            t_v = w2c[:, vi, :3, 3]
            K_v = intrinsics[:, vi].float()
            o_v = cam_o[:, vi]

            f_full = full_map[:, vi].float()
            f_stat = static_map[:, vi].float()
            f_dyn = dyn_map[:, vi].float()
            d_v = None if depth_z is None else depth_z[:, vi].detach().float()

            for start in range(0, n, self.chunk_size):
                end = min(start + self.chunk_size, n)
                pts = xyz[:, start:end, :].detach().float()  # (B, M, 3)

                cam_pts = torch.matmul(pts, R_v.transpose(-1, -2)) + t_v.unsqueeze(1)
                z_g = cam_pts[..., 2]
                proj = torch.matmul(cam_pts, K_v.transpose(-1, -2))
                u = proj[..., 0] / z_g.clamp(min=1e-4)
                v_pix = proj[..., 1] / z_g.clamp(min=1e-4)

                gx = 2.0 * u / float(w) - 1.0
                gy = 2.0 * v_pix / float(h) - 1.0
                in_frame = (z_g > 0.05) & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)
                grid = torch.stack([gx.clamp(-1.5, 1.5), gy.clamp(-1.5, 1.5)], dim=-1).unsqueeze(2)

                s_full = F.grid_sample(f_full, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).transpose(1, 2)
                s_stat = F.grid_sample(f_stat, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).transpose(1, 2)
                s_dyn = F.grid_sample(f_dyn, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).transpose(1, 2)

                if d_v is not None:
                    z_surf = F.grid_sample(d_v, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).squeeze(1)
                    has_surf = z_surf > 0.05
                    rel_err = (z_g - z_surf).abs() / z_surf.clamp(min=0.1)
                    depth_ok = (~has_surf) | (rel_err <= self.depth_rel_tol)
                else:
                    depth_ok = torch.ones_like(in_frame)

                w_m = (in_frame & depth_ok).float().unsqueeze(-1)  # (B, M, 1)
                samp = torch.cat([s_stat, s_dyn, s_full], dim=-1)  # (B, M, 100)
                samp_m = samp * w_m

                sum_x[:, start:end, :] = sum_x[:, start:end, :] + samp_m
                sum_w[:, start:end, :] = sum_w[:, start:end, :] + w_m

                vdir_m = F.normalize(pts - o_v.unsqueeze(1), dim=-1, eps=1e-6) * w_m  # (B, M, 3)

                # Trilinear splat into Coarse 8^3 and Fine 16^3 grids
                for grid_res, g_sum, g_dir, g_sup in (
                    (self.grid_ttt.coarse_res, coarse_sum, coarse_dir, coarse_sup),
                    (self.grid_ttt.fine_res, fine_sum, fine_dir, fine_sup),
                ):
                    c_idx, c_wts = _trilinear_indices_and_weights(pts, smin_f, sscale_f, grid_res)  # (B, M, 8)
                    for corner in range(8):
                        ci = c_idx[:, :, corner]                     # (B, M)
                        cw = c_wts[:, :, corner : corner + 1]        # (B, M, 1)
                        w_eff = w_m * cw
                        g_sum[:, vi].scatter_add_(1, ci.unsqueeze(-1).expand(-1, -1, sd), samp_m * cw)
                        g_dir[:, vi].scatter_add_(1, ci.unsqueeze(-1).expand(-1, -1, 3), vdir_m * cw)
                        g_sup[:, vi].scatter_add_(1, ci.unsqueeze(-1), w_eff)

        has_sup = (sum_w > 0.5).float()
        mean_x = (sum_x / sum_w.clamp(min=1.0)) * has_sup
        valid_frac = sum_w / float(max(v, 1))
        zero_sup = 1.0 - has_sup
        direct_obs = torch.cat([mean_x, valid_frac, zero_sup], dim=-1).to(dtype)  # (B, N, 102)

        def _finalize_grid(g_sum, g_dir, g_sup):
            valid = (g_sup > 1e-4).float()
            denom = g_sup.clamp(min=1e-4)
            feat = (g_sum / denom) * valid
            vdir = F.normalize(g_dir / denom, dim=-1, eps=1e-6) * valid
            return feat.to(dtype), vdir.to(dtype), g_sup.to(dtype)

        c_feat, c_dir, c_sup = _finalize_grid(coarse_sum, coarse_dir, coarse_sup)
        f_feat, f_dir, f_sup = _finalize_grid(fine_sum, fine_dir, fine_sup)
        return direct_obs, c_feat, c_dir, c_sup, f_feat, f_dir, f_sup, valid_frac.to(dtype)

    def _update_gaussians_chunked(
        self,
        state: GaussianState,
        coarse_read: torch.Tensor,  # (B, C_c, 128)
        fine_read: torch.Tensor,    # (B, C_f, 128)
        direct_obs: torch.Tensor,   # (B, N, 102)
        scene_min: torch.Tensor,
        scene_scale: torch.Tensor,
        scene_extent: torch.Tensor,
    ) -> GaussianState:
        """Trilinearly read both grids & fuse with direct + recurrent features in chunks."""
        coarse_gs = self.grid_ttt.interpolate_to_gaussians(
            coarse_read, state.xyz, scene_min, scene_scale, self.grid_ttt.coarse_res, self.chunk_size
        )
        fine_gs = self.grid_ttt.interpolate_to_gaussians(
            fine_read, state.xyz, scene_min, scene_scale, self.grid_ttt.fine_res, self.chunk_size
        )

        b, n, _ = state.xyz.shape
        next_rec_chunks = []
        delta_chunks = []
        for start in range(0, n, self.chunk_size):
            end = min(start + self.chunk_size, n)
            attr = torch.cat(
                [
                    state.xyz[:, start:end],
                    state.log_scales[:, start:end],
                    state.rotations[:, start:end],
                    state.opacity_logits[:, start:end],
                    state.sh_coeffs[:, start:end, 0, :],
                ],
                dim=-1,
            )  # (B, M, 14)
            inp = torch.cat(
                [
                    state.features[:, start:end],
                    coarse_gs[:, start:end],
                    fine_gs[:, start:end],
                    direct_obs[:, start:end],
                    attr,
                ],
                dim=-1,
            )  # (B, M, 404)
            h = self.gs_fuse(self.gs_norm(inp))
            next_rec_chunks.append(state.features[:, start:end] + self.gs_rec_head(h))
            delta_chunks.append(self.gs_delta_head(h))

        next_rec = torch.cat(next_rec_chunks, dim=1)
        delta = torch.cat(delta_chunks, dim=1)  # (B, N, 11 + 3*S)

        # Scene-scale-relative translation + unconstrained geometry & FULL native SH updates
        xyz_step = 0.02 * scene_extent
        sh_delta = delta[..., 11:].view(b, n, self.sh_coeffs_count, 3)
        # Stronger range on DC band (index 0), conservative range on higher-order SH bands
        sh_scale = torch.full((1, 1, self.sh_coeffs_count, 1), 0.10, device=delta.device, dtype=delta.dtype)
        sh_scale[:, :, 0, :] = 0.25

        return GaussianState(
            xyz=state.xyz + torch.tanh(delta[..., 0:3]) * xyz_step,
            log_scales=(state.log_scales + torch.tanh(delta[..., 3:6]) * 0.25).clamp(-20.0, 4.0),
            rotations=F.normalize(state.rotations + delta[..., 6:10] * 0.05, dim=-1, eps=1e-6),
            opacity_logits=(state.opacity_logits + torch.tanh(delta[..., 10:11]) * 0.5).clamp(-8.0, 8.0),
            sh_coeffs=state.sh_coeffs + torch.tanh(sh_delta) * sh_scale,
            features=next_rec,
            keep_prob=None,
            source_view_id=state.source_view_id,
            is_newborn=None,
        )

    def run_window(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor,
        static_map: torch.Tensor,
        carry: LoopCarryState,
        num_steps: int,
        target_c2w: Optional[torch.Tensor] = None,
        target_intrinsics: Optional[torch.Tensor] = None,
        init_depth: Optional[torch.Tensor] = None,
        renderer: Optional[Callable] = None,
        inference_final_only: bool = False,
    ) -> tuple[LoopCarryState, dict]:
        """Execute `num_steps` recurrent TTT loops starting from `carry`.

        Enables clean two-window truncated BPTT in Stage 2 (backpropagate window 1 and
        free graph BEFORE building window 2!) AND final-only fast inference.
        """
        b, v, _, h, w = images.shape
        render_fn = renderer if renderer is not None else render_gaussians_cpu_test

        state = carry.state
        c2w = carry.c2w
        fw_c, fw_f = carry.fast_weights
        scene_min = carry.scene_min
        scene_scale = carry.scene_scale
        scene_extent = carry.scene_extent

        post_obs_renders: list[torch.Tensor] = []
        post_target_renders: list[torch.Tensor] = []
        pose_deltas: list[torch.Tensor] = []

        for step_i in range(1, num_steps + 1):
            pose_snap = c2w
            with torch.no_grad():
                fb_rgb, fb_alpha, fb_depth = _render_with_optional_depth(
                    render_fn, state, pose_snap, intrinsics, h, w
                )
            if fb_depth is None:
                fb_depth = init_depth if init_depth is not None else torch.zeros_like(fb_alpha)

            residual = (images - fb_rgb).detach()
            fb_alpha_d = fb_alpha.detach()
            log_depth = torch.log1p(fb_depth.detach().clamp(min=0.0, max=100.0))

            dyn_in = torch.cat([images, residual, fb_alpha_d, log_depth], dim=2).view(b * v, 8, h, w)
            dyn_map = self.dyn_encoder(dyn_in)
            _, c_d, hd, wd = dyn_map.shape
            dyn_map = dyn_map.view(b, v, c_d, hd, wd)

            if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                direct_obs, c_feat, c_dir, c_sup, f_feat, f_dir, f_sup, _ = checkpoint(
                    self._project_and_splat,
                    state.xyz.detach(),
                    pose_snap.detach(),
                    intrinsics,
                    residual,
                    fb_alpha_d,
                    fb_depth,
                    static_map,
                    dyn_map,
                    scene_min,
                    scene_scale,
                    use_reentrant=False,
                )
            else:
                direct_obs, c_feat, c_dir, c_sup, f_feat, f_dir, f_sup, _ = self._project_and_splat(
                    state.xyz, pose_snap, intrinsics, residual, fb_alpha_d, fb_depth, static_map, dyn_map, scene_min, scene_scale
                )

            # Update BOTH 8^3 and 16^3 FP32 spatial-grid memories & read ONCE per cell
            c_read, v_sum_c, fw_c = self.grid_ttt.write_and_read_grid(
                c_feat, c_dir, c_sup, self.grid_ttt.coarse_centers, fw_c, reset_memory=self.reset_memory
            )
            f_read, _, fw_f = self.grid_ttt.write_and_read_grid(
                f_feat, f_dir, f_sup, self.grid_ttt.fine_centers, fw_f, reset_memory=self.reset_memory
            )

            # Trilinearly interpolate memory readouts to Gaussians & update geometry + full SH
            if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                state = checkpoint(
                    self._update_gaussians_chunked,
                    state,
                    c_read,
                    f_read,
                    direct_obs,
                    scene_min,
                    scene_scale,
                    scene_extent,
                    use_reentrant=False,
                )
            else:
                state = self._update_gaussians_chunked(
                    state, c_read, f_read, direct_obs, scene_min, scene_scale, scene_extent
                )

            # Coupled first-camera-anchored body-frame SE(3) pose refinement
            if self.pose_refiner is not None:
                c2w, d_pose = self.pose_refiner(v_sum_c, pose_snap, anchor_first_view=True)
                pose_deltas.append(d_pose)

            # Render post-update views (skipped on intermediate steps in `inference_final_only` mode!)
            is_last = step_i == num_steps
            if not inference_final_only:
                obs_rgb_post, _ = render_fn(state, c2w, intrinsics, h, w, exclude_source_view=False)
                post_obs_renders.append(obs_rgb_post)
                if target_c2w is not None and target_intrinsics is not None:
                    t_rgb, _ = render_fn(state, target_c2w, target_intrinsics, h, w, exclude_source_view=False)
                    post_target_renders.append(t_rgb)
            elif is_last and target_c2w is not None and target_intrinsics is not None:
                t_rgb, _ = render_fn(state, target_c2w, target_intrinsics, h, w, exclude_source_view=False)
                post_target_renders.append(t_rgb)

        next_carry = LoopCarryState(
            state=state,
            c2w=c2w,
            fast_weights=(fw_c, fw_f),
            scene_min=scene_min,
            scene_scale=scene_scale,
            scene_extent=scene_extent,
        )
        aux = {
            "post_obs_renders": post_obs_renders,
            "post_target_renders": post_target_renders,
            "pose_deltas": pose_deltas,
        }
        return next_carry, aux

    def forward(
        self,
        images: torch.Tensor,
        init_c2w: torch.Tensor,
        intrinsics: torch.Tensor,
        target_c2w: Optional[torch.Tensor] = None,
        target_intrinsics: Optional[torch.Tensor] = None,
        init_state: Optional[GaussianState] = None,
        init_depth: Optional[torch.Tensor] = None,
        native_feat_map: Optional[torch.Tensor] = None,
        renderer: Optional[Callable] = None,
        num_loops: Optional[int] = None,
        inference_final_only: bool = False,
    ) -> PipelineOutput:
        assert init_state is not None, "PoseFreeTTTGSv3 requires init_state from AnySplatAdapter."
        _, _, _, h, w = images.shape
        render_fn = renderer if renderer is not None else render_gaussians_cpu_test
        k_steps = self.num_loops if num_loops is None else num_loops

        init_target_render = None
        if (not inference_final_only) and target_c2w is not None and target_intrinsics is not None:
            init_target_render, _ = render_fn(init_state, target_c2w, target_intrinsics, h, w, exclude_source_view=False)

        static_map = self.encode_static(images, native_feat_map)
        carry = self.init_carry(init_state, init_c2w)
        carry, aux = self.run_window(
            images=images,
            intrinsics=intrinsics,
            static_map=static_map,
            carry=carry,
            num_steps=k_steps,
            target_c2w=target_c2w,
            target_intrinsics=target_intrinsics,
            init_depth=init_depth,
            renderer=render_fn,
            inference_final_only=inference_final_only,
        )

        return PipelineOutput(
            init_state=init_state,
            init_pose=init_c2w,
            post_states=[carry.state],
            post_poses=[carry.c2w],
            pose_deltas=aux["pose_deltas"],
            post_obs_renders=aux["post_obs_renders"],
            post_obs_alphas=[],
            post_target_renders=aux["post_target_renders"] if target_c2w is not None else None,
            post_target_alphas=None,
            init_target_render=init_target_render,
            uncertainty_maps=[],
            keep_probs=[],
        )
