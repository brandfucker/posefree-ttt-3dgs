"""RealEstate10K / DL3DV `.torch` chunk dataset loader & context-only Sim(3) alignment.

Matches pixelSplat / MVSplat / AnySplat `.torch` chunk conventions exactly:
- `cameras[:, :4]` = normalized [fx, fy, cx, cy]
- `cameras[:, 6:]` = flattened 3x4 OpenCV w2c -> inverted to c2w
- `images` = list of uint8 JPEG-encoded byte tensors

Includes strict context-only Sim(3) alignment (Umeyama for V>=3, exact view-0 +
baseline-scale alignment for V=2) so held-out target cameras are mapped into the
pose-free model's canonical frame with ZERO target-image leakage.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def parse_re10k_cameras(
    poses: torch.Tensor,  # (N, 18)
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (c2w, norm_K, pixel_K) of shapes (N, 4, 4), (N, 3, 3), (N, 3, 3)."""
    n = poses.shape[0]
    norm_k = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
    norm_k[:, 0, 0] = poses[:, 0]
    norm_k[:, 1, 1] = poses[:, 1]
    norm_k[:, 0, 2] = poses[:, 2]
    norm_k[:, 1, 2] = poses[:, 3]

    pixel_k = norm_k.clone()
    pixel_k[:, 0, :] *= float(width)
    pixel_k[:, 1, :] *= float(height)

    w2c = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(n, 1, 1)
    w2c[:, :3, :4] = poses[:, 6:].reshape(n, 3, 4)
    c2w = torch.linalg.inv(w2c)
    return c2w, norm_k, pixel_k


def align_gt_to_pred_sim3(
    c2w_gt_ctx: torch.Tensor,      # (V, 4, 4)
    c2w_pred_ctx: torch.Tensor,    # (V, 4, 4)
    c2w_gt_targets: torch.Tensor,  # (Vt, 4, 4)
) -> torch.Tensor:
    """Map GT target cameras into predicted canonical space using ONLY context cameras.

    Uses full SE(3) context rotations (SO(3) SVD projection of sum R_pred @ R_gt^T)
    plus closed-form least-squares scale and translation on camera centers.
    Completely immune to collinear-trajectory roll ambiguity (e.g., straight-hallway
    RE10K clips where point-only Umeyama can flip upside down).

    Differentiable & NaN-free wrt `c2w_pred_ctx`: uses exact SVD forward value `R_0`
    paired with the exact first-order SO(3) Fréchet-mean tangent Jacobian around `R_0`
    (completely avoiding singular-value degeneracy in `torch.linalg.svd` backward).
    """
    from ..models.pose_refiner import axis_angle_to_matrix

    device = c2w_pred_ctx.device
    gt_ctx = c2w_gt_ctx.float().to(device)
    pr_ctx = c2w_pred_ctx.float().to(device)
    gt_tgt = c2w_gt_targets.float().to(device)

    # 1. Exact roll-free global rotation (detached SVD optimum) + NaN-free SO(3) tangent Jacobian
    R_pr = pr_ctx[:, :3, :3]
    R_gt = gt_ctx[:, :3, :3]
    with torch.no_grad():
        M = torch.matmul(R_pr, R_gt.transpose(-1, -2)).sum(dim=0)
        U, _, Vt = torch.linalg.svd(M)
        D = torch.eye(3, device=device, dtype=torch.float32)
        if torch.linalg.det(U @ Vt) < 0:
            D[2, 2] = -1.0
        R0 = U @ D @ Vt  # (3, 3)

    if pr_ctx.requires_grad:
        # Residual in R0's tangent frame: E_i = R0^T R_pr_i R_gt_i^T
        E_rel = torch.matmul(R0.T.unsqueeze(0), torch.matmul(R_pr, R_gt.transpose(-1, -2)))
        skew = 0.5 * (E_rel - E_rel.transpose(-1, -2))
        omega = torch.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], dim=-1).mean(dim=0)
        d_omega = omega - omega.detach()
        R_align = R0 @ axis_angle_to_matrix(d_omega)
    else:
        R_align = R0

    # 2. Closed-form optimal scale s > 0 and translation t on camera centers (differentiable!)
    p_gt = gt_ctx[:, :3, 3]    # (V, 3)
    p_pr = pr_ctx[:, :3, 3]    # (V, 3)
    p_gt_rot = p_gt @ R_align.T

    mu_s = p_gt_rot.mean(dim=0, keepdim=True)
    mu_d = p_pr.mean(dim=0, keepdim=True)
    s_c = p_gt_rot - mu_s
    d_c = p_pr - mu_d
    denom = (s_c * s_c).sum()
    if denom.detach().item() < 1e-8:
        scale = torch.ones((), device=device, dtype=torch.float32)
    else:
        scale = ((d_c * s_c).sum() / denom.clamp(min=1e-8)).clamp(min=1e-4, max=1e4)
    t_align = (mu_d - scale * mu_s).squeeze(0)  # (3,)

    # 3. Apply Sim(3) transform to held-out GT target cameras (non-inplace for clean autograd)
    R_tgt = R_align.unsqueeze(0) @ gt_tgt[:, :3, :3]
    t_tgt = scale * (gt_tgt[:, :3, 3] @ R_align.T) + t_align.unsqueeze(0)
    top = torch.cat([R_tgt, t_tgt.unsqueeze(-1)], dim=-1)  # (Vt, 3, 4)
    bottom = torch.zeros((gt_tgt.shape[0], 1, 4), device=device, dtype=torch.float32)
    bottom[:, 0, 3] = 1.0
    aligned = torch.cat([top, bottom], dim=-2)
    return aligned.to(c2w_pred_ctx.dtype)


class RE10KTorchDataset(Dataset):
    """Lightweight deterministic/random loader over pixelSplat-format `.torch` chunks."""

    def __init__(
        self,
        chunk_dir: Path | str,
        image_height: int = 256,
        image_width: int = 448,
        num_context: int = 4,
        num_target: int = 4,
        max_scenes: Optional[int] = None,
        deterministic: bool = False,
        min_frame_gap: int = 20,
        max_frame_gap: int = 120,
        skip_first: int = 0,
        chunk_stride: int = 1,
        chunk_offset: int = 0,
        exclude_keys: Optional[set[str]] = None,
    ) -> None:
        super().__init__()
        self.chunk_dir = Path(chunk_dir)
        self.image_height = image_height
        self.image_width = image_width
        self.num_context = num_context
        self.num_target = num_target
        self.deterministic = deterministic
        self.min_frame_gap = min_frame_gap
        self.max_frame_gap = max_frame_gap

        chunk_paths = sorted(self.chunk_dir.glob("*.torch"))
        if not chunk_paths:
            raise FileNotFoundError(f"No .torch chunks found in {self.chunk_dir}")
        if chunk_stride > 1:
            chunk_paths = chunk_paths[chunk_offset::chunk_stride]

        self.examples: list[dict] = []
        min_needed = num_context + num_target
        seen_valid = 0
        for cp in chunk_paths:
            chunk = torch.load(cp, map_location="cpu", weights_only=False)
            for ex in chunk:
                if len(ex["images"]) >= min_needed:
                    if exclude_keys is not None and ex.get("key") in exclude_keys:
                        continue
                    if seen_valid < skip_first:
                        seen_valid += 1
                        continue
                    seen_valid += 1
                    self.examples.append(ex)
                    if max_scenes is not None and len(self.examples) >= max_scenes:
                        break
            if max_scenes is not None and len(self.examples) >= max_scenes:
                break

    def __len__(self) -> int:
        return len(self.examples)

    def _decode_frames(self, raw_imgs: list[torch.Tensor], indices: list[int]) -> torch.Tensor:
        out = []
        for idx in indices:
            im = Image.open(BytesIO(raw_imgs[idx].numpy().tobytes())).convert("RGB")
            im = im.resize((self.image_width, self.image_height), Image.BICUBIC)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            out.append(torch.from_numpy(arr).permute(2, 0, 1))
        return torch.stack(out, dim=0)  # (V, 3, H, W)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        n_frames = len(ex["images"])
        span = min(n_frames - 1, max(self.min_frame_gap, min(self.max_frame_gap, n_frames - 1)))

        if self.deterministic:
            start = (n_frames - 1 - span) // 2
            end = start + span
        else:
            max_start = max(0, n_frames - 1 - span)
            start = int(torch.randint(0, max_start + 1, (1,)).item()) if max_start > 0 else 0
            end = start + span

        # Evenly spaced context views spanning [start, end]
        ctx_idx = np.linspace(start, end, self.num_context, dtype=int).tolist()
        ctx_set = set(ctx_idx)
        candidates = [i for i in range(start, end + 1) if i not in ctx_set]
        if len(candidates) < self.num_target:
            candidates = [i for i in range(n_frames) if i not in ctx_set]

        if self.deterministic:
            pick = np.linspace(0, len(candidates) - 1, self.num_target, dtype=int)
            tgt_idx = [candidates[i] for i in pick]
        else:
            perm = torch.randperm(len(candidates))[: self.num_target].tolist()
            tgt_idx = sorted([candidates[i] for i in perm])

        c2w_all, _, pix_k_all = parse_re10k_cameras(ex["cameras"], self.image_height, self.image_width)
        ctx_images = self._decode_frames(ex["images"], ctx_idx)
        tgt_images = self._decode_frames(ex["images"], tgt_idx)

        return {
            "scene_key": ex.get("key", f"scene_{idx:05d}"),
            "ctx_idx": torch.tensor(ctx_idx, dtype=torch.long),
            "tgt_idx": torch.tensor(tgt_idx, dtype=torch.long),
            "context_images": ctx_images,
            "context_c2w_gt": c2w_all[ctx_idx],
            "context_K_gt": pix_k_all[ctx_idx],
            "target_images": tgt_images,
            "target_c2w_gt": c2w_all[tgt_idx],
            "target_K_gt": pix_k_all[tgt_idx],
        }
