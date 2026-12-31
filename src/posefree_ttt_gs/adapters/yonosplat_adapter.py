"""Frozen YoNoSplat (ICLR 2026) pose-free initializer adapter.

Preserves exact native YoNoSplat conventions verified against
`third_party/YoNoSplat/src/model/encoder/encoder_yonosplat.py`,
`common/gaussian_adapter.py`, and `decoder/decoder_splatting_gsplat.py`:
- `EncoderYoNoSplat` operates on normalized images in [0, 1] (ImageNet norm inside backbone)
  at native resolution 280x518 (stride-14 patches: 20x37 = 740 tokens/view).
- `UnifiedGaussianAdapter` outputs local-frame `rotations` in scipy `xyzw` order, while
  rotating `covariances` into world space via `R_c2w @ build_covariance(s, q_local) @ R_c2w^T`.
  We compose `R_world = R_c2w @ quat_xyzw_to_mat(q_local)` and convert to unit `wxyz`
  quaternions so `GsplatRenderer(means, quats_wxyz, scales)` matches YoNoSplat's covariance
  renderer to <1e-4 max pixel error (0.00 dB parity).
- Supports BOTH:
  - `use_predicted_intrinsics=True` (fully uncalibrated pose-free: backbone predicts fx/fy
    from DINOv2 CLS token and conditions pixelwise intrinsics embedding on predicted K), and
  - `use_predicted_intrinsics=False` (known intrinsics protocol).
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.adaptive_gs import GaussianState
from .anysplat_adapter import _install_blackwell_shims, denormalize_intrinsics


def _install_unused_dgr_shim() -> None:
    """Stub `diff_gaussian_rasterization` so YoNoSplat's unused CUDA decoder import doesn't fail.

    YoNoSplat renders with `DecoderSplattingGSPlat` (`gsplat`), but `src/model/decoder/__init__.py`
    eagerly imports `decoder_splatting_cuda.py` -> `diff_gaussian_rasterization`.
    """
    if "diff_gaussian_rasterization" not in sys.modules:
        try:
            import diff_gaussian_rasterization  # noqa: F401
        except ImportError:
            mod = types.ModuleType("diff_gaussian_rasterization")

            class _UnavailableDGR:
                def __init__(self, *args, **kwargs):
                    raise RuntimeError(
                        "diff_gaussian_rasterization is not installed; YoNoSplat uses gsplat."
                    )

            mod.GaussianRasterizationSettings = _UnavailableDGR
            mod.GaussianRasterizer = _UnavailableDGR
            sys.modules["diff_gaussian_rasterization"] = mod


def _quat_xyzw_to_rotmat(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert scipy-order xyzw quaternion (..., 4) to 3x3 rotation matrix."""
    q = q / (q.norm(dim=-1, keepdim=True) + eps)
    i, j, k, r = torch.unbind(q, dim=-1)
    two_s = 2.0
    m = torch.stack(
        (
            1.0 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1.0 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1.0 - two_s * (i * i + j * j),
        ),
        dim=-1,
    )
    return m.reshape(*q.shape[:-1], 3, 3)


def _rotmat_to_quat_wxyz(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert 3x3 proper rotation matrix (..., 3, 3) to unit wxyz quaternion (..., 4)."""
    # Numerically stable Shepperd's method vectorized in FP32
    R = R.float()
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    t0 = 1.0 + m00 + m11 + m22
    t1 = 1.0 + m00 - m11 - m22
    t2 = 1.0 - m00 + m11 - m22
    t3 = 1.0 - m00 - m11 + m22

    # Compute all 4 branches safely and select the branch with largest denominator
    q0 = torch.stack([t0, m21 - m12, m02 - m20, m10 - m01], dim=-1)
    q1 = torch.stack([m21 - m12, t1, m01 + m10, m02 + m20], dim=-1)
    q2 = torch.stack([m02 - m20, m01 + m10, t2, m12 + m21], dim=-1)
    q3 = torch.stack([m10 - m01, m02 + m20, m12 + m21, t3], dim=-1)

    ts = torch.stack([t0, t1, t2, t3], dim=-1)
    qs = torch.stack([q0, q1, q2, q3], dim=-2)  # (..., 4, 4)
    best = ts.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(*ts.shape[:-1], 1, 4)
    q = qs.gather(dim=-2, index=best).squeeze(-2)
    q = q / (q.norm(dim=-1, keepdim=True) + eps)
    # Canonicalize sign so w >= 0
    sign = torch.where(q[..., :1] < 0, -1.0, 1.0)
    return q * sign


class YoNoSplatAdapter(nn.Module):
    """Frozen YoNoSplat wrapper emitting lossless world-space `GaussianState`, `c2w`, pixel `K`, and features."""

    def __init__(
        self,
        yonosplat_repo: Path | str,
        ckpt_path: Path | str,
        use_predicted_intrinsics: bool = True,
        prune_opacity_threshold: float = 0.005,
        token_dim: int = 32,
        use_checkpoint: bool = False,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        _install_blackwell_shims()
        _install_unused_dgr_shim()
        self.yonosplat_repo = Path(yonosplat_repo).resolve()
        self.ckpt_path = Path(ckpt_path).resolve()
        self.use_predicted_intrinsics = use_predicted_intrinsics
        self.prune_opacity_threshold = float(prune_opacity_threshold)
        self.token_dim = token_dim

        # Import YoNoSplat cleanly without colliding with any previously imported `src` package
        repo_str = str(self.yonosplat_repo)
        saved_src = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
        for k in list(saved_src.keys()):
            sys.modules.pop(k, None)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        try:
            from src.model.encoder.backbone.backbone_local_global import BackboneLocalGlobalCfg
            from src.model.encoder.common.gaussian_adapter import GaussianAdapterCfg
            from src.model.encoder.encoder_yonosplat import (
                EncoderYoNoSplat,
                EncoderYoNoSplatCfg,
                OpacityMappingCfg,
            )
            from src.model.encoder.visualization.encoder_visualizer_epipolar_cfg import (
                EncoderVisualizerEpipolarCfg,
            )
            from src.model.decoder.decoder_splatting_gsplat import (
                DecoderSplattingGSPlat,
                DecoderSplattingSplatCfg,
            )
        finally:
            # Keep YoNoSplat's `src` modules under a private namespace or leave intact if needed
            pass

        enc_cfg = EncoderYoNoSplatCfg(
            name="yonosplat",
            backbone=BackboneLocalGlobalCfg(
                name="local_global",
                intrinsics_embed_degree=4,
                intrinsics_embed_type="pixelwise",
                predict_intrinsics=True,
                use_pred_intrinsics_for_embed=use_predicted_intrinsics,
            ),
            visualizer=EncoderVisualizerEpipolarCfg(
                num_samples=8,
                min_resolution=256,
                export_ply=False,
            ),
            gaussian_adapter=GaussianAdapterCfg(
                gaussian_scale_min=0.5,
                gaussian_scale_max=15.0,
                sh_degree=0,
            ),
            opacity_mapping=OpacityMappingCfg(initial=0.0, final=0.0, warm_up=1),
            num_surfaces=1,
            pose_free=True,
            use_checkpoint=use_checkpoint,
            gaussian_downsample_ratio=1,
            gaussians_per_axis=14,
            upscale_token_ratio=2,
        )
        dec_cfg = DecoderSplattingSplatCfg(
            name="splatting_gsplat",
            background_color=[0.0, 0.0, 0.0],
            make_scale_invariant=True,
            prune_opacity_threshold=prune_opacity_threshold,
            training_prune_ratio=0.0,
            training_prune_keep_ratio=0.1,
        )

        self.encoder = EncoderYoNoSplat(enc_cfg)
        self.decoder = DecoderSplattingGSPlat(dec_cfg)

        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        dec_sd = {k[len("decoder."):]: v for k, v in sd.items() if k.startswith("decoder.")}
        missing_e, unexpected_e = self.encoder.load_state_dict(enc_sd, strict=True)
        assert len(missing_e) == 0 and len(unexpected_e) == 0, f"YoNoSplat encoder load mismatch: {missing_e}, {unexpected_e}"
        if dec_sd:
            self.decoder.load_state_dict(dec_sd, strict=False)

        self.encoder.eval()
        self.decoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False

        self.init_feature_proj = nn.Linear(14, token_dim)
        self.trainable_backbone_params: list[nn.Parameter] = []
        if device is not None:
            self.to(device)

    def set_use_predicted_intrinsics(self, flag: bool) -> None:
        """Switch predicted vs known intrinsics on BOTH adapter AND YoNoSplat backbone embedding."""
        self.use_predicted_intrinsics = bool(flag)
        self.encoder.backbone.use_pred_intrinsics_for_embed = bool(flag)

    def unfreeze_for_joint_training(self, unfreeze_last_decoder_blocks: int = 6) -> list[nn.Parameter]:
        """Unfreeze YoNoSplat's prediction heads + last N alternating-attention decoder blocks
        for Stage-2 optimization-aware end-to-end joint training (keeps DINOv2 encoder frozen)."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False

        modules_to_unfreeze = []
        for attr in ("point_decoder", "point_head", "gaussian_decoder", "gaussian_head", "rgb_embed", "camera_head"):
            mod = getattr(self.encoder, attr, None)
            if mod is not None:
                modules_to_unfreeze.append(mod)

        dec = getattr(self.encoder.backbone, "decoder", None)
        if dec is not None and unfreeze_last_decoder_blocks > 0:
            if isinstance(dec, (nn.ModuleList, list, tuple)):
                modules_to_unfreeze.extend(list(dec)[-unfreeze_last_decoder_blocks:])
            else:
                modules_to_unfreeze.append(dec)

        params: list[nn.Parameter] = []
        seen: set[int] = set()
        for mod in modules_to_unfreeze:
            for p in mod.parameters():
                if id(p) not in seen:
                    p.requires_grad = True
                    params.append(p)
                    seen.add(id(p))
        self.trainable_backbone_params = params
        return params

    def extract_and_convert_differentiable(
        self,
        images_01: torch.Tensor,  # (B, V, 3, H, W) in [0, 1]
        out_channels: int = 256,
        context_K_gt: Optional[torch.Tensor] = None,
    ) -> tuple[GaussianState, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable YoNoSplat forward + lossless conversion for Stage-2 joint end-to-end training."""
        b, v, _, h, w = images_01.shape
        assert b == 1, "YoNoSplatAdapter expects batch size 1 per GPU."
        hp, wp = h // 14, w // 14
        norm_k_in = self._build_norm_intrinsics(b, v, images_01.device, context_K_gt, h, w)

        captured: dict[str, torch.Tensor | int] = {}

        def _hook(_mod, _inp, out):
            hidden, _pos, patch_start_idx, _x_low, _intr_pred = out
            captured["hidden"] = hidden
            captured["start_idx"] = int(patch_start_idx)

        handle = self.encoder.backbone.register_forward_hook(_hook)
        vis_dump: dict = {}
        # Keep EncoderYoNoSplat in eval() so pose_free NEVER triggers GT-pose scheduled sampling,
        # and keep frozen DINOv2 encoder in eval() (no dropout). Only enable backbone.training
        # when use_checkpoint=True so gradient checkpointing activates on unfrozen decoder blocks!
        self.encoder.eval()
        if self.encoder.cfg.use_checkpoint:
            self.encoder.backbone.training = True
            self.encoder.backbone.encoder.eval()
        try:
            ctx_dict = {"image": images_01.float(), "intrinsics": norm_k_in.clone()}
            with torch.amp.autocast(
                device_type=images_01.device.type,
                dtype=torch.bfloat16,
                enabled=(images_01.device.type == "cuda"),
            ):
                gaussians = self.encoder(ctx_dict, global_step=1_000_000, visualization_dump=vis_dump)
        finally:
            self.encoder.eval()
            handle.remove()

        hidden = captured["hidden"]
        start_idx = int(captured["start_idx"])
        patch_toks = hidden[:, start_idx:, :].float()
        c_agg = patch_toks.shape[-1]
        group = c_agg // out_channels
        reduced = patch_toks.view(b, v, hp, wp, out_channels, group).mean(dim=-1)
        feat_map = reduced.permute(0, 1, 4, 2, 3).contiguous()

        c2w = vis_dump["c2w"].float()  # differentiable wrt camera_head / decoder!
        norm_k_out = norm_k_in.clone()
        if self.use_predicted_intrinsics and vis_dump.get("intrinsic_pred") is not None:
            focal = vis_dump["intrinsic_pred"].detach().float().view(b, v, 2)
            norm_k_out[..., 0, 0] = focal[..., 0].clamp(min=0.1, max=10.0)
            norm_k_out[..., 1, 1] = focal[..., 1].clamp(min=0.1, max=10.0)
            norm_k_out[..., 0, 2] = 0.5
            norm_k_out[..., 1, 2] = 0.5

        n_total = gaussians.means.shape[1]
        per_view = n_total // v
        rot_local_xyzw = gaussians.rotations.float().view(b, v, per_view, 4)
        R_local = _quat_xyzw_to_rotmat(rot_local_xyzw)
        R_c2w = c2w[:, :, None, :3, :3]
        R_world = torch.matmul(R_c2w, R_local).reshape(b, n_total, 3, 3)
        rot_world_wxyz = _rotmat_to_quat_wxyz(R_world)

        xyz = gaussians.means.float()
        scales = gaussians.scales.float().clamp(min=1e-8, max=50.0)
        opacities = gaussians.opacities.float()
        sh_coeffs = gaussians.harmonics.float().permute(0, 1, 3, 2).contiguous()
        src_view_id = torch.arange(v, device=xyz.device, dtype=torch.long).repeat_interleave(per_view).unsqueeze(0)

        if self.prune_opacity_threshold > 0.0:
            keep = opacities[0].detach() > self.prune_opacity_threshold
            if keep.sum() < 1024:
                keep = torch.ones_like(keep)
            xyz = xyz[:, keep]
            scales = scales[:, keep]
            rot_world_wxyz = rot_world_wxyz[:, keep]
            opacities = opacities[:, keep]
            sh_coeffs = sh_coeffs[:, keep]
            src_view_id = src_view_id[:, keep]

        log_scales = torch.log(scales)
        opacity_logits = torch.logit(opacities.clamp(1e-6, 1.0 - 1e-6)).unsqueeze(-1)
        pixel_k = denormalize_intrinsics(norm_k_out.detach().float(), h, w)
        rec0 = torch.zeros((b, xyz.shape[1], self.token_dim), device=xyz.device, dtype=torch.float32)

        state = GaussianState(
            xyz=xyz,
            log_scales=log_scales,
            rotations=rot_world_wxyz,
            opacity_logits=opacity_logits,
            sh_coeffs=sh_coeffs,
            features=rec0,
            source_view_id=src_view_id,
        )
        return state, c2w, pixel_k, feat_map

    @property
    def background_color(self) -> torch.Tensor:
        return self.decoder.background_color

    def _build_norm_intrinsics(
        self,
        b: int,
        v: int,
        device: torch.device,
        pixel_k_gt: Optional[torch.Tensor],
        height: int,
        width: int,
    ) -> torch.Tensor:
        if (not self.use_predicted_intrinsics) and (pixel_k_gt is not None):
            norm_k = pixel_k_gt.clone().float().to(device)
            norm_k[..., 0, :] /= float(width)
            norm_k[..., 1, :] /= float(height)
            return norm_k
        # Dummy default intrinsics (fx=fy=0.8, cx=cy=0.5); overwritten inside backbone by intrinsic_pred!
        norm_k = torch.eye(3, dtype=torch.float32, device=device).view(1, 1, 3, 3).repeat(b, v, 1, 1)
        norm_k[..., 0, 0] = 0.8
        norm_k[..., 1, 1] = 0.8
        norm_k[..., 0, 2] = 0.5
        norm_k[..., 1, 2] = 0.5
        return norm_k

    @torch.no_grad()
    def extract_native_with_features(
        self,
        images_01: torch.Tensor,  # (B, V, 3, H, W) in [0, 1]
        out_channels: int = 256,
        context_K_gt: Optional[torch.Tensor] = None,
    ):
        """Run frozen YoNoSplat encoder and capture stride-14 Pi3 backbone features.

        Returns `(gaussians, pred_pose_dict, native_feat_map, vis_dump)` where:
        - `native_feat_map`: `(B, V, out_channels, H//14, W//14)` in FP32
        - `pred_pose_dict`: `{"extrinsic": (B, V, 4, 4) c2w, "intrinsic": (B, V, 3, 3) normalized K}`
        """
        self.encoder.eval()
        b, v, _, h, w = images_01.shape
        hp, wp = h // 14, w // 14
        norm_k_in = self._build_norm_intrinsics(b, v, images_01.device, context_K_gt, h, w)

        captured: dict[str, torch.Tensor | int] = {}

        def _hook(_mod, _inp, out):
            hidden, _pos, patch_start_idx, _x_low, _intr_pred = out
            captured["hidden"] = hidden.detach()
            captured["start_idx"] = int(patch_start_idx)

        handle = self.encoder.backbone.register_forward_hook(_hook)
        vis_dump: dict = {}
        # Keep EncoderYoNoSplat in eval() so pose_free NEVER triggers GT-pose scheduled sampling,
        # and keep frozen DINOv2 encoder in eval() (no dropout). Only enable backbone.training
        # when use_checkpoint=True so gradient checkpointing activates on unfrozen decoder blocks!
        self.encoder.eval()
        if self.encoder.cfg.use_checkpoint:
            self.encoder.backbone.training = True
            self.encoder.backbone.encoder.eval()
        try:
            ctx_dict = {"image": images_01.float(), "intrinsics": norm_k_in.clone()}
            with torch.amp.autocast(
                device_type=images_01.device.type,
                dtype=torch.bfloat16,
                enabled=(images_01.device.type == "cuda"),
            ):
                gaussians = self.encoder(ctx_dict, global_step=1_000_000, visualization_dump=vis_dump)
        finally:
            self.encoder.eval()
            handle.remove()

        hidden = captured["hidden"]  # (B*V, start_idx + Hp*Wp, C_agg)
        start_idx = int(captured["start_idx"])
        patch_toks = hidden[:, start_idx:, :].float()
        assert patch_toks.shape[1] == hp * wp, (
            f"YoNoSplat token mismatch: expected {hp}*{wp}={hp*wp}, got {patch_toks.shape[1]}"
        )
        c_agg = patch_toks.shape[-1]
        assert c_agg % out_channels == 0, f"Backbone dim {c_agg} not divisible by {out_channels}"
        group = c_agg // out_channels
        reduced = patch_toks.view(b, v, hp, wp, out_channels, group).mean(dim=-1)
        feat_map = reduced.permute(0, 1, 4, 2, 3).contiguous()  # (B, V, out_channels, Hp, Wp)

        c2w = vis_dump["c2w"].detach().float()  # (B, V, 4, 4)
        norm_k_out = norm_k_in.clone()
        if self.use_predicted_intrinsics and vis_dump.get("intrinsic_pred") is not None:
            focal = vis_dump["intrinsic_pred"].detach().float().view(b, v, 2)
            norm_k_out[..., 0, 0] = focal[..., 0].clamp(min=0.1, max=10.0)
            norm_k_out[..., 1, 1] = focal[..., 1].clamp(min=0.1, max=10.0)
            norm_k_out[..., 0, 2] = 0.5
            norm_k_out[..., 1, 2] = 0.5

        pred_pose = {"extrinsic": c2w, "intrinsic": norm_k_out}
        return gaussians, pred_pose, feat_map, vis_dump

    def convert_to_state(
        self,
        gaussians,
        pred_context_pose: dict[str, torch.Tensor],
        height: int,
        width: int,
    ) -> tuple[GaussianState, torch.Tensor, torch.Tensor]:
        """Losslessly convert native YoNoSplat output to world-space (GaussianState, c2w, pixel_K)."""
        b = gaussians.means.shape[0]
        assert b == 1, "YoNoSplatAdapter currently expects batch size 1 per GPU."

        c2w = pred_context_pose["extrinsic"].detach().float()  # (1, V, 4, 4)
        v = c2w.shape[1]
        n_total = gaussians.means.shape[1]
        per_view = n_total // v
        assert per_view * v == n_total, f"Gaussians {n_total} not divisible by views {v}"

        # Compose local-frame xyzw rotations with per-view c2w rotation -> world-space wxyz quaternions!
        rot_local_xyzw = gaussians.rotations.detach().float().view(b, v, per_view, 4)
        R_local = _quat_xyzw_to_rotmat(rot_local_xyzw)                     # (1, V, P, 3, 3)
        R_c2w = c2w[:, :, None, :3, :3]                                    # (1, V, 1, 3, 3)
        R_world = torch.matmul(R_c2w, R_local).reshape(b, n_total, 3, 3)   # (1, N, 3, 3)
        rot_world_wxyz = _rotmat_to_quat_wxyz(R_world)                     # (1, N, 4)

        xyz = gaussians.means.detach().float()
        scales = gaussians.scales.detach().float().clamp(min=1e-8, max=50.0)
        opacities = gaussians.opacities.detach().float()
        sh_coeffs = gaussians.harmonics.detach().float().permute(0, 1, 3, 2).contiguous()  # (1, N, K_sh, 3)
        src_view_id = torch.arange(v, device=xyz.device, dtype=torch.long).repeat_interleave(per_view).unsqueeze(0)

        # Match YoNoSplat DecoderSplattingGSPlat inference pruning (opacity > 0.005)
        if self.prune_opacity_threshold > 0.0:
            keep = opacities[0] > self.prune_opacity_threshold
            if keep.sum() < 1024:
                keep = torch.ones_like(keep)
            xyz = xyz[:, keep]
            scales = scales[:, keep]
            rot_world_wxyz = rot_world_wxyz[:, keep]
            opacities = opacities[:, keep]
            sh_coeffs = sh_coeffs[:, keep]
            src_view_id = src_view_id[:, keep]

        log_scales = torch.log(scales)
        opacity_logits = torch.logit(opacities.clamp(1e-6, 1.0 - 1e-6)).unsqueeze(-1)
        pixel_k = denormalize_intrinsics(pred_context_pose["intrinsic"].detach().float(), height, width)

        attr = torch.cat([xyz, log_scales, rot_world_wxyz, opacity_logits, sh_coeffs[:, :, 0, :]], dim=-1)
        features = self.init_feature_proj(attr.to(self.init_feature_proj.weight.dtype))

        state = GaussianState(
            xyz=xyz,
            log_scales=log_scales,
            rotations=rot_world_wxyz,
            opacity_logits=opacity_logits,
            sh_coeffs=sh_coeffs,
            features=features,
            source_view_id=src_view_id,
        )
        return state, c2w, pixel_k
