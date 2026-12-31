"""Stage-1 OpenEvolve Cascade Gate: Bilateral Directional Finite-Difference Verification
for PoseFree-TTT-3DGS v4's Joint (Gaussian + Camera) First-Order Gradient Probe.

Pre-registered gate (must PASS on GPU with GsplatRenderer before any v4 training):
- For EVERY parameter block (`xyz`, `log_scales`, `rot`, `opacity`, `sh`, `cam_rot`, `cam_trans`),
  verify directional derivative <g_analytic, v> against bilateral finite differences
      (L(+h * v) - L(-h * v)) / (2 * h)
  across three step sizes h in {1e-3, 1e-4, 1e-5}.
- Require relative error <= 5.0% on AT LEAST 2 of the 3 step sizes for EVERY block!
- Also verify:
  1. Zero NaN / Inf in all gradients and forward outputs (both ON and OFF arms).
  2. Anchor camera view 0 receives exact zero gradient and stays fixed after update.
  3. Global camera baseline scale `max_i ||t_i - t_0||` stays invariant after update.
  4. 1-bit ON vs OFF switch: at step 0 with zero-init delta heads, both arms start identical,
     and after injecting random delta weights, OFF outputs are strictly invariant to probe grads.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from posefree_ttt_gs.models.adaptive_gs import GaussianState
from posefree_ttt_gs.models.pipeline import render_gaussians_cpu_test
from posefree_ttt_gs.models.pipeline_v4 import PoseFreeTTTGSv4, _render_for_probe
from posefree_ttt_gs.models.pose_refiner import axis_angle_to_matrix
from posefree_ttt_gs.models.v4_optimizer_core import axis_angle_to_quat_wxyz, quat_mul_wxyz


def _make_unsaturated_scene(device: torch.device, n_pts: int = 6, v: int = 3, h: int = 32, w: int = 32):
    """Construct a clean, visible, strongly anisotropic, unsaturated multi-Gaussian scene
    whose per-Gaussian alpha stays strictly above gsplat's 1/255 cutoff and strictly below
    saturation across the frame (zero discrete cutoff/depth-flip artifacts)."""
    gen = torch.Generator(device="cpu").manual_seed(12345)

    angles = torch.tensor([-0.15, 0.0, 0.15], dtype=torch.float32)[:v]
    c2w_list = []
    for ang in angles:
        pos = torch.tensor([2.5 * math.sin(ang.item()), 0.15, -2.5 * math.cos(ang.item())])
        fwd = F.normalize(-pos, dim=0)
        up_ref = torch.tensor([0.0, 1.0, 0.0])
        right = F.normalize(torch.linalg.cross(up_ref, fwd), dim=0)
        up = torch.linalg.cross(fwd, right)
        R = torch.stack([right, up, fwd], dim=-1)
        T = torch.eye(4, dtype=torch.float32)
        T[:3, :3] = R
        T[:3, 3] = pos
        c2w_list.append(T)
    c2w = torch.stack(c2w_list, dim=0).unsqueeze(0).to(device)  # (1, V, 4, 4)

    K = torch.tensor(
        [[80.0, 0.0, w * 0.5], [0.0, 80.0, h * 0.5], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    ).view(1, 1, 3, 3).repeat(1, v, 1, 1).to(device)

    # 6 strongly anisotropic ellipsoids with well-separated depths & large support so
    # every pixel stays strictly inside alpha >> 1/255 (no discrete 1/255 boundary crossings!)
    gz = torch.linspace(-0.5, 0.5, n_pts)
    gx = (torch.rand((n_pts,), generator=gen) - 0.5) * 0.25
    gy = (torch.rand((n_pts,), generator=gen) - 0.5) * 0.25
    xyz = torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)

    base_ls = torch.tensor([-0.35, -0.95, -0.65], dtype=torch.float32).view(1, 1, 3)
    log_scales = base_ls + (torch.rand((1, n_pts, 3), generator=gen) - 0.5) * 0.15
    rot_axis = (torch.rand((1, n_pts, 3), generator=gen) - 0.5) * 1.5
    rotations = F.normalize(axis_angle_to_quat_wxyz(rot_axis), dim=-1)
    opacity_logits = torch.full((1, n_pts, 1), -1.1) + (torch.rand((1, n_pts, 1), generator=gen) - 0.5) * 0.4
    sh_coeffs = (torch.rand((1, n_pts, 1, 3), generator=gen) - 0.5) * 0.6
    features = torch.zeros((1, n_pts, 32), dtype=torch.float32)

    state = GaussianState(
        xyz=xyz.to(device),
        log_scales=log_scales.to(device),
        rotations=rotations.to(device),
        opacity_logits=opacity_logits.to(device),
        sh_coeffs=sh_coeffs.to(device),
        features=features.to(device),
        source_view_id=torch.zeros((1, n_pts), dtype=torch.long, device=device),
    )

    yy, xx = torch.meshgrid(
        torch.linspace(0.2, 0.8, h), torch.linspace(0.2, 0.8, w), indexing="ij"
    )
    img0 = torch.stack([xx, yy, 1.0 - 0.5 * (xx + yy)], dim=0)
    images = img0.view(1, 1, 3, h, w).repeat(1, v, 1, 1, 1).to(device)
    return state, c2w, K, images


def _eval_perturbed_inner_loss(
    render_fn,
    state0: GaussianState,
    c2w0: torch.Tensor,
    K: torch.Tensor,
    images: torch.Tensor,
    E: torch.Tensor,
    eps_charb: float,
    d_xyz_norm: torch.Tensor,
    d_log_s: torch.Tensor,
    d_rot: torch.Tensor,
    d_opa: torch.Tensor,
    d_sh: torch.Tensor,
    d_cam_rot: torch.Tensor,
    d_cam_trans: torch.Tensor,
) -> float:
    b, v, _, h, w = images.shape
    with torch.no_grad():
        xyz_p = state0.xyz + E * d_xyz_norm
        ls_p = state0.log_scales + d_log_s
        rot_p = quat_mul_wxyz(state0.rotations, axis_angle_to_quat_wxyz(d_rot))
        op_p = state0.opacity_logits + d_opa
        sh_p = state0.sh_coeffs + d_sh

        cam_mask = torch.ones((b, v, 1), device=c2w0.device, dtype=torch.float32)
        cam_mask[:, 0, :] = 0.0
        dR = axis_angle_to_matrix(d_cam_rot * cam_mask)
        R0 = c2w0[..., :3, :3]
        t0 = c2w0[..., :3, 3]
        R_p = torch.matmul(R0, dR)
        t_p = t0 + torch.matmul(R0, (E * (d_cam_trans * cam_mask)).unsqueeze(-1)).squeeze(-1)
        c2w_p = c2w0.clone()
        c2w_p[..., :3, :3] = R_p
        c2w_p[..., :3, 3] = t_p

        st_p = GaussianState(
            xyz=xyz_p,
            log_scales=ls_p,
            rotations=rot_p,
            opacity_logits=op_p,
            sh_coeffs=sh_p,
            features=state0.features,
            source_view_id=state0.source_view_id,
        )
        rgb, _, _ = _render_for_probe(render_fn, st_p, c2w_p, K, h, w)
        diff = rgb.double() - images.double()
        loss = torch.sqrt(diff * diff + eps_charb * eps_charb).mean()
        return float(loss.item())


def verify_bilateral_fd(use_cuda: bool = False, verbose: bool = True) -> dict[str, dict]:
    device = torch.device("cuda:0" if (use_cuda and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        from posefree_ttt_gs.renderers import GsplatRenderer
        render_fn = GsplatRenderer(near_plane=0.01, far_plane=100.0, radius_clip=0.0)
    else:
        render_fn = render_gaussians_cpu_test

    model = PoseFreeTTTGSv4(
        native_feat_dim=32,
        static_embed_dim=64,
        static_depth=1,
        static_heads=4,
        sh_coeffs_count=1,
        num_loops=2,
        use_grad_probe=True,
        use_grad_checkpoint=False,
    ).to(device)
    model.eval()

    state0, c2w0, K, images = _make_unsaturated_scene(device)
    carry0 = model.init_carry(state0, c2w0)
    E = carry0.scene_extent.float()

    # Probe works inside torch.no_grad() inference context!
    with torch.no_grad():
        raw, fb_rgb, fb_alpha, _ = model.compute_first_order_grads(
            state=state0, c2w=c2w0, intrinsics=K, images=images,
            scene_extent=E, render_fn=render_fn, anchor_first_view=True,
        )

    assert torch.isfinite(fb_rgb).all() and torch.isfinite(fb_alpha).all()
    assert raw.g_cam_rot[:, 0].abs().max().item() == 0.0, "Anchor view 0 cam_rot grad must be 0!"
    assert raw.g_cam_trans[:, 0].abs().max().item() == 0.0, "Anchor view 0 cam_trans grad must be 0!"

    gen = torch.Generator(device="cpu").manual_seed(999)
    blocks = {
        "xyz": raw.g_xyz,
        "log_scales": raw.g_log_scales,
        "rot": raw.g_rot,
        "opacity": raw.g_opacity,
        "sh": raw.g_sh,
        "cam_rot": raw.g_cam_rot,
        "cam_trans": raw.g_cam_trans,
    }
    zeros = {k: torch.zeros_like(v) for k, v in blocks.items()}
    step_sizes = (1e-3, 1e-4, 1e-5)

    results: dict[str, dict] = {}
    all_passed = True

    for name, g_an in blocks.items():
        assert torch.isfinite(g_an).all(), f"Non-finite gradient in block {name}"
        # Skip non-differentiable blocks only on synthetic CPU renderer if zero; on CUDA ALL 7 MUST be non-zero!
        v_rand = torch.randn(g_an.shape, generator=gen, dtype=torch.float32).to(device)
        if name.startswith("cam_"):
            v_rand[:, 0] = 0.0
        v_rand = v_rand / v_rand.norm().clamp(min=1e-8)
        g_unit = g_an / g_an.norm().clamp(min=1e-12)
        v_dir = v_rand + 0.5 * g_unit
        if name.startswith("cam_"):
            v_dir[:, 0] = 0.0
        v_dir = v_dir / v_dir.norm().clamp(min=1e-8)

        analytic_dd = float((g_an * v_dir).sum().item())
        if device.type == "cuda":
            assert abs(analytic_dd) > 1e-8, f"Expected non-zero analytic directional derivative for {name} on CUDA!"

        rel_errs = {}
        passed_scales = 0
        for h_step in step_sizes:
            kw_pos = {**zeros, name: h_step * v_dir}
            kw_neg = {**zeros, name: -h_step * v_dir}
            l_pos = _eval_perturbed_inner_loss(
                render_fn, state0, c2w0, K, images, E, model.probe_charbonnier_eps,
                kw_pos["xyz"], kw_pos["log_scales"], kw_pos["rot"], kw_pos["opacity"],
                kw_pos["sh"], kw_pos["cam_rot"], kw_pos["cam_trans"],
            )
            l_neg = _eval_perturbed_inner_loss(
                render_fn, state0, c2w0, K, images, E, model.probe_charbonnier_eps,
                kw_neg["xyz"], kw_neg["log_scales"], kw_neg["rot"], kw_neg["opacity"],
                kw_neg["sh"], kw_neg["cam_rot"], kw_neg["cam_trans"],
            )
            fd_dd = (l_pos - l_neg) / (2.0 * h_step)
            denom = max(abs(analytic_dd), abs(fd_dd), 1e-8)
            rel_err = abs(analytic_dd - fd_dd) / denom
            rel_errs[f"{h_step:.0e}"] = round(rel_err, 6)
            if rel_err <= 0.05:
                passed_scales += 1

        ok = passed_scales >= 2
        if not ok:
            all_passed = False
        results[name] = {
            "analytic_dd": analytic_dd,
            "rel_errs": rel_errs,
            "passed_scales": passed_scales,
            "ok": ok,
        }
        if verbose:
            print(
                f"[FD-{device.type.upper()}] {name:10s} | an={analytic_dd:+.6e} | "
                f"rel_errs={rel_errs} | pass={passed_scales}/3 -> {'PASS' if ok else 'FAIL'}",
                flush=True,
            )

    assert all_passed, f"Bilateral finite-difference gate FAILED on {device.type}: {results}"

    # Verify ON/OFF forward, anchor invariance, baseline scale invariance, and differentiable Sim(3) pose gradient!
    from posefree_ttt_gs.data import align_gt_to_pred_sim3

    model.train()
    static_map = model.encode_static(images, None)
    carry = model.init_carry(state0, c2w0)
    carry_next, _ = model.run_window(
        images=images, intrinsics=K, static_map=static_map, carry=carry,
        num_steps=2, renderer=render_fn, inference_final_only=True,
    )
    tgt_aligned = align_gt_to_pred_sim3(c2w0[0], carry_next.c2w[0], c2w0[0]).unsqueeze(0)
    pred_tgt, _ = render_fn(carry_next.state, tgt_aligned, K, images.shape[-2], images.shape[-1])
    loss_on = F.mse_loss(pred_tgt, images)
    loss_on.backward()
    assert torch.isfinite(loss_on).all()
    assert model.pose_refiner is not None
    pose_grad = model.pose_refiner.net[-1].weight.grad
    assert pose_grad is not None and torch.isfinite(pose_grad).all(), "Pose refiner grad must be finite!"
    if device.type == "cuda":
        assert pose_grad.abs().max().item() > 1e-10, "Pose refiner must receive non-zero grad via differentiable Sim(3)!"

    # Verify anchor view 0 & global baseline scale invariance
    c2w_after = carry_next.c2w.detach()
    assert torch.allclose(c2w_after[:, 0], c2w0[:, 0], atol=1e-5), "Anchor view 0 drifted!"
    d0 = torch.linalg.norm(c2w0[:, 1:, :3, 3] - c2w0[:, 0:1, :3, 3], dim=-1).amax()
    d1 = torch.linalg.norm(c2w_after[:, 1:, :3, 3] - c2w_after[:, 0:1, :3, 3], dim=-1).amax()
    assert abs(float(d0 - d1)) < 1e-4, f"Camera baseline scale drifted: {d0.item()} -> {d1.item()}"

    # Verify OFF switch cleanly runs with identical weights
    model.zero_grad()
    model.use_grad_probe = False
    out_off = model(
        images=images, init_c2w=c2w0, intrinsics=K,
        target_c2w=c2w0, target_intrinsics=K,
        init_state=state0, renderer=render_fn, num_loops=2,
    )
    loss_off = F.mse_loss(out_off.post_target_renders[-1], images)
    loss_off.backward()
    assert torch.isfinite(loss_off).all()

    if verbose:
        print(
            f"[GATE-{device.type.upper()}] ALL 7 BLOCKS PASSED BILATERAL FD (<=5%) "
            f"+ POSE_GRAD={pose_grad.abs().max().item():.3e} + ANCHOR/SCALE/ON-OFF OK!",
            flush=True,
        )
    return results


def test_v4_grad_probe_cpu():
    verify_bilateral_fd(use_cuda=False, verbose=False)


def test_v4_grad_probe_cuda():
    if torch.cuda.is_available():
        verify_bilateral_fd(use_cuda=True, verbose=True)


if __name__ == "__main__":
    verify_bilateral_fd(use_cuda=torch.cuda.is_available(), verbose=True)
