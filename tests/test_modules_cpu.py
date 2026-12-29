"""Strict CPU unit tests verifying every audited invariant of PoseFree-TTT-3DGS."""

import math

import torch

from posefree_ttt_gs.losses import UncertaintyGatedDistillationLoss
from posefree_ttt_gs.models import (
    LargeChunkTTTLayer,
    PoseFreeTTTGS,
    PoseResidualRefiner,
)
from posefree_ttt_gs.utils import compute_psnr, compute_ssim


def test_ttt_layer_duplication_invariance_and_zero_write_carry():
    """Verify duplication invariance of fast-weight updates and exact identity carry when write_memory=False."""
    torch.manual_seed(0)
    layer = LargeChunkTTTLayer(dim=64, num_heads=4, beta=0.5)
    x = torch.randn(1, 16, 64)
    _, fw_1x = layer(x)
    x_dup = torch.cat([x, x, x], dim=1)  # 3x duplicated tokens
    _, fw_3x = layer(x_dup)
    assert torch.allclose(fw_1x, fw_3x, atol=1e-5), "Fast-weight update must be invariant to token duplication!"

    # Zero-write / write_memory=False must preserve carried fast weight identically
    _, fw_carry = layer(x, fast_weight=fw_1x, write_memory=False)
    assert torch.allclose(fw_carry, fw_1x, atol=1e-6)


def test_pose_refiner_body_frame_90deg_rotation():
    """Verify right/body-frame SE(3) composition T' = T @ Delta_T on a 90-degree rotated camera."""
    refiner = PoseResidualRefiner(dim=32, max_rot_rad=0.1, max_trans_step=0.1)
    # Zero-init identity check
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    # Rotate camera 1 by +90 deg around Z: body +x maps to world +y
    c2w[0, 1, 0, 0] = 0.0
    c2w[0, 1, 0, 1] = -1.0
    c2w[0, 1, 1, 0] = 1.0
    c2w[0, 1, 1, 1] = 0.0

    tokens = torch.randn(1, 2, 32)
    updated_id, delta_id = refiner(tokens, c2w, anchor_first_view=True)
    assert torch.allclose(updated_id, c2w, atol=1e-5)
    assert torch.allclose(delta_id[:, 0], torch.zeros_like(delta_id[:, 0]))

    # Set bias to pure body-frame +x translation; world translation must move along +y (not +x)
    with torch.no_grad():
        refiner.net[-1].bias.zero_()
        refiner.net[-1].bias[3] = 0.05  # body +x
    updated, _ = refiner(tokens, c2w, anchor_first_view=True)
    dt_world = updated[0, 1, :3, 3] - c2w[0, 1, :3, 3]
    assert abs(float(dt_world[0])) < 1e-5, f"Expected ~0 world X shift, got {dt_world}"
    assert float(dt_world[1]) > 0.01, f"Expected positive world Y shift for 90-deg Z camera, got {dt_world}"
    # View 0 remains strictly anchored
    assert torch.allclose(updated[0, 0], c2w[0, 0], atol=1e-6)


def test_k1_final_novel_view_and_pose_gradients():
    """Verify K=1 final novel-view RGB loss delivers finite nonzero grads to delta head & surviving spawn decoder,
    and post-update context render delivers nonzero grads to pose refiner."""
    torch.manual_seed(42)
    b, v, h, w = 1, 3, 32, 32
    images = torch.rand(b, v, 3, h, w)
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(b, v, 1, 1)
    c2w[:, 1, 0, 3] = 0.15
    c2w[:, 2, 0, 3] = -0.15
    intrinsics = torch.tensor([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]])
    intrinsics = intrinsics.view(1, 1, 3, 3).repeat(b, v, 1, 1)

    target_c2w = torch.eye(4).view(1, 1, 4, 4).repeat(b, 2, 1, 1)
    target_c2w[:, 0, 0, 3] = 0.05
    target_c2w[:, 1, 0, 3] = -0.05
    target_K = intrinsics[:, :2]
    gt_novel = torch.rand(b, 2, 3, h, w)

    model = PoseFreeTTTGS(
        dim=64,
        ttt_depth=2,
        ttt_heads=4,
        num_loops=1,
        subsample_stride=4,
        feedback_stride=8,
        spawn_per_loop=16,
        max_gaussians=256,
    )
    out = model(images, c2w, intrinsics, target_c2w=target_c2w, target_intrinsics=target_K)
    assert len(out.post_states) == 1
    assert len(out.post_target_renders) == 1
    # Newborns must survive compaction at K=1
    assert out.post_states[-1].is_newborn is not None
    assert int(out.post_states[-1].is_newborn.sum()) == 16

    # Backprop ONLY final novel-view RGB loss
    novel_loss = (out.post_target_renders[-1] - gt_novel).abs().mean()
    novel_loss.backward()

    delta_grad = model.gs_delta_head[-1].weight.grad
    spawn_grad = model.adaptive_gs.spawn_decoder[-1].weight.grad
    assert delta_grad is not None and torch.isfinite(delta_grad).all() and delta_grad.abs().sum() > 0
    assert spawn_grad is not None and torch.isfinite(spawn_grad).all() and spawn_grad.abs().sum() > 0

    # Separately test pose_refiner gradient through post-update context render
    model.zero_grad()
    out2 = model(images, c2w, intrinsics)
    obs_loss = (out2.post_obs_renders[-1] - images).abs().mean()
    obs_loss.backward()
    pose_grad = model.pose_refiner.net[-1].weight.grad
    assert pose_grad is not None and torch.isfinite(pose_grad).all() and pose_grad.abs().sum() > 0


def test_distillation_pseudo_only_empty_mask_and_zero_outside_support():
    """Verify teacher loss works with gt_novel=None, handles empty mask safely, and gives 0 grad outside support."""
    criterion = UncertaintyGatedDistillationLoss(lambda_obs=0.0, lambda_novel_gt=0.0, lambda_distill=1.0)
    pred = torch.rand(1, 2, 3, 16, 16, requires_grad=True)
    teacher = torch.rand(1, 2, 3, 16, 16)

    # Empty mask -> finite zero loss
    empty_mask = torch.zeros(1, 2, 1, 16, 16)
    loss_empty, _ = criterion(post_target_renders=[pred], gt_novel=None, difix_target=teacher, teacher_mask=empty_mask)
    assert torch.isfinite(loss_empty) and float(loss_empty) == 0.0

    # Support only on top-left 4x4 block -> bottom-right pixels must receive strictly zero gradient
    mask = torch.zeros(1, 2, 1, 16, 16)
    mask[:, :, :, :4, :4] = 1.0
    loss, stats = criterion(post_target_renders=[pred], gt_novel=None, difix_target=teacher, teacher_mask=mask)
    assert torch.isfinite(loss) and stats["distill"] > 0.0
    loss.backward()
    assert pred.grad[:, :, :, 8:, 8:].abs().max().item() == 0.0
    assert pred.grad[:, :, :, :4, :4].abs().sum().item() > 0.0

    psnr = compute_psnr(pred.detach(), teacher)
    ssim = compute_ssim(pred.detach().view(2, 3, 16, 16), teacher.view(2, 3, 16, 16))
    assert torch.isfinite(psnr) and torch.isfinite(ssim)
