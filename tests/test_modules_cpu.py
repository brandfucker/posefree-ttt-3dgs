"""Strict CPU unit tests verifying v1 & v2 invariants of PoseFree-TTT-3DGS."""

import torch

from posefree_ttt_gs.losses import UncertaintyGatedDistillationLoss
from posefree_ttt_gs.models import (
    GaussianState,
    LargeChunkTTTLayer,
    PoseFreeTTTGS,
    PoseFreeTTTGSv2,
    PoseResidualRefiner,
    SpatialGridTTTLayer,
)
from posefree_ttt_gs.utils import compute_psnr, compute_ssim


def test_ttt_layer_duplication_invariance_and_zero_write_carry():
    torch.manual_seed(0)
    layer = LargeChunkTTTLayer(dim=64, num_heads=4, beta=0.5)
    x = torch.randn(1, 16, 64)
    _, fw_1x = layer(x)
    x_dup = torch.cat([x, x, x], dim=1)
    _, fw_3x = layer(x_dup)
    assert torch.allclose(fw_1x, fw_3x, atol=1e-5)
    _, fw_carry = layer(x, fast_weight=fw_1x, write_memory=False)
    assert torch.allclose(fw_carry, fw_1x, atol=1e-6)


def test_spatial_grid_ttt_cell_isolation_and_zero_write():
    torch.manual_seed(1)
    layer = SpatialGridTTTLayer(dim=32, num_heads=4, grid_res=4, beta=0.5)
    b, v, c, d = 1, 3, 64, 32
    keys = torch.randn(b, v, c, d)
    vals = torch.randn(b, v, c, d)
    valid = torch.zeros(b, v, c, 1)
    valid[:, :, 5, :] = 1.0  # only cell 5 has valid observations

    fw0 = layer.init_fast_weight(b, keys.device)
    _, fw1 = layer.write_cells(keys, vals, valid, fast_weight=fw0, write_memory=True)
    # Unsupported cells must remain strictly untouched (exact identity carry)
    assert torch.allclose(fw1[:, 0], fw0[:, 0], atol=1e-6)
    assert not torch.allclose(fw1[:, 5], fw0[:, 5], atol=1e-6)

    # write_memory=False leaves even supported cell 5 untouched
    _, fw_nowrite = layer.write_cells(keys, vals, valid, fast_weight=fw0, write_memory=False)
    assert torch.allclose(fw_nowrite, fw0, atol=1e-6)


def test_pose_refiner_body_frame_90deg_rotation():
    refiner = PoseResidualRefiner(dim=32, max_rot_rad=0.1, max_trans_step=0.1)
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    c2w[0, 1, 0, 0] = 0.0
    c2w[0, 1, 0, 1] = -1.0
    c2w[0, 1, 1, 0] = 1.0
    c2w[0, 1, 1, 1] = 0.0

    tokens = torch.randn(1, 2, 32)
    updated_id, delta_id = refiner(tokens, c2w, anchor_first_view=True)
    assert torch.allclose(updated_id, c2w, atol=1e-5)
    assert torch.allclose(delta_id[:, 0], torch.zeros_like(delta_id[:, 0]))

    with torch.no_grad():
        refiner.net[-1].bias.zero_()
        refiner.net[-1].bias[3] = 0.05
    updated, _ = refiner(tokens, c2w, anchor_first_view=True)
    dt_world = updated[0, 1, :3, 3] - c2w[0, 1, :3, 3]
    assert abs(float(dt_world[0])) < 1e-5
    assert float(dt_world[1]) > 0.01
    assert torch.allclose(updated[0, 0], c2w[0, 0], atol=1e-6)


def test_v2_pipeline_direct_projection_equal_count_replace_and_gradients():
    torch.manual_seed(42)
    b, v, h, w = 1, 3, 32, 32
    n = 128
    images = torch.rand(b, v, 3, h, w)
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(b, v, 1, 1)
    c2w[:, 1, 0, 3] = 0.15
    c2w[:, 2, 0, 3] = -0.15
    intrinsics = torch.tensor([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]).view(1, 1, 3, 3).repeat(b, v, 1, 1)

    target_c2w = c2w[:, :2].clone()
    target_K = intrinsics[:, :2].clone()
    gt_novel = torch.rand(b, 2, 3, h, w)

    # Initial state centered in front of cameras at z ~ 2.0
    xyz = torch.randn(b, n, 3) * 0.3
    xyz[..., 2] = xyz[..., 2].abs() + 1.5
    init_state = GaussianState(
        xyz=xyz,
        log_scales=torch.full((b, n, 3), -3.5),
        rotations=torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).repeat(b, n, 1),
        opacity_logits=torch.zeros(b, n, 1),
        sh_coeffs=torch.zeros(b, n, 1, 3),
        features=torch.randn(b, n, 32),
    )
    init_depth = torch.full((b, v, 1, h, w), 2.0)

    model = PoseFreeTTTGSv2(
        dim=32,
        ttt_depth=2,
        ttt_heads=4,
        grid_res=4,
        num_loops=2,
        replace_loops=(2,),
        max_replace_per_round=16,
        use_grad_checkpoint=False,
    )
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    # Step 0: exact zero-init heads receive non-zero gradients first
    out = model(
        images=images,
        init_c2w=c2w,
        intrinsics=intrinsics,
        target_c2w=target_c2w,
        target_intrinsics=target_K,
        init_state=init_state,
        init_depth=init_depth,
    )
    assert len(out.post_states) == 2
    # Equal-count 1-for-1 replacement keeps exact Gaussian count N
    assert out.post_states[-1].num_gaussians == n
    assert len(out.replaced_counts) == 1 and out.replaced_counts[0] > 0

    loss0 = (out.post_target_renders[-1] - gt_novel).abs().mean()
    loss0.backward()
    assert model.gs_delta_head[-1].weight.grad is not None and model.gs_delta_head[-1].weight.grad.abs().sum() > 0
    assert model.adaptive_gs.spawn_decoder[-1].weight.grad is not None and model.adaptive_gs.spawn_decoder[-1].weight.grad.abs().sum() > 0
    opt.step()
    opt.zero_grad()

    # Step 1: once zero-init heads move off zero, gradients must flow all the way to img_feat_enc and grid_ttt
    out1 = model(
        images=images,
        init_c2w=c2w,
        intrinsics=intrinsics,
        target_c2w=target_c2w,
        target_intrinsics=target_K,
        init_state=init_state,
        init_depth=init_depth,
    )
    loss1 = (out1.post_target_renders[-1] - gt_novel).abs().mean()
    loss1.backward()
    assert model.img_feat_enc[0].weight.grad is not None and model.img_feat_enc[0].weight.grad.abs().sum() > 0
    assert model.grid_ttt.layers[0].k_proj.weight.grad is not None and model.grid_ttt.layers[0].k_proj.weight.grad.abs().sum() > 0


def test_distillation_pseudo_only_empty_mask_and_zero_outside_support():
    criterion = UncertaintyGatedDistillationLoss(lambda_obs=0.0, lambda_novel_gt=0.0, lambda_distill=1.0)
    pred = torch.rand(1, 2, 3, 16, 16, requires_grad=True)
    teacher = torch.rand(1, 2, 3, 16, 16)

    empty_mask = torch.zeros(1, 2, 1, 16, 16)
    loss_empty, _ = criterion(post_target_renders=[pred], gt_novel=None, difix_target=teacher, teacher_mask=empty_mask)
    assert torch.isfinite(loss_empty) and float(loss_empty) == 0.0

    mask = torch.zeros(1, 2, 1, 16, 16)
    mask[:, :, :, :4, :4] = 1.0
    loss, stats = criterion(post_target_renders=[pred], gt_novel=None, difix_target=teacher, teacher_mask=mask)
    assert torch.isfinite(loss) and stats["distill"] > 0.0
    loss.backward()
    assert pred.grad[:, :, :, 8:, 8:].abs().max().item() == 0.0
    assert pred.grad[:, :, :, :4, :4].abs().sum().item() > 0.0
    assert torch.isfinite(compute_psnr(pred.detach(), teacher))
    assert torch.isfinite(compute_ssim(pred.detach().view(2, 3, 16, 16), teacher.view(2, 3, 16, 16)))
