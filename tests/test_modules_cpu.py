"""Fast CPU unit tests validating PoseFree-TTT-3DGS forward & backward passes."""

import torch

from posefree_ttt_gs.losses import UncertaintyGatedDistillationLoss
from posefree_ttt_gs.models import (
    LargeChunkTTTLayer,
    PoseFreeTTTGS,
    PoseResidualRefiner,
)
from posefree_ttt_gs.utils import compute_psnr, compute_ssim


def test_ttt_layer_linear_memory_and_query():
    layer = LargeChunkTTTLayer(dim=64, num_heads=4)
    x = torch.randn(2, 32, 64, requires_grad=True)
    y, fw = layer(x)
    assert y.shape == (2, 32, 64)
    assert fw.shape == (2, 4, 16, 16)

    q = torch.randn(2, 8, 64)
    q_out = layer.query_memory(q, fw)
    assert q_out.shape == (2, 8, 64)
    (y.sum() + q_out.sum()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_pose_refiner_zero_init_identity():
    refiner = PoseResidualRefiner(dim=64)
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(2, 4, 1, 1)
    tokens = torch.randn(2, 4, 64)
    updated, delta = refiner(tokens, c2w, anchor_first_view=True)
    assert torch.allclose(updated, c2w, atol=1e-5)
    assert torch.allclose(delta[:, 0], torch.zeros_like(delta[:, 0]))


def test_end_to_end_pipeline_and_distillation_loss():
    b, v, h, w = 1, 3, 32, 32
    images = torch.rand(b, v, 3, h, w)
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(b, v, 1, 1)
    c2w[:, 1, 0, 3] = 0.2
    c2w[:, 2, 0, 3] = -0.2
    intrinsics = torch.tensor([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]])
    intrinsics = intrinsics.view(1, 1, 3, 3).repeat(b, v, 1, 1)

    model = PoseFreeTTTGS(
        dim=64,
        ttt_depth=2,
        ttt_heads=4,
        num_loops=2,
        subsample_stride=4,
        spawn_per_loop=16,
        max_gaussians=512,
    )
    out = model(images, c2w, intrinsics)
    assert len(out.states) == 3  # init + 2 loops
    assert out.states[-1].num_gaussians > out.states[0].num_gaussians

    criterion = UncertaintyGatedDistillationLoss()
    difix_target = torch.rand_like(images)
    unc_mask = torch.rand(b, v, 1, h, w)
    loss, stats = criterion(
        rendered_obs_list=out.rendered_obs,
        gt_obs=images,
        rendered_novel_list=out.rendered_obs,
        gt_novel=images,
        difix_novel=difix_target,
        uncertainty_novel=unc_mask,
        keep_gates=out.keep_gates,
        pose_deltas=out.pose_deltas,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert stats["loss"] > 0.0
    psnr = compute_psnr(out.rendered_obs[-1].detach(), images)
    ssim = compute_ssim(out.rendered_obs[-1].detach().view(b * v, 3, h, w), images.view(b * v, 3, h, w))
    assert torch.isfinite(psnr) and torch.isfinite(ssim)
