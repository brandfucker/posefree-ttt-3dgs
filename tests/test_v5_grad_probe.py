"""Unit tests for PoseFree-TTT-3DGS v5: parameter budget, Step-0 FP32 identity, and all 6 ablation variants."""

import torch

from posefree_ttt_gs.models.adaptive_gs import GaussianState
from posefree_ttt_gs.models.v5_light_optimizer import build_v5_variant


def _make_dummy_scene(b: int = 1, v: int = 2, n: int = 64, h: int = 28, w: int = 42):
    torch.manual_seed(0)
    images = torch.rand(b, v, 3, h, w)
    c2w = torch.eye(4).view(1, 1, 4, 4).repeat(b, v, 1, 1)
    c2w[:, 1, 0, 3] = 0.25
    K = torch.tensor([[30.0, 0.0, w / 2.0], [0.0, 30.0, h / 2.0], [0.0, 0.0, 1.0]]).view(1, 1, 3, 3).repeat(b, v, 1, 1)
    xyz = torch.randn(b, n, 3) * 0.3
    xyz[..., 2] += 2.0
    rot = torch.zeros(b, n, 4)
    rot[..., 0] = 1.0
    state = GaussianState(
        xyz=xyz,
        log_scales=torch.full((b, n, 3), -3.0),
        rotations=rot,
        opacity_logits=torch.zeros(b, n, 1),
        sh_coeffs=torch.zeros(b, n, 1, 3),
        features=torch.zeros(b, n, 32),
        source_view_id=torch.zeros(b, n, dtype=torch.long),
    )
    nat = torch.randn(b, v, 256, h // 14, w // 14)
    return images, c2w, K, state, nat


def test_v5_param_budget_and_step0_identity():
    images, c2w, K, state, nat = _make_dummy_scene()
    for variant in ("full", "deltasplat_repro", "no_probe", "no_moments", "no_3d_precond", "no_pose_cov"):
        model = build_v5_variant(variant, num_loops=2, use_grad_checkpoint=False)
        n_params = sum(p.numel() for p in model.parameters())
        assert n_params < 3_500_000, f"v5 {variant} exceeded lightweight 3.5M param budget: {n_params:,}"

        out = model(
            images=images, init_c2w=c2w, intrinsics=K,
            init_state=state, native_feat_map=nat,
            num_loops=2, inference_final_only=True,
        )
        st_k = out.post_states[-1]
        c2w_k = out.post_poses[-1]
        assert torch.allclose(st_k.xyz, state.xyz, atol=1e-6), f"{variant} xyz drifted at Step-0!"
        assert torch.allclose(st_k.log_scales, state.log_scales, atol=1e-6), f"{variant} scale drifted at Step-0!"
        assert torch.allclose(st_k.rotations, state.rotations, atol=1e-6), f"{variant} rot drifted at Step-0!"
        assert torch.allclose(st_k.opacity_logits, state.opacity_logits, atol=1e-6), f"{variant} opa drifted at Step-0!"
        assert torch.allclose(st_k.sh_coeffs, state.sh_coeffs, atol=1e-6), f"{variant} sh drifted at Step-0!"
        assert torch.allclose(c2w_k, c2w, atol=1e-6), f"{variant} pose drifted at Step-0!"
