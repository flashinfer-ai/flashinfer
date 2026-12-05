"""Single-rank SM90 Humming MXFP4 MegaMoE with a non-gated ReLU^2 FC1.

``fc1_activation="relu2"`` keeps FC1's ``intermediate`` weight rows in natural
order (no gate/up interleave) and applies ``relu(x)^2`` in the FC1 epilogue;
each epilogue warpgroup forms one 128-channel FC2 activation scale.  The
oracle reuses the independent Humming decode of
``test_sm90_pull_mxfp4_kernel_vs_reference.py``.

Run the single-GPU check on Hopper::

    MEGA_NO_DIST=1 CUDA_VISIBLE_DEVICES=0 pytest -v -m arch_hopper \
        tests/moe_ep/test_sm90_pull_mxfp4_relu2_kernel_vs_reference.py
"""

from __future__ import annotations

import pytest

from .test_sm90_pull_mxfp4_kernel_vs_reference import (
    _decode_processed_leg,
    _hybrid_wgmma_reference,
    _make_raw_leg,
    _quantize_fc2_k64_reference,
    _require_hopper,
    _sm90_tree,
)

FC1_SCALE_K = 64
FC2_SCALE_K = 128


def _relu2_problem(
    *, hidden, intermediate, experts=2, topk=2, num_tokens=13, max_tokens=32
):
    import torch

    generator = torch.Generator(device="cuda").manual_seed(4049)
    hidden_states = (
        torch.randn(
            num_tokens, hidden, dtype=torch.float32, device="cuda", generator=generator
        )
        * 0.5
    ).to(torch.bfloat16)
    token = torch.arange(num_tokens, device="cuda", dtype=torch.int64)
    topk_ids = torch.stack([(token + k).remainder(experts) for k in range(topk)], dim=1)
    first = 0.2 + 0.6 * (token.to(torch.float32) + 1.0) / (num_tokens + 1.0)
    topk_weights = torch.stack((first, 1.0 - first), dim=1).contiguous()
    w13, w13_scale = _make_raw_leg(
        experts=experts, rows=intermediate, logical_k=hidden, salt=1
    )
    w2, w2_scale = _make_raw_leg(
        experts=experts, rows=hidden, logical_k=intermediate, salt=9
    )
    return {
        "hidden": hidden,
        "intermediate": intermediate,
        "experts": experts,
        "topk": topk,
        "num_tokens": num_tokens,
        "max_tokens": max_tokens,
        "hidden_states": hidden_states.contiguous(),
        "topk_ids": topk_ids.contiguous(),
        "topk_weights": topk_weights,
        "w13": w13,
        "w13_scale": w13_scale,
        "w2": w2,
        "w2_scale": w2_scale,
    }


def _relu2_reference_terms(
    *, problem, symm_buffer, transformed_l1, transformed_l2, weights_before_fc2
):
    """Per-(token, slot) FC2 rows ``[n, topk, hidden]`` in BF16."""
    import torch

    n = problem["num_tokens"]
    fc1_weight, fc1_residual = _decode_processed_leg(transformed_l1)
    fc2_weight, fc2_residual = _decode_processed_leg(transformed_l2)
    terms = torch.zeros(
        (n, problem["topk"], problem["hidden"]), dtype=torch.bfloat16, device="cuda"
    )
    old_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for expert in range(problem["experts"]):
            routed = (symm_buffer.topk_idx[:n] == expert).nonzero(as_tuple=False)
            assert routed.numel() > 0
            tokens, slots = routed[:, 0], routed[:, 1]
            activation = symm_buffer.x[tokens]
            fc1_scale = symm_buffer.x_sf[tokens, 0][:, None].expand(
                -1, problem["hidden"] // FC1_SCALE_K
            )
            fc1 = _hybrid_wgmma_reference(
                activation, fc1_scale, fc1_weight[expert], fc1_residual[expert]
            )
            act = torch.relu(fc1).square()
            if weights_before_fc2:
                act.mul_(
                    symm_buffer.topk_weights[tokens, slots]
                    .to(torch.float32)
                    .unsqueeze(1)
                )
            fc2_activation, fc2_scale = _quantize_fc2_k64_reference(act, FC2_SCALE_K)
            fc2 = _hybrid_wgmma_reference(
                fc2_activation,
                fc2_scale,
                fc2_weight[expert],
                fc2_residual[expert],
                FC2_SCALE_K,
            )
            terms[tokens, slots] = fc2.to(torch.bfloat16)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_allow_tf32
    return terms


def _check_close(actual, expected, label):
    import torch

    actual = actual.to(torch.float32)
    expected = expected.to(torch.float32)
    assert torch.isfinite(actual).all()
    relative_l2 = (actual - expected).norm() / expected.norm().clamp_min(1.0e-6)
    print(
        f"[sm90 mxfp4 relu2 {label}] rel_l2={relative_l2.item():.4g} "
        f"max|d|={(actual - expected).abs().max().item():.4g} "
        f"amax(ref)={expected.abs().max().item():.4g}"
    )
    scale = expected.abs().max().clamp_min(1.0e-6)
    torch.testing.assert_close(
        actual / scale, expected / scale, rtol=3.0e-2, atol=2.0e-2
    )
    assert relative_l2.item() < 0.035


def _run(
    monkeypatch,
    *,
    mma_tiler_mnk,
    defer_topk_reduce,
    weights_before_fc2,
    pingpong=False,
    cluster_shape_mnk=(1, 1, 1),
    hidden=512,
    intermediate=512,
    num_tokens=13,
    max_tokens=32,
):
    _require_hopper()
    import torch

    from flashinfer.moe_ep import PrequantizedMoEWeights
    from flashinfer.moe_ep.backends.mega.kernel.sm90.fp8_mxfp4_bf16_pull_cutedsl import (
        preprocess_mega_weights,
    )
    from flashinfer.moe_ep.backends.mega.kernel.sm90.fp8_mxfp4_bf16_pull_cutedsl.staging import (
        stage_mega_moe_inputs,
    )

    monkeypatch.setenv("MEGA_NO_DIST", "1")
    pkg = _sm90_tree()
    problem = _relu2_problem(
        hidden=hidden,
        intermediate=intermediate,
        num_tokens=num_tokens,
        max_tokens=max_tokens,
    )
    raw = PrequantizedMoEWeights(
        w13=problem["w13"],
        w2=problem["w2"],
        w13_scale=problem["w13_scale"],
        w2_scale=problem["w2_scale"],
    )
    transformed_l1, transformed_l2 = preprocess_mega_weights(
        raw,
        intermediate_size=intermediate,
        hidden_size=hidden,
        fc1_activation="relu2",
    )
    symm_buffer = pkg.get_symm_buffer_for_hopper_mxfp4_mega_moe(
        problem["experts"],
        problem["max_tokens"],
        problem["topk"],
        hidden,
        intermediate,
        0,
        1,
        swap_ab=True,
        pingpong=pingpong,
        mma_tiler_mnk=mma_tiler_mnk,
        active_dispatch_warps=1,
        cluster_shape_mnk=cluster_shape_mnk,
        apply_routing_weights_before_fc2=weights_before_fc2,
        fc1_activation="relu2",
        defer_topk_reduce=defer_topk_reduce,
    )
    try:
        assert symm_buffer._frontend.config.fc2_act_scale_k == FC2_SCALE_K
        stage_mega_moe_inputs(
            problem["hidden_states"],
            problem["topk_weights"],
            problem["topk_ids"],
            symm_buffer.x,
            symm_buffer.x_sf,
            symm_buffer.topk_idx,
            symm_buffer.topk_weights,
            quantize_input=True,
        )
        n = problem["num_tokens"]
        terms = _relu2_reference_terms(
            problem=problem,
            symm_buffer=symm_buffer,
            transformed_l1=transformed_l1,
            transformed_l2=transformed_l2,
            weights_before_fc2=weights_before_fc2,
        )
        if defer_topk_reduce:
            rows = pkg.hopper_mxfp4_mega_moe(
                None,
                transformed_l1,
                transformed_l2,
                symm_buffer,
                num_tokens=n,
                sync=True,
            )
            assert rows.shape == (n, problem["topk"], hidden)
            _check_close(rows, terms, "unreduced")
            again = pkg.hopper_mxfp4_mega_moe(
                None,
                transformed_l1,
                transformed_l2,
                symm_buffer,
                num_tokens=n,
                sync=True,
            )
            assert torch.equal(again, rows)
            return
        y = torch.empty((n, hidden), dtype=torch.bfloat16, device="cuda")
        pkg.hopper_mxfp4_mega_moe(
            y, transformed_l1, transformed_l2, symm_buffer, num_tokens=n, sync=True
        )
        weight = (
            torch.ones_like(problem["topk_weights"])
            if weights_before_fc2
            else symm_buffer.topk_weights[:n]
        )
        expected = (terms.to(torch.float32) * weight.unsqueeze(-1)).sum(dim=1)
        _check_close(y, expected, "reduced")
    finally:
        symm_buffer.destroy()


@pytest.mark.arch_hopper
@pytest.mark.parametrize(
    "mma_tiler_mnk", [(256, 32, 128), (256, 64, 256), (128, 32, 128)]
)
def test_sm90_mxfp4_relu2_reduced_matches_reference(monkeypatch, mma_tiler_mnk):
    _run(
        monkeypatch,
        mma_tiler_mnk=mma_tiler_mnk,
        defer_topk_reduce=False,
        weights_before_fc2=True,
    )


@pytest.mark.arch_hopper
def test_sm90_mxfp4_relu2_weights_in_reduce_matches_reference(monkeypatch):
    _run(
        monkeypatch,
        mma_tiler_mnk=(256, 32, 128),
        defer_topk_reduce=False,
        weights_before_fc2=False,
    )


@pytest.mark.arch_hopper
@pytest.mark.parametrize("mma_tiler_mnk", [(256, 32, 128), (128, 16, 128)])
def test_sm90_mxfp4_relu2_unreduced_rows_match_reference(monkeypatch, mma_tiler_mnk):
    _run(
        monkeypatch,
        mma_tiler_mnk=mma_tiler_mnk,
        defer_topk_reduce=True,
        weights_before_fc2=False,
    )


# The default tactics for hidden 8192 / intermediate 4096 / 256 experts / top-8
# on 8 ranks, smallest to largest token bucket.
@pytest.mark.arch_hopper
@pytest.mark.parametrize(
    "mma_tiler_mnk, cluster_shape_mnk",
    [
        ((256, 16, 256), (2, 1, 1)),
        ((256, 32, 128), (1, 1, 1)),
        ((256, 64, 256), (2, 1, 1)),
    ],
)
def test_sm90_mxfp4_relu2_unreduced_rows_large_shape(
    monkeypatch, mma_tiler_mnk, cluster_shape_mnk
):
    _run(
        monkeypatch,
        mma_tiler_mnk=mma_tiler_mnk,
        cluster_shape_mnk=cluster_shape_mnk,
        defer_topk_reduce=True,
        weights_before_fc2=False,
        hidden=8192,
        intermediate=4096,
        num_tokens=77,
        max_tokens=128,
    )
