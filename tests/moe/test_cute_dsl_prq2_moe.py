"""PRQ2 W2A4 swap-AB MoE on SM100/SM103 against the stock W4A4 path.

The PRQ2 kernels decode seeds and signed G128 scales into operand A in the
kernel. The stock W4A4 kernels read the same values from expanded NVFP4
operands. Both must give the same output bits, and both must match the
bit-exact swap-AB reference.
"""

import pytest
import torch

from flashinfer.tllm_enums import DEFAULT_SWIGLU_LIMIT, ActivationType
from flashinfer.utils import get_compute_capability

from tests.moe.test_helpers.cute_dsl_moe_swap_ab_reference import (
    assert_cute_dsl_moe_bits,
    cute_dsl_moe_reference,
)
from tests.moe.test_helpers.prq2_reference import (
    expand_prq_to_nvfp4,
    expand_prq2_to_nvfp4,
    make_prq_weights,
    make_prq2_weights,
)


def _require_sm100_family():
    from flashinfer.cute_dsl import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("Requires CuTe DSL")
    if not torch.cuda.is_available() or get_compute_capability(
        torch.device("cuda")
    ) not in ((10, 0), (10, 3)):
        pytest.skip("Requires SM100 or SM103")


def _inputs(tokens, experts, hidden, inter, top_k, seed=0):
    gen = torch.Generator().manual_seed(seed)
    device = "cuda"
    w1, s1 = make_prq2_weights(experts, inter, hidden, generator=gen, device=device)
    w2, s2 = make_prq2_weights(experts, hidden, inter, generator=gen, device=device)
    # Finite NVFP4 activations: any E2M1 byte, E4M3 scales in [2^-6, 2^2).
    x = torch.randint(0, 256, (tokens, hidden // 2), generator=gen, dtype=torch.uint8)
    x_sf = (
        torch.ldexp(
            1 + torch.randint(0, 8, (tokens, hidden // 16), generator=gen) / 8,
            torch.randint(-6, 2, (tokens, hidden // 16), generator=gen),
        )
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    scores = torch.rand(tokens, experts, generator=gen)
    ids = scores.topk(top_k, dim=-1).indices.to(torch.int32)
    weights = torch.softmax(torch.randn(tokens, top_k, generator=gen), -1)
    return dict(
        x=x.to(device),
        x_sf=x_sf.to(device),
        token_selected_experts=ids.to(device),
        token_final_scales=weights.to(device),
        w1=(w1, s1),
        w2=(w2, s2),
        w1_alpha=torch.ones(experts, device=device),
        w2_alpha=torch.ones(experts, device=device),
        fc2_input_scale=torch.ones(1, device=device),
    )


def _run(inputs, weight_dtype, tile_m, tile_n, **options):
    from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl

    if weight_dtype.startswith("prq"):
        (w1, s1), (w2, s2) = inputs["w1"], inputs["w2"]
    else:
        fmt = inputs.get("fmt", "prq2")
        w1, s1 = expand_prq_to_nvfp4(fmt, *inputs["w1"])
        w2, s2 = expand_prq_to_nvfp4(fmt, *inputs["w2"])
    experts = inputs["w1_alpha"].numel()
    cluster = (min(tile_m, 256) // 128, 1)
    return _moe_core_impl(
        x=inputs["x"],
        x_sf=inputs["x_sf"],
        token_selected_experts=inputs["token_selected_experts"],
        token_final_scales=inputs["token_final_scales"],
        w1_weight=w1,
        w1_weight_sf=s1,
        w1_alpha=inputs["w1_alpha"],
        fc2_input_scale=inputs["fc2_input_scale"],
        w2_weight=w2,
        w2_weight_sf=s2,
        w2_alpha=inputs["w2_alpha"],
        num_experts=experts,
        top_k=inputs["token_selected_experts"].shape[1],
        num_local_experts=experts,
        tile_size=tile_n,
        gemm1_mma_tiler_mn=(tile_m, tile_n),
        gemm1_cluster_shape_mn=cluster,
        gemm2_mma_tiler_mn=(tile_m, tile_n),
        gemm2_cluster_shape_mn=cluster,
        use_fused_finalize=False,
        activation_type=ActivationType.Relu2.value,
        weight_dtype=weight_dtype,
        swap_ab=True,
        **options,
    ).clone()


@pytest.mark.parametrize(
    "tokens,experts,hidden,inter,top_k",
    [
        (8, 8, 1024, 1536, 2),
        (17, 16, 256, 384, 3),
        (300, 16, 1024, 1536, 9),
        (1000, 240, 1024, 1536, 9),
    ],
)
@pytest.mark.parametrize(
    "tile_m,tile_n", [(128, 128), (128, 64), (256, 128), (256, 256), (512, 128)]
)
def test_prq2_matches_expanded_w4a4(
    tokens, experts, hidden, inter, top_k, tile_m, tile_n
):
    _require_sm100_family()
    inputs = _inputs(tokens, experts, hidden, inter, top_k)
    actual = _run(inputs, "prq2", tile_m, tile_n)
    expected = _run(inputs, "float4_e2m1fn", tile_m, tile_n)
    assert_cute_dsl_moe_bits(actual, expected)


# hidden 1024, top-9 expert pairs (experts, intermediate) at hidden 1024, top-9; M 1 to 16384.
@pytest.mark.parametrize("experts,inter", [(240, 1536), (304, 2048), (368, 2560)])
@pytest.mark.parametrize("tokens", [1, 129, 4096, 16384])
def test_prq2_hidden1024_top9_shapes_match_expanded_w4a4(experts, inter, tokens):
    _require_sm100_family()
    inputs = _inputs(tokens, experts, 1024, inter, 9, seed=tokens)
    for tile_m, tile_n in ((128, 128), (256, 256)):
        actual = _run(inputs, "prq2", tile_m, tile_n)
        expected = _run(inputs, "float4_e2m1fn", tile_m, tile_n)
        assert_cute_dsl_moe_bits(actual, expected)


def _public_args(inputs, weight_mode):
    if weight_mode == "prq2_w2a4":
        (w1, s1), (w2, s2) = inputs["w1"], inputs["w2"]
    else:
        w1, s1 = expand_prq2_to_nvfp4(*inputs["w1"])
        w2, s2 = expand_prq2_to_nvfp4(*inputs["w2"])
    return dict(
        x=inputs["x"],
        x_sf=inputs["x_sf"],
        token_selected_experts=inputs["token_selected_experts"],
        token_final_scales=inputs["token_final_scales"],
        w1_weight=w1,
        w1_weight_sf=s1,
        w1_alpha=inputs["w1_alpha"],
        fc2_input_scale=inputs["fc2_input_scale"],
        w2_weight=w2,
        w2_weight_sf=s2,
        w2_alpha=inputs["w2_alpha"],
    )


def test_prq2_public_api_and_wrapper_match_w4a4():
    _require_sm100_family()
    from flashinfer.fused_moe.cute_dsl.fused_moe import (
        CuteDslMoEWrapper,
        cute_dsl_fused_moe,
    )

    experts, hidden, inter, top_k = 16, 1024, 1536, 9
    inputs = _inputs(257, experts, hidden, inter, top_k, seed=5)
    outputs = {}
    for mode in ("prq2_w2a4", "w4a4"):
        common = dict(
            num_experts=experts,
            top_k=top_k,
            use_fused_finalize=False,
            activation_type=ActivationType.Relu2.value,
            quant_mode=mode,
            swap_ab=True,
        )
        outputs[mode] = cute_dsl_fused_moe(**_public_args(inputs, mode), **common)
        wrapper = CuteDslMoEWrapper(
            num_experts=experts,
            top_k=top_k,
            hidden_size=hidden,
            intermediate_size=inter,
            use_fused_finalize=False,
            activation_type=ActivationType.Relu2.value,
            quant_mode=mode,
            swap_ab=True,
        )
        outputs[mode + "-wrapper"] = wrapper.run(**_public_args(inputs, mode))
    assert_cute_dsl_moe_bits(outputs["prq2_w2a4"], outputs["w4a4"])
    assert_cute_dsl_moe_bits(outputs["prq2_w2a4-wrapper"], outputs["w4a4-wrapper"])


def test_prq2_requires_swap_ab():
    from flashinfer.fused_moe.cute_dsl.fused_moe import _check_prq2_supported

    with pytest.raises(ValueError, match="swap_ab=True"):
        _check_prq2_supported("prq2_w2a4", False, "cpu")
    _check_prq2_supported("w4a4", False, "cpu")


@pytest.mark.parametrize("tokens", [8, 129])
def test_prq2_matches_reference(tokens):
    _require_sm100_family()
    inputs = _inputs(tokens, 8, 512, 768, 2, seed=1)
    actual = _run(inputs, "prq2", 128, 128)
    w1, s1 = expand_prq2_to_nvfp4(*inputs["w1"])
    w2, s2 = expand_prq2_to_nvfp4(*inputs["w2"])
    expected = cute_dsl_moe_reference(
        x=inputs["x"],
        x_sf=inputs["x_sf"],
        token_selected_experts=inputs["token_selected_experts"],
        token_final_scales=inputs["token_final_scales"],
        w1_weight=w1,
        w1_weight_sf=s1,
        w1_alpha=inputs["w1_alpha"],
        fc2_input_scale=inputs["fc2_input_scale"],
        w2_weight=w2,
        w2_weight_sf=s2,
        w2_alpha=inputs["w2_alpha"],
        activation_type=ActivationType.Relu2,
    )
    assert_cute_dsl_moe_bits(actual, expected)


def test_prq2_expansion_matches_lcg_rule():
    gen = torch.Generator().manual_seed(3)
    seeds, scales = make_prq2_weights(1, 128, 128, generator=gen, device="cpu")
    payload, sf = expand_prq2_to_nvfp4(seeds, scales)
    first = int(seeds.view(torch.int32)[0, 0, 0]) & 0xFFFF
    word = (first * 1664525 + 1013904223) & 0xFFFFFFFF
    if int(scales[0, 0, 0]) & 0x80:
        word ^= 0x88888888
    assert payload[0, 0, :4].tolist() == [(word >> (8 * i)) & 255 for i in range(4)]
    assert int(sf[0, 0, 0, 0, 0, 0]) == int(scales[0, 0, 0]) & 0x7F
    assert int(sf[5, 2, 0, 3, 1, 0]) == int(scales[0, 69, 0]) & 0x7F


@pytest.mark.parametrize("tile_m,tile_n", [(128, 64), (256, 128)])
def test_prq2_shared_operand_a_matches_expanded_w4a4(tile_m, tile_n):
    _require_sm100_family()
    inputs = _inputs(300, 16, 1024, 1536, 9, seed=7)
    actual = _run(inputs, "prq2", tile_m, tile_n, prq2_operand_a="shared")
    expected = _run(inputs, "float4_e2m1fn", tile_m, tile_n)
    assert_cute_dsl_moe_bits(actual, expected)


def test_prq2_tactic_operand_a_field():
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab_tuner import (
        DEFAULT_SWAP_AB_MOE_TACTIC,
        canonicalize_swap_ab_tactic,
    )

    assert canonicalize_swap_ab_tactic(DEFAULT_SWAP_AB_MOE_TACTIC)[5] == (
        "tmem",
        "tmem",
    )
    assert canonicalize_swap_ab_tactic(DEFAULT_SWAP_AB_MOE_TACTIC)[6] == 4
    eight = canonicalize_swap_ab_tactic(DEFAULT_SWAP_AB_MOE_TACTIC + ("tmem", 8))
    assert eight[5:] == (("tmem", "tmem"), 8)
    with pytest.raises(ValueError):
        canonicalize_swap_ab_tactic(DEFAULT_SWAP_AB_MOE_TACTIC + ("tmem", 6))
    shared = canonicalize_swap_ab_tactic(DEFAULT_SWAP_AB_MOE_TACTIC + ("shared",))
    assert shared[5] == ("shared", "shared")
    mixed = canonicalize_swap_ab_tactic(
        DEFAULT_SWAP_AB_MOE_TACTIC + (["slab", "tmem"],)
    )
    assert mixed[5] == ("slab", "tmem")
    with pytest.raises(ValueError):
        canonicalize_swap_ab_tactic(DEFAULT_SWAP_AB_MOE_TACTIC + ("smem",))


# Slab reuse: one expert's route tiles run back to back and reuse the decoded A.
@pytest.mark.parametrize(
    "experts,inter", [(16, 1536), (240, 1536), (304, 2048), (368, 2560)]
)
@pytest.mark.parametrize("tokens", [129, 4096])
@pytest.mark.parametrize("tile_m,tile_n", [(128, 64), (128, 128), (256, 128)])
def test_prq2_slab_reuse_matches_expanded_w4a4(experts, inter, tokens, tile_m, tile_n):
    _require_sm100_family()
    inputs = _inputs(tokens, experts, 1024, inter, 9, seed=11 + tokens)
    actual = _run(inputs, "prq2", tile_m, tile_n, prq2_operand_a="slab")
    expected = _run(inputs, "float4_e2m1fn", tile_m, tile_n)
    assert_cute_dsl_moe_bits(actual, expected)


@pytest.mark.parametrize(
    "operand_a", [("slab", "tmem"), ("tmem", "slab"), ("shared", "slab")]
)
def test_prq2_per_gemm_operand_a_matches_expanded_w4a4(operand_a):
    _require_sm100_family()
    inputs = _inputs(4096, 304, 1024, 2048, 9, seed=13)
    actual = _run(inputs, "prq2", 256, 128, prq2_operand_a=operand_a)
    expected = _run(inputs, "float4_e2m1fn", 256, 128)
    assert_cute_dsl_moe_bits(actual, expected)


# TMEM operand A at K256 stages (M128/M256, and M512 with two channel tiles), with
# the A columns inside the overlapping accumulator interval; shared A at M512 K256.
# FC2 K = 2688 leaves a 128-wide tail stage.
@pytest.mark.parametrize(
    "tile_m,tile_n,operand_a",
    [
        (128, 256, "tmem"),
        (256, 256, "tmem"),
        (256, 128, "tmem"),
        (512, 128, "tmem"),
        (512, 64, "tmem"),
        (512, 128, "shared"),
    ],
)
@pytest.mark.parametrize("tokens", [300, 4096])
def test_prq2_k256_operand_a_matches_expanded_w4a4(tile_m, tile_n, operand_a, tokens):
    _require_sm100_family()
    inputs = _inputs(tokens, 16, 1024, 2688, 9, seed=17 + tokens)
    depth = dict(gemm1_k_steps=4, gemm2_k_steps=4)
    actual = _run(inputs, "prq2", tile_m, tile_n, prq2_operand_a=operand_a, **depth)
    expected = _run(inputs, "float4_e2m1fn", tile_m, tile_n, **depth)
    assert_cute_dsl_moe_bits(actual, expected)


# M512 decodes into TMEM only at K256; a K512 "tmem" tactic falls back to shared
# operand A (the TMEM fit check must not admit it), so its bits equal "shared".
@pytest.mark.parametrize("tile_n", [32, 128])
def test_prq2_m512_k512_keeps_shared_operand_a(tile_n):
    _require_sm100_family()
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab_kernel import (
        Sm100BlockScaledGroupedGemmKernel,
    )

    assert not Sm100BlockScaledGroupedGemmKernel.prq2_tmem_a_fits(512, tile_n, 8)
    inputs = _inputs(300, 16, 1024, 2688, 9, seed=31)
    depth = dict(gemm1_k_steps=8, gemm2_k_steps=8)
    actual = _run(inputs, "prq2", 512, tile_n, prq2_operand_a="tmem", **depth)
    expected = _run(inputs, "prq2", 512, tile_n, prq2_operand_a="shared", **depth)
    assert_cute_dsl_moe_bits(actual, expected)


# "tsfa" keeps the scale factors of operand A in tensor memory (with the shared
# scale block) at one A stage less; its bits equal the default placement.
@pytest.mark.parametrize(
    "tile_m,tile_n,k_steps", [(512, 128, 4), (256, 128, 8), (512, 64, 4)]
)
def test_prq2_tsfa_operand_a_matches_tmem(tile_m, tile_n, k_steps):
    _require_sm100_family()
    inputs = _inputs(4096, 16, 1024, 2688, 9, seed=37)
    depth = dict(gemm1_k_steps=k_steps, gemm2_k_steps=k_steps)
    actual = _run(inputs, "prq2", tile_m, tile_n, prq2_operand_a="tsfa", **depth)
    expected = _run(inputs, "prq2", tile_m, tile_n, prq2_operand_a="tmem", **depth)
    assert_cute_dsl_moe_bits(actual, expected)


# FC1 with two epilogue warpgroups (8 warps) splits the token slabs; the bits
# must equal the 4-warp stock W4A4 result, for PRQ2 and for stock W4A4.
@pytest.mark.parametrize(
    "tile_m,tile_n,k_steps",
    [(256, 256, 4), (256, 256, 8), (512, 128, 4), (128, 128, 8)],
)
@pytest.mark.parametrize("tokens", [300, 4096])
def test_fc1_eight_epilogue_warps_match_expanded_w4a4(tile_m, tile_n, k_steps, tokens):
    _require_sm100_family()
    inputs = _inputs(tokens, 16, 1024, 2688, 9, seed=29 + tokens)
    depth = dict(gemm1_k_steps=k_steps, gemm2_k_steps=k_steps)
    expected = _run(inputs, "float4_e2m1fn", tile_m, tile_n, **depth)
    for weight_dtype in ("prq2", "float4_e2m1fn"):
        actual = _run(
            inputs, weight_dtype, tile_m, tile_n, gemm1_epilogue_warps=8, **depth
        )
        assert_cute_dsl_moe_bits(actual, expected)


# PRQ2 W2A16: the SM100 W4A16 kernel expands the same seed and scale tensors in
# its transform warps. It must match the same kernel on the expanded NVFP4 weights.
def _run_w2a16(
    tokens, experts, hidden, inter, top_k, activation, swiglu_limit, prq2, tactic, seed
):
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import launch_w4a16_moe

    gen = torch.Generator().manual_seed(seed)
    rows = 2 * inter if activation == ActivationType.Swiglu else inter
    w1, s1 = make_prq2_weights(experts, rows, hidden, generator=gen, device="cuda")
    w2, s2 = make_prq2_weights(experts, hidden, inter, generator=gen, device="cuda")
    x = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16).cuda()
    ids = (
        torch.rand(tokens, experts, generator=gen)
        .topk(top_k, -1)
        .indices.to(torch.int32)
        .cuda()
    )
    scales = torch.softmax(torch.randn(tokens, top_k, generator=gen), -1).cuda()
    if not prq2:
        w1, s1 = expand_prq2_to_nvfp4(w1, s1)
        w2, s2 = expand_prq2_to_nvfp4(w2, s2)
    return launch_w4a16_moe(
        x=x,
        token_selected_experts=ids,
        token_final_scales=scales,
        w1_weight=w1,
        w1_weight_sf=s1,
        w1_alpha=torch.ones(experts, device="cuda"),
        w2_weight=w2,
        w2_weight_sf=s2,
        w2_alpha=torch.ones(experts, device="cuda"),
        num_experts=experts,
        num_local_experts=experts,
        local_expert_offset=0,
        moe_output=torch.empty(tokens, hidden, dtype=torch.bfloat16, device="cuda"),
        use_fused_finalize=False,
        enable_pdl=False,
        activation_type=activation,
        swiglu_limit=swiglu_limit,
        tactic=tactic,
        swap_ab=True,
        prq2_weights=prq2,
    ).clone()


@pytest.mark.parametrize(
    "experts,hidden,inter,top_k,activation,swiglu_limit",
    [
        # hidden 1024, top-9
        (16, 1024, 1536, 9, ActivationType.Relu2, DEFAULT_SWIGLU_LIMIT),
        # Super (K tail)
        (32, 1024, 2688, 22, ActivationType.Relu2, DEFAULT_SWIGLU_LIMIT),
        (1, 4096, 5376, 1, ActivationType.Relu2, DEFAULT_SWIGLU_LIMIT),  # Super shared
        (8, 5120, 2304, 6, ActivationType.Swiglu, 10.0),  # hidden 5120, top-6 SwiGLU
        # hidden 2560, top-10 SwiGLU (K tail)
        (16, 2560, 640, 10, ActivationType.Swiglu, DEFAULT_SWIGLU_LIMIT),
        # 384 rows: a (2, 1) cluster pads past the last row tile (guarded scale loads)
        (8, 384, 1536, 6, ActivationType.Relu2, DEFAULT_SWIGLU_LIMIT),
    ],
)
@pytest.mark.parametrize("tokens", [1, 8, 32, 128])
@pytest.mark.parametrize("route_tile,cluster", [(8, (1, 1)), (32, (2, 1))])
def test_prq2_w2a16_matches_expanded_w4a16(
    experts, hidden, inter, top_k, activation, swiglu_limit, tokens, route_tile, cluster
):
    _require_sm100_family()
    gemm = ((128, route_tile, 256), cluster, True)
    args = (tokens, experts, hidden, inter, top_k, activation, swiglu_limit)
    actual = _run_w2a16(*args, True, (gemm, gemm), seed=tokens)
    expected = _run_w2a16(*args, False, (gemm, gemm), seed=tokens)
    assert torch.isfinite(actual.float()).all()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_prq2_w2a16_rejects_two_cta_tiles():
    _require_sm100_family()
    gemm = ((256, 32, 256), (2, 1), True)
    with pytest.raises(ValueError, match="one-CTA M128"):
        _run_w2a16(
            8,
            16,
            1024,
            1536,
            9,
            ActivationType.Relu2,
            DEFAULT_SWIGLU_LIMIT,
            True,
            (gemm, gemm),
            0,
        )


def test_prq2_w2a16_public_api_matches_launcher():
    """quant_mode='prq2_w2a16' (explicit tactic and autotuned) equals the launcher."""
    _require_sm100_family()
    from flashinfer.autotuner import autotune
    from flashinfer.fused_moe.cute_dsl.fused_moe import cute_dsl_fused_moe

    experts, hidden, inter, top_k, tokens = 16, 1024, 1536, 9, 32
    gen = torch.Generator().manual_seed(5)
    w1, s1 = make_prq2_weights(experts, inter, hidden, generator=gen, device="cuda")
    w2, s2 = make_prq2_weights(experts, hidden, inter, generator=gen, device="cuda")
    x = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16).cuda()
    ids = (
        torch.rand(tokens, experts, generator=gen)
        .topk(top_k, -1)
        .indices.to(torch.int32)
        .cuda()
    )
    scales = torch.softmax(torch.randn(tokens, top_k, generator=gen), -1).cuda()
    kwargs = dict(
        x=x,
        x_sf=None,
        token_selected_experts=ids,
        token_final_scales=scales,
        w1_weight=w1,
        w1_weight_sf=s1,
        w1_alpha=torch.ones(experts, device="cuda"),
        fc2_input_scale=None,
        w2_weight=w2,
        w2_weight_sf=s2,
        w2_alpha=torch.ones(experts, device="cuda"),
        num_experts=experts,
        top_k=top_k,
        use_fused_finalize=False,
        activation_type=ActivationType.Relu2.value,
        quant_mode="prq2_w2a16",
        swap_ab=True,
    )
    gemm = ((128, 8, 256), (1, 1), True)
    actual = cute_dsl_fused_moe(**kwargs, tactic=(gemm, gemm)).clone()
    expected = _run_w2a16(
        tokens,
        experts,
        hidden,
        inter,
        top_k,
        ActivationType.Relu2,
        DEFAULT_SWIGLU_LIMIT,
        True,
        (gemm, gemm),
        5,
    )
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    # Untuned call: the runner falls back to the PRQ2 default (one-CTA M128) tactic.
    untuned = cute_dsl_fused_moe(**kwargs).clone()
    assert torch.equal(untuned.view(torch.int16), expected.view(torch.int16))
    with autotune(True):
        tuned = cute_dsl_fused_moe(**kwargs).clone()
    assert torch.isfinite(tuned.float()).all()
    with pytest.raises(ValueError, match="swap_ab"):
        cute_dsl_fused_moe(**{**kwargs, "swap_ab": False})


# ModelOpt layout: uint8 seed bytes, signed E4M3 scales [E, N, K/G] with G = 128,
# 32 or 16, and a per-expert FP32 weight_scale_2 as w1_alpha / w2_alpha. PRQ1
# expands with the dual32 codebook (weight dtype "prq1").
def _modelopt_inputs(fmt, group, tokens, experts, hidden, inter, top_k, seed):
    inputs = _inputs(tokens, experts, hidden, inter, top_k, seed=seed)
    gen = torch.Generator().manual_seed(seed + 101)
    for name, rows, k in (("w1", inter, hidden), ("w2", hidden, inter)):
        inputs[name] = make_prq_weights(
            fmt, experts, rows, k, generator=gen, device="cuda", group=group
        )
    for name in ("w1_alpha", "w2_alpha"):
        inputs[name] = (0.25 + 4 * torch.rand(experts, generator=gen)).cuda()
    inputs["fmt"] = fmt
    return inputs


def _with_group(inputs, group):
    """The same seeds with the G128 scales repeated to G (same weights)."""
    out = dict(inputs)
    for name in ("w1", "w2"):
        seeds, scales = inputs[name]
        out[name] = (seeds, scales.repeat_interleave(128 // group, dim=-1).contiguous())
    return out


def test_prq_seeds_must_be_uint8():
    from flashinfer.fused_moe.cute_dsl.moe_utils import (
        prq_scale_group,
        prq_seed_words,
    )

    words = torch.zeros(2, 128, 64, dtype=torch.int32)
    with pytest.raises(TypeError, match="uint8 seed bytes"):
        prq_seed_words(words, "prq2")
    seeds = prq_seed_words(words.view(torch.uint8), "prq2")
    assert seeds.dtype == torch.int32 and seeds.data_ptr() == words.data_ptr()
    assert prq_seed_words(words.view(torch.uint8), "prq1").dtype == torch.uint16
    prq3 = torch.zeros(2, 128, 384, dtype=torch.uint8)
    assert prq_seed_words(prq3, "prq3").shape == (2, 128, 96)
    one = torch.zeros(1, 128, 32, dtype=torch.uint8).as_strided(
        (1, 128, 32), (1, 32, 1)
    )
    assert prq_seed_words(one, "prq2").shape == (1, 128, 8)
    with pytest.raises(ValueError, match="32-byte"):
        prq_seed_words(words.view(torch.uint8).view(-1)[4:260].view(1, 1, 256), "prq2")
    for group in (128, 32, 16):
        scales = torch.zeros(2, 128, 1024 // group, dtype=torch.uint8)
        assert prq_scale_group(scales, seeds, 1024) == group
    with pytest.raises(ValueError, match="G in"):
        prq_scale_group(torch.zeros(2, 128, 16, dtype=torch.uint8), seeds, 1024)


@pytest.mark.parametrize("operand_a", ["tmem", "shared"])
@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("fmt", ["prq2", "prq1", "prq3"])
def test_prq_group_scales_match_reference(fmt, group, operand_a):
    _require_sm100_family()
    inputs = _modelopt_inputs(fmt, group, 129, 8, 512, 768, 2, seed=group)
    actual = _run(inputs, fmt, 128, 128, prq2_operand_a=operand_a)
    assert_cute_dsl_moe_bits(actual, _modelopt_reference(inputs, fmt))


@pytest.mark.parametrize("operand_a", ["tmem", "shared"])
def test_prq3_g128_matches_reference(operand_a):
    _require_sm100_family()
    inputs = _modelopt_inputs("prq3", 128, 129, 8, 512, 768, 2, seed=7)
    actual = _run(inputs, "prq3", 128, 128, prq2_operand_a=operand_a)
    assert_cute_dsl_moe_bits(actual, _modelopt_reference(inputs, "prq3"))


def _modelopt_reference(inputs, fmt):
    w1, s1 = expand_prq_to_nvfp4(fmt, *inputs["w1"])
    w2, s2 = expand_prq_to_nvfp4(fmt, *inputs["w2"])
    return cute_dsl_moe_reference(
        x=inputs["x"],
        x_sf=inputs["x_sf"],
        token_selected_experts=inputs["token_selected_experts"],
        token_final_scales=inputs["token_final_scales"],
        w1_weight=w1,
        w1_weight_sf=s1,
        w1_alpha=inputs["w1_alpha"],
        fc2_input_scale=inputs["fc2_input_scale"],
        w2_weight=w2,
        w2_weight_sf=s2,
        w2_alpha=inputs["w2_alpha"],
        activation_type=ActivationType.Relu2,
    )


# Every operand-A placement (TMEM with shared or TMEM SFA and the shared scale
# block, slab reuse, M512, shared A) at G32/G16: G128 scales repeated to G give
# the G128 bits, and varied G scales give the bits of the shared-A placement
# (the shared-A case itself: the reference). FC2 K = 2688 leaves a 128-wide tail stage.
@pytest.mark.parametrize(
    "tile_m,tile_n,k_steps,operand_a",
    [
        (128, 128, None, "tmem"),
        (128, 64, None, "slab"),
        (256, 128, 8, "tsfa"),
        (512, 128, 4, "tmem"),
        (512, 64, 4, "tsfa"),
        (256, 256, 4, "shared"),
    ],
)
@pytest.mark.parametrize("group", [32, 16])
@pytest.mark.parametrize("fmt", ["prq2", "prq1", "prq3"])
def test_prq_group_scales_operand_a_paths(
    fmt, group, tile_m, tile_n, k_steps, operand_a
):
    _require_sm100_family()
    depth = dict(gemm1_k_steps=k_steps, gemm2_k_steps=k_steps)
    g128 = _modelopt_inputs(fmt, 128, 1024, 16, 1024, 2688, 9, seed=41)
    run = dict(prq2_operand_a=operand_a, **depth)
    assert_cute_dsl_moe_bits(
        _run(_with_group(g128, group), fmt, tile_m, tile_n, **run),
        _run(g128, fmt, tile_m, tile_n, **run),
    )
    varied = _modelopt_inputs(fmt, group, 1024, 16, 1024, 2688, 9, seed=43)
    expected = (
        _modelopt_reference(varied, fmt)
        if operand_a == "shared"
        else _run(varied, fmt, tile_m, tile_n, prq2_operand_a="shared", **depth)
    )
    assert_cute_dsl_moe_bits(_run(varied, fmt, tile_m, tile_n, **run), expected)


# A16: the W4A16 kernel on the PRQ seeds equals the same kernel on the expanded
# NVFP4 weights for G32/G16 scales and non-unit per-expert alphas.
def _at_offset(t, offset):
    """A copy of ``t`` that starts ``offset`` bytes into a fresh buffer."""
    buf = torch.empty(t.numel() + 64, dtype=t.dtype, device=t.device)
    start = (-buf.data_ptr()) % 32 + offset
    out = buf[start : start + t.numel()].view(t.shape)
    out.copy_(t)
    return out


def _run_modelopt_a16(
    fmt,
    group,
    tokens,
    experts,
    hidden,
    inter,
    top_k,
    activation,
    prq,
    tactic,
    seed,
    scale_offset=0,
):
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import launch_w4a16_moe

    gen = torch.Generator().manual_seed(seed)
    rows = 2 * inter if activation == ActivationType.Swiglu else inter
    w1, s1 = make_prq_weights(
        fmt, experts, rows, hidden, generator=gen, device="cuda", group=group
    )
    w2, s2 = make_prq_weights(
        fmt, experts, hidden, inter, generator=gen, device="cuda", group=group
    )
    alphas = [(0.25 + 4 * torch.rand(experts, generator=gen)).cuda() for _ in "12"]
    x = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16).cuda()
    ids = (
        torch.rand(tokens, experts, generator=gen)
        .topk(top_k, -1)
        .indices.to(torch.int32)
        .cuda()
    )
    scales = torch.softmax(torch.randn(tokens, top_k, generator=gen), -1).cuda()
    if not prq:
        w1, s1 = expand_prq_to_nvfp4(fmt, w1, s1)
        w2, s2 = expand_prq_to_nvfp4(fmt, w2, s2)
    elif scale_offset:
        s1, s2 = _at_offset(s1, scale_offset), _at_offset(s2, scale_offset)
    return launch_w4a16_moe(
        x=x,
        token_selected_experts=ids,
        token_final_scales=scales,
        w1_weight=w1,
        w1_weight_sf=s1,
        w1_alpha=alphas[0],
        w2_weight=w2,
        w2_weight_sf=s2,
        w2_alpha=alphas[1],
        num_experts=experts,
        num_local_experts=experts,
        local_expert_offset=0,
        moe_output=torch.empty(tokens, hidden, dtype=torch.bfloat16, device="cuda"),
        use_fused_finalize=False,
        enable_pdl=False,
        activation_type=activation,
        tactic=tactic,
        swap_ab=True,
        prq2_weights=prq and fmt == "prq2",
        prq1_weights=prq and fmt == "prq1",
        prq3_weights=prq and fmt == "prq3",
    ).clone()


@pytest.mark.parametrize(
    "experts,hidden,inter,top_k,activation",
    [
        (16, 1024, 1536, 9, ActivationType.Relu2),
        (16, 2560, 640, 10, ActivationType.Swiglu),  # K tail
    ],
)
@pytest.mark.parametrize("tokens", [1, 32])
@pytest.mark.parametrize(
    "route_tile,cluster,tile_k", [(8, (1, 1), 256), (32, (2, 1), 256), (8, (1, 1), 64)]
)
@pytest.mark.parametrize("group", [128, 32, 16])
@pytest.mark.parametrize("fmt", ["prq2", "prq1", "prq3"])
def test_prq_modelopt_a16_matches_expanded_w4a16(
    fmt,
    group,
    experts,
    hidden,
    inter,
    top_k,
    activation,
    tokens,
    route_tile,
    cluster,
    tile_k,
):
    _require_sm100_family()
    if fmt == "prq1":
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16_utils import (
            _HAS_DIRECT_FP4_TO_BF16_CVT,
        )

        if not _HAS_DIRECT_FP4_TO_BF16_CVT:
            pytest.skip("PRQ1 W1A16 needs CUDA >= 13.2")
    if fmt != "prq2" and tile_k < 128:
        pytest.skip("PRQ1/PRQ3 A16 tiles cover K >= 128")
    gemm = ((128, route_tile, tile_k), cluster, True)
    args = (fmt, group, tokens, experts, hidden, inter, top_k, activation)
    actual = _run_modelopt_a16(*args, True, (gemm, gemm), seed=tokens + group)
    expected = _run_modelopt_a16(*args, False, (gemm, gemm), seed=tokens + group)
    assert torch.isfinite(actual.float()).all()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


# The A16 kernel builds a TMA descriptor on the scale pointer: every G needs a
# 16-byte aligned scale base. A 16-byte offset view gives the aligned bits.
@pytest.mark.parametrize("group", [32, 16])
def test_prq_a16_scale_views_need_16_byte_alignment(group):
    _require_sm100_family()
    gemm = ((128, 8, 256), (1, 1), True)
    args = ("prq2", group, 8, 8, 512, 768, 2, ActivationType.Relu2, True)
    expected = _run_modelopt_a16(*args, (gemm, gemm), seed=5)
    actual = _run_modelopt_a16(*args, (gemm, gemm), seed=5, scale_offset=16)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    with pytest.raises(ValueError, match="aligned"):
        _run_modelopt_a16(*args, (gemm, gemm), seed=5, scale_offset=4)
