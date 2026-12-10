"""PRQ1 (1 bit, G128 scales, 1.06 bpw) MoE on SM100/SM103: W1A4 (swap-AB) and W1A16 (W4A16 kernel).

PRQ1 stores one uint16 seed per 16 weights ([E, N, K/16]; dual32 codebook by default,
lcg64 selectable) and one
signed E4M3 scale per 128 weights ([E, N, K/128]). Both paths read the same
tensors. Each must give the same output bits as the same kernel on the expanded
NVFP4 weights.
"""

import pytest
import torch

from flashinfer.tllm_enums import DEFAULT_SWIGLU_LIMIT, ActivationType
from flashinfer.utils import get_compute_capability

from tests.moe.test_helpers.cute_dsl_moe_swap_ab_reference import (
    assert_cute_dsl_moe_bits,
)
from tests.moe.test_helpers.prq2_reference import (
    DUAL32_HI,
    DUAL32_LO,
    LCG64_ADD,
    LCG64_MUL,
    expand_prq1_to_nvfp4,
    make_prq1_weights,
    prq1_words,
)


def _require_sm100_family():
    from flashinfer.cute_dsl import is_cute_dsl_available

    if not is_cute_dsl_available():
        pytest.skip("Requires CuTe DSL")
    if not torch.cuda.is_available() or get_compute_capability(
        torch.device("cuda")
    ) not in ((10, 0), (10, 3)):
        pytest.skip("Requires SM100 or SM103")


def _require_direct_bf16_cvt():
    # PRQ1 W1A16 decodes with cvt.rn.bf16x2.e2m1x2 (CUDA >= 13.2).
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16_utils import (
        _HAS_DIRECT_FP4_TO_BF16_CVT,
    )

    if not _HAS_DIRECT_FP4_TO_BF16_CVT:
        pytest.skip(
            "PRQ1 W1A16 needs the direct E2M1 -> BF16 conversion (CUDA >= 13.2)"
        )


def test_prq1_words_match_full_width_lcg64():
    s = torch.arange(1 << 16, dtype=torch.int64)
    seeds = torch.where(s >= 1 << 15, s - (1 << 16), s).to(torch.int16)
    words = prq1_words(seeds.view(torch.uint16).reshape(1, 128, -1), "lcg64").reshape(
        -1, 2
    )
    got = [lo | (hi << 32) for lo, hi in words.tolist()]
    assert got == [(LCG64_MUL * x + LCG64_ADD) % (1 << 64) for x in range(1 << 16)]


def test_prq1_expansion_nibble_order_and_sign():
    gen = torch.Generator().manual_seed(3)
    seeds, scales = make_prq1_weights(1, 128, 256, generator=gen, device="cpu")
    payload, _ = expand_prq1_to_nvfp4(seeds, scales, "lcg64")
    seed = int(seeds.view(torch.int16)[0, 5, 3]) & 0xFFFF
    word = (LCG64_MUL * seed + LCG64_ADD) % (1 << 64)
    if int(scales[0, 5, 0]) & 0x80:
        word ^= 0x8888888888888888
    # Seed 3 of row 5 holds weights 48..63: bytes 24..31, low nibble first.
    assert payload[0, 5, 24:32].tolist() == [(word >> (8 * i)) & 255 for i in range(8)]


def _a4_inputs(tokens, experts, hidden, inter, top_k, gated, seed):
    from tests.moe.test_cute_dsl_prq2_moe import _inputs

    inputs = _inputs(
        tokens, experts, hidden, 2 * inter if gated else inter, top_k, seed=seed
    )
    gen = torch.Generator().manual_seed(seed + 7)
    inputs["w1"] = make_prq1_weights(
        experts, 2 * inter if gated else inter, hidden, generator=gen, device="cuda"
    )
    inputs["w2"] = make_prq1_weights(
        experts, hidden, inter, generator=gen, device="cuda"
    )
    return inputs


def _run_a4(
    inputs, prq1, tile_m, tile_n, activation, swiglu_limit, codebook="lcg64", **options
):
    from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl

    (w1, s1), (w2, s2) = inputs["w1"], inputs["w2"]
    if not prq1:
        w1, s1 = expand_prq1_to_nvfp4(w1, s1, codebook)
        w2, s2 = expand_prq1_to_nvfp4(w2, s2, codebook)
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
        activation_type=activation.value,
        swiglu_limit=swiglu_limit,
        weight_dtype=(
            ("prq1_dual32" if codebook == "dual32" else "prq1_lcg64")
            if prq1
            else "float4_e2m1fn"
        ),
        swap_ab=True,
        **options,
    ).clone()


A4_SHAPES = [  # experts, hidden, inter, top_k, activation, swiglu_limit
    # hidden 1024, top-9
    (16, 1024, 1536, 9, ActivationType.Relu2, DEFAULT_SWIGLU_LIMIT),
    (32, 1024, 2688, 22, ActivationType.Relu2, DEFAULT_SWIGLU_LIMIT),  # Super (K tail)
    (8, 5120, 2304, 6, ActivationType.Swiglu, 10.0),  # hidden 5120, top-6 SwiGLU
    # hidden 2560, top-10 SwiGLU
    (16, 2560, 640, 10, ActivationType.Swiglu, DEFAULT_SWIGLU_LIMIT),
]


@pytest.mark.parametrize(
    "experts,hidden,inter,top_k,activation,swiglu_limit", A4_SHAPES
)
@pytest.mark.parametrize("tokens", [32, 300])
@pytest.mark.parametrize(
    "tile_m,operand_a,k_steps",
    [
        (128, "tmem", None),
        (256, "tmem", None),
        (128, "shared", None),
        (128, "slab", None),
        (128, "tmem", 4),
        (512, "tmem", None),
    ],
)
def test_prq1_w1a4_matches_expanded_w4a4(
    experts,
    hidden,
    inter,
    top_k,
    activation,
    swiglu_limit,
    tokens,
    tile_m,
    operand_a,
    k_steps,
):
    _require_sm100_family()
    gated = activation == ActivationType.Swiglu
    inputs = _a4_inputs(tokens, experts, hidden, inter, top_k, gated, seed=tokens)
    steps = (
        {} if k_steps is None else dict(gemm1_k_steps=k_steps, gemm2_k_steps=k_steps)
    )
    actual = _run_a4(
        inputs,
        True,
        tile_m,
        128,
        activation,
        swiglu_limit,
        prq2_operand_a=operand_a,
        **steps,
    )
    expected = _run_a4(inputs, False, tile_m, 128, activation, swiglu_limit, **steps)
    assert torch.isfinite(actual.float()).all()
    assert_cute_dsl_moe_bits(actual, expected)


def _run_a16(
    tokens,
    experts,
    hidden,
    inter,
    top_k,
    activation,
    swiglu_limit,
    prq1,
    tactic,
    seed,
    codebook="lcg64",
):
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import launch_w4a16_moe

    gen = torch.Generator().manual_seed(seed)
    rows = 2 * inter if activation == ActivationType.Swiglu else inter
    w1, s1 = make_prq1_weights(experts, rows, hidden, generator=gen, device="cuda")
    w2, s2 = make_prq1_weights(experts, hidden, inter, generator=gen, device="cuda")
    x = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16).cuda()
    ids = (
        torch.rand(tokens, experts, generator=gen)
        .topk(top_k, -1)
        .indices.to(torch.int32)
        .cuda()
    )
    scales = torch.softmax(torch.randn(tokens, top_k, generator=gen), -1).cuda()
    if not prq1:
        w1, s1 = expand_prq1_to_nvfp4(w1, s1, codebook)
        w2, s2 = expand_prq1_to_nvfp4(w2, s2, codebook)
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
        prq1_weights=prq1,
        prq1_codebook=codebook,
    ).clone()


@pytest.mark.parametrize(
    "experts,hidden,inter,top_k,activation,swiglu_limit", A4_SHAPES
)
@pytest.mark.parametrize("tokens", [1, 8, 32, 128])
@pytest.mark.parametrize("route_tile,cluster", [(8, (1, 1)), (32, (2, 1))])
def test_prq1_w1a16_matches_expanded_w4a16(
    experts, hidden, inter, top_k, activation, swiglu_limit, tokens, route_tile, cluster
):
    _require_sm100_family()
    _require_direct_bf16_cvt()
    gemm = ((128, route_tile, 256), cluster, True)
    args = (tokens, experts, hidden, inter, top_k, activation, swiglu_limit)
    actual = _run_a16(*args, True, (gemm, gemm), seed=tokens)
    expected = _run_a16(*args, False, (gemm, gemm), seed=tokens)
    assert torch.isfinite(actual.float()).all()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_prq1_public_api_one_weight_set():
    """quant_mode 'prq1_w1a4' and 'prq1_w1a16' with prq1_codebook='lcg64' read the
    same stored tensors and equal 'w4a4' / 'w4a16' on the lcg64 expansion
    (explicit and untuned)."""
    _require_sm100_family()
    from flashinfer.fused_moe.cute_dsl.fused_moe import cute_dsl_fused_moe

    experts, hidden, inter, top_k, tokens = 16, 1024, 1536, 9, 64
    inputs = _a4_inputs(tokens, experts, hidden, inter, top_k, False, seed=11)
    (w1, s1), (w2, s2) = inputs["w1"], inputs["w2"]
    (e1, f1), (e2, f2) = (
        expand_prq1_to_nvfp4(w1, s1, "lcg64"),
        expand_prq1_to_nvfp4(w2, s2, "lcg64"),
    )
    common = dict(
        token_selected_experts=inputs["token_selected_experts"],
        token_final_scales=inputs["token_final_scales"],
        w1_alpha=inputs["w1_alpha"],
        w2_alpha=inputs["w2_alpha"],
        num_experts=experts,
        top_k=top_k,
        use_fused_finalize=False,
        activation_type=ActivationType.Relu2.value,
        swap_ab=True,
    )
    a4 = dict(
        x=inputs["x"], x_sf=inputs["x_sf"], fc2_input_scale=inputs["fc2_input_scale"]
    )
    prq1_a4 = cute_dsl_fused_moe(
        **common,
        **a4,
        w1_weight=w1,
        w1_weight_sf=s1,
        w2_weight=w2,
        w2_weight_sf=s2,
        quant_mode="prq1_w1a4",
        prq1_codebook="lcg64",
    ).clone()
    ref_a4 = cute_dsl_fused_moe(
        **common,
        **a4,
        w1_weight=e1,
        w1_weight_sf=f1,
        w2_weight=e2,
        w2_weight_sf=f2,
        quant_mode="w4a4",
    ).clone()
    assert_cute_dsl_moe_bits(prq1_a4, ref_a4)
    _require_direct_bf16_cvt()
    x16 = torch.randn(tokens, hidden, generator=torch.Generator().manual_seed(2)) * 0.5
    a16 = dict(x=x16.to(torch.bfloat16).cuda(), x_sf=None, fc2_input_scale=None)
    gemm = ((128, 32, 256), (1, 1), True)
    for tactic in ((gemm, gemm), None):
        prq1_a16 = cute_dsl_fused_moe(
            **common,
            **a16,
            w1_weight=w1,
            w1_weight_sf=s1,
            w2_weight=w2,
            w2_weight_sf=s2,
            quant_mode="prq1_w1a16",
            tactic=tactic,
            prq1_codebook="lcg64",
        ).clone()
        ref_a16 = cute_dsl_fused_moe(
            **common,
            **a16,
            w1_weight=e1,
            w1_weight_sf=f1,
            w2_weight=e2,
            w2_weight_sf=f2,
            quant_mode="w4a16",
            tactic=tactic or (((128, 8, 256), (1, 1), True),) * 2,
        ).clone()
        assert torch.equal(prq1_a16.view(torch.int16), ref_a16.view(torch.int16))


# dual32 codebook: same storage, words lo = 1664525 s + 1013904223, hi = 1103515245 s + 12345.


def test_prq1_dual32_words_match_formula():
    s = torch.arange(1 << 16, dtype=torch.int64)
    seeds = torch.where(s >= 1 << 15, s - (1 << 16), s).to(torch.int16)
    words = prq1_words(seeds.view(torch.uint16).reshape(1, 128, -1), "dual32").reshape(
        -1, 2
    )
    got = [lo | (hi << 32) for lo, hi in words.tolist()]
    m = (1 << 32) - 1
    want = [
        ((DUAL32_LO[0] * x + DUAL32_LO[1]) & m)
        | (((DUAL32_HI[0] * x + DUAL32_HI[1]) & m) << 32)
        for x in range(1 << 16)
    ]
    assert got == want
    assert want[1] == 1015568748 | (1103527590 << 32)
    assert got != [(LCG64_MUL * x + LCG64_ADD) % (1 << 64) for x in range(1 << 16)]


@pytest.mark.parametrize(
    "experts,hidden,inter,top_k,activation,swiglu_limit", A4_SHAPES
)
@pytest.mark.parametrize(
    "tile_m,operand_a,k_steps",
    [
        (128, "tmem", None),
        (256, "tmem", None),
        (128, "shared", None),
        (128, "slab", None),
        (128, "tmem", 4),
        (512, "tmem", None),
    ],
)
def test_prq1_dual32_w1a4_matches_expanded_w4a4(
    experts, hidden, inter, top_k, activation, swiglu_limit, tile_m, operand_a, k_steps
):
    _require_sm100_family()
    gated = activation == ActivationType.Swiglu
    inputs = _a4_inputs(300, experts, hidden, inter, top_k, gated, seed=300)
    steps = (
        {} if k_steps is None else dict(gemm1_k_steps=k_steps, gemm2_k_steps=k_steps)
    )
    actual = _run_a4(
        inputs,
        True,
        tile_m,
        128,
        activation,
        swiglu_limit,
        "dual32",
        prq2_operand_a=operand_a,
        **steps,
    )
    expected = _run_a4(
        inputs, False, tile_m, 128, activation, swiglu_limit, "dual32", **steps
    )
    assert torch.isfinite(actual.float()).all()
    assert_cute_dsl_moe_bits(actual, expected)


@pytest.mark.parametrize(
    "experts,hidden,inter,top_k,activation,swiglu_limit", A4_SHAPES
)
@pytest.mark.parametrize("tokens", [1, 128])
@pytest.mark.parametrize("route_tile,cluster", [(8, (1, 1)), (32, (2, 1))])
def test_prq1_dual32_w1a16_matches_expanded_w4a16(
    experts, hidden, inter, top_k, activation, swiglu_limit, tokens, route_tile, cluster
):
    _require_sm100_family()
    _require_direct_bf16_cvt()
    gemm = ((128, route_tile, 256), cluster, True)
    args = (tokens, experts, hidden, inter, top_k, activation, swiglu_limit)
    actual = _run_a16(*args, True, (gemm, gemm), seed=tokens, codebook="dual32")
    expected = _run_a16(*args, False, (gemm, gemm), seed=tokens, codebook="dual32")
    assert torch.isfinite(actual.float()).all()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_prq1_dual32_public_api():
    """The default codebook (dual32) on the same stored tensors equals w4a4 / w4a16
    on the dual32 expansion (explicit and untuned) and differs from lcg64; the
    wrapper matches for both codebooks."""
    _require_sm100_family()
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab_tuner import (
        DEFAULT_SWAP_AB_MOE_TACTIC,
    )
    from flashinfer.fused_moe.cute_dsl.fused_moe import (
        CuteDslMoEWrapper,
        cute_dsl_fused_moe,
    )

    experts, hidden, inter, top_k, tokens = 16, 1024, 1536, 9, 64
    inputs = _a4_inputs(tokens, experts, hidden, inter, top_k, False, seed=11)
    (w1, s1), (w2, s2) = inputs["w1"], inputs["w2"]
    (e1, f1) = expand_prq1_to_nvfp4(w1, s1, "dual32")
    (e2, f2) = expand_prq1_to_nvfp4(w2, s2, "dual32")
    common = dict(
        token_selected_experts=inputs["token_selected_experts"],
        token_final_scales=inputs["token_final_scales"],
        w1_alpha=inputs["w1_alpha"],
        w2_alpha=inputs["w2_alpha"],
        num_experts=experts,
        top_k=top_k,
        use_fused_finalize=False,
        activation_type=ActivationType.Relu2.value,
        swap_ab=True,
    )
    prq1 = dict(w1_weight=w1, w1_weight_sf=s1, w2_weight=w2, w2_weight_sf=s2)
    ref = dict(w1_weight=e1, w1_weight_sf=f1, w2_weight=e2, w2_weight_sf=f2)
    a4 = dict(
        x=inputs["x"], x_sf=inputs["x_sf"], fc2_input_scale=inputs["fc2_input_scale"]
    )
    ref_a4 = cute_dsl_fused_moe(**common, **a4, **ref, quant_mode="w4a4").clone()
    d32_a4 = cute_dsl_fused_moe(**common, **a4, **prq1, quant_mode="prq1_w1a4").clone()
    lcg_a4 = cute_dsl_fused_moe(
        **common, **a4, **prq1, quant_mode="prq1_w1a4", prq1_codebook="lcg64"
    ).clone()
    assert_cute_dsl_moe_bits(d32_a4, ref_a4)
    assert not torch.equal(d32_a4.view(torch.int16), lcg_a4.view(torch.int16))
    with pytest.raises(ValueError):
        cute_dsl_fused_moe(
            **common, **a4, **prq1, quant_mode="prq1_w1a4", prq1_codebook="x"
        )
    wrapper_args = {
        k: common[k]
        for k in (
            "num_experts",
            "top_k",
            "use_fused_finalize",
            "activation_type",
            "swap_ab",
        )
    }
    run_args = dict(
        x=a4["x"],
        x_sf=a4["x_sf"],
        fc2_input_scale=a4["fc2_input_scale"],
        token_selected_experts=common["token_selected_experts"],
        token_final_scales=common["token_final_scales"],
        w1_alpha=common["w1_alpha"],
        w2_alpha=common["w2_alpha"],
        tactic=DEFAULT_SWAP_AB_MOE_TACTIC,
    )
    ref_wrapper = CuteDslMoEWrapper(
        **wrapper_args, hidden_size=hidden, intermediate_size=inter, quant_mode="w4a4"
    )
    for codebook in (None, "lcg64"):
        (g1, h1), (g2, h2) = (
            expand_prq1_to_nvfp4(w, sf, codebook or "dual32")
            for w, sf in ((w1, s1), (w2, s2))
        )
        wrapper = CuteDslMoEWrapper(
            **wrapper_args,
            hidden_size=hidden,
            intermediate_size=inter,
            quant_mode="prq1_w1a4",
            **({} if codebook is None else {"prq1_codebook": codebook}),
        )
        assert wrapper.prq1_codebook == (codebook or "dual32")
        assert_cute_dsl_moe_bits(
            wrapper.run(**run_args, **prq1).clone(),
            ref_wrapper.run(
                **run_args, w1_weight=g1, w1_weight_sf=h1, w2_weight=g2, w2_weight_sf=h2
            ).clone(),
        )
    _require_direct_bf16_cvt()
    x16 = torch.randn(tokens, hidden, generator=torch.Generator().manual_seed(2)) * 0.5
    a16 = dict(x=x16.to(torch.bfloat16).cuda(), x_sf=None, fc2_input_scale=None)
    gemm = ((128, 32, 256), (1, 1), True)
    for tactic in ((gemm, gemm), None):
        d32_a16 = cute_dsl_fused_moe(
            **common, **a16, **prq1, quant_mode="prq1_w1a16", tactic=tactic
        ).clone()
        ref_a16 = cute_dsl_fused_moe(
            **common,
            **a16,
            **ref,
            quant_mode="w4a16",
            tactic=tactic or (((128, 8, 256), (1, 1), True),) * 2,
        ).clone()
        assert torch.equal(d32_a16.view(torch.int16), ref_a16.view(torch.int16))
