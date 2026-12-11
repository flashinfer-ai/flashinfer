"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""TRT-LLM-gen compatibility of the Blackwell swap-AB W4A8 MoE.

With ``trtllm_gen_weights=True`` the swap-AB MXFP4 x MXFP8 MoE reads the
weights and scales prepared for ``trtllm_fp4_block_scale_moe`` in place; with
``situ_tanh_approx=True`` it computes SiTU with TRT-LLM-gen's instruction
sequence. The layout options must preserve the default swap-AB output bit
for bit. Comparisons with TRT-LLM-gen also depend on the finalize order.
"""

import pytest
import torch

from flashinfer.cute_dsl import is_cute_dsl_available
from flashinfer.cute_dsl.utils import is_cute_dsl_arch_supported

_ARCH = torch.cuda.get_device_capability() if torch.cuda.is_available() else None

pytestmark = pytest.mark.skipif(
    _ARCH not in ((10, 0), (10, 3))
    or not is_cute_dsl_available()
    or not is_cute_dsl_arch_supported(*_ARCH, native_only=True),
    reason="needs the CuTe DSL swap-AB W4A8 MoE on SM100 or SM103",
)
requires_sm100 = pytest.mark.skipif(
    _ARCH != (10, 0),
    reason="bitwise agreement with TRT-LLM-gen is verified on SM100 only",
)

# Kimi-K3 TP8 rank: 896 local experts, top-16, routed hidden 3584 and
# intermediate 3072 / 8.
NUM_EXPERTS, TOP_K, HIDDEN, INTERMEDIATE = 896, 16, 3584, 384
SITU_BETAS = (4.0, 25.0)
# The automatic tactic, then route tiles 32/64/128 with 2-CTA FC1/FC2 tiles.
TACTICS = (
    None,
    (32, ((256, 32), (2, 1), False), ((512, 32), (2, 1), False), (4, 4)),
    (64, ((256, 64), (2, 1), False), ((512, 64), (2, 1), False), (4, 4)),
    (128, ((256, 128), (2, 1), False), ((256, 128), (2, 1), False), (4, 4)),
)
TACTIC_IDS = ["auto", "rt32", "rt64", "rt128"]


@pytest.fixture(scope="module")
def weights():
    """Random MXFP4 bytes standing in for TRT-LLM-gen's prepared layout."""
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(0)
    e, h, i = NUM_EXPERTS, HIDDEN, INTERMEDIATE

    def randint(low, high, shape):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device=device, generator=g
        )

    # UE8M0 codes 118..124 keep every product and sum finite.
    return {
        "w1": randint(0, 256, (e, 2 * i, h // 2)),
        "w1_sf": randint(118, 125, (e, 2 * i, h // 32)),
        "w2": randint(0, 256, (e, h, i // 2)),
        "w2_sf": randint(118, 125, (e, h, i // 32)),
    }


def _activations(num_tokens, seed):
    from flashinfer import mxfp8_quantize

    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(num_tokens, HIDDEN, device="cuda", generator=g)
    x_q, x_sf = mxfp8_quantize(x.to(torch.bfloat16), is_sf_swizzled_layout=False)
    return x_q, x_sf.view(torch.uint8).reshape(num_tokens, HIDDEN // 32)


def _inputs(num_tokens, routing, seed):
    x_q, x_sf = _activations(num_tokens, seed)
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    logits = torch.randn(num_tokens, NUM_EXPERTS, device="cuda", generator=g) * 2.0
    if routing == "skewed":
        # 32 hot experts take most routes, many of them nearly every token.
        hot = torch.randperm(NUM_EXPERTS, device="cuda", generator=g)[:32]
        logits[:, hot] += 4.0
    bias = torch.randn(NUM_EXPERTS, device="cuda", generator=g) * 0.5
    return x_q, x_sf, logits.float(), bias.float()


def _reference(w, x_q, x_sf, logits, bias, betas=SITU_BETAS):
    from flashinfer import trtllm_fp4_block_scale_moe
    from flashinfer.fused_moe import RoutingMethodType
    from flashinfer.tllm_enums import ActivationType, SfLayout

    out = torch.empty(x_q.shape[0], HIDDEN, dtype=torch.bfloat16, device="cuda")
    trtllm_fp4_block_scale_moe(
        routing_logits=logits,
        routing_bias=bias,
        hidden_states=x_q,
        hidden_states_scale=x_sf.view(torch.float8_e4m3fn),
        gemm1_weights=w["w1"],
        gemm1_weights_scale=w["w1_sf"].view(torch.float8_e4m3fn),
        gemm1_bias=None,
        gemm1_alpha=torch.full((NUM_EXPERTS,), betas[0], device="cuda"),
        gemm1_beta=torch.full((NUM_EXPERTS,), betas[1], device="cuda"),
        gemm1_clamp_limit=None,
        gemm2_weights=w["w2"],
        gemm2_weights_scale=w["w2_sf"].view(torch.float8_e4m3fn),
        gemm2_bias=None,
        output1_scale_scalar=None,
        output1_scale_gate_scalar=None,
        output2_scale_scalar=None,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        n_group=1,
        topk_group=1,
        intermediate_size=INTERMEDIATE,
        local_expert_offset=0,
        local_num_experts=NUM_EXPERTS,
        routed_scaling_factor=1.0,
        routing_method_type=int(RoutingMethodType.DeepSeekV3),
        do_finalize=True,
        activation_type=ActivationType.Situ.value,
        tune_max_num_tokens=8192,
        hidden_states_scale_layout=SfLayout.layout_linear,
        output=out,
    )
    return out


def _routing(logits, bias):
    """The ids and weights the monolithic TRT-LLM-gen op routes with."""
    from flashinfer.fused_moe import RoutingMethodType, trtllm_gen_routing

    r = trtllm_gen_routing(
        logits,
        bias,
        RoutingMethodType.DeepSeekV3,
        TOP_K,
        n_group=1,
        topk_group=1,
        local_num_experts=NUM_EXPERTS,
        routed_scaling_factor=1.0,
    )
    return r.topk_ids.to(torch.int32).contiguous(), r.topk_weights.float().contiguous()


def _mma_scales(w1_sf, w2_sf, num_experts, hidden, intermediate):
    """uint8 MMA views of TRT-LLM-gen's 128x4-interleaved scale bytes."""
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

    return (
        convert_sf_to_mma_layout(
            w1_sf.view(torch.uint8).reshape(-1),
            m=2 * intermediate,
            k=hidden,
            num_groups=num_experts,
            sf_vec_size=32,
        ),
        convert_sf_to_mma_layout(
            w2_sf.view(torch.uint8).reshape(-1),
            m=hidden,
            k=intermediate,
            num_groups=num_experts,
            sf_vec_size=32,
        ),
    )


def _swap_ab_moe(x_q, x_sf, ids, scales, w1, w1_sf, w2, w2_sf, num_experts, **kw):
    from flashinfer import cute_dsl_fused_moe
    from flashinfer.tllm_enums import ActivationType

    betas = kw.pop("betas", SITU_BETAS)
    ones = torch.ones(num_experts, dtype=torch.float32, device="cuda")
    return cute_dsl_fused_moe(
        x_q,
        x_sf,
        ids,
        scales,
        w1,
        w1_sf,
        ones,
        None,
        w2,
        w2_sf,
        ones,
        num_experts,
        ids.shape[1],
        use_fused_finalize=False,
        activation_type=ActivationType.Swiglu.value,
        situ_beta=betas[0],
        situ_linear_beta=betas[1],
        quant_mode="w4a8",
        swap_ab=True,
        **kw,
    )


def _candidate(w, x_q, x_sf, ids, scales, tactic, situ_tanh_approx=True, **kw):
    w1_sf, w2_sf = _mma_scales(
        w["w1_sf"], w["w2_sf"], NUM_EXPERTS, HIDDEN, INTERMEDIATE
    )
    return _swap_ab_moe(
        x_q,
        x_sf,
        ids,
        scales,
        w["w1"],
        w1_sf,
        w["w2"],
        w2_sf,
        NUM_EXPERTS,
        tactic=tactic,
        trtllm_gen_weights=True,
        situ_tanh_approx=situ_tanh_approx,
        **kw,
    )


def _assert_same_bits(actual, expected):
    same = actual.view(torch.int16) == expected.view(torch.int16)
    assert bool(same.all()), (
        f"{(~same).sum().item()} of {same.numel()} outputs differ "
        f"(max |d| {(actual.float() - expected.float()).abs().max().item():.3e})"
    )


@pytest.mark.parametrize("aligned", [True, False], ids=["256b", "128b"])
@pytest.mark.parametrize("num_tokens", [1, 300, 2048])
@pytest.mark.parametrize("hidden", [HIDDEN, 7168])
def test_unpermute_trtllm_gen_columns(hidden, num_tokens, aligned):
    """Shuffled-column finalize equals the default finalize on natural columns."""
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize import moe_unpermute

    g = torch.Generator(device="cuda").manual_seed(num_tokens)
    rows = num_tokens * TOP_K
    natural = torch.randn(rows, hidden, device="cuda", generator=g) * 4
    natural = natural.to(torch.bfloat16)
    # An 8-element offset leaves the input 16- but not 32-byte aligned.
    offset = 0 if aligned else 8
    storage = torch.empty(rows * hidden + 8, dtype=torch.bfloat16, device="cuda")
    shuffled = storage[offset : offset + rows * hidden].view(rows, hidden)
    h = torch.arange(hidden, device="cuda")
    shuffled[:, h // 32 * 32 + h % 4 * 8 + h % 32 // 4] = natural
    mapping = torch.randperm(rows, device="cuda", generator=g).to(torch.int32)
    mapping = mapping.view(num_tokens, TOP_K).contiguous()
    mapping[0, -1] = -1  # a masked route
    scales = torch.rand(num_tokens, TOP_K, device="cuda", generator=g)
    expected = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device="cuda")
    actual = torch.empty_like(expected)
    moe_unpermute(natural, expected, mapping, scales, num_tokens, TOP_K)
    moe_unpermute(
        shuffled, actual, mapping, scales, num_tokens, TOP_K, trtllm_gen_columns=True
    )
    _assert_same_bits(actual, expected)


# Fewer experts than Kimi-K3: the layout question does not depend on the count.
LAYOUT_EXPERTS, LAYOUT_TOP_K = 64, 8


@pytest.fixture(scope="module")
def prepared_weights():
    """One canonical weight set prepared for TRT-LLM-gen and for swap-AB."""
    from flashinfer.fused_moe import QuantConfig, QuantFormat
    from flashinfer.fused_moe.prepare import (
        prepare_cute_dsl_weights,
        prepare_trtllm_fp4_weights,
    )

    e, h, i = LAYOUT_EXPERTS, HIDDEN, INTERMEDIATE
    g = torch.Generator(device="cuda").manual_seed(1)
    w1 = torch.randn(e, 2 * i, h, device="cuda", generator=g).to(torch.bfloat16)
    w2 = torch.randn(e, h, i, device="cuda", generator=g).to(torch.bfloat16)
    geometry = dict(
        quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        num_local_experts=e,
        hidden_size=h,
        intermediate_size=i,
    )
    trt = prepare_trtllm_fp4_weights(w1, w2, **geometry)
    w1_sf, w2_sf = _mma_scales(
        trt["gemm1_weights_scale"], trt["gemm2_weights_scale"], e, h, i
    )
    swap_ab = prepare_cute_dsl_weights(w1, w2, swap_ab=True, **geometry)
    return {
        "trtllm_gen": (trt["gemm1_weights"], w1_sf, trt["gemm2_weights"], w2_sf),
        "swap_ab": (
            swap_ab["w1_weight"],
            swap_ab["w1_weight_sf"],
            swap_ab["w2_weight"],
            swap_ab["w2_weight_sf"],
        ),
    }


@pytest.mark.parametrize("situ_tanh_approx", [False, True])
@pytest.mark.parametrize("tactic", [TACTICS[0], TACTICS[2]], ids=["auto", "rt64"])
@pytest.mark.parametrize("num_tokens", [256, 2048])
def test_trtllm_gen_layout_matches_default_layout(
    prepared_weights, num_tokens, tactic, situ_tanh_approx
):
    """The same canonical weights give the same bits in either prepared layout."""
    x_q, x_sf = _activations(num_tokens, seed=num_tokens)
    g = torch.Generator(device="cuda").manual_seed(num_tokens + 1)
    logits = torch.randn(num_tokens, LAYOUT_EXPERTS, device="cuda", generator=g)
    scales, ids = torch.topk(logits.softmax(dim=-1), LAYOUT_TOP_K, dim=-1)
    ids, scales = ids.to(torch.int32), scales.float().contiguous()
    actual = _swap_ab_moe(
        x_q,
        x_sf,
        ids,
        scales,
        *prepared_weights["trtllm_gen"],
        LAYOUT_EXPERTS,
        tactic=tactic,
        trtllm_gen_weights=True,
        situ_tanh_approx=situ_tanh_approx,
    )
    expected = _swap_ab_moe(
        x_q,
        x_sf,
        ids,
        scales,
        *prepared_weights["swap_ab"],
        LAYOUT_EXPERTS,
        tactic=tactic,
        situ_tanh_approx=situ_tanh_approx,
    )
    torch.cuda.synchronize()
    _assert_same_bits(actual, expected)


@requires_sm100
@pytest.mark.parametrize("tactic", TACTICS, ids=TACTIC_IDS)
@pytest.mark.parametrize("routing", ["random", "skewed"])
@pytest.mark.parametrize("num_tokens", [512, 1024, 2048, 4096, 8192])
def test_matches_trtllm_gen(weights, num_tokens, routing, tactic):
    x_q, x_sf, logits, bias = _inputs(num_tokens, routing, seed=num_tokens)
    expected = _reference(weights, x_q, x_sf, logits, bias)
    ids, scales = _routing(logits, bias)
    actual = _candidate(weights, x_q, x_sf, ids, scales, tactic)
    torch.cuda.synchronize()
    _assert_same_bits(actual, expected)


@requires_sm100
def test_trtllm_gen_small_batch_finalize_order():
    """Cancellation distinguishes grouped and ordered reduction at 84/85 tokens."""
    from flashinfer import mxfp8_quantize

    device = "cuda"
    num_tokens = 85
    x = torch.ones(num_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
    x_q, x_sf = mxfp8_quantize(x, is_sf_swizzled_layout=False)
    x_sf = x_sf.view(torch.uint8).reshape(num_tokens, HIDDEN // 32)
    logits = torch.zeros(num_tokens, NUM_EXPERTS, device=device)
    bias = torch.linspace(0, 1, NUM_EXPERTS, device=device)
    ids, _ = _routing(logits, bias)

    w = {
        "w1": torch.full(
            (NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2),
            0x22,
            dtype=torch.uint8,
            device=device,
        ),
        "w1_sf": torch.full(
            (NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 32),
            118,
            dtype=torch.uint8,
            device=device,
        ),
        "w2": torch.zeros(
            NUM_EXPERTS, HIDDEN, INTERMEDIATE // 2, dtype=torch.uint8, device=device
        ),
        "w2_sf": torch.full(
            (NUM_EXPERTS, HIDDEN, INTERMEDIATE // 32),
            127,
            dtype=torch.uint8,
            device=device,
        ),
    }
    # Slots 0 and 1 cancel. With grouped partial sums, slot 4's contribution
    # rounds away before the partial sums are combined.
    for slot, weight_byte, scale_byte in (
        (0, 0x22, 153),
        (1, 0xAA, 153),
        (4, 0x22, 127),
    ):
        expert = ids[0, slot].item()
        w["w2"][expert].fill_(weight_byte)
        w["w2_sf"][expert].fill_(scale_byte)

    for size, trtllm_expected in ((84, 0), (85, 624)):
        reference = _reference(w, x_q[:size], x_sf[:size], logits[:size], bias)
        ids, scales = _routing(logits[:size], bias)
        candidate = _candidate(w, x_q[:size], x_sf[:size], ids, scales, None)
        _assert_same_bits(reference, torch.full_like(reference, trtllm_expected))
        _assert_same_bits(candidate, torch.full_like(candidate, 624))


@requires_sm100
def test_matches_trtllm_gen_other_betas(weights):
    """Betas whose reciprocals are inexact in FP32 also match TRT-LLM-gen."""
    betas = (1.5, 7.0)
    x_q, x_sf, logits, bias = _inputs(2048, "random", seed=5)
    expected = _reference(weights, x_q, x_sf, logits, bias, betas=betas)
    ids, scales = _routing(logits, bias)
    actual = _candidate(weights, x_q, x_sf, ids, scales, None, betas=betas)
    torch.cuda.synchronize()
    _assert_same_bits(actual, expected)


@requires_sm100
def test_situ_tanh_approx_is_required(weights):
    """FlashInfer's default SiTU rounds differently; the option is load-bearing."""
    x_q, x_sf, logits, bias = _inputs(2048, "random", seed=7)
    expected = _reference(weights, x_q, x_sf, logits, bias)
    ids, scales = _routing(logits, bias)
    actual = _candidate(weights, x_q, x_sf, ids, scales, None, situ_tanh_approx=False)
    torch.cuda.synchronize()
    same = (actual.view(torch.int16) == expected.view(torch.int16)).float().mean()
    # Only last-bit tanh differences that flip an MXFP8 rounding remain.
    assert 0.9 < same.item() < 1.0


@requires_sm100
@pytest.mark.parametrize("num_tokens", [1024, 8192])
def test_graph_replay_matches_trtllm_gen(weights, num_tokens):
    from flashinfer import CuteDslMoEWrapper
    from flashinfer.tllm_enums import ActivationType

    tactic = TACTICS[1] if num_tokens <= 1024 else TACTICS[3]
    wrapper = CuteDslMoEWrapper(
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        use_cuda_graph=True,
        activation_type=ActivationType.Swiglu.value,
        situ_beta=SITU_BETAS[0],
        situ_linear_beta=SITU_BETAS[1],
        use_fused_finalize=False,
        quant_mode="w4a8",
        swap_ab=True,
        trtllm_gen_weights=True,
        situ_tanh_approx=True,
    )
    w1_sf, w2_sf = _mma_scales(
        weights["w1_sf"], weights["w2_sf"], NUM_EXPERTS, HIDDEN, INTERMEDIATE
    )
    ones = torch.ones(NUM_EXPERTS, dtype=torch.float32, device="cuda")
    x_q, x_sf, logits, bias = _inputs(num_tokens, "random", seed=11)
    ids, scales = _routing(logits, bias)
    inputs = dict(
        x=x_q,
        x_sf=x_sf,
        token_selected_experts=ids,
        token_final_scales=scales,
        w1_weight=weights["w1"],
        w1_weight_sf=w1_sf,
        w1_alpha=ones,
        fc2_input_scale=None,
        w2_weight=weights["w2"],
        w2_weight_sf=w2_sf,
        w2_alpha=ones,
        tactic=tactic,
    )
    wrapper.run(**inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = wrapper.run(**inputs)
    for seed, routing in ((12, "random"), (13, "skewed"), (14, "random")):
        x_q2, x_sf2, logits2, bias2 = _inputs(num_tokens, routing, seed=seed)
        ids2, scales2 = _routing(logits2, bias2)
        x_q.copy_(x_q2)
        x_sf.copy_(x_sf2)
        ids.copy_(ids2)
        scales.copy_(scales2)
        graph.replay()
        expected = _reference(weights, x_q2, x_sf2, logits2, bias2)
        torch.cuda.synchronize()
        _assert_same_bits(captured, expected)
