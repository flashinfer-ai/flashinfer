"""MXFP8 distribution-aware (DA) body execution with ``do_finalize=False``.

Verifies that ``prepare_mxfp8_da_body`` / ``run_mxfp8_da_body`` accept
``do_finalize=False`` and return ``(gemm2_output, expert_weights,
expanded_idx_to_permuted_idx)`` matching stock
``trtllm_fp8_block_scale_routed_moe(..., do_finalize=False)``, including
all-unrouted batches and CUDA Graph replay.
"""

from __future__ import annotations

import pytest
import torch

from flashinfer.fused_moe import (
    Fp8QuantizationType,
    QuantConfig,
    QuantFormat,
    TrtllmFp8BlockConfig,
    populate_trtllm_moe_routing_metadata_,
    trtllm_fp8_block_scale_routed_moe,
    trtllm_moe_allocate_routing_metadata_multi_tile,
)
from flashinfer.fused_moe.core import (
    _torch_view_of_ffi_tensor,
    get_trtllm_moe_sm100_module,
)
from flashinfer.fused_moe.da_moe import DABody
from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs, alloc_trtllm_moe_output
from flashinfer.tllm_enums import (
    ActivationType,
    DtypeTrtllmGen,
    RoutingInputMode,
    RoutingMethodType,
)
from flashinfer.utils import device_support_pdl, get_compute_capability

HIDDEN, INTERMEDIATE, NUM_EXPERTS, TOP_K = 1024, 1024, 16, 2
# Local experts [LOCAL_OFFSET, LOCAL_OFFSET + LOCAL) of NUM_EXPERTS.
LOCAL_OFFSET, LOCAL = 8, 8
TILES = (8, 32, 64)


@pytest.fixture(scope="module")
def experts():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    major, minor = get_compute_capability(torch.device("cuda"))
    if not TrtllmFp8BlockConfig.supported(major * 10 + minor):
        pytest.skip("TRT-LLM MXFP8 MoE is not supported on this GPU")
    torch.manual_seed(0)
    quant = QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8)
    w1 = torch.randn(LOCAL, 2 * INTERMEDIATE, HIDDEN, device="cuda") * 0.02
    w2 = torch.randn(LOCAL, HIDDEN, INTERMEDIATE, device="cuda") * 0.02
    view = TrtllmFp8BlockConfig.prepare_weights(
        w1.bfloat16(),
        w2.bfloat16(),
        quant=quant,
        num_local_experts=LOCAL,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        device=torch.device("cuda"),
    )
    return quant, view


def _activations(quant, num_tokens: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(num_tokens, HIDDEN, device="cuda", generator=g) * 2
    return TrtllmFp8BlockConfig.prepare_activations(x.bfloat16(), quant=quant)


def _routing(num_tokens: int, seed: int, packed: bool, no_local: bool = False):
    """Distinct experts per token; packed int32 or an (ids, fp32 weights) pair."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    pool = torch.arange(NUM_EXPERTS, device="cuda")
    if no_local:
        pool = pool[(pool < LOCAL_OFFSET) | (pool >= LOCAL_OFFSET + LOCAL)]
    ids = torch.stack(
        [
            pool[torch.randperm(pool.numel(), device="cuda", generator=g)[:TOP_K]]
            for _ in range(num_tokens)
        ]
    ).to(torch.int32)
    weights = torch.rand(num_tokens, TOP_K, device="cuda", generator=g)
    if not packed:
        return ids, weights
    w = weights.bfloat16().view(torch.int16).to(torch.int32) & 0xFFFF
    return (ids << 16) | w


def _split_routing(routing):
    if isinstance(routing, tuple):
        return routing[0], routing[1], RoutingInputMode.UnpackedPrecomputed
    return routing, None, RoutingInputMode.PackedPrecomputed


def _allocate(routing, tile_n: int):
    ids, weights, mode = _split_routing(routing)
    return trtllm_moe_allocate_routing_metadata_multi_tile(
        ids,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        local_expert_offset=LOCAL_OFFSET,
        num_local_experts=LOCAL,
        tile_ns=(tile_n,),
        routing_input_mode=mode,
        topk_weights=weights,
    )


def _call_stock_unfinalized(view, hidden_states, scale, routing):
    return trtllm_fp8_block_scale_routed_moe(
        topk_ids=routing,
        routing_bias=None,
        hidden_states=hidden_states,
        hidden_states_scale=scale,
        gemm1_weights=view["gemm1_weights"],
        gemm1_weights_scale=view["gemm1_weights_scale"],
        gemm2_weights=view["gemm2_weights"],
        gemm2_weights_scale=view["gemm2_weights_scale"],
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        n_group=0,
        topk_group=0,
        intermediate_size=INTERMEDIATE,
        local_expert_offset=LOCAL_OFFSET,
        local_num_experts=LOCAL,
        routed_scaling_factor=1.0,
        routing_method_type=RoutingMethodType.Renormalize.value,
        use_shuffled_weight=True,
        weight_layout=0,
        do_finalize=False,
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
    )


def _make_da_body_state(view, hidden_states, scale, routing, tile_n: int):
    ids, weights, mode = _split_routing(routing)
    device = hidden_states.device
    num_tokens = hidden_states.shape[0]
    mod = get_trtllm_moe_sm100_module()
    moe_runner = mod.MoERunner(
        mod.moe_op,
        top_k=TOP_K,
        num_local_experts=LOCAL,
        dtype_act=DtypeTrtllmGen.MxE4m3,
        dtype_weights=DtypeTrtllmGen.MxE4m3,
        fp8_quantization_type=Fp8QuantizationType.MxFp8,
        hidden_size=HIDDEN,
        hidden_size_output=HIDDEN,
        intermediate_size=INTERMEDIATE,
        activation_type=ActivationType.Swiglu.value,
        weight_layout=0,
        use_shuffled_weight=True,
        num_experts=NUM_EXPERTS,
    )
    body_runner = mod.DABodyRunner(moe_runner)
    output = alloc_trtllm_moe_output(num_tokens, HIDDEN, False, device)
    expert_weights = (
        weights
        if weights is not None
        else torch.empty(0, dtype=torch.bfloat16, device=device)
    )
    inputs = MoeRunnerInputs(
        output=output,
        routing_logits=None,
        topk_ids=ids,
        expert_weights=expert_weights,
        hidden_states=hidden_states,
        hidden_states_scale=scale,
        gemm1_lora_delta=None,
        per_token_scale=None,
    ).to_list()
    runner_kwargs = {
        "routing_input_mode": mode,
        "routing_bias": None,
        "gemm1_weights": view["gemm1_weights"],
        "gemm1_weights_scale": view["gemm1_weights_scale"],
        "gemm2_weights": view["gemm2_weights"],
        "gemm2_weights_scale": view["gemm2_weights_scale"],
        "num_experts": NUM_EXPERTS,
        "n_group": 0,
        "topk_group": 0,
        "local_expert_offset": LOCAL_OFFSET,
        "local_num_experts": LOCAL,
        "routed_scaling_factor": 1.0,
        "routing_method_type": RoutingMethodType.Renormalize.value,
        "use_shuffled_weight": True,
        "weight_layout": 0,
        "do_finalize": False,
        "enable_pdl": device_support_pdl(device),
    }
    body = DABody(tactic=-1, tile_n=tile_n)
    return body_runner, body, inputs, runner_kwargs


def _reduce_unfinalized(num_tokens: int, out):
    """Weighted per-token sum over unfinalized FC2 rows, zeroing unrouted (-1) slots."""
    gemm2_out, expert_weights, expanded_idx_to_permuted_idx = out[:3]
    idx = expanded_idx_to_permuted_idx.long().view(num_tokens, TOP_K)
    # Padded/unrouted slots (-1) may hold uninitialized FC2 rows (NaN * 0 is NaN);
    # zero their products explicitly.
    rows = gemm2_out.float()[idx.clamp(min=0)] * expert_weights.float().view(
        num_tokens, TOP_K, 1
    )
    return torch.where((idx >= 0).view(num_tokens, TOP_K, 1), rows, 0.0).sum(dim=1)


@pytest.mark.parametrize("packed", [True, False], ids=["packed", "unpacked_fp32"])
@pytest.mark.parametrize("tile_n", TILES)
@pytest.mark.parametrize("num_tokens", [1, 16, 64])
def test_mxfp8_da_unfinalized_matches_stock_routed_moe(
    experts, num_tokens, tile_n, packed
):
    quant, view = experts
    hidden_states, scale = _activations(quant, num_tokens, seed=num_tokens)
    routing = _routing(num_tokens, seed=num_tokens, packed=packed)
    want = _reduce_unfinalized(
        num_tokens, _call_stock_unfinalized(view, hidden_states, scale, routing)
    )

    ids, weights, _ = _split_routing(routing)
    metadata = _allocate(routing, tile_n)
    populate_trtllm_moe_routing_metadata_(metadata, ids, weights)

    body_runner, body, inputs, runner_kwargs = _make_da_body_state(
        view, hidden_states, scale, routing, tile_n
    )
    workspace = body_runner.prepare_body(
        inputs, body, metadata.slots[0], **runner_kwargs
    )
    assert len(workspace) == 5

    raw_out = body_runner.forward_from_metadata(
        inputs, body, metadata.slots[0], workspace, **runner_kwargs
    )
    assert len(raw_out) == 3
    out = [_torch_view_of_ffi_tensor(t) for t in raw_out]
    assert out[0].data_ptr() == _torch_view_of_ffi_tensor(workspace[2]).data_ptr()
    assert out[1].data_ptr() == metadata.slots[0].expert_weights.data_ptr()
    assert (
        out[2].data_ptr() == metadata.slots[0].expanded_idx_to_permuted_idx.data_ptr()
    )

    torch.testing.assert_close(
        _reduce_unfinalized(num_tokens, out), want, rtol=1e-2, atol=1e-2
    )


def test_mxfp8_da_unfinalized_no_local_tokens(experts):
    quant, view = experts
    num_tokens = 16
    tile_n = 8
    hidden_states, scale = _activations(quant, num_tokens, seed=7)
    routing = _routing(num_tokens, seed=7, packed=True, no_local=True)
    want = _reduce_unfinalized(
        num_tokens, _call_stock_unfinalized(view, hidden_states, scale, routing)
    )

    ids, weights, _ = _split_routing(routing)
    metadata = _allocate(routing, tile_n)
    populate_trtllm_moe_routing_metadata_(metadata, ids, weights)

    body_runner, body, inputs, runner_kwargs = _make_da_body_state(
        view, hidden_states, scale, routing, tile_n
    )
    workspace = body_runner.prepare_body(
        inputs, body, metadata.slots[0], **runner_kwargs
    )
    raw_out = body_runner.forward_from_metadata(
        inputs, body, metadata.slots[0], workspace, **runner_kwargs
    )
    out = [_torch_view_of_ffi_tensor(t) for t in raw_out]
    assert (out[2] == -1).all()

    got = _reduce_unfinalized(num_tokens, out)
    assert torch.equal(got, want)
    assert not got.any()


def test_mxfp8_da_unfinalized_cuda_graph_replay(experts):
    quant, view = experts
    num_tokens = 32
    tile_n = 32
    hidden_states, scale = _activations(quant, num_tokens, seed=0)
    routing = _routing(num_tokens, seed=0, packed=True)
    metadata = _allocate(routing, tile_n)

    body_runner, body, inputs, runner_kwargs = _make_da_body_state(
        view, hidden_states, scale, routing, tile_n
    )
    workspace = body_runner.prepare_body(
        inputs, body, metadata.slots[0], **runner_kwargs
    )

    def run():
        populate_trtllm_moe_routing_metadata_(metadata, routing, None)
        return body_runner.forward_from_metadata(
            inputs, body, metadata.slots[0], workspace, **runner_kwargs
        )

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = [_torch_view_of_ffi_tensor(t) for t in run()]

    for seed in (1, 2, 3):
        new_hidden_states, new_scale = _activations(quant, num_tokens, seed=seed)
        hidden_states.copy_(new_hidden_states)
        scale.copy_(new_scale)
        routing.copy_(_routing(num_tokens, seed=seed, packed=True))
        graph.replay()
        torch.cuda.synchronize()
        want = _reduce_unfinalized(
            num_tokens,
            _call_stock_unfinalized(view, new_hidden_states, new_scale, routing),
        )
        torch.testing.assert_close(
            _reduce_unfinalized(num_tokens, captured), want, rtol=1e-2, atol=1e-2
        )
