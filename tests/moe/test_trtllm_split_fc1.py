"""Split MXFP8 FC1 against a reference with an explicit BF16 rounding point."""

from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest
import torch

import flashinfer.fused_moe.core as core
from flashinfer.tllm_enums import ActivationType, RoutingMethodType, SfLayout
from flashinfer.utils import get_compute_capability


def _case(device, tokens, width, local_experts=32):
    # Each FC1 up row sums two inputs at different scales. Gate and FC2
    # select single columns, so the reference needs no quantized GEMM.
    top_k = 2
    row = torch.arange(tokens, device=device)
    col = torch.arange(width, device=device)
    ids = (row[:, None] * 3 + torch.arange(top_k, device=device)) % 32
    probs = torch.full(ids.shape, 0.5, dtype=torch.bfloat16, device=device)
    x = (1 + ((row[:, None] + col) % 8) / 8).to(torch.float8_e4m3fn)
    exponents = (row[:, None] + col[::32] // 32) % 7 - 5
    scales = (exponents + 127).byte().view(torch.float8_e4m3fn)

    # MXFP4 codes 2 and 1 represent 1 and 0.5 respectively.
    eye = torch.zeros(width, width // 2, dtype=torch.uint8, device=device)
    shift = 4 * (col % 2)
    eye[col, col // 2] = (2 << shift).byte()
    up = eye | (eye.roll(-32, dims=0) >> 1)
    w1 = torch.cat([up, eye.roll(-64, dims=0)])
    w1 = w1[core._maybe_get_cached_w3_w1_permute_indices({}, w1, 128)]
    w2 = eye[core.get_w2_permute_indices_with_cache({}, eye, 128)]

    def weight_scales(n):
        # Constant 1.0 in E8M0 is invariant under weight scale shuffling.
        return torch.full(
            (local_experts, n, width // 32), 127, device=device, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)

    delta = ((row[:, None, None] + col.repeat(2)) % 5 - 2) / 8
    delta = (delta + torch.arange(top_k, device=device)[None, :, None] / 4).bfloat16()
    ones = torch.ones(local_experts, device=device)
    return dict(
        topk_ids=(ids.int(), probs),
        routing_bias=None,
        hidden_states=x,
        hidden_states_scale=scales,
        hidden_states_scale_layout=SfLayout.layout_linear,
        gemm1_weights=w1.repeat(local_experts, 1, 1),
        gemm1_weights_scale=weight_scales(2 * width),
        gemm1_bias=None,
        gemm1_alpha=ones * 1.25,
        gemm1_beta=ones * 0.25,
        gemm1_clamp_limit=2 + torch.arange(local_experts, device=device) % 3.0,
        gemm1_lora_delta=delta,
        gemm2_weights=w2.repeat(local_experts, 1, 1),
        gemm2_weights_scale=weight_scales(width),
        gemm2_bias=None,
        output1_scale_scalar=ones,
        output1_scale_gate_scalar=ones,
        output2_scale_scalar=ones,
        num_experts=32,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=width,
        local_expert_offset=32 - local_experts,
        local_num_experts=local_experts,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.Renormalize.value,
        enable_pdl=False,
    )


def _reference(kw):
    ids, probs = kw["topk_ids"]
    local = ids.long() - kw["local_expert_offset"]
    idx = local.clamp_min(0)
    exp = kw["hidden_states_scale"].view(torch.uint8).float() - 127
    x = kw["hidden_states"].float() * torch.exp2(exp).repeat_interleave(32, -1)
    up = (x + 0.5 * x.roll(-32, dims=1)).bfloat16().float()
    gate = x.roll(-64, dims=1)
    du, dg = kw["gemm1_lora_delta"].float().chunk(2, dim=-1)
    limit = kw["gemm1_clamp_limit"][idx, None]
    up = (up[:, None] + du).clamp(-limit, limit)
    gate = (gate[:, None] + dg).minimum(limit)
    y = (
        gate
        * torch.sigmoid(gate * kw["gemm1_alpha"][idx, None])
        * (up + kw["gemm1_beta"][idx, None])
    )
    blocks = y.unflatten(-1, (-1, 32))
    scale = torch.exp2(
        torch.ceil(torch.log2(blocks.abs().amax(-1, keepdim=True) / 448)).clamp_min(
            -127
        )
    )
    quantized = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).flatten(-2)
    quantized = torch.where(local[..., None] >= 0, quantized, 0.0)
    return quantized, (quantized * probs[..., None]).sum(1)


@pytest.mark.cpu_only
def test_split_fc1_profiles_and_runs_the_same_mode(monkeypatch):
    module = MagicMock()
    op = module.build_and_load.return_value.trtllm_fp4_block_scale_moe
    op.return_value = [
        None,
        torch.arange(6, dtype=torch.int32),
        torch.empty(6, 128, dtype=torch.uint8),
    ]
    namespace = core._build_trtllm_moe_namespace(module)
    monkeypatch.setattr(core, "get_trtllm_moe_sm100_module", lambda: namespace)
    keys = []

    def profile(name, runners, config, inputs, **kwargs):
        (runner,) = runners
        keys.append(runner.get_cache_key_extras(inputs))
        runner.forward(inputs, tactic=[16, 0], **kwargs)
        return runner, [16, 0]

    monkeypatch.setattr(core.AutoTuner.get(), "choose_one", profile)
    kw = _case("cpu", 3, 128)
    call = core.trtllm_fp4_block_scale_routed_moe
    workspace = torch.empty(256, dtype=torch.uint8)
    assert len(call(**kw)) == 3
    assert len(call(**kw, split_gemm1_lora_delta=True, workspace_buffer=workspace)) == 3
    assert keys[0] != keys[1]
    assert [c.args[-1] for c in op.call_args_list] == [False, False, True, True]
    assert all(c.args[43] is workspace for c in op.call_args_list[-2:])


@pytest.mark.cpu_only
@pytest.mark.parametrize("split", [False, True])
def test_split_fc1_workspace_query(monkeypatch, split):
    module = MagicMock()
    op = module.moe_op.trtllm_fp4_block_scale_moe
    op.return_value = [torch.tensor([4096])]
    monkeypatch.setattr(core, "get_trtllm_moe_sm100_module", lambda: module)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    impl = core._trtllm_fused_moe_workspace_size_impl

    def on_cpu(*args, **kwargs):
        kwargs["device"] = torch.device("cpu")
        return impl(*args, **kwargs)

    monkeypatch.setattr(core, "_trtllm_fused_moe_workspace_size_impl", on_cpu)
    size = core.trtllm_fused_moe_workspace_size(
        17,
        256,
        128,
        32,
        2,
        quant_mode="mxfp4_mxfp8",
        device=torch.device("cuda:0"),
        tactic=(16, -1),
        split_gemm1_lora_delta=split,
    )
    assert size == 4096
    args = op.call_args.args
    assert args[35] == [16, -1]
    assert args[43:45] == (None, True)
    assert args[-1] is split
    if split:
        assert args[0] == core.RoutingInputMode.PackedPrecomputed
        assert args[1] is None
        assert args[10].shape == (17, 2, 256)
        assert args[10].dtype == torch.bfloat16
        assert args[10].stride() == (0, 0, 0)
    else:
        assert args[0] == core.RoutingInputMode.FromLogits
        assert args[10] is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "override",
    [
        dict(quant_mode="nvfp4"),
        dict(num_fused_shared_experts=1),
        dict(activation_type=ActivationType.Geglu.value),
        dict(valid_hidden_size=96),
        dict(valid_intermediate_size=96),
        dict(hidden_size=96),
        dict(intermediate_size=96),
    ],
)
def test_split_fc1_workspace_rejects_unsupported_shapes(override):
    kwargs = dict(quant_mode="mxfp4_mxfp8", hidden_size=128, intermediate_size=128)
    kwargs.update(override)
    with pytest.raises(ValueError, match="split_gemm1_lora_delta"):
        core.trtllm_fused_moe_workspace_size(
            17, num_experts=32, top_k=2, split_gemm1_lora_delta=True, **kwargs
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "override",
    [
        dict(hidden_states=torch.empty(0, 128, dtype=torch.float8_e4m3fn)),
        dict(gemm1_lora_delta=None),
        dict(gemm1_bias=torch.empty(1)),
        dict(activation_type=ActivationType.Geglu.value),
        dict(hidden_states_scale=None),
        dict(per_token_scale=torch.empty(3)),
        dict(gemm2_weights_scale=torch.empty(1)),
        dict(valid_hidden_size=96),
        dict(intermediate_size=96),
        dict(num_fused_shared_experts=1),
        dict(fc2_input_out=(torch.empty(1),) * 3),
    ],
)
def test_split_fc1_rejects_unsupported_inputs(override):
    kw = _case("cpu", 3, 128)
    kw.update(override)
    with pytest.raises(ValueError, match="split_gemm1_lora_delta"):
        core.trtllm_fp4_block_scale_routed_moe(**kw, split_gemm1_lora_delta=True)


@pytest.mark.parametrize("tile", [16, 128])
@pytest.mark.parametrize("finalize", [False, True])
@pytest.mark.parametrize("local_experts", [16, 32])
def test_split_fc1_outputs(monkeypatch, tile, finalize, local_experts):
    if not torch.cuda.is_available() or get_compute_capability(
        torch.device("cuda")
    ) not in ((10, 0), (10, 3)):
        pytest.skip("Requires SM100 or SM103")
    kw = _case("cuda", 517, 1024, local_experts)
    kw["enable_pdl"] = finalize
    monkeypatch.setattr(
        core.AutoTuner.get(), "choose_one", lambda *a, **kw: (None, [tile, -1])
    )
    rows, reduced = _reference(kw)
    if finalize:
        ids, probs = kw["topk_ids"]
        kw["topk_ids"] = (ids << 16) | (probs.view(torch.int16).int() & 0xFFFF)
    result = core.trtllm_fp4_block_scale_routed_moe(
        **kw, split_gemm1_lora_delta=True, do_finalize=finalize
    )
    assert len(result) == (3 if finalize else 4)
    mapping, activation = result[-2:]
    assert activation.dtype == torch.uint8
    if finalize:
        actual, expected = result[0].float(), reduced
    else:
        indices = mapping.view(517, 2).long()
        actual = torch.where(
            (indices >= 0)[..., None], result[0][indices.clamp_min(0)].float(), 0.0
        )
        expected = rows
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.01)


@pytest.mark.parametrize("finalize", [False, True])
def test_split_fc1_workspace_reuse(monkeypatch, finalize):
    if not torch.cuda.is_available() or get_compute_capability(
        torch.device("cuda")
    ) not in ((10, 0), (10, 3)):
        pytest.skip("Requires SM100 or SM103")
    tile = 16
    monkeypatch.setattr(
        core.AutoTuner.get(), "choose_one", lambda *a, **kw: (None, [tile, -1])
    )
    kw = _case("cuda", 517, 1024)
    size = core.trtllm_fused_moe_workspace_size
    query = dict(quant_mode="mxfp4_mxfp8", split_gemm1_lora_delta=True)
    n = size(517, 1024, 1024, 32, 2, tactic=(tile, -1), **query)
    assert 0 < n <= size(517, 1024, 1024, 32, 2, **query)
    storage = torch.full((n + 512,), 0xA5, dtype=torch.uint8, device="cuda")
    workspace = storage[256:-256]

    def run(buffer):
        return core.trtllm_fp4_block_scale_routed_moe(
            **kw,
            do_finalize=finalize,
            split_gemm1_lora_delta=True,
            workspace_buffer=buffer,
        )

    def allocations(buffer):
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        result = run(buffer)
        torch.cuda.synchronize()
        return result, torch.cuda.memory_stats()["allocation.all.allocated"] - before

    run(None)  # Warm up JIT and tactics.
    _, baseline = allocations(None)
    result, buffered = allocations(workspace)
    assert baseline - buffered == 3
    assert (workspace != 0xA5).any()
    assert (storage[:256] == 0xA5).all() and (storage[-256:] == 0xA5).all()
    for tensor in result:
        assert not 0 <= tensor.data_ptr() - workspace.data_ptr() < n
    saved = [tensor.view(torch.uint8).clone() for tensor in result]
    workspace.zero_()
    kw["gemm1_lora_delta"].neg_()
    reused = run(workspace)
    for tensor, original in zip(result, saved, strict=True):
        assert torch.equal(tensor.view(torch.uint8), original)

    # Removing one byte forces just the final BF16 allocation to fall back.
    partial, count = allocations(workspace[:-1])
    assert count == buffered + 1
    rows, reduced = _reference(kw)
    for output in (reused, partial):
        if finalize:
            actual, expected = output[0].float(), reduced
        else:
            indices = output[-2].view(517, 2).long()
            actual, expected = output[0][indices].float(), rows
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.01)
    with pytest.raises(RuntimeError, match="aligned"):
        run(workspace[1:])
