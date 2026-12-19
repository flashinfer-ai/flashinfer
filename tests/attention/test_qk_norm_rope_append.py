"""Fused weighted QK RMSNorm, NeoX RoPE and physical-slot KV append."""

import pytest
import torch

from flashinfer.rope import qk_rmsnorm_rope_append_paged_kv_cache as fused
from flashinfer.trace.templates.rope import _qk_rmsnorm_rope_append_init as make_inputs


def reference(inputs):
    # FP64 normalization is independent of the CUDA reduction implementation.
    n = inputs["qkv"].shape[0]
    hq = inputs["num_q_heads"]
    hk = inputs["key_cache"].shape[2]
    q, k, v = inputs["qkv"].split((hq * 128, hk * 128, hk * 128), dim=-1)
    result = []
    c, s = inputs["cos_sin_cache"][inputs["positions"].long()].double().chunk(2, -1)
    for x, w, h in ((q, inputs["q_weight"], hq), (k, inputs["k_weight"], hk)):
        x = x.reshape(n, h, 128).double()
        x = (
            x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + inputs["eps"])
            * w.double()
        )
        a, b = x.to(torch.bfloat16).double().chunk(2, -1)
        result.append(
            torch.cat(
                (a * c[:, None] - b * s[:, None], b * c[:, None] + a * s[:, None]), -1
            ).to(torch.bfloat16)
        )
    kc, vc = inputs["key_cache"].clone(), inputs["value_cache"].clone()
    valid = inputs["slot_mapping"] >= 0
    slots = inputs["slot_mapping"][valid].long()
    kc.view(-1, hk, 128)[slots] = result[1][valid]
    vc.view(-1, hk, 128)[slots] = v.reshape(n, hk, 128)[valid]
    return result[0], kc, vc


def check(inputs, q, expected):
    # BF16 rounding boundaries may differ after FP32/FP64 reductions.
    torch.testing.assert_close(q, expected[0], rtol=0.008, atol=0.03125)
    torch.testing.assert_close(
        inputs["key_cache"], expected[1], rtol=0.008, atol=0.03125
    )
    torch.testing.assert_close(inputs["value_cache"], expected[2], rtol=0, atol=0)


@pytest.mark.parametrize(
    "n,hq,hk,page",
    [
        (0, 32, 8, 16),
        (1, 32, 8, 1),
        (7, 32, 8, 16),
        (32, 16, 4, 16),
        (8, 8, 8, 64),
        (7, 8, 1, 16),
    ],
)
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_qk_norm_rope_append(n, hq, hk, page, pos_dtype, slot_dtype):
    inputs = make_inputs(
        nnz=n, num_q_heads=hq, num_kv_heads=hk, page_size=page, num_pages=max(8, n)
    )
    inputs["positions"] = inputs["positions"].to(pos_dtype)
    inputs["slot_mapping"] = inputs["slot_mapping"].to(slot_dtype)
    if n > 1:
        inputs["slot_mapping"][1] = -1
        inputs["positions"][0] = 2047
        inputs["slot_mapping"][0] = 0
    original_k = inputs["key_cache"].clone()
    before = inputs["qkv"].clone()
    expected = reference(inputs)
    out = torch.empty((n, hq, 128), dtype=torch.bfloat16, device="cuda")
    actual = fused(**inputs, out_q=out)
    assert actual is out
    check(inputs, actual, expected)
    torch.testing.assert_close(inputs["qkv"], before, rtol=0, atol=0)
    untouched = torch.ones(original_k.shape[0] * page, device="cuda", dtype=torch.bool)
    valid_slots = inputs["slot_mapping"][inputs["slot_mapping"] >= 0].long()
    untouched[valid_slots] = False
    torch.testing.assert_close(
        inputs["key_cache"].view(-1, hk, 128)[untouched],
        original_k.view(-1, hk, 128)[untouched],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("scale", [0.0, 1e-5, 1000.0])
def test_norm_extremes(scale):
    inputs = make_inputs(nnz=7)
    inputs["qkv"].mul_(scale)
    expected = reference(inputs)
    check(inputs, fused(**inputs), expected)


def test_graph_replay_updates_all_inputs():
    inputs = make_inputs(nnz=8)
    out = fused(**inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fused(**inputs, out_q=out)
    for _ in range(3):
        inputs["qkv"].normal_()
        inputs["q_weight"].normal_()
        inputs["k_weight"].normal_()
        inputs["positions"].random_(2048)
        inputs["slot_mapping"].copy_(torch.randperm(128, device="cuda")[:8])
        inputs["slot_mapping"][-1] = -1
        inputs["cos_sin_cache"].normal_()
        expected = reference(inputs)
        graph.replay()
        check(inputs, out, expected)


@pytest.mark.parametrize(
    "change",
    [
        "qkv_dtype",
        "weight_dtype",
        "table_dtype",
        "positions_dtype",
        "slot_dtype",
        "positions_shape",
        "cache_shape",
        "noncontiguous",
        "negative_eps",
        "nan_eps",
        "tiny_eps",
        "huge_eps",
        "output_shape",
        "overlap_cache",
        "overlap_input",
        "head_ratio",
        "cpu_positions",
    ],
)
def test_invalid_arguments(change):
    inputs = make_inputs(nnz=8)
    if change == "qkv_dtype":
        inputs["qkv"] = inputs["qkv"].float()
    elif change == "weight_dtype":
        inputs["q_weight"] = inputs["q_weight"].float()
    elif change == "table_dtype":
        inputs["cos_sin_cache"] = inputs["cos_sin_cache"].bfloat16()
    elif change == "positions_dtype":
        inputs["positions"] = inputs["positions"].float()
    elif change == "slot_dtype":
        inputs["slot_mapping"] = inputs["slot_mapping"].float()
    elif change == "positions_shape":
        inputs["positions"] = inputs["positions"][:-1]
    elif change == "cache_shape":
        inputs["value_cache"] = inputs["value_cache"][:1]
    elif change == "noncontiguous":
        inputs["q_weight"] = torch.ones(256, device="cuda", dtype=torch.bfloat16)[::2]
    elif change == "negative_eps":
        inputs["eps"] = -1.0
    elif change == "nan_eps":
        inputs["eps"] = float("nan")
    elif change == "tiny_eps":
        inputs["eps"] = 1e-300
    elif change == "huge_eps":
        inputs["eps"] = 1e300
    elif change == "output_shape":
        inputs["out_q"] = torch.empty(8, 31, 128, device="cuda", dtype=torch.bfloat16)
    elif change == "overlap_cache":
        inputs["value_cache"] = inputs["key_cache"]
    elif change == "overlap_input":
        inputs["out_q"] = inputs["qkv"].view(-1)[: 8 * 32 * 128].view(8, 32, 128)
    elif change == "head_ratio":
        inputs["num_q_heads"] = 31
    elif change == "cpu_positions":
        inputs["positions"] = inputs["positions"].cpu()
    with pytest.raises((RuntimeError, ValueError)):
        fused(**inputs)


def test_nondefault_stream():
    inputs = make_inputs(nnz=8)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        inputs["qkv"].fill_(0.25)
        expected = reference(inputs)
        actual = fused(**inputs)
    torch.cuda.current_stream().wait_stream(stream)
    check(inputs, actual, expected)
