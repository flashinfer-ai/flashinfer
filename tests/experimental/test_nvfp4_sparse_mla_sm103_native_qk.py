# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""SM103 sparse MLA with native block-scaled NVFP4 QK and E4M3 PV."""

import pytest
import torch

from flashinfer import nvfp4_kv_quantize
from flashinfer.experimental.nvfp4_sparse_mla_decode.native_qk import _split_plan
from flashinfer.mla import (
    nvfp4_sparse_mla_decode_native_qk as decode,
    nvfp4_sparse_mla_native_qk_workspace_size as workspace_size,
)
from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) != (10, 3),
    reason="Native NVFP4 sparse MLA QK requires SM103",
)

TOPK = 2048
SCALE = 576**-0.5
FP8 = torch.float8_e4m3fn
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@pytest.fixture(autouse=True)
def fp32_matmul():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _pack_cache(latent):
    packed, scales = nvfp4_kv_quantize(
        latent[:, :512].contiguous(), torch.ones(1, device=latent.device)
    )
    rope = latent[:, 512:].to(FP8).view(torch.uint8)
    scales = scales.unflatten(-1, (8, 4)).transpose(-1, -2).flatten(-2)
    return torch.cat((packed, rope, scales), -1)


def test_prims_ts_record_bytes():
    """Every E2M1 code, 32 distinct scales and a separate unscaled RoPE tail."""
    sf = torch.arange(24, 56, device="cuda", dtype=torch.uint8)
    values = torch.tensor(E2M1, device="cuda")
    block = torch.cat((values, -values))
    nope = (block * sf.view(FP8).float()[:, None]).flatten()
    rope = torch.arange(-32, 32, device="cuda") / 16
    latent = torch.cat((nope, rope)).bfloat16()
    actual = _pack_cache(latent[None])

    expected = torch.empty(352, device="cuda", dtype=torch.uint8)
    even = torch.arange(0, 16, 2, device="cuda", dtype=torch.uint8)
    expected[:256] = (even | ((even + 1) << 4)).repeat(32)
    expected[256:320] = rope.to(FP8).view(torch.uint8)
    b = torch.arange(32, device="cuda")
    expected[320 + 8 * (b % 4) + b // 4] = sf
    assert torch.equal(actual, expected[None])


@pytest.fixture(scope="module")
def cache():
    gen = torch.Generator(device="cuda").manual_seed(17)
    latent = torch.randn(4096, 576, generator=gen, device="cuda").bfloat16()
    return _pack_cache(latent)


def _inputs(tokens, heads):
    gen = torch.Generator(device="cuda").manual_seed(1000 * heads + tokens)
    q = torch.randn(tokens, heads, 576, generator=gen, device="cuda").bfloat16()
    idx = torch.randint(
        4096, (tokens, TOPK), generator=gen, device="cuda", dtype=torch.int32
    )
    # Valid row IDs beyond each prefix catch implementations that only mask -1.
    pattern = torch.tensor(
        [2048, 0, 1, 127, 128, 129, 2047, 2048], device="cuda", dtype=torch.int32
    )
    lengths = pattern.repeat((tokens + 7) // 8)[:tokens]
    idx[1:, 17::31] = -1
    if tokens >= 8:
        idx[7].fill_(-1)  # Positive length, no keys.
    if tokens >= 9:
        idx[8, :128] = -1
        idx[8, 256:384] = -1  # Empty first and interior tiles.
        q[8, :, :16].zero_()
    return q, idx, lengths


def _dequantize(cache):
    raw = cache.view(-1, 352)
    packed = raw[:, :256]
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
    lut = torch.tensor(E2M1, device=cache.device)
    values = lut[(codes & 7).long()] * torch.where(codes < 8, 1.0, -1.0)
    b = torch.arange(32, device=cache.device)
    sf = raw[:, 320 + 8 * (b % 4) + b // 4].view(FP8).float()
    nope = values * sf.repeat_interleave(16, -1)
    return torch.cat((nope, raw[:, 256:320].view(FP8).float()), -1)


def _quantized_query(q):
    """Round a BF16 query independently of the kernel's native conversions."""
    groups = q[..., :512].float().unflatten(-1, (32, 16))
    sf = (groups.abs().amax(-1, keepdim=True) * (1 / 6)).to(FP8).float()
    x = groups.abs() * sf.reciprocal().masked_fill(sf == 0, 0)
    lut = torch.tensor(E2M1, device=q.device)
    midpoints = (lut[1:] + lut[:-1]) / 2
    code = torch.bucketize(x, midpoints)
    # bucketize chooses the lower neighbor at ties. Move odd codes up to even.
    code += (x == 0.75) | (x == 1.75) | (x == 3.5)
    nope = (torch.copysign(lut[code], groups) * sf).flatten(-2)
    return torch.cat((nope, q[..., 512:].to(FP8).float()), -1)


def _online_fp8_pv(tokens, heads, splits):
    """Whether the selected native route uses shard-local online FP8 P."""
    if heads in (12, 16):
        return splits <= 8
    return heads == 96 and splits < 16 and tokens * splits > 74


def _reference(q, cache, idx, lengths, scale=SCALE, *, quantized=True, num_splits=0):
    """FP32 attention over decoded KV, optionally emulating Q, V and P rounding."""
    q = q.reshape(q.shape[0], -1, 576)
    query = _quantized_query(q) if quantized else q.float()
    kv = _dequantize(cache)
    valid = (idx >= 0) & (idx < len(kv))
    if lengths is not None:
        valid &= torch.arange(TOPK, device=q.device) < lengths[:, None]
    out = torch.empty(*q.shape[:-1], 512, device=q.device)
    lse = torch.empty(q.shape[:-1], device=q.device)
    prefix, splits = _split_plan(q.shape[0], q.shape[1], num_splits)
    segments = (
        ((0, prefix, 1), (prefix, q.shape[0], splits))
        if prefix
        else ((0, q.shape[0], splits),)
    )
    for segment_start, segment_end, segment_splits in segments:
        online = _online_fp8_pv(segment_end - segment_start, q.shape[1], segment_splits)
        for start in range(segment_start, segment_end, 8):
            rows = slice(start, min(start + 8, segment_end))
            keys = kv[idx[rows].masked_fill(~valid[rows], 0).long()]
            scores = torch.bmm(query[rows], keys.transpose(1, 2)) * scale
            scores.masked_fill_(~valid[rows, None, :], -torch.inf)
            lse[rows] = scores.logsumexp(-1)
            log_z = lse[rows].masked_fill(~valid[rows].any(-1, keepdim=True), 0)
            if not quantized:
                weights = (scores - log_z[..., None]).exp()
                out[rows] = torch.bmm(weights, keys[..., :512])
                continue
            values = keys[..., :512].to(FP8).float()
            tiles = scores.unflatten(-1, (-1, 128))
            anchor = tiles.amax(-1, keepdim=True)
            if online:
                # Each split resets its running maximum before its first tile.
                running = []
                for shard in range(segment_splits):
                    first = shard * 16 // segment_splits
                    last = (shard + 1) * 16 // segment_splits
                    running.append(anchor[..., first:last, :].cummax(-2).values)
                anchor = torch.cat(running, dim=-2)
            safe = anchor.masked_fill(torch.isneginf(anchor), 0)
            p = ((tiles - safe).exp() * 448).to(FP8).float()
            weights = p * (anchor - log_z[..., None, None]).exp() / 448
            out[rows] = torch.bmm(weights.flatten(-2), values)
    return out, lse


def _compare(label, actual, reference, *, rel_l2, max_abs, lse_atol):
    out, lse = actual
    ref, ref_lse = reference
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert lse.shape == ref_lse.shape and lse.dtype == torch.float32
    empty = torch.isneginf(ref_lse)
    assert torch.equal(torch.isneginf(lse), empty)
    assert torch.count_nonzero(out[empty]) == 0
    error = out.float() - ref.float()
    lse_error = (lse - ref_lse).masked_fill(empty, 0)
    relative = (error.norm() / ref.float().norm().clamp_min(1e-12)).item()
    peak = error.abs().max().item()
    lse_peak = lse_error.abs().max().item()
    print(
        f"{label} T={out.size(0)} H={out.size(1)} O_rel_L2={relative:.6g} "
        f"O_max_abs={peak:.6g} LSE_max_abs={lse_peak:.6g}"
    )
    assert relative <= rel_l2 and peak <= max_abs and lse_peak <= lse_atol


def _check_native(actual, reference):
    _compare(
        "native/quantized-fp32",
        actual,
        reference,
        rel_l2=0.0025,
        max_abs=0.01,
        lse_atol=1e-5,
    )


@pytest.mark.parametrize("heads", [12, 16, 96])
@pytest.mark.parametrize("tokens", [1, 4, 16, 17, 32, 33, 64, 65, 128])
def test_native_qk(cache, tokens, heads):
    q, idx, lengths = _inputs(tokens, heads)
    actual = decode(q, cache, idx, lengths, return_lse=True)
    _check_native(actual, _reference(q, cache, idx, lengths))


@pytest.mark.parametrize("heads", [64, 128])
def test_other_heads(cache, heads):
    q, idx, lengths = _inputs(4, heads)
    actual = decode(q, cache, idx, lengths, return_lse=True)
    _check_native(actual, _reference(q, cache, idx, lengths))


@pytest.mark.parametrize("length", [0, 1, 2, 127, 128, 129, 2047, 2048])
def test_single_token_prefix(cache, length):
    q, idx, lengths = _inputs(1, 12)
    lengths.fill_(length)
    idx[0, 1] = len(cache)  # Slot zero remains valid in the same live prefix.
    idx[:, 2::13] = -1
    actual = decode(q, cache, idx, lengths, return_lse=True)
    _check_native(actual, _reference(q, cache, idx, lengths))


@pytest.mark.parametrize("splits", [1, 2, 3, 4, 6, 8, 16])
def test_explicit_split_no_lengths(cache, splits):
    q, idx, _ = _inputs(4, 16)
    workspace = torch.empty(
        workspace_size(4, 16, splits), device="cuda", dtype=torch.uint8
    )
    kwargs = dict(num_splits=splits, sm_scale=1 / 32, workspace=workspace)
    actual = decode(q, cache, idx, return_lse=True, **kwargs)
    _check_native(actual, _reference(q, cache, idx, None, 1 / 32, num_splits=splits))
    assert torch.equal(decode(q, cache, idx, **kwargs), actual[0])


@pytest.mark.parametrize("heads,tokens", [(12, 1), (16, 1), (96, 75)])
def test_online_pv_running_max(heads, tokens):
    # RoPE controls the logits independently of V. Alternate head groups
    # with opposite maxima and include both rising and falling tile peaks.
    q = torch.zeros(tokens, heads, 576, device="cuda", dtype=torch.bfloat16)
    q[0, ::2, 512] = 1
    q[0, 1::2, 512] = -1
    kv = torch.zeros(16, 352, device="cuda", dtype=torch.uint8)
    kv[:, :256] = 0x22
    kv[1::2, :256] = 0xAA
    kv[:, 320:] = 0x38
    peaks = torch.tensor([0, -1, 0.5, -0.25, 0.75, 0.25, -1.5, 1], device="cuda")
    kv[:, 256] = peaks.repeat(2).to(FP8).view(torch.uint8)
    idx = torch.arange(16, device="cuda", dtype=torch.int32).repeat_interleave(128)
    idx = idx.repeat(tokens, 1)
    lengths = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    lengths[0] = TOPK
    actual = decode(q, kv, idx, lengths, sm_scale=1, return_lse=True, num_splits=1)
    ref, lse = _reference(q, kv, idx, lengths, 1, num_splits=1)
    torch.testing.assert_close(actual[0], ref.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(actual[1], lse, rtol=0, atol=1e-5)


@pytest.mark.parametrize("heads", [12, 16, 96])
@pytest.mark.parametrize("tokens", [17, 19, 38, 66, 75, 99])
def test_graph_replay(cache, heads, tokens):
    q, idx, lengths = _inputs(tokens, heads)
    q = q[:, None]
    # Exercise contiguous views with nonzero storage offsets at the FFI boundary.
    kv = torch.empty(len(cache) + 1, 352, device="cuda", dtype=torch.uint8)[1:]
    kv.copy_(cache)
    size = workspace_size(tokens, heads)
    workspace = (
        torch.empty(size + 16, device="cuda", dtype=torch.uint8)[16:] if size else None
    )
    out = torch.empty(tokens + 1, heads, 512, device="cuda", dtype=torch.bfloat16)[1:]
    lse = torch.empty(tokens + 1, heads, device="cuda", dtype=torch.float32)[1:]

    def run():
        return decode(
            q, kv, idx, lengths, workspace=workspace, out=out, lse=lse, return_lse=True
        )

    result, stats = run()
    assert result.data_ptr() == out.data_ptr() and stats.data_ptr() == lse.data_ptr()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for changed in (False, True):
        if changed:
            q.neg_()
            idx.copy_(idx.roll(13, 1))
            lengths.copy_(lengths.roll(1))
            kv.copy_(kv.roll(113, 0))
        out.fill_(torch.nan)
        lse.fill_(torch.nan)
        if workspace is not None:
            workspace.fill_(255)
        graph.replay()
        _check_native((out, lse), _reference(q, kv, idx, lengths))


@pytest.mark.parametrize("heads", [12, 16, 96])
@pytest.mark.parametrize("tokens", [1, 4, 16, 17, 32, 33, 64, 65, 128])
def test_prims_ts_accuracy(cache, heads, tokens):
    """Compare both kernels to the same unrounded BF16 Q and decoded KV."""
    pytest.importorskip("cutlass", minversion="4.7.0")
    from flashinfer.attention.prims_ts import BatchSparseMLADecodePagedTSWrapper

    q, idx, lengths = _inputs(tokens, heads)
    # Keep single-key rows from dominating the norm of the output comparison.
    lengths[lengths == 1] = TOPK
    ref = _reference(q, cache, idx, lengths, quantized=False)
    native = decode(q, cache, idx, lengths, return_lse=True)
    prims = BatchSparseMLADecodePagedTSWrapper()
    prims.plan(
        q.device,
        tokens,
        heads,
        max_topk=TOPK,
        q_dtype=FP8,
        qk_rope_head_dim=64,
        kv_cache_format="nvfp4.fp8rope",
        return_lse=True,
    )
    out, lse = prims.run(q[:, None].to(FP8), cache.view(-1, 64, 352), idx, lengths)
    baseline = out[:, 0], lse[:, 0]
    _compare("prims/fp32", baseline, ref, rel_l2=0.09, max_abs=0.15, lse_atol=0.08)
    _compare("native/fp32", native, ref, rel_l2=0.18, max_abs=0.3, lse_atol=0.16)
    _compare("native/prims", native, baseline, rel_l2=0.2, max_abs=0.3, lse_atol=0.18)
