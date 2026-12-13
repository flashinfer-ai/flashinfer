# SPDX-License-Identifier: Apache-2.0
"""Independent block-16 oracle for native K3.1 sparse NVFP4 QK and PV."""

import math

import pytest
import torch

from flashinfer import nvfp4_kv_quantize
from flashinfer.mla import (
    nvfp4_sparse_mla_decode_native_qk as decode,
    nvfp4_sparse_mla_native_qk_workspace_size as workspace_size,
)
from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) != (10, 3),
    reason="Native NVFP4 sparse MLA requires SM103",
)

FP8 = torch.float8_e4m3fn
K = 2048
P_GAIN = 1536.0
LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@pytest.fixture(autouse=True)
def _full_precision():
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old)


def _round16(x):
    """Emulate E2M1 with nearest-even rounding and a shared E4M3 scale."""
    groups = x.unflatten(-1, (-1, 16))
    scale = (groups.abs().amax(-1, keepdim=True) * (1 / 6)).to(FP8).float()
    mag = groups.abs() * scale.reciprocal().masked_fill(scale == 0, 0)
    levels = x.new_tensor(LEVELS)
    code = torch.bucketize(mag, (levels[:-1] + levels[1:]) * 0.5)
    code += (mag == 0.75) | (mag == 1.75) | (mag == 3.5)
    return (torch.copysign(levels[code], groups) * scale).flatten(-2)


def _decode_cache(cache):
    raw = cache.view(-1, 352)
    packed = raw[:, :256]
    bits = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
    levels = torch.tensor(LEVELS, device=cache.device)
    values = levels[(bits & 7).long()] * torch.where(bits < 8, 1.0, -1.0)
    b = torch.arange(32, device=cache.device)
    sf = raw[:, 320 + 8 * (b % 4) + b // 4].view(FP8).float()
    return torch.cat(
        (values * sf.repeat_interleave(16, -1), raw[:, 256:320].view(FP8).float()), -1
    )


def _reference(q, cache, idx, lengths):
    """Repack V along selected candidates, preserving every masked position."""
    keys = _decode_cache(cache)
    q = q.float().reshape(len(q), -1, 576)
    q = torch.cat((_round16(q[..., :512]), q[..., 512:].to(FP8).float()), -1)
    out = torch.zeros_like(q[..., :512])
    lse = torch.full(q.shape[:2], -torch.inf, device=q.device)
    for row, length in enumerate(lengths.tolist()):
        width = ((length + 127) // 128) * 128
        if width == 0:
            continue
        ids = idx[row, :width]
        valid = (ids >= 0) & (ids < len(keys))
        valid &= torch.arange(width, device=q.device) < length
        kv = keys[ids.clamp(0, len(keys) - 1).long()].masked_fill(~valid[:, None], 0)
        # The FP32 log2 transform precedes the row maximum. Replacing
        # exp2(x*log2(e) - m) by exp(x - m') can change rounding at an
        # E2M1 midpoint (notably 2.5 for the 96-head, two-row case).
        dot = q[row] @ kv.T
        dot.masked_fill_(~valid, -torch.inf)
        lse[row] = (dot * (1 / 32)).logsumexp(-1)
        tiles = (dot * (math.log2(math.e) / 32)).unflatten(-1, (-1, 128))
        anchor = tiles.amax(-1, keepdim=True)
        anchor.masked_fill_(torch.isneginf(anchor), 0)
        # The numerator uses quantized P. The denominator uses full FP32 P.
        p = _round16((tiles - anchor).exp2() * P_GAIN)
        log_z = lse[row].masked_fill(torch.isneginf(lse[row]), 0)
        weights = p * (anchor * math.log(2) - log_z[:, None, None]).exp() / P_GAIN
        v = _round16(kv[:, :512].T.contiguous()).T
        out[row] = weights.flatten(-2) @ v
    return out, lse


def _compare(actual, expected):
    out, lse = actual
    ref, ref_lse = expected
    assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
    torch.testing.assert_close(lse, ref_lse, rtol=0, atol=3e-4)
    empty = torch.isneginf(ref_lse)
    assert torch.count_nonzero(out[empty]) == 0
    diff = out.float() - ref
    relative = diff.norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-8)
    assert relative.max().item() < 0.008
    assert diff.abs().max().item() < 0.016


def _inputs(heads, lengths, dtype):
    gen = torch.Generator(device="cuda").manual_seed(713 + heads)
    opts = dict(device="cuda", generator=gen)
    # Build raw records directly. Adjacent candidates carry unrelated scales.
    kv = torch.randint(256, (4096, 352), dtype=torch.uint8, **opts)
    kv[:, 256:320] = torch.randn(4096, 64, **opts).to(FP8).view(torch.uint8)
    kv[:, 320:] = torch.randint(17, 49, (4096, 32), dtype=torch.uint8, **opts)
    q = torch.randn(len(lengths), heads, 576, **opts).to(dtype)
    idx = torch.randint(len(kv), (len(q), K), dtype=torch.int32, **opts)
    idx[:, 9::23] = -1
    return q, kv, idx, torch.tensor(lengths, device="cuda", dtype=torch.int32)


def _run(q, kv, idx, lengths, splits=0, **kwargs):
    return decode(
        q,
        kv,
        idx,
        lengths,
        sm_scale=1 / 32,
        num_splits=splits,
        pv_dtype="nvfp4",
        return_lse=True,
        **kwargs,
    )


def test_exact_probability_and_value_groups():
    # Equal logits give P=1. In the first row, 0.25 rounds to 0 under
    # the neighboring 6's scale. In the second, it has its own scale.
    kv = torch.zeros(3, 352, dtype=torch.uint8, device="cuda")
    kv[:2, :256] = 0x22
    kv[0, 320:] = 0x4C  # E4M3 6
    kv[1, 320:] = 0x28  # E4M3 0.25
    kv[0, 256] = 0xB8  # E4M3 -1
    q = torch.zeros(3, 12, 576, device="cuda", dtype=torch.bfloat16)
    q[2, :, 512] = 32
    idx = torch.full((3, K), -1, device="cuda", dtype=torch.int32)
    idx[0, 0], idx[0, 1] = 0, 1
    idx[1, 0], idx[1, 16] = 0, 1
    idx[2, 0], idx[2, 1] = 2, 0
    out, lse = _run(q, kv, idx, None, splits=1)
    # For logits [0,-1], exp(-1)*6 rounds to E2M1 2. The denominator
    # stays 1+exp(-1), so a kernel that silently uses FP8 PV will fail.
    expected = out.new_tensor([3, 3.125, 2 / (1 + math.exp(-1))])
    assert torch.equal(out, expected[:, None, None].expand_as(out))
    stats = lse.new_tensor([math.log(2), math.log(2), math.log1p(math.exp(-1))])
    torch.testing.assert_close(lse, stats[:, None].expand_as(lse), rtol=0, atol=1e-5)


@pytest.mark.parametrize("heads", [12, 96])
@pytest.mark.parametrize("dtype", [torch.bfloat16, FP8])
def test_partial_sparse_tiles(heads, dtype):
    lengths = [0, 1, 15, 16, 17, 127, 128, 129, 2047, 2048, 2048]
    q, kv, idx, lens = _inputs(heads, lengths, dtype)
    idx[-1].fill_(-1)
    idx[-2, :128] = -1
    idx[-2, 256:384] = -1
    idx[-3, 3] = len(kv)
    expected = _reference(q, kv, idx, lens)
    for splits in (1, 2, 3, 4, 6, 8, 16):
        _compare(_run(q, kv, idx, lens, splits), expected)


@pytest.mark.parametrize(
    "tokens",
    [
        1,
        2,
        3,
        4,
        5,
        8,
        9,
        10,
        16,
        17,
        18,
        19,
        24,
        25,
        32,
        33,
        34,
        37,
        38,
        49,
        50,
        64,
        65,
        66,
        74,
        75,
        98,
        99,
        128,
    ],
)
@pytest.mark.parametrize("heads", [12, 16, 96])
def test_automatic_dispatch(heads, tokens):
    # Check channel offsets and split boundaries against the independent
    # oracle, including both narrow output partitions. Keep the full row
    # in every case and sample the other rows on large CUDA graph shapes.
    q, kv, idx, lens = _inputs(heads, [2048] * tokens, FP8)
    idx[:, :16] = idx[0, :16].clone()
    if tokens > 1:
        lens[-1] = 129
    out, lse = _run(q, kv, idx, lens)
    take = slice(None, None, max(1, tokens - 1))
    _compare((out[take], lse[take]), _reference(q[take], kv, idx[take], lens[take]))


@pytest.mark.parametrize("heads", [64, 128])
def test_wide_head_tiles(heads):
    q, kv, idx, lens = _inputs(heads, [2048, 129, 0], FP8)
    _compare(_run(q, kv, idx, lens, splits=2), _reference(q, kv, idx, lens))


def test_full_length_precision_budget():
    """Measure arithmetic error on shared packed KV, excluding writer error."""
    gen = torch.Generator(device="cuda").manual_seed(3104)
    opts = dict(device="cuda", generator=gen)
    original_q = torch.randn(4, 12, 576, **opts)
    q = original_q.to(FP8)
    latent = torch.randn(4096, 576, **opts).bfloat16()
    packed, sf = nvfp4_kv_quantize(
        latent[:, :512].contiguous(), torch.ones(1, device="cuda")
    )
    tail = latent[:, 512:].to(FP8).view(torch.uint8)
    sf = sf.unflatten(-1, (8, 4)).transpose(-1, -2).flatten(-2)
    cache = torch.cat((packed, tail, sf), dim=-1)
    ids = torch.stack([torch.randperm(len(cache), **opts)[:K] for _ in range(4)]).int()
    lengths = ids.new_full((len(q),), K)
    keys = _decode_cache(cache)[ids.long()]
    scale = 576**-0.5
    logits = torch.bmm(q.float(), keys.transpose(1, 2)) * scale
    ref = torch.bmm(logits.softmax(-1), keys[..., :512])
    ref_lse = logits.logsumexp(-1)

    # Torch-only FP8 control with a 128-key probability scale. This models
    # operand rounding without assuming a particular Prims-TS launch plan.
    rounded = keys.to(FP8).float()
    scores = torch.bmm(q.float(), rounded.transpose(1, 2)) * scale
    stats = scores.logsumexp(-1)
    tiles = scores.unflatten(-1, (-1, 128))
    peak = tiles.amax(-1, keepdim=True)
    p = ((tiles - peak).exp() * 448).to(FP8).float()
    w = p * (peak - stats[..., None, None]).exp() / 448
    fp8 = torch.bmm(w.flatten(-2), rounded[..., :512]), stats

    def native(dtype):
        return decode(
            q, cache, ids, lengths, sm_scale=scale, pv_dtype=dtype, return_lse=True
        )

    mixed = native("fp8")
    full = native("nvfp4")
    # Keep the existing FP8 and native-QK synthetic budgets. For full FP4,
    # allow 0.16 incremental PV error (about 0.24 total in quadrature).
    # PV happens after softmax and must not consume any extra LSE budget.
    for name, (out, lse), max_rel, max_lse in (
        ("torch-fp8", fp8, 0.09, 0.08),
        ("nvfp4-fp8", mixed, 0.18, 0.16),
        ("nvfp4-nvfp4", full, 0.24, 0.16),
    ):
        rel = ((out.float() - ref).norm() / ref.norm()).item()
        error = (lse - ref_lse).abs().max().item()
        print(f"{name}: O_rel_L2={rel:.6g} LSE_max_abs={error:.6g}")
        assert rel < max_rel and error < max_lse
    delta = (full[0].float() - mixed[0].float()).norm() / ref.norm()
    print(f"PV_only: O_rel_L2={delta.item():.6g}")
    assert delta < 0.16
    torch.testing.assert_close(full[1], mixed[1], rtol=0, atol=3e-4)

    # Isolate the additional errors introduced by P and V, holding the
    # native QK logits and all masks fixed. Include a separate end-to-end
    # reference before cache packing and before the E4M3 query cast.
    q4 = torch.cat((_round16(q[..., :512].float()), q[..., 512:].float()), -1)
    logits4 = torch.bmm(q4, keys.transpose(1, 2)) * scale
    tiles4 = logits4.unflatten(-1, (-1, 128))
    anchor = tiles4.amax(-1, keepdim=True)
    p4 = _round16((tiles4 - anchor).exp() * P_GAIN)
    log_z = logits4.logsumexp(-1)
    w4 = (p4 * (anchor - log_z[..., None, None]).exp() / P_GAIN).flatten(-2)
    w = logits4.softmax(-1)
    v = keys[..., :512]
    v4 = _round16(v.transpose(1, 2).contiguous()).transpose(1, 2)
    ideal = torch.bmm(w, v)
    for name, value in (
        ("P4", torch.bmm(w4, v)),
        ("V4", torch.bmm(w, v4)),
        ("P4V4", torch.bmm(w4, v4)),
    ):
        print(f"{name}: rel_L2={((value - ideal).norm() / ideal.norm()).item():.6g}")
    _compare(full, (torch.bmm(w4, v4), log_z))
    original_k = latent[ids.long()].float()
    scores = torch.bmm(original_q, original_k.transpose(1, 2)) * scale
    high = torch.bmm(scores.softmax(-1), original_k[..., :512])
    for name, result in (("mixed", mixed), ("full", full)):
        err = result[0].float() - high
        row_rel = err.norm(dim=-1) / high.norm(dim=-1)
        print(
            f"{name} vs original: rel_L2={(err.norm() / high.norm()).item():.6g} "
            f"row_p50={row_rel.median().item():.6g} "
            f"row_p95={row_rel.quantile(0.95).item():.6g} "
            f"LSE_max_abs={(result[1] - scores.logsumexp(-1)).abs().max().item():.6g}"
        )
        assert torch.isfinite(row_rel).all()


def test_eight_local_partials():
    """Emulate DCP8 on one GPU, keeping all 128-key tile boundaries intact."""
    q, kv, idx, lengths = _inputs(96, [2048, 2048, 0], FP8)
    # Row zero is balanced. Row one lives entirely on the last rank.
    # Row two is empty on all ranks. Each rank still has capacity for 2048.
    local = idx.new_full((8, 3, K), -1)
    local[:, 0, :256] = idx[0].view(8, 256)
    local[7, 1] = idx[1]
    sizes = lengths.new_zeros(8, 3)
    sizes[:, 0] = 256
    sizes[7, 1] = K
    out, lse = _run(q.repeat(8, 1, 1), kv, local.flatten(0, 1), sizes.flatten())
    out = out.view(8, 3, 96, 512)
    lse = lse.view(8, 3, 96)
    assert torch.isneginf(lse[:7, 1:]).all()
    assert torch.count_nonzero(out[:7, 1:]) == 0
    log_z = lse.logsumexp(0)
    weights = (lse - log_z.masked_fill(torch.isneginf(log_z), 0)).exp()
    merged = (weights[..., None] * out.float()).sum(0)
    _compare((merged.bfloat16(), log_z), _reference(q, kv, idx, lengths))


@pytest.mark.parametrize("splits", [0, 3, 6])
def test_graph_uses_live_storage(splits):
    q, kv, idx, lengths = _inputs(12, [2048, 1, 0, 129], FP8)
    q = q[:, None]
    kv = kv.view(-1, 64, 352)
    workspace = torch.empty(
        workspace_size(4, 12, splits), device="cuda", dtype=torch.uint8
    )
    out = torch.empty(4, 12, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(4, 12, device="cuda", dtype=torch.float32)

    def launch():
        return _run(
            q, kv, idx, lengths, splits=splits, workspace=workspace, out=out, lse=lse
        )

    actual, stats = launch()
    assert actual.data_ptr() == out.data_ptr() and stats.data_ptr() == lse.data_ptr()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for changed in (False, True):
        if changed:
            q.copy_((-q.float()).to(FP8))
            kv.copy_(kv.roll(1, 0))
            idx.copy_(idx.roll(3, 1))
            lengths.copy_(lengths.roll(1))
        workspace.fill_(255)
        out.fill_(torch.nan)
        lse.fill_(torch.nan)
        graph.replay()
        _compare((out, lse), _reference(q, kv, idx, lengths))


@pytest.mark.parametrize("heads", [12, 16, 96])
@pytest.mark.parametrize("dtype", [FP8, torch.bfloat16])
def test_full_pipeline_graph_reuse(heads, dtype):
    """Reuse every stage across empty tiles, sparse gaps and page padding."""
    # Make the wide case use the full 96-head dispatch, even at one split.
    tokens = 128 if heads == 96 else 6
    q, kv, ids, lengths = _inputs(heads, [K] * tokens, dtype)
    lengths[1:5] = lengths.new_tensor([0, 127, 2047, 897])
    pages = kv.new_full((64, 65, 352), 255)[:, :64]
    pages.copy_(kv.view_as(pages))
    idx = ids.new_full((tokens, K + 7), -1)[:, :K]
    idx.copy_(ids)
    idx[0, :128] = -1
    idx[0, 512:896] = len(kv)
    idx[3, 1024:1536] = -1
    idx[4].fill_(-1)
    out = torch.empty(tokens, heads, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(tokens, heads, device="cuda", dtype=torch.float32)

    def launch():
        _run(q, pages, idx, lengths, splits=1, out=out, lse=lse)

    launch()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    for changed in (False, True):
        if changed:
            idx.copy_(idx.roll(257, 1))
            lengths.copy_(lengths.roll(1))
            q.copy_((-q.float()).to(dtype))
            pages.copy_(pages.roll(5, 0))
            if heads == 96:
                lengths[-1] = 129
        out.fill_(torch.nan)
        lse.fill_(torch.nan)
        graph.replay()
        assert not out.isnan().any()
        assert not lse.isnan().any()
        cache = pages.contiguous()
        _compare((out[:6], lse[:6]), _reference(q[:6], cache, idx[:6], lengths[:6]))
        if heads == 96:
            ref = _reference(q[-1:], cache, idx[-1:], lengths[-1:])
            _compare((out[-1:], lse[-1:]), ref)


@pytest.mark.parametrize("dtype", [FP8, torch.bfloat16])
def test_full_width_kv_row_addressing(dtype):
    """A page gap must change the address calculation, never the result."""
    # Ten rows and eight splits select the 96-head, two-tile kernel.
    q, kv, idx, lengths = _inputs(
        96, [0, 1, 63, 64, 65, 128, 129, 511, K - 1, K], dtype
    )
    pages = kv.view(64, 64, 352)
    padded = kv.new_full((64, 65, 352), 255)[:, :64]
    padded.copy_(pages)
    idx[-1, :6] = idx.new_tensor([0, 63, 64, 4095, 4096, -1])
    expected, expected_lse = _run(q, padded, idx, lengths, splits=8)
    for cache in (kv, pages):
        out, lse = _run(q, cache, idx, lengths, splits=8)
        assert torch.equal(out, expected)
        assert torch.equal(lse, expected_lse)


@pytest.mark.parametrize("dtype", [FP8, torch.bfloat16])
def test_wide_negative_logits_and_holes(dtype):
    """Zero-filled holes must never win the maximum of a negative block."""
    # Ten tokens and eight splits select the full-width multi-tile kernel.
    q, kv, idx, lens = _inputs(96, [1, 15, 16, 17, 63, 64, 65, 128, 257, K], dtype)
    q = torch.zeros_like(q, dtype=torch.float32)
    q[..., 512] = 32
    q = q.to(dtype)
    kv.zero_()
    kv[:, 0] = 0x22
    kv[:, 320] = 0x38
    rope = torch.tensor([-24, -28, -32], device="cuda").to(FP8).view(torch.uint8)
    kv[:, 256] = rope[torch.arange(len(kv), device="cuda") % 3]
    # Mix complete, partially valid and empty blocks in both 64-key halves.
    idx[-1, :128] = torch.arange(128, device="cuda")
    idx[-1, 16:32] = -1
    idx[-1, 79] = len(kv)
    idx[-1, 128:256] = -1
    _compare(_run(q, kv, idx, lens, splits=8), _reference(q, kv, idx, lens))


@pytest.mark.parametrize("offset", [0, 16])
def test_wide_e4m3_query_range(offset):
    """Match direct Q conversion at every finite E4M3 block magnitude."""
    q, kv, idx, lens = _inputs(96, [1, 2, 7, 15, 16, 31, 63, 64, 127, 128], FP8)
    # Each 16-channel group contains a peak and a smaller signed value.
    # Cycle over finite E4M3 codes, including the scale underflow region.
    groups = q.view(torch.uint8)[..., :512].unflatten(-1, (32, 16))
    groups.zero_()
    codes = torch.arange(len(q) * 96 * 32, device="cuda").view(len(q), 96, 32)
    groups[..., 0] = (codes % 127).to(torch.uint8)
    groups[..., 1] = (128 + (codes % 127) // 2).to(torch.uint8)
    # Only the first tile contributes to either run. The 16-way split uses
    # direct Q conversion. The 8-way split exercises the shared reciprocal.
    expected, expected_lse = _run(q, kv, idx, lens, splits=16)
    if offset:
        # The vector loads must work with just 16-byte alignment. Put a
        # NaN sentinel before Q and leave no padding after its last head.
        raw = torch.full((q.numel() + offset,), 127, dtype=torch.uint8, device="cuda")
        misaligned = raw[1 : 1 + q.numel()].view(FP8).view_as(q)
        with pytest.raises(ValueError, match="aligned"):
            _run(misaligned, kv, idx, lens, splits=8)
        shifted = raw[offset:].view(FP8).view_as(q)
        shifted.copy_(q)
        q = shifted
    out, lse = _run(q, kv, idx, lens, splits=8)
    assert torch.equal(out, expected)
    assert torch.equal(lse, expected_lse)


@pytest.mark.parametrize("heads", [12, 16, 96])
def test_value_scale_pairs(heads):
    # Repeat every pair of finite nonnegative E4M3 scales in all four
    # 128-channel slices and all four 16-key groups per half tile. The
    # second key contains all 16 signed E2M1 codes within each group.
    tokens = 1024
    kv = torch.zeros(tokens, 8, 2, 352, device="cuda", dtype=torch.uint8)
    pairs = torch.arange(tokens * 2 * 8, device="cuda").view(tokens, 2, 8)
    pairs = (pairs % (127 * 127)).repeat_interleave(4, dim=1).repeat(1, 1, 4)
    # Logical channel block b is stored at 8 * (b % 4) + b // 4.
    pairs = pairs.view(tokens, 8, 8, 4).transpose(2, 3).reshape(tokens, 8, 32)
    kv[:, :, 0, :256] = 0x77
    kv[:, :, 0, 320:] = pairs // 127
    kv[:, :, 1, 320:] = pairs % 127
    codes = torch.arange(8, device="cuda", dtype=torch.uint8) * 0x22 + 0x10
    kv[:, :, 1, :256] = codes.repeat(32)

    # Use RoPE to select exactly the second key, leaving the first in
    # the V scale reduction. All other probabilities underflow to zero.
    q = torch.zeros(tokens, heads, 576, device="cuda", dtype=torch.bfloat16)
    for group in range(8):
        kv[:, group, 1, 256 + group] = 0x60  # E4M3 32
        q[:, group::8, 512 + group] = 128
    idx = torch.full((tokens, K), -1, dtype=torch.int32, device="cuda")
    idx[:, :128].view(tokens, 8, 16)[:, :, :2] = torch.arange(
        tokens * 16, device="cuda", dtype=torch.int32
    ).view(tokens, 8, 2)
    lengths = torch.full((tokens,), 128, device="cuda", dtype=torch.int32)
    cache = kv.view(-1, 352)
    out, lse = _run(q.to(FP8), cache, idx, lengths, splits=1)
    values = _decode_cache(cache)[:, :512].view(tokens, 8, 2, 512)[:, ::4]
    padded = torch.nn.functional.pad(values.transpose(-1, -2), (0, 14))
    expected = _round16(padded)[..., 1].to(torch.bfloat16)
    selected = (torch.arange(heads, device="cuda") % 8) // 4
    assert torch.equal(out, expected[:, selected])
    torch.testing.assert_close(lse, torch.full_like(lse, 128), atol=2e-5, rtol=0)


@pytest.mark.parametrize("tokens,splits", [(75, 1), (10, 8)])
def test_wide_output_stripes(tokens, splits):
    """Give every head its own winning key and every channel block a distinct scale."""
    # Both grids select H96. One nonzero KV per 16 rows makes V requantization
    # exact. The 96 RoPE vectors are positive and negative coordinate axes.
    h = torch.arange(96, device="cuda")
    sign = 1.0 - 2.0 * (h % 2)
    q = torch.zeros(tokens, 96, 576, device="cuda")
    q[:, h, 512 + h // 2] = 64 * sign
    kv = torch.zeros(96, 352, dtype=torch.uint8, device="cuda")
    kv[:, :256] = 0x77  # Two E2M1 sixes.
    kv[h, 256 + h // 2] = (64 * sign).to(FP8).view(torch.uint8)
    block = torch.arange(32, device="cuda")
    kv[:, 320:] = (h[:, None] + block) % 96 + 16
    idx = torch.full((tokens, K), -1, dtype=torch.int32, device="cuda")
    idx[:, 16 * h] = h.to(torch.int32)
    out, lse = _run(q.to(FP8), kv, idx, None, splits=splits)
    # The matching logit is 128, the rest are 0 or -128. No other row
    # contributes at BF16 precision. Check direct and partial output stores.
    expected = _decode_cache(kv)[:, :512].to(out.dtype)
    assert torch.equal(out, expected.expand_as(out))
    torch.testing.assert_close(lse, torch.full_like(lse, 128), atol=2e-5, rtol=0)
