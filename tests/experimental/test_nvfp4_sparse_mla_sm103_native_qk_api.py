# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 by FlashInfer team.
"""Public contract and a closed-form reference for native NVFP4 sparse MLA."""

import pytest
import torch
from packaging.version import Version

from flashinfer.experimental.nvfp4_sparse_mla_decode import jit
from flashinfer.mla import (
    nvfp4_sparse_mla_decode_native_qk as decode,
    nvfp4_sparse_mla_native_qk_workspace_size as workspace_size,
    prepare_nvfp4_sparse_mla_decode as prepare,
)
from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) != (10, 3),
    reason="Native NVFP4 sparse MLA QK requires SM103",
)


def test_experimental_entry():
    assert decode.is_experimental
    assert workspace_size.is_experimental
    assert prepare.is_experimental


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_tokens", 0),
        ("max_tokens", 2**31),
        ("num_heads", 15),
        ("num_splits", 5),
        ("pv_dtype", "bf16"),
        ("device", "cpu"),
    ],
)
def test_prepare_rejects_invalid_buckets(key, value):
    options = dict(max_tokens=16, num_heads=12)
    options[key] = value
    with pytest.raises(ValueError, match=key):
        prepare(**options)


@pytest.mark.parametrize("capability", [(10, 0), (9, 0)])
def test_rejects_other_architectures(monkeypatch, capability):
    inputs = _inputs("cuda")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    with pytest.raises(ValueError, match="SM103"):
        decode(**inputs)
    with pytest.raises(ValueError, match="SM103"):
        prepare(max_tokens=2, num_heads=12)
    with pytest.raises(ValueError, match="SM103"):
        jit.gen_native_qk_module(f"sm_{capability[0]}{capability[1]}a")


def test_rejects_old_cuda_toolkit(monkeypatch):
    monkeypatch.delenv("FLASHINFER_NVCC", raising=False)
    monkeypatch.setattr(jit, "get_cuda_version", lambda: Version("13.0"))
    # Bypass the spec cache if an earlier test has already loaded the module.
    with pytest.raises(RuntimeError, match=r"CUDA 13\.1\+.*PTX ISA 9\.1"):
        jit.gen_native_qk_module.__wrapped__("sm_103a")


def test_rejects_old_nvcc_override(monkeypatch):
    from flashinfer.attn_scores import prefill_indexer

    monkeypatch.setenv("FLASHINFER_NVCC", "nvcc")
    monkeypatch.setattr(jit, "get_cuda_version", lambda: Version("13.1"))
    monkeypatch.setattr(prefill_indexer, "_jit_nvcc_release", lambda: "13.0")
    with pytest.raises(RuntimeError, match=r"CUDA 13\.1\+"):
        jit.gen_native_qk_module.__wrapped__("sm_103a")


@pytest.mark.parametrize("sm_scale", [2.5e38, 1e-100])
def test_rejects_invalid_fp32_log2_scale(sm_scale):
    inputs = _inputs("cuda")
    runner = prepare(max_tokens=2, num_heads=12)
    for run in (decode, runner.run):
        with pytest.raises(ValueError, match="sm_scale"):
            run(**inputs, sm_scale=sm_scale)


@pytest.mark.parametrize("paged", [False, True])
def test_singleton_outer_strides(paged):
    # Simulate the singleton strides reported by the DLPack fallback.
    q = torch.zeros(1, 12, 576, dtype=torch.bfloat16, device="cuda")
    idx = torch.empty_strided((1, 2048), (1, 1), dtype=torch.int32, device="cuda")
    shape, strides = ((1, 64, 352), (1, 352, 1)) if paged else ((1, 352), (1, 1))
    kv = torch.empty_strided(shape, strides, dtype=torch.uint8, device="cuda")
    kv.zero_()
    last = kv.view(-1, 352)[-1]
    last[:256] = 0x22  # E2M1 ones
    last[320:] = 0x38  # E4M3 unit scales
    idx.fill_(-1)
    idx[0, 0] = 63 if paged else 0
    runner = prepare(max_tokens=1, num_heads=12)
    for run in (decode, runner.run):
        out, lse = run(q, kv, idx, return_lse=True)
        assert (out == 1).all()
        assert (lse == 0).all()


def test_runner_bucket_guards_and_reuse():
    runner = prepare(max_tokens=2, num_heads=12)
    inputs = _inputs("cuda")
    out, lse = runner(**inputs)
    for q, match in [
        (inputs["q"].cpu(), "device"),
        (inputs["q"].repeat(2, 1, 1), "max_tokens"),
        (inputs["q"][:, :8], "num_heads"),
    ]:
        with pytest.raises(ValueError, match=match):
            runner(**{**inputs, "q": q})
    for arg in ("sm_scale", "return_lse"):
        with pytest.raises(TypeError, match="host scalars"):
            runner(**{**inputs, arg: inputs["q"][0, 0, 0]})
    for t in (1, 0, 2):
        new_out, new_lse = runner.run(
            inputs["q"][:t], inputs["kv_cache"], inputs["indices"][:t], return_lse=True
        )
        assert new_out.shape == (t, 12, 512)
        assert new_lse.shape == (t, 12)
        if t:
            assert new_out.data_ptr() == out.data_ptr()
            assert new_lse.data_ptr() == lse.data_ptr()
    dest, stats = torch.empty_like(out), torch.empty_like(lse)
    actual, actual_lse = runner(**inputs, out=dest, lse=stats)
    assert actual is dest and actual_lse is stats
    assert torch.equal(dest, out) and torch.equal(stats, lse)


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize(
    "capacity,heads,requested,splits,pv",
    [
        (17, 12, 0, 8, "fp8"),
        (32, 96, 0, 4, "fp8"),
        (96, 96, 1, 1, "fp8"),
        (192, 12, 0, 1, "fp8"),
        (8, 16, 2, 2, "nvfp4"),
    ],
)
def test_runner_graph_no_allocation(capacity, heads, requested, splits, pv, return_lse):
    opts = dict(
        device="cuda", generator=torch.Generator(device="cuda").manual_seed(618)
    )
    q = torch.randn(capacity, 1, heads, 576, **opts).to(torch.bfloat16)
    kv = torch.randint(1, 52, (64, 65, 352), dtype=torch.uint8, **opts)[:, :64]
    idx = torch.randint(0, 4096, (capacity, 2051), dtype=torch.int32, **opts)[:, :2048]
    lengths = torch.randint(128, 2049, (capacity,), dtype=torch.int32, **opts)
    runner = prepare(
        max_tokens=capacity,
        num_heads=heads,
        device=q.device,
        num_splits=requested,
        pv_dtype=pv,
    )
    assert runner.plan.num_split == splits
    size = workspace_size(capacity, heads, splits)
    assert (0 if runner.workspace is None else runner.workspace.numel()) == size

    def allocations():
        return torch.cuda.memory_stats(q.device)["allocation.all.allocated"]

    def run(t):
        return runner.run(q[:t], kv, idx[:t], lengths[:t], return_lse=return_lse)

    mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        before = allocations()
        for t in (1, capacity, capacity - 1):
            run(t)
        assert allocations() == before
    finally:
        torch.cuda.set_sync_debug_mode(mode)

    t = capacity - 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Exclude the graph's own setup allocations from the runner's count.
        before = allocations()
        result = run(t)
        assert allocations() == before
    tensors = result if return_lse else (result,)
    for _ in range(2):
        q.neg_()
        idx.copy_(idx.roll(29, 1))
        lengths.copy_(lengths.roll(1))
        lengths[0] = 0
        kv[..., 320:].fill_(0x38)
        for tensor in tensors:
            tensor.fill_(torch.nan)
        before = allocations()
        graph.replay()
        assert allocations() == before
        reference = decode(
            q[:t],
            kv,
            idx[:t],
            lengths[:t],
            num_splits=splits,
            pv_dtype=pv,
            return_lse=return_lse,
        )
        expected = reference if return_lse else (reference,)
        for actual, ref in zip(tensors, expected, strict=True):
            assert torch.equal(actual, ref)


@pytest.mark.parametrize("splits", [-1, 5, 32])
def test_rejects_invalid_splits(splits):
    with pytest.raises(ValueError, match="split"):
        workspace_size(2, 12, splits)


@pytest.mark.parametrize("heads", [12, 16, 96])
@pytest.mark.parametrize(
    "tokens,splits",
    [
        (16, 8),
        (17, 8),
        (18, 8),
        (19, 6),
        (24, 6),
        (25, 4),
        (33, 4),
        (34, 4),
        (37, 4),
        (38, 3),
        (49, 3),
        (50, 2),
        (65, 2),
        (66, 2),
        (74, 2),
        (75, 3),
        (98, 3),
        (99, 1),
    ],
)
def test_workspace_auto_splits(tokens, heads, splits):
    # Each partial stores 512 BF16 values and an FP32 maximum and sum.
    expected = 0 if splits == 1 else tokens * heads * splits * (512 * 2 + 8)
    assert workspace_size(tokens, heads) == expected
    assert workspace_size(tokens, heads, splits) == expected


@pytest.mark.parametrize(
    "heads,tokens,splits",
    [
        (12, 1, 16),
        (12, 8, 16),
        (16, 9, 16),
        (12, 10, 8),
        (96, 2, 16),
        (96, 3, 16),
        (96, 4, 16),
        (96, 5, 8),
        (128, 1, 8),
        (64, 75, 1),
        (128, 98, 1),
    ],
)
def test_head_specific_workspace(heads, tokens, splits):
    assert workspace_size(tokens, heads) == workspace_size(tokens, heads, splits)


def test_invalid_problem_size():
    with pytest.raises(ValueError, match="num_tokens"):
        workspace_size(-1, 12)
    with pytest.raises(ValueError, match="num_heads"):
        workspace_size(2, 15)


def _inputs(device):
    return dict(
        q=torch.zeros((2, 12, 576), dtype=torch.bfloat16, device=device),
        kv_cache=torch.zeros((2, 352), dtype=torch.uint8, device=device),
        indices=torch.full((2, 2048), -1, dtype=torch.int32, device=device),
        topk_length=torch.tensor([130, 2048], dtype=torch.int32, device=device),
        return_lse=True,
    )


def test_rejects_cpu_inputs():
    with pytest.raises(ValueError, match="CUDA"):
        decode(**_inputs("cpu"))


@pytest.mark.parametrize("pv_dtype", ["auto", "bf16", "fp4", None, torch.float8_e4m3fn])
def test_rejects_unknown_pv_dtype(pv_dtype):
    with pytest.raises(ValueError, match="pv_dtype"):
        decode(**_inputs("cpu"), pv_dtype=pv_dtype)


@pytest.mark.parametrize(
    "name,shape,dtype",
    [
        ("q", (2, 12, 576), torch.float16),
        ("q", (2, 12, 512), torch.bfloat16),
        ("q", (2, 2, 12, 576), torch.bfloat16),
        ("q", (2, 15, 576), torch.bfloat16),
        ("kv_cache", (2, 368), torch.uint8),
        ("kv_cache", (2, 352), torch.int8),
        ("kv_cache", (2, 3, 2, 352), torch.uint8),
        ("kv_cache", (2, 0, 352), torch.uint8),
        ("indices", (2, 2047), torch.int32),
        ("indices", (2, 2048), torch.int64),
        ("topk_length", (2, 1), torch.int32),
        ("topk_length", (2,), torch.int64),
        ("out", (2, 12, 576), torch.bfloat16),
        ("out", (2, 12, 512), torch.float32),
        ("lse", (2, 12), torch.bfloat16),
        ("lse", (12, 2), torch.float32),
        ("workspace", (1,), torch.uint8),
        ("workspace", (1,), torch.float32),
    ],
)
def test_invalid_tensor(name, shape, dtype):
    inputs = _inputs("cuda")
    inputs[name] = torch.zeros(shape, dtype=dtype, device="cuda")
    with pytest.raises(ValueError, match=name):
        decode(**inputs, num_splits=4)


def test_rejects_padded_or_misaligned_kv():
    inputs = _inputs("cuda")
    inputs["kv_cache"] = torch.zeros(2, 368, device="cuda", dtype=torch.uint8)[:, :352]
    with pytest.raises(ValueError, match="contiguous"):
        decode(**inputs)
    raw = torch.zeros(2 * 352 + 1, device="cuda", dtype=torch.uint8)
    inputs["kv_cache"] = raw[1:].view(2, 352)
    with pytest.raises(ValueError, match="aligned"):
        decode(**inputs)


def test_invalid_page_and_index_strides():
    inputs = _inputs("cuda")
    for kv in (
        torch.zeros(3, 705, device="cuda", dtype=torch.uint8)[:, :704].view(3, 2, 352),
        torch.zeros(3, 2, 368, device="cuda", dtype=torch.uint8)[:, :, :352],
        inputs["kv_cache"][None].expand(3, -1, -1),
    ):
        with pytest.raises(ValueError, match="kv_cache"):
            decode(**{**inputs, "kv_cache": kv})
    for idx in (
        torch.zeros(2, 4096, device="cuda", dtype=torch.int32)[:, ::2],
        inputs["indices"][:1].expand(2, -1),
    ):
        with pytest.raises(ValueError, match="indices"):
            decode(**{**inputs, "indices": idx})


@pytest.mark.parametrize("pv_dtype", ["nvfp4", "fp8"])
@pytest.mark.parametrize("layout", ["paged", "nhd", "hnd"])
@pytest.mark.parametrize("page_size", [3, 64])
@pytest.mark.parametrize("num_splits", [1, 16])
def test_page_and_index_strides(pv_dtype, layout, page_size, num_splits):
    # Neither the page gap nor the row gap is a multiple of its record size.
    # Poison both to expose inadvertent flattening or ignoring the index stride.
    size = page_size * 352
    storage = torch.full((3, size + 48), 255, device="cuda", dtype=torch.uint8)
    kv = storage[:, 16 : size + 16].view(3, page_size, 352)
    kv[..., :256] = 0x22
    kv[..., 256:320] = 0
    for page, bits in enumerate((0x38, 0x40, 0x48)):  # 1, 2, 4 in E4M3
        kv[page, :, 320:] = bits
        kv[page, :, 256] = bits
    indices = torch.zeros((2, 2067), device="cuda", dtype=torch.int32)[:, 7:2055]
    indices.fill_(-1)
    indices[0, 0] = 0
    indices[0, 129] = 3 * page_size - 1
    indices[1, 0] = page_size
    indices[1, 127] = page_size - 1
    indices[1, 128] = 2 * page_size
    indices[1, 2047] = page_size + 1
    inputs = _inputs("cuda")
    inputs["q"][..., 512] = 1
    inputs["pv_dtype"] = pv_dtype
    inputs["num_splits"] = num_splits
    inputs["kv_cache"] = kv.contiguous().view(-1, 352)
    inputs["indices"] = indices.contiguous()
    expected, expected_lse = decode(**inputs)
    if layout == "nhd":
        kv = kv.unsqueeze(2)
    elif layout == "hnd":
        kv = kv.unsqueeze(1)
    inputs["kv_cache"] = kv
    inputs["indices"] = indices
    out, lse = decode(**inputs)
    assert torch.equal(out, expected)
    assert torch.equal(lse, expected_lse)


@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("pv_dtype", ["fp8", "nvfp4"])
def test_one_key_rounding_and_empty_row(q_dtype, pv_dtype):
    inputs = _inputs("cuda")
    q, cache, idx = inputs["q"], inputs["kv_cache"], inputs["indices"]
    # With scale 1 the seven E2M1 midpoints round to 0, 1, 1, 2, 2, 4, 4.
    q[0, :, :8] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6], device="cuda")
    q[0, :, 512] = 0.5
    q[0, 1::2].neg_()
    cache[1, :256] = 0x22  # E2M1 ones
    cache[1, 256] = 0xC0  # E4M3 -2
    cache[1, 320:] = 0x38  # E4M3 unit scales
    idx[0, 129] = 1
    idx[0, 130:] = 0
    # Include a nonzero, aligned storage offset in the two query dtypes.
    inputs["q"] = torch.empty(3, 12, 576, dtype=q_dtype, device="cuda")[1:]
    inputs["q"].copy_(q)
    out, lse = decode(**inputs, sm_scale=1 / 32, num_splits=16, pv_dtype=pv_dtype)
    # P=448 and V=1 are exact in FP8. In NVFP4, P=1536 is exactly 6*256,
    # while the E4M3 scale of V rounds from 1/6 to 0.171875.
    # The two outputs differ even after BF16 rounding, detecting a fallback.
    value = 1.0 if pv_dtype == "fp8" else 6 * 0.171875
    assert torch.equal(out[0], torch.full_like(out[0], value))
    assert torch.count_nonzero(out[1]) == 0
    # One unmasked row gives LSE = QK * scale. The RoPE term contributes -1.
    expected = torch.full_like(lse[0], (20 - 1) / 32)
    expected[1::2].neg_()
    torch.testing.assert_close(lse[0], expected, rtol=0, atol=1e-6)
    assert torch.isneginf(lse[1]).all()


@pytest.mark.parametrize("heads", [12, 16, 96])
@pytest.mark.parametrize("splits", [1, 2])
def test_one_dirty_head_per_row(heads, splits):
    # Each row raises exactly one head's maximum. Cycle through the whole
    # mask, including the last head of every correction group. The first
    # and last live tiles have opposite values and equal cardinality.
    q = torch.zeros(heads, heads, 576, device="cuda", dtype=torch.bfloat16)
    q[:, :, 512].fill_diagonal_(1)
    cache = torch.zeros(2, 368, dtype=torch.uint8, device="cuda")[:, :352]
    cache[0, :256] = 0x22
    cache[1, :256] = 0xAA
    cache[:, 320:] = 0x38
    cache[1, 256] = 0x40  # E4M3 2.0
    indices = torch.full((heads, 2048), -1, dtype=torch.int32, device="cuda")
    indices[:, :128] = 0
    indices[:, 896:1024] = 1
    out, lse = decode(
        q, cache[:, None], indices, sm_scale=1, num_splits=splits, return_lse=True
    )
    diagonal = torch.eye(heads, device="cuda")
    expected = -diagonal.tanh()
    torch.testing.assert_close(
        out, expected.bfloat16()[..., None].expand_as(out), rtol=0, atol=0
    )
    scores = 2 * diagonal
    ref = (
        torch.logaddexp(scores, torch.zeros_like(scores)) + scores.new_tensor(128).log()
    )
    torch.testing.assert_close(lse, ref, rtol=0, atol=1e-5)


@pytest.mark.parametrize("heads", [12, 16, 96])
@pytest.mark.parametrize("splits", [1, 2, 4, 8])
def test_fp8_pv_slice_reuse(heads, splits):
    """Each 128-channel slice and each 128-key tile has a distinct value."""
    # Keep enough token/split pairs to exercise the full 96-head CTA.
    tokens = 80 // splits
    q = torch.zeros(tokens, heads, 576, device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros(16, 352, device="cuda", dtype=torch.uint8)
    cache[:, :256] = 0x22
    # Every scale is exactly representable. P is constant for zero Q.
    tiles = torch.arange(16, device="cuda")
    values = ((tiles[:, None] + torch.arange(4, device="cuda")) % 8 + 1).float()
    scales = values.repeat_interleave(2, 1).repeat(1, 4)
    cache[:, 320:] = scales.to(torch.float8_e4m3fn).view(torch.uint8)
    indices = tiles.int().repeat_interleave(128).repeat(tokens, 1)
    # Make the first, middle and last block empty on different rows. Leave
    # one live key in the last tile to check that stale P cannot leak in.
    indices[1::3, :128] = -1
    indices[2::3, 768:896] = -1
    lengths = torch.full((tokens,), 2048, device="cuda", dtype=torch.int32)
    lengths[::3] = 1920
    lengths[1::3] = 1921
    valid = (indices >= 0) & (torch.arange(2048, device="cuda") < lengths[:, None])
    counts = valid.view(tokens, 16, 128).sum(-1).float()
    total = counts.sum(-1)
    expected = (counts[:, :, None] * values).sum(1) / total[:, None]
    out, lse = decode(q, cache, indices, lengths, num_splits=splits, return_lse=True)
    ref = expected.repeat_interleave(128, 1)[:, None].expand_as(out)
    assert (out.float() - ref).norm() <= 0.005 * ref.norm()
    torch.testing.assert_close(
        lse, total.log()[:, None].expand_as(lse), atol=3e-5, rtol=0
    )


@pytest.mark.parametrize("heads", [12, 16, 96])
@pytest.mark.parametrize(
    "tokens,rows,splits",
    [
        (148, 0, 1),
        (149, 1, 16),
        (192, 44, 3),
        (222, 74, 2),
        (223, 0, 1),
        (296, 0, 1),
        (320, 24, 6),
        (512, 68, 2),
    ],
)
def test_partial_wave_workspace(tokens, rows, splits, heads):
    assert workspace_size(tokens, heads) == rows * heads * splits * 1032
    assert workspace_size(tokens, heads, 1) == 0
    assert workspace_size(tokens, heads, 2) == tokens * heads * 2 * 1032


@pytest.mark.parametrize("heads", [64, 128])
def test_tiled_head_workspace_keeps_uniform_launch(heads):
    assert workspace_size(192, heads) == 0


@pytest.mark.parametrize("pv_dtype", ["nvfp4", "fp8"])
@pytest.mark.parametrize(
    "tokens,heads,tail_splits",
    [
        (149, 12, 16),
        (192, 96, 3),
        (197, 96, 3),
        (198, 96, 2),
        (222, 12, 2),
        (222, 16, 2),
        (223, 12, 1),
        (320, 16, 6),
        (512, 12, 2),
        (512, 96, 2),
    ],
)
def test_partial_wave_graph(tokens, heads, tail_splits, pv_dtype):
    """Captured automatic scheduling matches two explicit launches after replay."""
    gen = torch.Generator(device="cuda").manual_seed(731)
    opts = dict(device="cuda", generator=gen)
    q = torch.randn(tokens, heads, 576, **opts).to(torch.float8_e4m3fn)
    kv = torch.randint(1, 52, (128, 65, 352), dtype=torch.uint8, **opts)[:, :64]
    idx = torch.randint(0, 8192, (tokens, 2051), dtype=torch.int32, **opts)[:, :2048]
    lengths = torch.randint(129, 2049, (tokens,), dtype=torch.int32, **opts)
    prefix = tokens - tokens % 148
    lengths[prefix - 1] = 0
    lengths[prefix] = 2048
    idx[prefix, :128] = -1
    y = torch.empty(tokens, heads, 512, dtype=torch.bfloat16, device="cuda")
    lse = torch.empty(tokens, heads, device="cuda")
    work = torch.empty(workspace_size(tokens, heads), dtype=torch.uint8, device="cuda")

    def run():
        return decode(
            q,
            kv,
            idx,
            lengths,
            out=y,
            lse=lse,
            return_lse=True,
            pv_dtype=pv_dtype,
            workspace=work,
        )

    if work.numel():
        with pytest.raises(ValueError, match="workspace"):
            decode(q, kv, idx, lengths, pv_dtype=pv_dtype, workspace=work[:-1])
    actual, stats = run()
    assert actual is y and stats is lse
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(2):
        y.fill_(torch.nan)
        lse.fill_(torch.nan)
        graph.replay()
        for rows, n in [(slice(None, prefix), 1), (slice(prefix, None), tail_splits)]:
            ref, ref_lse = decode(
                q[rows],
                kv,
                idx[rows],
                lengths[rows],
                return_lse=True,
                pv_dtype=pv_dtype,
                num_splits=n,
            )
            assert torch.equal(y[rows], ref)
            assert torch.equal(lse[rows], ref_lse)
        lengths.copy_(lengths.roll(1))
        idx.copy_(idx.roll(17, 1))
    # Exercise the nullable length and LSE arguments on both groups of rows.
    result = decode(q, kv, idx, pv_dtype=pv_dtype)
    assert result.shape == y.shape and result.isfinite().all()
    for rows, n in [(slice(None, prefix), 1), (slice(prefix, None), tail_splits)]:
        ref = decode(q[rows], kv, idx[rows], pv_dtype=pv_dtype, num_splits=n)
        assert torch.equal(result[rows], ref)


@pytest.mark.parametrize("heads", [12, 96])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_two_way_tail_flat_kv(heads, dtype):
    """Cover the flat kernel and guard the exact tail-only workspace."""
    tokens, prefix = 346, 296
    opts = dict(
        device="cuda", generator=torch.Generator(device="cuda").manual_seed(236)
    )
    q = torch.randn(tokens, 1, heads, 576, **opts).to(dtype)
    kv = torch.randint(1, 52, (4096, 352), dtype=torch.uint8, **opts)
    idx = torch.randint(0, 4096, (tokens, 2048), dtype=torch.int32, **opts)
    idx[prefix - 1 : prefix + 1] = -1
    size = workspace_size(tokens, heads)
    assert size == (tokens - prefix) * 2 * heads * 1032
    buf = torch.full((size + 32,), 173, device="cuda", dtype=torch.uint8)
    out, lse = decode(
        q, kv, idx, pv_dtype="nvfp4", workspace=buf[16:-16], return_lse=True
    )
    assert (buf[:16] == 173).all() and (buf[-16:] == 173).all()
    for rows, n in [(slice(None, prefix), 1), (slice(prefix, None), 2)]:
        ref, stats = decode(
            q[rows], kv, idx[rows], pv_dtype="nvfp4", num_splits=n, return_lse=True
        )
        assert torch.equal(out[rows], ref)
        assert torch.equal(lse[rows], stats)
