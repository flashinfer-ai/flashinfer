# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 by FlashInfer team.
"""Accuracy and public-contract checks for native Prims-TS sparse MLA.

The test-only preparer adapts vLLM's page-stride mapping and stable compaction
(0aee727ff6131a1b647941186ceef8f4777bdac2); native Q/KV are never repacked.
"""

import dataclasses
import functools
from unittest.mock import patch
import weakref

import pytest
import torch

from flashinfer.attention.prims_ts.variants import mla_decode as mla_decode_module
import flashinfer.attention.prims_ts.variants.mla_decode.launch as mla_launch
import flashinfer.attention.prims_ts.variants.mla_decode.sparse_plan as mla_sparse
from flashinfer.attention.prims_ts.variants.mla_decode.kernel import (
    sparse_selection as sparse_policy,
)

pytest.importorskip("cutlass", minversion="4.7.0")
try:
    import triton
    import triton.language as tl
except ImportError:  # only the page-slot preparer below needs Triton
    triton = None
from flashinfer.attention.prims_ts import (
    BatchSparseMLADecodePagedTSWrapper,
    MLAAttentionTuning,
    batch_sparse_mla_decode_with_paged_kv_cache,
    get_prims_ts_sparse_mla_decode_workspace_size,
)
from flashinfer.cute_dsl.utils import is_cute_dsl_arch_supported
from flashinfer.utils import get_compute_capability

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3), (10, 7))
    or not is_cute_dsl_arch_supported(*get_compute_capability(torch.device("cuda"))),
    reason="Requires SM100/SM103/SM107 and a CuTe DSL that can target it",
)


# Reference: FP64 math, explicit masks, and an unchanged FP8 rounding bound.
_MLA_MODULES = (mla_decode_module, mla_launch, mla_sparse)


def _patch_mla(monkeypatch, name, value):
    """Patch a helper in every split module that looks it up."""
    patched = False
    for module in _MLA_MODULES:
        if hasattr(module, name):
            monkeypatch.setattr(module, name, value)
            patched = True
    assert patched, name


def _reference(
    query,
    kv_cache,
    extra_kv_cache,
    indices,
    extra_indices=None,
    *,
    lengths=None,
    extra_lengths=None,
    q_scale=1.0,
    kv_scale=1.0,
    output_scale=1.0,
    attention_sinks=None,
    softmax_scale=512**-0.5,
    p_scale=448.0,
):
    """Compute sparse attention and an FP8 probability-rounding bound with an FP64 oracle."""
    rows, heads = query.numel() // (query.shape[-2] * query.shape[-1]), query.shape[-2]
    q = query.reshape(rows, heads, query.shape[-1])
    output = torch.empty((rows, heads, 512), device=query.device, dtype=torch.float64)
    lse = torch.empty((rows, heads), device=query.device, dtype=torch.float64)
    bound = torch.empty_like(output)
    for start in range(0, rows, 32):
        end = min(start + 32, rows)
        values, masks = [], []
        for cache, ids, lens in (
            (kv_cache, indices, lengths),
            (extra_kv_cache, extra_indices, extra_lengths),
        ):
            if cache is None:
                continue
            ids = ids.reshape(rows, -1)[start:end]
            valid = ids >= 0
            if lens is not None:
                valid &= (
                    torch.arange(ids.shape[-1], device=query.device)[None, :]
                    < lens.reshape(-1)[start:end, None]
                )
            safe = ids.masked_fill(~valid, 0).long()
            value = (
                cache[safe // cache.shape[1], safe % cache.shape[1]].double() * kv_scale
            )
            values.append(value.masked_fill(~valid[..., None], 0))
            masks.append(valid)
        kv, valid = torch.cat(values, dim=1), torch.cat(masks, dim=1)
        empty = ~valid.any(-1)
        logits = (
            torch.bmm(q[start:end].double() * q_scale, kv.transpose(1, 2))
            * softmax_scale
        )
        logits.masked_fill_(~valid[:, None, :], -torch.inf)
        row_lse = logits.logsumexp(-1)
        normalizer = (
            row_lse
            if attention_sinks is None
            else torch.logaddexp(row_lse, attention_sinks.double()[None, :])
        )
        normalizer = normalizer.masked_fill(empty[:, None], 0)
        weights = (logits - normalizer[..., None]).exp()
        output[start:end] = torch.bmm(weights, kv[..., :512]) * output_scale
        lse[start:end] = row_lse
        absolute = kv[..., :512].abs()
        sensitivity = torch.bmm(weights, absolute)
        underflow = (logits.amax(-1) - normalizer).exp()[..., None] * absolute.sum(1)[
            :, None, :
        ]
        bound[start:end] = (
            output_scale
            * (
                (2**-4 + 3 * 2**-8 + 1e-5) * sensitivity
                + (2**-10 / p_scale) * underflow
            )
            + 1e-6
        ).masked_fill(empty[:, None, None], 0)
    return (
        output.reshape(*query.shape[:-1], 512),
        lse.reshape(query.shape[:-1]),
        bound.reshape(*query.shape[:-1], 512),
    )


# Preparation: convert physical page slots into compact storage-row lists.
if triton is not None:

    @triton.jit
    def _map_indices(
        indices,
        lengths,
        out,
        counts,
        STRIDE: tl.constexpr,
        K: tl.constexpr,
        PAGE: tl.constexpr,
        PAGE_ROWS: tl.constexpr,
        HAS_LENGTH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK)
        length = tl.load(lengths + row) if HAS_LENGTH else K
        token = tl.load(indices + row * STRIDE + col, col < K, -1)
        valid = (col < K) & (col < length) & (token >= 0)
        destination = tl.cumsum(valid.to(tl.int32)) - valid.to(tl.int32)
        storage_row = token // PAGE * PAGE_ROWS + token % PAGE
        tl.store(out + row * K + destination, storage_row, valid)
        count = tl.sum(valid.to(tl.int32))
        tl.store(counts + row, count)
        tl.store(out + row * K + col, -1, (col >= count) & (col < K))


def map_sparse_indices(
    indices, lengths, *, page_size, page_stride_rows, out=None, counts=None
):
    if triton is None:
        pytest.skip("the page-slot preparer requires Triton")
    rows, width = indices.shape
    if out is None:
        out = torch.empty_like(indices, memory_format=torch.contiguous_format)
    if counts is None:
        counts = torch.empty(rows, device=indices.device, dtype=torch.int32)
    if rows:
        _map_indices[(rows,)](
            indices,
            lengths,
            out,
            counts,
            indices.stride(0),
            width,
            page_size,
            page_stride_rows,
            lengths is not None,
            triton.next_power_of_2(width),
            num_warps=4,
        )
    return out, counts


def prepare_sparse_mla_indices(
    wrapper,
    query,
    kv_cache,
    indices,
    lengths=None,
    *,
    extra_kv_cache=None,
    extra_indices=None,
    extra_lengths=None,
    out=None,
):
    """Test adapter mapping/compacting each source into storage-row indices.

    Inputs are physical page-slot indices, as in the original model fixtures.
    All allocations/preparation belong outside measured attention. Supplying
    out reuses addresses and supports preparation in graph-lifetime tests.
    Scales and attention_sinks are passed directly to run(); this adapter does not copy them.
    """
    state = wrapper.state
    if state is None:
        raise ValueError("a prepared attention plan is required")
    rows = query.numel() // (state["num_qo_heads"] * query.shape[-1])
    ks, kc = state["max_topk"], state["max_extra_topk"]
    device = query.device

    def empty(shape, dtype=torch.int32):
        return torch.empty(shape, device=device, dtype=dtype)

    if out is None:
        out = dict(
            indices=empty((rows, ks)),
            lengths=empty((rows,)),
            extra_indices=empty((rows, kc)) if kc else None,
            extra_lengths=empty((rows,)) if kc else None,
        )

    def map_pool(cache, idx, lens, width, dst, count):
        """Map logical rows using this pool's actual record stride, including scales."""
        axis = 2 if cache.ndim == 4 and state["kv_layout"] == "HND" else 1
        page = cache.shape[axis]
        map_sparse_indices(
            idx.view(rows, width),
            None if lens is None else lens.view(rows),
            page_size=page,
            page_stride_rows=cache.stride(0) // cache.stride(axis),
            out=dst,
            counts=count,
        )

    map_pool(kv_cache, indices, lengths, ks, out["indices"], out["lengths"])
    if kc:
        if extra_kv_cache is None or extra_indices is None:
            raise ValueError("the extra pool and indices are required")
        map_pool(
            extra_kv_cache,
            extra_indices,
            extra_lengths,
            kc,
            out["extra_indices"],
            out["extra_lengths"],
        )
    return out


def _inverse_output_rope(values, positions, cos_sin):
    result = values.reshape(positions.numel(), values.shape[-2], 512).clone()
    table = cos_sin[positions.reshape(-1)].to(result.dtype)
    c, s = table[:, None, :32], table[:, None, 32:]
    x, y = result[..., 448::2].clone(), result[..., 449::2].clone()
    result[..., 448::2] = x * c + y * s
    result[..., 449::2] = y * c - x * s
    return result


def _dequant_output(output, scales, block_size):
    if scales.dtype == torch.int32:
        exponent = torch.stack([(scales >> i) & 255 for i in (0, 8, 16, 24)], -1)
        scales = torch.exp2(exponent.flatten(-2).float() - 127)
    values = (
        output.float().unflatten(-1, (-1, block_size)) * scales[..., None]
    ).flatten(-2)
    return values, scales


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "batch,queries,heads,topk,block,fmt,packed",
    [
        (64, 1, 128, 513, 32, "ue8m0", False),
        (64, 1, 128, 513, 128, "fp32", False),
        (128, 1, 8, 513, 32, "fp32", False),
        (128, 1, 16, 513, 128, "ue8m0", False),
        (32, 1, 32, 513, 32, "ue8m0", False),
        (32, 1, 32, 513, 128, "fp32", False),
        # H64 on the padded 2CTA tile: heads 64..127 are inactive rows of the
        # fused-output epilogue (FP8 Q).
        (32, 1, 64, 513, 128, "fp32", False),
        (1, 1, 16, 513, 128, "ue8m0", False),
        (1, 1, 8, 8193, 32, "fp32", False),
        (2, 2, 24, 513, 32, "ue8m0", True),
        (1, 3, 64, 129, 128, "ue8m0", False),
        (1, 1, 128, 2049, 128, "fp32", False),
        # Capacity 1152 at one and eight rows (the M64 split grid).
        (1, 1, 128, 1024, 128, "fp32", False),
        (8, 1, 128, 1024, 32, "ue8m0", False),
        # T == G and T != G, T > 1: token-major and group-major differ here.
        (16, 1, 128, 513, 128, "ue8m0", False),
        (5, 1, 128, 513, 32, "fp32", False),
        (5, 1, 16, 513, 128, "ue8m0", False),
        # Short lists (capacity 256), fused output: 80-row plans keep the
        # staged output tile; 1025-row plans store from registers on SM103/SM107
        # (token-flattened ones on SM107 only).
        (80, 1, 128, 64, 128, "fp32", False),
        (80, 1, 128, 64, 32, "ue8m0", False),
        (1, 1025, 128, 64, 128, "fp32", False),
        (1, 1025, 128, 64, 32, "ue8m0", False),
        (1025, 1, 128, 64, 128, "fp32", False),
        (1, 161, 64, 513, 32, "ue8m0", False),
        # Packed multiwave queries reuse the quantized output's shared stages.
        (2, 81, 128, 513, 32, "fp32", True),
    ],
)
def test_rope_quant_graph(
    dtype,
    batch,
    queries,
    heads,
    topk,
    block,
    fmt,
    packed,
    groups=None,
    output_padding=0,
    cache_format="native",
    extra_topk=128,
):
    """Exercise final stores and reductions through public automatic dispatch."""
    torch.manual_seed(317)
    rows = batch * queries - int(packed)
    shape = (rows, heads, 512) if packed else (batch, queries, heads, 512)
    q = (torch.randn(shape, device="cuda") * 0.5).to(dtype)
    kv = (torch.randn(1024, 1, 512, device="cuda") * 0.5).to(dtype)
    extra = (torch.randn(256, 1, 512, device="cuda") * 0.5).to(dtype)
    kv_reference, extra_reference = kv, extra
    primary_tensor_scale = None
    if cache_format != "native":
        assert dtype == torch.float8_e4m3fn
        kv, kv_reference = (
            make_tensor_fp8_cache(1024, 1)
            if cache_format == "fp8"
            else make_nvfp4_cache(1024, 1)
        )
        extra, extra_reference = make_nvfp4_cache(256, 1)
        if cache_format == "fp8":
            primary_tensor_scale = 0.25
    # Duplicates are intentional: output fusion must preserve sparse semantics.
    indices = torch.randint(1024, (rows, topk), device="cuda", dtype=torch.int32)
    extra_indices = torch.randint(
        256, (rows, extra_topk), device="cuda", dtype=torch.int32
    )
    lengths = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    extra_lengths = torch.full((rows,), extra_topk, device="cuda", dtype=torch.int32)
    if rows > 1:
        lengths[0], extra_lengths[0] = 0, 0
        lengths[-1] = min(topk, 17)
    attention_sinks = torch.linspace(-3, 4, heads, device="cuda")
    attention_sinks[0] = torch.inf
    descales = dict(
        kv_scale=0.5 if dtype == torch.float8_e4m3fn else 1.0,
        output_scale=0.75,
    )
    # Positions past the run's last token must never be read: an out-of-range
    # sentinel follows the live positions, so such a read (for example an
    # off-by-one in the row mapping) faults instead of passing silently.
    position_storage = torch.full(
        (rows + 1,), 1 << 30, device="cuda", dtype=torch.int32
    )
    positions = position_storage[:rows].view(shape[:-2])
    positions.copy_(
        (torch.arange(rows, device="cuda", dtype=torch.int32) * 3 + 19).view(shape[:-2])
    )
    theta = torch.randn(rows * 3 + 64, 32, device="cuda")
    # Vectorized RoPE loads must honor the public 16-byte alignment contract.
    storage = torch.empty(theta.numel() * 2 + 4, device="cuda")
    cos_sin = storage[4:].view(-1, 64)
    cos_sin.copy_(torch.cat((theta.cos(), theta.sin()), -1))
    groups = max(1, heads // 8) if groups is None else groups
    wrapper = BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(
        "cuda",
        batch,
        heads,
        max_topk=topk,
        max_extra_topk=extra_topk,
        kv_cache_format=cache_format,
        extra_kv_cache_format="nvfp4" if cache_format != "native" else None,
        max_q_len=queries,
        packed_query=packed,
        q_dtype=dtype,
        use_attention_sinks=True,
        return_lse=True,
        output_quant_block_size=block,
        out_scale_format=fmt,
        num_output_groups=groups,
    )
    metadata = prepare_sparse_mla_indices(
        wrapper,
        q,
        kv,
        indices,
        lengths,
        extra_kv_cache=extra,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
    )
    indptr = (
        torch.tensor([0, queries, rows], device="cuda", dtype=torch.int32)
        if packed
        else None
    )
    kwargs = dict(
        qo_indptr=indptr,
        attention_sinks=attention_sinks,
        token_positions=positions,
        cos_sin_cache=cos_sin,
        softmax_scale=512**-0.5 * descales["kv_scale"],
        output_scale=descales["output_scale"] * descales["kv_scale"],
    )
    if primary_tensor_scale is not None:
        kwargs["kv_cache_scale"] = primary_tensor_scale
    output, scales, lse = wrapper.run(q, kv, **metadata, extra_kv_cache=extra, **kwargs)
    channels = heads // groups * 512
    assert output.shape == (rows, groups, channels)
    assert output.dtype == torch.float8_e4m3fn
    # Physical storage is group-major [G, T, C]; the public view is token-major.
    assert output.stride() == (channels, rows * channels, 1)
    assert output.transpose(0, 1).is_contiguous()
    padded = (rows + 3) // 4 * 4
    columns = heads // groups * 512 // block // (4 if fmt == "ue8m0" else 1)
    assert scales.shape == (rows, groups, columns)
    assert scales.stride() == (1, columns * padded, padded)
    # Graph replay also exercises caller-owned output aligned to 16, not 32.
    output_storage = torch.empty(
        groups * (rows + output_padding) * channels + 16,
        device=output.device,
        dtype=output.dtype,
    )
    output_backing = (
        output_storage[16:]
        .view(groups, rows + output_padding, channels)
        .transpose(0, 1)
    )
    output_backing.view(torch.uint8).fill_(123)
    output = output_backing[:rows]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(
            q,
            kv,
            **metadata,
            extra_kv_cache=extra,
            out=output,
            out_scale=scales,
            lse=lse,
            validate=False,
            **kwargs,
        )
    # Query positions are graph-live, including packed/chunked query batches.
    positions.add_(7)
    if primary_tensor_scale is not None:
        kv_reference = kv_reference.float() * primary_tensor_scale
    graph.replay()
    if output_padding:
        assert torch.all(output_backing[rows:].view(torch.uint8) == 123)
    ref, ref_lse, bound = _reference(
        q,
        kv_reference,
        extra_reference,
        indices,
        extra_indices,
        lengths=lengths,
        extra_lengths=extra_lengths,
        attention_sinks=attention_sinks,
        **descales,
    )
    ref = _inverse_output_rope(ref, positions, cos_sin)
    # Rotate the componentwise attention error bound using absolute coefficients.
    bound = bound.reshape(rows, heads, 512)
    c, s = (
        cos_sin[positions.flatten(), :32].abs()[:, None],
        cos_sin[positions.flatten(), 32:].abs()[:, None],
    )
    bx, by = bound[..., 448::2].clone(), bound[..., 449::2].clone()
    bound[..., 448::2] = bx * c + by * s
    bound[..., 449::2] = by * c + bx * s
    actual, dequant_scales = _dequant_output(output, scales, block)
    actual = actual.reshape(rows, heads, 512)
    # E4M3 RN adds at most 1/16 relative error plus half a subnormal step.
    rounding = dequant_scales.repeat_interleave(block, dim=-1).view_as(actual) / 1024
    allowed = bound + (ref.abs() + bound) / 16 + rounding + 1e-6
    assert torch.all((actual - ref).abs() <= allowed)
    assert (actual - ref).norm() / ref.norm().clamp_min(1e-20) < 0.06
    torch.testing.assert_close(lse.double(), ref_lse, atol=0.03, rtol=0.01)
    assert torch.count_nonzero(actual[:, 0]) == 0
    if rows > 1:
        assert torch.count_nonzero(actual[0]) == 0


@pytest.mark.parametrize(
    "batch,queries,topk,block,fmt,output_scale",
    [
        # 1025 rows at capacity 256 with 128-value blocks, FP32 and UE8M0
        # scales (the configuration the planner folds on SM107).
        (1, 1025, 64, 128, "fp32", 1.0),
        (1, 1025, 64, 128, "ue8m0", 1.0),
        # A huge output scale on an all-zero row overflows the folded
        # multiplier; the quantizer must fall back to the unfolded order.
        (1, 1025, 64, 128, "fp32", 1e37),
    ],
)
def test_rope_quant_fold_matches_unfolded(
    batch, queries, topk, block, fmt, output_scale, monkeypatch
):
    """Folding the row normalization into the quantizer keeps every block scale.

    The planner folds only on SM107; forcing both settings covers the folded
    epilogue on every SM10x device. UE8M0 scales are powers of two, so the
    folded data is bitwise equal; FP32 scales may move a byte by one code.
    """
    tune = mla_sparse.tune_native_fp8_2cta_schedule
    torch.manual_seed(511)
    heads, extra_topk = 128, 128
    rows = batch * queries
    q = (torch.randn(batch, queries, heads, 512, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    kv = (torch.randn(1024, 1, 512, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    extra = (torch.randn(256, 1, 512, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    indices = torch.randint(1024, (rows, topk), device="cuda", dtype=torch.int32)
    extra_indices = torch.randint(
        256, (rows, extra_topk), device="cuda", dtype=torch.int32
    )
    lengths = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    extra_lengths = torch.full((rows,), extra_topk, device="cuda", dtype=torch.int32)
    lengths[0], extra_lengths[0] = 0, 0
    # Row 1 attends to one all-zero KV row only: its output is exactly zero.
    kv[0].zero_()
    indices[1, 0], lengths[1], extra_lengths[1] = 0, 1, 0
    positions = (torch.arange(rows, device="cuda", dtype=torch.int32) * 3 + 19).view(
        batch, queries
    )
    theta = torch.randn(rows * 3 + 64, 32, device="cuda")
    cos_sin = torch.cat((theta.cos(), theta.sin()), -1).contiguous()

    forced_plans = []

    def run(fold):
        def forced(profile, **kwargs):
            tuned = tune(profile, **kwargs)
            if (
                tuned.family == "2cta"
                and tuned.split_kv == 1
                and kwargs["fused_output_quant"]
                and kwargs["q_is_fp8"]
            ):
                tuned = dataclasses.replace(tuned, fold_output_norm=fold)
                forced_plans.append(fold)
            return tuned

        monkeypatch.setattr(mla_sparse, "tune_native_fp8_2cta_schedule", forced)
        wrapper = BatchSparseMLADecodePagedTSWrapper()
        wrapper.plan(
            "cuda",
            batch,
            heads,
            max_topk=topk,
            max_extra_topk=extra_topk,
            max_q_len=queries,
            q_dtype=torch.float8_e4m3fn,
            output_quant_block_size=block,
            out_scale_format=fmt,
            num_output_groups=heads // 8,
        )
        metadata = prepare_sparse_mla_indices(
            wrapper,
            q,
            kv,
            indices,
            lengths,
            extra_kv_cache=extra,
            extra_indices=extra_indices,
            extra_lengths=extra_lengths,
        )
        output, scales = wrapper.run(
            q,
            kv,
            **metadata,
            extra_kv_cache=extra,
            token_positions=positions,
            cos_sin_cache=cos_sin,
            softmax_scale=512**-0.5,
            output_scale=output_scale,
        )[:2]
        # Premise of the comparison: the forced setting reached the kernel.
        kernel = wrapper.state["compile_spec"].kernel
        assert kernel.make_config().fold_output_norm is fold
        return output.clone(), scales.clone()

    ref_output, ref_scales = run(False)
    output, scales = run(True)
    # The empty row and the all-zero row stay exactly zero (no NaN from
    # 0 * inf).
    for result in (ref_output, output):
        assert not torch.any(result[:2].view(torch.uint8) & 0x7F)
    # Both runs planned the H128 2CTA fused-output kernel, so the flag applied.
    assert False in forced_plans and True in forced_plans
    # The public scale view is strided; compare the stored values bitwise.
    assert torch.equal(
        scales.contiguous().view(torch.uint8), ref_scales.contiguous().view(torch.uint8)
    )
    codes = output.view(torch.uint8).to(torch.int16)
    ref_codes = ref_output.view(torch.uint8).to(torch.int16)
    if fmt == "ue8m0":
        assert torch.equal(codes, ref_codes)
    else:
        # Same sign; at most one E4M3 code apart (sign-magnitude encoding).
        assert torch.equal(codes >> 7, ref_codes >> 7)
        assert int(((codes & 127) - (ref_codes & 127)).abs().max()) <= 1
        assert float((codes != ref_codes).float().mean()) < 1e-4


def _plan_with_deferred_compilation(wrapper, *args, **kwargs):
    cache_info = mla_decode_module.get_compiled_mla_decode.cache_info()
    wrapper.plan(*args, **kwargs, compile=False)
    spec = wrapper.state["compile_spec"]
    assert wrapper.state["compiled"] is None
    assert mla_decode_module.get_compiled_mla_decode.cache_info() == cache_info
    with pytest.raises(RuntimeError, match=r"plan\(compile=True\)"):
        wrapper.run(None, None, None, None, validate=False)
    wrapper.plan(*args, **kwargs)
    compiled = wrapper.state["compiled"]
    assert compiled is not None and wrapper.state["compile_spec"] == spec
    wrapper.plan(*args, **kwargs, compile=False)
    assert wrapper.state["compiled"] is None
    wrapper.plan(*args, **kwargs)
    assert wrapper.state["compiled"] is compiled


@pytest.mark.parametrize("block", [32, 128])
@pytest.mark.parametrize("fmt", ["fp32", "ue8m0"])
def test_rope_quant_scales_and_contract(block, fmt):
    """One selected KV makes output/scale arithmetic independently checkable."""
    q = torch.zeros((1, 1, 8, 512), device="cuda", dtype=torch.bfloat16)
    kv = torch.linspace(-1, 1, 512, device="cuda").to(torch.bfloat16).view(1, 1, 512)
    kv[..., :32] = 0
    kv[..., 32:64] = 1e-8
    indices = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    positions = torch.ones((1, 1), device="cuda", dtype=torch.int32)
    cos_sin = torch.tensor(
        # Exact quarter-turn: isolate scale/packing checks from FMA rounding
        # at FP8 ties. The graph test above covers arbitrary angles.
        [[1.0] * 32 + [0.0] * 32, [0.0] * 32 + [1.0] * 32],
        device="cuda",
    )
    wrapper = BatchSparseMLADecodePagedTSWrapper()
    _plan_with_deferred_compilation(
        wrapper,
        "cuda",
        1,
        8,
        max_topk=1,
        output_quant_block_size=block,
        out_scale_format=fmt,
        num_output_groups=2,
    )
    metadata = prepare_sparse_mla_indices(wrapper, q, kv, indices)
    output, scales = wrapper.run(
        q, kv, **metadata, token_positions=positions, cos_sin_cache=cos_sin
    )
    reference = _inverse_output_rope(kv.expand(1, 8, 512).float(), positions, cos_sin)
    grouped = reference.reshape(1, 2, 2048).unflatten(-1, (-1, block))
    expected_scales = grouped.abs().amax(-1).clamp_min(1e-4) / 448
    if fmt == "ue8m0":
        expected_scales = expected_scales.log2().ceil().exp2()
    expected = (grouped / expected_scales[..., None]).to(torch.float8_e4m3fn).float()
    expected = (expected * expected_scales[..., None]).flatten(-2)
    actual, actual_scales = _dequant_output(output, scales, block)
    torch.testing.assert_close(actual_scales, expected_scales, atol=0, rtol=2e-6)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
    if block == 32 and fmt == "ue8m0":
        eager_out, eager_scales = batch_sparse_mla_decode_with_paged_kv_cache(
            q,
            kv,
            **metadata,
            output_quant_block_size=block,
            out_scale_format=fmt,
            num_output_groups=2,
            token_positions=positions,
            cos_sin_cache=cos_sin,
        )
        torch.testing.assert_close(eager_out.float(), output.float(), atol=0, rtol=0)
        torch.testing.assert_close(eager_scales, scales, atol=0, rtol=0)
        misaligned = (
            torch.empty(output.numel() + 1, dtype=output.dtype, device="cuda")[1:]
            .view(2, 1, 2048)
            .transpose(0, 1)
        )
        with pytest.raises(ValueError, match="aligned"):
            wrapper.run(
                q,
                kv,
                **metadata,
                token_positions=positions,
                cos_sin_cache=cos_sin,
                out=misaligned,
            )
        scale_storage = torch.empty(
            scales.untyped_storage().nbytes() // 4 + 1,
            dtype=scales.dtype,
            device="cuda",
        )
        misaligned_scales = scale_storage.as_strided(scales.shape, scales.stride(), 1)
        with pytest.raises(ValueError, match="out_scale"):
            wrapper.run(
                q,
                kv,
                **metadata,
                token_positions=positions,
                cos_sin_cache=cos_sin,
                out_scale=misaligned_scales,
            )
    with pytest.raises(ValueError, match="token_positions"):
        wrapper.run(
            q, kv, **metadata, token_positions=positions + 2, cos_sin_cache=cos_sin
        )
    with pytest.raises(ValueError, match="out_scale"):
        wrapper.run(
            q,
            kv,
            **metadata,
            token_positions=positions,
            cos_sin_cache=cos_sin,
            out_scale=scales.contiguous(),
        )

    # A packed zero-token batch needs valid empty views, but no device launch.
    wrapper.plan(
        "cuda",
        1,
        8,
        max_topk=1,
        packed_query=True,
        output_quant_block_size=block,
        out_scale_format=fmt,
        num_output_groups=2,
    )
    empty_q = q.view(1, 8, 512)[:0]
    empty_metadata = prepare_sparse_mla_indices(wrapper, empty_q, kv, indices[:0])
    empty_out, empty_scales = wrapper.run(
        empty_q,
        kv,
        **empty_metadata,
        qo_indptr=torch.zeros(2, device="cuda", dtype=torch.int32),
        token_positions=positions.view(-1)[:0],
        cos_sin_cache=cos_sin,
    )
    assert empty_out.shape == (0, 2, 2048)
    assert empty_scales.shape == (0, 2, 2048 // block // (4 if fmt == "ue8m0" else 1))


@pytest.mark.parametrize("rows,groups", [(3, 2), (1, 2), (3, 1)])
def test_rope_quant_output_layout_contract(rows, groups):
    """Require physical [G,T,C] storage while ignoring singleton-axis strides."""
    heads = 8
    q = torch.zeros((rows, 1, heads, 512), device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(4, 1, 512, device="cuda").to(torch.bfloat16)
    indices = torch.zeros((rows, 1), device="cuda", dtype=torch.int32)
    positions = torch.ones((rows, 1), device="cuda", dtype=torch.int32)
    cos_sin = torch.zeros(4, 64, device="cuda")
    cos_sin[:, :32] = 1
    wrapper = BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(
        "cuda",
        rows,
        heads,
        max_topk=1,
        output_quant_block_size=128,
        out_scale_format="fp32",
        num_output_groups=groups,
    )
    metadata = prepare_sparse_mla_indices(wrapper, q, kv, indices)
    token_major = torch.empty(
        (rows, groups, heads // groups * 512), dtype=torch.float8_e4m3fn, device="cuda"
    )

    def run(out):
        return wrapper.run(
            q, kv, **metadata, token_positions=positions, cos_sin_cache=cos_sin, out=out
        )

    if rows > 1 and groups > 1:
        with pytest.raises(ValueError, match="group-major"):
            run(token_major)
    else:
        out, _ = run(token_major)
        assert out.data_ptr() == token_major.data_ptr()
    if rows == 1 and groups > 1:
        overlapping = token_major.as_strided(
            token_major.shape, (heads // groups * 512, 0, 1)
        )
        with pytest.raises(ValueError, match="group-major"):
            run(overlapping)
    group_major = token_major.view(groups, rows, -1).transpose(0, 1)
    out, _ = run(group_major)
    assert out.data_ptr() == group_major.data_ptr()


@pytest.mark.parametrize(
    "heads,groups,block,fmt",
    [(128, 1, 128, "fp32"), (128, 2, 32, "ue8m0"), (24, 8, 128, "fp32")],
)
def test_rope_quant_group_layout(heads, groups, block, fmt):
    """Cover partial/whole-group TMA boxes and non-power-of-two head groups."""
    rows = (
        torch.cuda.get_device_properties(0).multi_processor_count if heads == 128 else 3
    )
    test_rope_quant_graph(
        torch.float8_e4m3fn,
        rows,
        1,
        heads,
        513,
        block,
        fmt,
        False,
        groups=groups,
        output_padding=3,
    )


def test_rope_quant_plan_options():
    plan = dict(
        device="cuda", batch_size=1, num_qo_heads=8, max_topk=1, num_output_groups=2
    )
    for block, error in ((True, TypeError), (32.0, TypeError), (64, ValueError)):
        with pytest.raises(error, match="output_quant_block_size"):
            get_prims_ts_sparse_mla_decode_workspace_size(
                **plan, output_quant_block_size=block
            )
    with pytest.raises(ValueError, match="out_scale_format"):
        get_prims_ts_sparse_mla_decode_workspace_size(
            **plan, output_quant_block_size=32, out_scale_format="e4m3"
        )
    with pytest.raises(ValueError, match="num_output_groups"):
        get_prims_ts_sparse_mla_decode_workspace_size(
            **dict(plan, num_output_groups=3), output_quant_block_size=32
        )


# Accuracy and important public validation contracts.


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "batch,queries,heads,topk,extra,packed,prefix",
    [
        pytest.param(1, 3, 8, 129, True, False, False, id="small-head-tail"),
        pytest.param(2, 2, 24, 513, True, True, False, id="packed-partial-heads"),
        pytest.param(2, 2, 6, 65, True, True, False, id="odd-head-packed"),
        pytest.param(2, 3, 64, 129, False, False, False, id="single-source"),
        pytest.param(4, 1, 64, 513, True, False, True, id="wide-query"),
        pytest.param(64, 1, 128, 513, True, False, True, id="two-cta"),
        pytest.param(16, 1, 128, 2049, True, False, False, id="small-grid-wide-kv"),
        pytest.param(0, 1, 96, 513, True, False, True, id="partial-wide-heads"),
        pytest.param(0, 1, 8, 513, True, False, True, id="single-stream-short-kv"),
        pytest.param(0, 2, 8, 2049, True, False, True, id="small-head-long-kv-reuse"),
        pytest.param(1, 0, 64, 513, True, False, True, id="multiwave-prefill"),
        pytest.param(0, 4, 128, 2049, True, False, True, id="multiwave-decode"),
        pytest.param(0, 1, 128, 1025, True, False, True, id="two-cta-wave"),
        # Long decode lists with holes: softmax also reads the offset ring.
        pytest.param(
            0, 1, 128, 1025, True, False, False, id="two-cta-wave-holes-decode"
        ),
        # Mid-grid H64 rows on one padded 2CTA cluster per row.
        pytest.param(32, 1, 64, 513, True, False, True, id="h64-two-cta-mid"),
        pytest.param(16, 4, 64, 1025, True, False, False, id="h64-two-cta-mid-holes"),
        # Long-Q wave grids stage the BF16 output through SMEM/TMA stores.
        pytest.param(1, 0, 128, 1025, True, False, True, id="two-cta-wave-prefill"),
        pytest.param(1, 0, 128, 513, True, False, False, id="two-cta-wave-holes"),
        # Short lists (capacity 256 and 384) with enough rows for the H128 2CTA tile.
        pytest.param(0, 1, 128, 64, True, False, True, id="short-two-cta-decode"),
        pytest.param(1, 0, 128, 64, True, False, True, id="short-two-cta-prefill"),
        pytest.param(0, 1, 128, 256, True, False, True, id="short-two-cta-384"),
        # Short lists below one 2CTA wave: one 2CTA cluster per row.
        pytest.param(64, 1, 128, 64, True, False, True, id="short-two-cta-one-wave"),
        pytest.param(
            64, 1, 128, 256, True, False, True, id="short-two-cta-one-wave-384"
        ),
        pytest.param(1, 3, 8, 8193, True, False, False, id="long-split-reduction"),
        # Lists of nine KV tiles (capacity 1152) at one and eight rows: the M64
        # split grid with four V partitions, and retained K tiles with holes.
        pytest.param(1, 1, 128, 1024, True, False, True, id="mid-list-one-row"),
        pytest.param(8, 1, 128, 1024, True, False, False, id="mid-list-eight-rows"),
    ],
)
def test_native_graph(
    dtype,
    batch,
    queries,
    heads,
    topk,
    extra,
    packed,
    prefix,
    late_max=False,
):
    # Scale throughput cases with hardware, without asserting exact
    # tiles, split counts, register budgets or private policy identities.
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    batch = batch or sms
    queries = queries or (sms + 1)
    rows = batch * queries - int(packed)
    shape = (rows, heads, 512) if packed else (batch, queries, heads, 512)
    torch.manual_seed(131)
    q = (torch.randn(shape, device="cuda") * 0.15).to(dtype)
    a_storage = (torch.randn(4, 33, 512, device="cuda") * 0.15).to(dtype)
    b_storage = (torch.randn(7, 17, 512, device="cuda") * 0.15).to(dtype)
    a_storage[:, 32] = torch.nan
    b_storage[:, 16] = torch.nan
    a, b = a_storage[:, :32], b_storage[:, :16]
    if late_max:
        # The first extra KV tile raises every row max, forcing correction
        # before either D256 panel can reuse its TMEM accumulator.
        q[..., 0] = 16
        b[..., 0] = 32
    ka, kb = (128, topk) if extra else (topk, 0)
    ai = (torch.arange(ka, device="cuda", dtype=torch.int32) % 128).repeat(rows, 1)
    bi = (
        (torch.arange(kb, device="cuda", dtype=torch.int32) % 112).repeat(rows, 1)
        if extra
        else None
    )
    al = torch.full((rows,), ka, device="cuda", dtype=torch.int32)
    bl = torch.full((rows,), kb, device="cuda", dtype=torch.int32) if extra else None
    if rows > 1:
        # An empty first row; a single-row plan keeps its lists.
        al[0] = 0
        if extra:
            bl[0] = 0
    attention_sinks = torch.randn(heads, device="cuda")
    attention_sinks[0], attention_sinks[1] = torch.inf, -torch.inf
    kv_scale = 0.75 if dtype == torch.float8_e4m3fn else 1.0
    q_scale = 1.25 if dtype == torch.float8_e4m3fn else 1.0
    offsets = (
        torch.tensor([0, 1, 3], device="cuda", dtype=torch.int32) if packed else None
    )
    # Packed cases also cover the rank-four HND pool interface; the oracle
    # receives the same underlying padded storage as rank-three views.
    primary, secondary = (a.unsqueeze(1), b.unsqueeze(1)) if packed else (a, b)
    if not extra:
        primary = a.unsqueeze(2)  # NHD, singleton KV head
    w = BatchSparseMLADecodePagedTSWrapper()
    w.plan(
        q.device,
        batch,
        heads,
        max_topk=ka,
        max_extra_topk=kb,
        max_q_len=queries,
        packed_query=packed,
        q_dtype=dtype,
        kv_layout="HND" if packed else "NHD",
        use_attention_sinks=True,
        return_lse=True,
        assume_valid_prefix=prefix,
    )
    attention_scale = 512**-0.5
    output_multiplier = 0.75
    scales = dict(
        softmax_scale=attention_scale * q_scale * kv_scale,
        output_scale=output_multiplier * kv_scale,
        attention_sinks=attention_sinks,
    )

    def prepare(out=None):
        """Refresh selected-row metadata in reusable graph-stable buffers."""
        # Metadata remains live in replay; scales are host-composed before capture.
        return prepare_sparse_mla_indices(
            w,
            q,
            primary,
            ai,
            al,
            extra_kv_cache=secondary if extra else None,
            extra_indices=bi,
            extra_lengths=bl,
            out=out,
        )

    meta = prepare()
    out = torch.empty_like(q, dtype=torch.bfloat16)
    lse = torch.empty(q.shape[:-1], device=q.device)

    def run(
        checked=False, target_lse=lse, target_offsets=offsets, **metadata_overrides
    ):
        """Launch into caller-owned outputs using the current host-composed scales."""
        return w.run(
            q,
            primary,
            **(meta | metadata_overrides),
            extra_kv_cache=secondary if extra else None,
            qo_indptr=target_offsets,
            out=out,
            lse=target_lse,
            validate=checked,
            **scales,
        )

    def check(target_lse=lse):
        """Compare output and natural-log LSE with the independent FP64 oracle."""
        prefix_shape = q.shape[:-2]
        ref, ref_lse, bound = _reference(
            q,
            a,
            b if extra else None,
            ai.reshape(*prefix_shape, ka),
            bi.reshape(*prefix_shape, kb) if extra else None,
            lengths=al.reshape(prefix_shape),
            extra_lengths=bl.reshape(prefix_shape) if extra else None,
            q_scale=q_scale,
            kv_scale=kv_scale,
            softmax_scale=attention_scale,
            output_scale=output_multiplier,
            attention_sinks=attention_sinks,
        )
        if dtype == torch.float8_e4m3fn:
            assert ((out.double() - ref).abs() <= bound).all()
        else:
            torch.testing.assert_close(out.double(), ref, atol=8e-4, rtol=0.01)
        torch.testing.assert_close(target_lse.double(), ref_lse, atol=2e-4, rtol=1e-4)

    run(checked=True)
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prepare(out=meta)
        run()
    # Transition from contiguous bulk loads to irregular gathers, activate an
    # empty row, and empty the last row. Preparation refreshes stable buffers.
    ai.copy_(ai.flip(-1))
    ai[:, 5::17] = -1
    if rows > 1:
        al[0], al[-1] = 1, 0
    if extra:
        bi.copy_(bi.flip(-1))
        bi[:, 3::11] = -1
        if rows > 1:
            bl[0], bl[-1] = 1, 0
    graph.replay()
    torch.cuda.synchronize()
    check()
    # Host scales change between eager launches without planning or compiling.
    # A captured graph retains its FP32 values; recapture for the new scales.
    if dtype == torch.float8_e4m3fn:
        kv_scale, q_scale = 1.25, 0.5
    attention_scale *= 0.75
    output_multiplier = 1.25
    scales.update(
        softmax_scale=attention_scale * q_scale * kv_scale,
        output_scale=output_multiplier * kv_scale,
    )
    run(checked=True)
    check()
    updated_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(updated_graph):
        prepare(out=meta)
        run()
    updated_graph.replay()
    torch.cuda.synchronize()
    check()
    invalid_scales = dict(scales, softmax_scale=torch.ones((), device=q.device))
    with pytest.raises(TypeError, match="same scalar/tensor type"):
        w.run(
            q,
            primary,
            **meta,
            extra_kv_cache=secondary if extra else None,
            qo_indptr=offsets,
            validate=False,
            **invalid_scales,
        )
    if rows > 1:
        # The replay emptied the last row (a single row keeps its lists).
        assert torch.count_nonzero(out.reshape(rows, heads, 512)[-1]) == 0
        assert torch.isneginf(lse.reshape(rows, heads)[-1]).all()
    if packed:
        if extra:
            for name in ("indices", "lengths", "extra_indices", "extra_lengths"):
                with pytest.raises(
                    ValueError, match="indices and lengths are required"
                ):
                    run(**{name: None})
        with pytest.raises(TypeError, match="qo_indptr must be a torch.Tensor"):
            run(target_offsets=None)
        unaligned = torch.empty(lse.numel() + 1, device=q.device)[1:].view_as(lse)
        with pytest.raises(ValueError, match="16-byte-aligned"):
            run(checked=True, target_lse=unaligned)
    if packed and heads == 6 and dtype == torch.bfloat16:
        empty_meta = prepare_sparse_mla_indices(
            w,
            q[:0],
            primary,
            ai[:0],
            al[:0],
            extra_kv_cache=secondary,
            extra_indices=bi[:0],
            extra_lengths=bl[:0],
        )
        with pytest.raises(ValueError, match="extra indices and lengths are required"):
            w.run(
                q[:0],
                primary,
                **(empty_meta | {"extra_lengths": None}),
                extra_kv_cache=secondary,
                qo_indptr=torch.zeros_like(offsets),
                validate=False,
                **scales,
            )
        empty, empty_lse = w.run(
            q[:0],
            primary,
            **empty_meta,
            extra_kv_cache=secondary,
            qo_indptr=torch.zeros_like(offsets),
            **scales,
        )
        assert empty.numel() == empty_lse.numel() == 0


@pytest.mark.parametrize("batch,topk", [(16, 1024), (24, 128)])
def test_dv_panel_graph(batch, topk):
    # One-wave BF16-output rows at capacity 1152 and 256 (two D256 output
    # panels per row on SM100): the first extra KV tile raises every row max,
    # so correction must finish before a panel reuses its TMEM accumulator.
    test_native_graph(
        torch.float8_e4m3fn, batch, 1, 128, topk, True, False, False, late_max=True
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_large_query_native_graph(dtype):
    # A long Q grid exercises persistent work-tile advancement, including
    # BF16's static scheduler and FP8's CLC scheduler on the same public inputs.
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    test_native_graph(dtype, 1, 8 * sms, 32, 513, True, False, True)


@pytest.mark.parametrize("scheduler", ["static", "clc"])
def test_keep_ab_runtime_task_cache(scheduler, monkeypatch):
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.sparse_selection import (
        SparseMlaProfile,
    )

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    # Pin the affected task and scheduler independently of dispatch policy.
    profile = SparseMlaProfile(
        family="keep",
        tile_size_q=64,
        split_kv=1,
        scheduler=scheduler,
        head_dim_ctas=1,
        gather_issue_warps=4,
        reuse_kv=True,
        reuse_kv_stages=8,
        kv_tile_size=64,
        page_pipeline_stages=1,
    )
    _patch_mla(monkeypatch, "select_sparse_mla_profile", lambda **kwargs: profile)
    compile_kernel = mla_launch.get_compiled_mla_decode
    configs = []

    def checked_compile(spec):
        cfg = spec.kernel.make_config()
        assert cfg.kernel_variant == "keeps_mma_ab"
        assert cfg.num_insts_kv == 1
        assert cfg.tile_size_q == cfg.tile_size_kv == 64
        # Generic sparse kernels take the KV capacity at run time.
        assert cfg.seq_len_kv is None
        assert cfg.num_ctas_per_seq_kv == cfg.num_ctas_per_head_dim == 1
        assert cfg.fixed_sparse_kv_tiles == 0
        assert cfg.kv_stages == 8
        assert cfg.batch_size == sms + 1
        assert cfg.use_persistent_scheduler == 1
        assert cfg.use_clc_dynamic_persistent_scheduler == int(scheduler == "clc")
        configs.append(cfg)
        return compile_kernel(spec)

    _patch_mla(monkeypatch, "get_compiled_mla_decode", checked_compile)
    # Keep the independent oracle and changed-metadata replay gates unchanged.
    test_native_graph(torch.bfloat16, sms + 1, 1, 64, 513, True, False, True)
    assert configs


# The 64-head WS FP8 gather schedule on a persistent grid: warp-specialized M64
# MMAs, Q copied into TMEM, and TMA tensor stores of the output.
_WS_GATHER_PROFILE = dict(
    family="keep",
    tile_size_q=64,
    split_kv=1,
    scheduler="static",
    head_dim_ctas=1,
    gather_issue_warps=8,
    reuse_kv=True,
    kv_tile_size=128,
    uniform_offset_cache=True,
    paired_correction=True,
    ws_mma=True,
    ws_store_cols=64,
    ws_tma_store=True,
    page_pipeline_stages=2,
)


@pytest.mark.parametrize("q_in_kv", [False, True])
def test_keep_ab_ws_gather_graph(q_in_kv, monkeypatch):
    """Q staged in two K/V ring slices lets the WS schedule retain ten D128 stages."""
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.sparse_selection import (
        SparseMlaProfile,
    )

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    options = dict(ws_q_in_kv=True, reuse_kv_stages=10) if q_in_kv else {}
    profile = SparseMlaProfile(**_WS_GATHER_PROFILE, **options)
    _patch_mla(monkeypatch, "select_sparse_mla_profile", lambda **kwargs: profile)
    compile_kernel = mla_launch.get_compiled_mla_decode
    configs = []

    def checked_compile(spec):
        cfg = spec.kernel.make_config()
        assert cfg.kernel_variant == "keeps_mma_ab"
        assert cfg.ws_pv and cfg.ws_tma_output
        assert cfg.q_in_kv == q_in_kv
        # The Q stage shrinks to a stub, so the ring keeps two more slices.
        assert cfg.kv_stages == (10 if q_in_kv else 8)
        configs.append(cfg)
        return compile_kernel(spec)

    _patch_mla(monkeypatch, "get_compiled_mla_decode", checked_compile)
    # Keep the independent oracle and changed-metadata replay gates unchanged.
    test_native_graph(torch.float8_e4m3fn, sms + 1, 1, 64, 513, True, False, True)
    assert configs


@pytest.mark.parametrize(
    "overrides,message",
    [
        pytest.param(
            dict(ws_tma_store=False, ws_store_cols=0, ws_tail_staged_stripes=4),
            "staged WS tail needs WS TMA output stores",
            id="staged-tail-without-tma-store",
        ),
        pytest.param(
            dict(ws_tail_staged_stripes=9),
            r"ws_tail_staged_stripes must be in \[0, 8\]",
            id="staged-tail-stripes",
        ),
        pytest.param(
            dict(ws_mma=False, ws_store_cols=0, ws_tma_store=False, ws_q_in_kv=True),
            "Q in the K/V ring needs the keeps-MMA-AB WS FP8 schedule",
            id="q-in-kv-without-ws",
        ),
    ],
)
def test_keep_ab_ws_gather_profile_rejected(overrides, message, monkeypatch):
    """Profile options a schedule cannot honor fail at plan time."""
    from dataclasses import replace

    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.sparse_selection import (
        SparseMlaProfile,
    )

    profile = replace(SparseMlaProfile(**_WS_GATHER_PROFILE), **overrides)
    _patch_mla(monkeypatch, "select_sparse_mla_profile", lambda **kwargs: profile)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    w = BatchSparseMLADecodePagedTSWrapper()
    with pytest.raises(ValueError, match=message):
        w.plan(
            torch.device("cuda"),
            sms + 1,
            64,
            max_topk=128,
            max_extra_topk=513,
            max_q_len=1,
            q_dtype=torch.float8_e4m3fn,
            kv_layout="NHD",
            use_attention_sinks=True,
            return_lse=True,
            assume_valid_prefix=True,
        )


def test_keep_ab_ws_tma_store_rejects_two_cta_output_quant(monkeypatch):
    """WS TMA output needs a quantizer that stages SW128 WS rows.

    MlaOutputQuant's shared output is the two-CTA box layout, so the WS TMA
    quantized store must refuse it instead of writing past the warp's slice.
    """
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.device.output_quant import (
        MlaOutputQuant,
    )
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.sparse_selection import (
        SparseMlaProfile,
    )

    assert not MlaOutputQuant.stages_ws_sw128_rows
    profile = SparseMlaProfile(**_WS_GATHER_PROFILE)
    _patch_mla(monkeypatch, "select_sparse_mla_profile", lambda **kwargs: profile)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    w = BatchSparseMLADecodePagedTSWrapper()
    with pytest.raises(ValueError, match="stages_ws_sw128_rows"):
        w.plan(
            torch.device("cuda"),
            sms + 1,
            64,
            max_topk=128,
            max_extra_topk=513,
            q_dtype=torch.float8_e4m3fn,
            use_attention_sinks=True,
            assume_valid_prefix=True,
            output_quant_block_size=32,
            # A WS TMA box holds whole groups of at most 32 heads.
            num_output_groups=2,
        )


def test_retained_nvfp4_keep_ab_rejects_v_split(monkeypatch):
    """Retained NVFP4 Keep-AB runs WS N256 PV passes, which cannot split V."""
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.sparse_selection import (
        SparseMlaProfile,
    )

    profile = SparseMlaProfile(
        family="keep",
        tile_size_q=64,
        split_kv=1,
        scheduler="nonpersistent",
        head_dim_ctas=4,
        gather_issue_warps=8,
        reuse_kv=True,
        kv_tile_size=128,
    )
    _patch_mla(monkeypatch, "select_sparse_mla_profile", lambda **kwargs: profile)
    w = BatchSparseMLADecodePagedTSWrapper()
    with pytest.raises(ValueError, match="requires one V owner"):
        w.plan(
            torch.device("cuda"),
            1,
            64,
            max_topk=128,
            q_dtype=torch.float8_e4m3fn,
            kv_cache_format="nvfp4",
        )


# Long enough that a dependent PDL launch is resident and past its prologue
# before the predecessor below writes anything (about 1 ms at 2 GHz).
_PDL_SPIN_CYCLES = 2_000_000

_PDL_PREDECESSOR_CPP = r"""
void restore_late(std::vector<at::Tensor> dst, std::vector<at::Tensor> src,
                  int64_t spin_cycles);
void probe_without_wait(at::Tensor src, at::Tensor seen);
"""

_PDL_PREDECESSOR_CUDA = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

constexpr int kMaxRegions = 8;

struct Regions {
  uint32_t* dst[kMaxRegions];
  const uint32_t* src[kMaxRegions];
  int64_t words[kMaxRegions];
  int count;
};

// Releases its PDL dependents at entry, spins, and only then restores each
// region, so a dependent that reads a region before its grid-dependency wait
// sees the poisoned bytes.
__global__ void restore_late_kernel(Regions regions, int64_t spin_cycles) {
  asm volatile("griddepcontrol.launch_dependents;");
  int64_t start = clock64();
  while (clock64() - start < spin_cycles) {
  }
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int r = 0; r < regions.count; ++r) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
         i < regions.words[r]; i += stride) {
      regions.dst[r][i] = regions.src[r][i];
    }
  }
}

// A PDL dependent without a grid-dependency wait: it records the first word
// of src as it finds it.
__global__ void probe_without_wait_kernel(const uint32_t* src, uint32_t* seen) {
  seen[0] = *reinterpret_cast<const volatile uint32_t*>(src);
}

void restore_late(std::vector<at::Tensor> dst, std::vector<at::Tensor> src,
                  int64_t spin_cycles) {
  TORCH_CHECK(!dst.empty() && dst.size() == src.size() && dst.size() <= kMaxRegions);
  Regions regions{};
  regions.count = static_cast<int>(dst.size());
  for (int r = 0; r < regions.count; ++r) {
    for (const at::Tensor& t : {dst[r], src[r]}) {
      TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kByte);
      TORCH_CHECK(t.numel() % 4 == 0 && reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0);
    }
    TORCH_CHECK(dst[r].numel() == src[r].numel());
    regions.dst[r] = static_cast<uint32_t*>(dst[r].data_ptr());
    regions.src[r] = static_cast<const uint32_t*>(src[r].data_ptr());
    regions.words[r] = dst[r].numel() / 4;
  }
  restore_late_kernel<<<32, 256, 0, at::cuda::getCurrentCUDAStream()>>>(regions, spin_cycles);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void probe_without_wait(at::Tensor src, at::Tensor seen) {
  TORCH_CHECK(src.is_cuda() && seen.is_cuda() && seen.element_size() == 4);
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(1);
  config.blockDim = dim3(1);
  config.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attribute;
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&config, probe_without_wait_kernel,
                                    static_cast<const uint32_t*>(src.data_ptr()),
                                    static_cast<uint32_t*>(seen.data_ptr())));
}
"""


@functools.cache
def _pdl_predecessor():
    """Build the test-only PDL predecessor (see _PDL_PREDECESSOR_CUDA)."""
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    return load_inline(
        name="test_attention_ts_sparse_mla_pdl_predecessor",
        cpp_sources=[_PDL_PREDECESSOR_CPP],
        cuda_sources=[_PDL_PREDECESSOR_CUDA],
        extra_cuda_cflags=[
            f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
        ],
        functions=["restore_late", "probe_without_wait"],
        verbose=False,
    )


def _byte_span(tensor):
    """Return a contiguous byte view of the storage a strided tensor view spans."""
    span = 1 + sum(
        (n - 1) * s for n, s in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        tensor.untyped_storage(),
        tensor.storage_offset() * tensor.element_size(),
        (span * tensor.element_size(),),
        (1,),
    )


def _pdl_window_is_open():
    """Whether a PDL dependent of the predecessor runs before it restores anything.

    Without that window (``CUDA_LAUNCH_BLOCKING=1``, or a driver that serializes
    PDL launches), no launch below can read its inputs before they are written,
    so the test has nothing to check.
    """
    predecessor = _pdl_predecessor()
    poisoned = torch.full((16,), 0xFF, device="cuda", dtype=torch.uint8)
    seen = torch.zeros(1, device="cuda", dtype=torch.int32)
    # A process's first launch of each kernel loads it (lazy module loading)
    # and does not overlap its predecessor; load both before measuring.
    predecessor.restore_late([poisoned.clone()], [poisoned.clone()], 0)
    predecessor.probe_without_wait(poisoned, seen)
    torch.cuda.synchronize()
    predecessor.restore_late([poisoned], [torch.zeros_like(poisoned)], _PDL_SPIN_CYCLES)
    predecessor.probe_without_wait(poisoned, seen)
    torch.cuda.synchronize()
    assert torch.count_nonzero(poisoned) == 0
    return seen.item() == -1


def _late_inputs(compiled, launches=None):
    """Precede each launch of a compiled sparse MLA callable with a PDL predecessor
    that poisons Q and the sparse index tables (NaN and -1 bytes), zeroes the sparse
    lengths, and restores them only after releasing its dependents, so any read
    issued before the attention grid's dependency wait changes the output.
    ``launches`` collects each launch's arguments."""
    predecessor = _pdl_predecessor()

    def launch(*args):
        if launches is not None:
            launches.append(args)
        # Positional ABI of _launch_mla_decode: Q latent first, sparse inputs
        # (indices, extra indices, lengths, extra lengths, ...) twelfth.
        sparse = args[11]
        poisons = (
            (args[0], 0xFF),
            (sparse[0], 0xFF),
            (sparse[1], 0xFF),
            (sparse[2], 0),
            (sparse[3], 0),
        )
        late = [
            (_byte_span(t), value)
            for t, value in poisons
            if isinstance(t, torch.Tensor) and t.numel()
        ]
        saved = [region.clone() for region, _ in late]
        for region, value in late:
            region.fill_(value)
        predecessor.restore_late(
            [region for region, _ in late], saved, _PDL_SPIN_CYCLES
        )
        return compiled(*args)

    return launch


def _same_bytes(a, b):
    """Whether two tensors hold the same bytes; unlike ``torch.equal``, ``-0.0``
    differs from ``+0.0`` and identical NaNs match."""
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def _pdl_outputs(run_test, check_config, profile, wait_after_prologue):
    """Run ``run_test`` (an existing oracle and replay test) with each attention
    kernel compiled with ``enable_pdl`` and ``wait_after_prologue`` as its
    ``pdl_wait_after_prologue``, each launch preceded by the late predecessor
    (_late_inputs), its compiled configs checked, and ``profile`` instead of the
    policy's schedule when one is given.

    The kernel is traced rather than loaded from the compile caches, and its own
    predicate (ThroughputLatencyMlaDecodeTs.waits_after_prologue: scalar scales,
    no KV producer, persistent, no split partials) must place the wait as
    configured. Returns the output and LSE of the test's first launch, which is
    eager and whose inputs depend only on the test's arguments, for bitwise
    comparison between launches, and the first compiled kernel's spec, callable
    and first launch arguments.
    """
    import copy
    from dataclasses import replace

    from flashinfer.attention.prims_ts import mla_decode
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.latency_1cta.kernel import (
        ThroughputLatencyMlaDecodeTs,
    )

    compile_kernel = mla_decode.get_compiled_mla_decode
    waits_after_prologue = ThroughputLatencyMlaDecodeTs.waits_after_prologue
    configs, outputs, first = [], [], {}

    def checked_compile(spec):
        kernel = copy.copy(spec.kernel)
        kernel.enable_pdl = True
        kernel.pdl_wait_after_prologue = wait_after_prologue
        spec = replace(
            spec,
            kernel=kernel,
            kernel_signature=mla_decode.mla_kernel_compile_signature(kernel),
        )
        cfg = spec.kernel.make_config()
        check_config(cfg)
        configs.append(cfg)
        traced = []

        def recording(self, *args, **kwargs):
            traced.append(waits_after_prologue(self, *args, **kwargs))
            return traced[-1]

        with pytest.MonkeyPatch.context() as trace:
            trace.setenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "1")
            trace.setattr(
                ThroughputLatencyMlaDecodeTs, "waits_after_prologue", recording
            )
            compiled = compile_kernel.__wrapped__(spec)
        assert traced
        if wait_after_prologue:
            assert all(traced), "the PDL launch kept the entry wait"
        else:
            assert not any(traced), "the entry-wait PDL launch moved its wait"
        launches = []
        if not first:
            first.update(spec=spec, compiled=compiled, launches=launches)
        return _late_inputs(compiled, launches)

    run = BatchSparseMLADecodePagedTSWrapper.run

    def recording_run(self, *args, **kwargs):
        result = run(self, *args, **kwargs)
        if not outputs:
            outputs.append((kwargs["out"].clone(), kwargs["lse"].clone()))
        return result

    with pytest.MonkeyPatch.context() as patch:
        if profile is not None:
            patch.setattr(
                mla_sparse, "select_sparse_mla_profile", lambda **kwargs: profile
            )
        patch.setattr(mla_decode, "get_compiled_mla_decode", checked_compile)
        patch.setattr(BatchSparseMLADecodePagedTSWrapper, "run", recording_run)
        run_test()
    assert configs and outputs and first["launches"]
    return (
        *outputs[0],
        first["spec"],
        first["compiled"],
        first["launches"][0],
    )


def _early_start_paths(spec, compiled, args, attempts=3):
    """The launch paths (``"eager"``, ``"replayed"``) on which the attention grid
    itself was seen to start before its late predecessor (_late_inputs) restored
    its inputs, within ``attempts`` tries of each.

    A twin of ``compiled`` traced without its grid-dependency wait reads the
    poisoned inputs exactly when the grid starts early, and its output then
    differs from ``compiled``'s on the same arguments. CUDA does not guarantee
    that a PDL dependent overlaps its predecessor, so a path can miss.
    """
    from cutlass.experimental import primitives as prims

    from flashinfer.attention.prims_ts import mla_decode

    griddepcontrol = prims.griddepcontrol

    def without_wait(*a, kind=None, **kw):
        if kind == prims.GridDepAction.WAIT:
            return None
        return griddepcontrol(*a, kind=kind, **kw)

    with pytest.MonkeyPatch.context() as trace:
        trace.setenv("FLASHINFER_CUTE_DSL_DISABLE_CACHE", "1")
        trace.setattr(prims, "griddepcontrol", without_wait)
        twin = mla_decode.get_compiled_mla_decode.__wrapped__(spec)
    # Load the twin (lazy module loading) before any launch that must overlap.
    twin(*args)
    torch.cuda.synchronize()
    outputs = [t for t in (args[5], args[6]) if isinstance(t, torch.Tensor)]

    def eager(launch):
        launch(*args)
        torch.cuda.synchronize()
        return [t.clone() for t in outputs]

    graphs = {}

    def replayed(launch):
        if launch not in graphs:
            graphs[launch] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[launch]):
                launch(*args)
        graphs[launch].replay()
        torch.cuda.synchronize()
        return [t.clone() for t in outputs]

    def differ(a, b):
        return not all(_same_bytes(x, y) for x, y in zip(a, b, strict=True))

    waited, unwaited = _late_inputs(compiled), _late_inputs(twin)
    return {
        name
        for name, run in (("eager", eager), ("replayed", replayed))
        if any(differ(run(waited), run(unwaited)) for _ in range(attempts))
    }


@pytest.mark.parametrize("schedule", ["bf16-static", "fp8-ws-gather", "fp8-nvfp4"])
def test_pdl_wait_after_prologue_graph(schedule):
    """A PDL launch of a persistent grid that waits after its prologue reads only
    what its predecessor wrote, and matches the entry-wait PDL launch bit for bit.

    Every eager and replayed launch of both arms follows a predecessor that
    releases it at entry and writes Q, the sparse indices and their lengths about
    a millisecond later, so a read issued before the wait sees NaN Q, -1 indices
    and zero lengths. A twin of the deferred kernel without its wait must see
    them, eagerly and replayed. If it does not within a few tries, the attention
    grid started late, the arms could not tell a misplaced wait from a correct
    one, and the case is skipped as inconclusive.
    """
    from flashinfer.attention.prims_ts.variants.mla_decode.kernel.sparse_selection import (
        SparseMlaProfile,
    )

    if not _pdl_window_is_open():
        pytest.skip("PDL dependents do not overlap their predecessor on this setup")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    profile = None
    if schedule == "fp8-nvfp4":
        # The policy's persistent retained NVFP4 schedule over an FP8 primary pool,
        # whose E4M3 tiles are TMA-gathered.
        def run_test():
            test_d512_nvfp4_sources_graph(64, 160, 129, 513, primary_format="fp8")

    else:
        if schedule == "bf16-static":
            dtype = torch.bfloat16
            profile = SparseMlaProfile(
                family="keep",
                tile_size_q=64,
                split_kv=1,
                scheduler="static",
                head_dim_ctas=1,
                gather_issue_warps=4,
                reuse_kv=True,
                reuse_kv_stages=8,
                kv_tile_size=64,
                page_pipeline_stages=1,
            )
        else:
            dtype = torch.float8_e4m3fn
            profile = SparseMlaProfile(**_WS_GATHER_PROFILE)

        def run_test():
            test_native_graph(dtype, sms + 1, 1, 64, 513, True, False, True)

    def launch_config(wait_after_prologue):
        def check(cfg):
            # The prologue wait applies to persistent single-split grids only.
            assert cfg.use_persistent_scheduler == 1
            assert cfg.num_ctas_per_seq_kv == 1
            assert cfg.tma_fp8_primary_tiles == (schedule == "fp8-nvfp4")
            assert cfg.use_pdl
            assert cfg.pdl_wait_after_prologue == wait_after_prologue

        return check

    reference = _pdl_outputs(run_test, launch_config(False), profile, False)
    deferred = _pdl_outputs(run_test, launch_config(True), profile, True)
    assert _same_bytes(deferred[0], reference[0])
    assert _same_bytes(deferred[1], reference[1])
    missed = {"eager", "replayed"} - _early_start_paths(*deferred[2:])
    if missed:
        pytest.skip(
            "inconclusive: the attention grid started only after its predecessor "
            f"wrote its inputs ({', '.join(sorted(missed))}), so a misplaced wait "
            "would go unnoticed"
        )


def test_caller_workspace_single_source_and_eager_api(monkeypatch, tmp_path):
    from flashinfer.jit import cute_dsl_core

    q = torch.zeros(1, 1, 16, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.ones(2, 1, 512, device="cuda", dtype=torch.bfloat16)
    kv[1] *= 2
    indices = torch.tensor([[[0, 1, -1]]], device="cuda", dtype=torch.int32)
    args = dict(
        device=q.device, batch_size=1, num_qo_heads=16, max_topk=3, return_lse=True
    )
    size = get_prims_ts_sparse_mla_decode_workspace_size(**args)
    workspace = torch.empty(size, device=q.device, dtype=torch.uint8)
    wrapper = BatchSparseMLADecodePagedTSWrapper(workspace)
    with monkeypatch.context() as empty_cache:
        empty_cache.setattr(cute_dsl_core.jit_env, "FLASHINFER_JIT_DIR", tmp_path)
        discovery = BatchSparseMLADecodePagedTSWrapper()
        allocations = torch.cuda.memory_stats(q.device)["allocation.all.allocated"]
        discovery.plan(**args, compile=False)
        assert (
            torch.cuda.memory_stats(q.device)["allocation.all.allocated"] == allocations
        )
        assert discovery.workspace_size_bytes == size
        assert not discovery.is_kernel_cached()
        assert not list(tmp_path.iterdir())
    _plan_with_deferred_compilation(wrapper, **args)
    assert wrapper.is_kernel_cached() == (not cute_dsl_core.cute_dsl_cache_disabled())
    metadata = prepare_sparse_mla_indices(wrapper, q, kv, indices)
    with (
        patch.object(
            mla_decode_module,
            "validate_mla_query",
            side_effect=AssertionError("query validation"),
        ),
        patch.object(
            mla_decode_module,
            "validate_mla_out",
            side_effect=AssertionError("output validation"),
        ),
    ):
        result, lse = wrapper.run(q, kv, **metadata, validate=False)
    torch.testing.assert_close(result, torch.full_like(q, 1.5))
    eager, eager_lse = batch_sparse_mla_decode_with_paged_kv_cache(
        q, kv, **metadata, return_lse=True
    )
    torch.testing.assert_close(result, eager, atol=0, rtol=0)
    torch.testing.assert_close(lse, eager_lse, atol=0, rtol=0)
    first_lse = lse.clone()
    shorter = prepare_sparse_mla_indices(
        wrapper, q, kv, indices, torch.ones((1, 1), device=q.device, dtype=torch.int32)
    )
    _, next_lse = wrapper.run(q, kv, **shorter)
    torch.testing.assert_close(next_lse, torch.zeros_like(next_lse), atol=0, rtol=0)
    torch.testing.assert_close(lse, first_lse, atol=0, rtol=0)
    torch.testing.assert_close(result, eager, atol=0, rtol=0)
    short = BatchSparseMLADecodePagedTSWrapper(workspace[:-1])
    for compile_kernel in (False, True):
        with pytest.raises(ValueError, match="workspace"):
            short.plan(**args, compile=compile_kernel)
    bad = indices.clone()
    bad[..., 0] = 2
    with pytest.raises(ValueError, match="outside pool"):
        wrapper.run(q, kv, **dict(metadata, indices=bad.view(1, 3)))
    with pytest.raises(ValueError, match="positive"):
        wrapper.run(q, kv, **metadata, softmax_scale=1e-100)

    # Repeated bindings must keep reading live storage when only one input changes.
    for _ in range(2):
        wrapper.run(q, kv, **metadata, out=result, lse=lse, validate=False)
    kv.add_(2)
    wrapper.run(q, kv, **metadata, out=result, lse=lse, validate=False)
    torch.testing.assert_close(result, torch.full_like(result, 3.5))
    replacement_kv = kv + 4
    wrapper.run(q, replacement_kv, **metadata, out=result, lse=lse, validate=False)
    torch.testing.assert_close(result, torch.full_like(result, 7.5))
    replacement_q = torch.ones_like(q)
    wrapper.run(replacement_q, kv, **metadata, out=result, lse=lse, validate=False)
    torch.testing.assert_close(result, torch.full_like(result, 4.0))
    replacement_indices = torch.zeros_like(metadata["indices"])
    replacement_out = torch.full_like(result, torch.nan)
    old_output = result.clone()
    wrapper.run(
        replacement_q,
        kv,
        **dict(metadata, indices=replacement_indices),
        out=replacement_out,
        lse=lse,
        validate=False,
    )
    torch.testing.assert_close(replacement_out, torch.full_like(result, 3.0))
    torch.testing.assert_close(result, old_output, atol=0, rtol=0)

    # Same object/address, different pool extent: checked calls must use the new bound.
    pointer = kv.data_ptr()
    kv.resize_(1, 1, 512)
    assert kv.data_ptr() == pointer
    with pytest.raises(ValueError, match="outside pool"):
        wrapper.run(q, kv, **metadata)

    # Model the allocator reusing the old address after a bound storage grows.
    binding = wrapper.state["view_cache"]["out"]
    growing = torch.empty_like(result)
    for _ in range(2):
        wrapper.run(q, replacement_kv, **metadata, out=growing, lse=lse, validate=False)
    old_pointer = growing.data_ptr()
    growing.resize_(growing.numel() + 8192)
    assert growing.data_ptr() != old_pointer
    recycled = torch.empty_like(result)
    data_ptr = torch.Tensor.data_ptr
    with patch.object(
        torch.Tensor,
        "data_ptr",
        lambda t: old_pointer if t is recycled else data_ptr(t),
    ):
        assert binding.get(recycled) is None

    # A live plan must release its aliases when the caller drops a bound input.
    owner = torch.ones_like(q)
    query_view = owner.view_as(q)
    for _ in range(2):
        wrapper.run(
            query_view, replacement_kv, **metadata, out=result, lse=lse, validate=False
        )
    owner_ref = weakref.ref(owner)
    del query_view, owner
    assert owner_ref() is None
    assert wrapper.state["view_cache"]["query"].views is None

    wrapper.plan(**(args | {"return_lse": False}))
    for _ in range(2):
        wrapper.run(
            q,
            replacement_kv,
            **metadata,
            extra_kv_cache=replacement_kv,
            out=result,
            lse=lse,
            validate=False,
        )
    slots = wrapper.state["view_cache"]
    assert slots["lse"].views and slots["extra_kv_cache"].views
    wrapper.run(q, replacement_kv, **metadata, out=result, validate=False)
    assert slots["lse"].views is None and slots["extra_kv_cache"].views is None

    # A hit through a detached alias transfers the cached views' lifetime to it.
    pool = slots["kv_cache"]
    cached_rows = weakref.ref(pool.views[0])
    kv_alias = replacement_kv.detach()
    replacement_kv.set_(kv)
    wrapper.run(q, kv_alias, **metadata, out=result, validate=False)
    assert pool.views[0] is cached_rows()
    del kv_alias
    assert cached_rows() is None


def test_valid_prefix_eager_contract():
    q = torch.zeros(1, 1, 16, 512, device="cuda", dtype=torch.bfloat16)
    swa = torch.ones(2, 1, 512, device=q.device, dtype=q.dtype)
    swa[1] *= 2
    compressed = swa * 10
    si = torch.tensor([[[0, 1, -1]]], device=q.device, dtype=torch.int32)
    ci = torch.tensor([[[1, -1, 0]]], device=q.device, dtype=torch.int32)
    lengths = torch.tensor([[2]], device=q.device, dtype=torch.int32)
    ci[..., 1] = 0
    wrapper = BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(
        q.device, 1, 16, max_topk=3, max_extra_topk=3, assume_valid_prefix=True
    )
    metadata = prepare_sparse_mla_indices(
        wrapper,
        q,
        swa,
        si,
        lengths,
        extra_kv_cache=compressed,
        extra_indices=ci,
        extra_lengths=lengths,
    )
    metadata["extra_indices"][0, 1] = -1
    kwargs = dict(assume_valid_prefix=True, return_lse=True)
    with pytest.raises(ValueError, match="extra active prefix contains a hole"):
        batch_sparse_mla_decode_with_paged_kv_cache(
            q, swa, **metadata, extra_kv_cache=compressed, **kwargs
        )
    metadata["extra_indices"][0, 1] = 0
    result, lse = batch_sparse_mla_decode_with_paged_kv_cache(
        q, swa, **metadata, extra_kv_cache=compressed, **kwargs
    )
    # Q=0 gives uniform attention over values 1, 2, 20, 10.
    torch.testing.assert_close(result, torch.full_like(result, 8.25))
    torch.testing.assert_close(lse, torch.full_like(lse, 4.0).log())


def test_sparse_indices_graph():
    """Caller index/length tensors remain live through graph replay."""
    q = torch.zeros(1, 1, 16, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.ones(2, 1, 512, device=q.device, dtype=q.dtype)
    kv[1] *= 3
    indices = torch.tensor([[0, -1, 1]], device=q.device, dtype=torch.int32)
    lengths = torch.tensor([3], device=q.device, dtype=torch.int32)
    w = BatchSparseMLADecodePagedTSWrapper()
    w.plan(q.device, 1, 16, max_topk=3, return_lse=True)
    out, lse = w.run(q, kv, indices, lengths)
    torch.testing.assert_close(out, torch.full_like(out, 2.0))
    torch.testing.assert_close(lse, torch.full_like(lse, 2.0).log())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w.run(q, kv, indices, lengths, out=out, lse=lse, validate=False)
    indices[0, 2] = -1
    graph.replay()
    torch.testing.assert_close(out, torch.ones_like(out))
    torch.testing.assert_close(lse, torch.zeros_like(lse))
    lengths.zero_()
    graph.replay()
    assert torch.count_nonzero(out) == 0 and torch.isneginf(lse).all()


@pytest.mark.parametrize(
    "heads,prefix", [(8, False), (8, True), (128, False), (128, True)]
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_source_tile_boundary_graph(heads, prefix, dtype):
    """Move the extra-source boundary between 128/256 during graph replay."""
    batch = (
        1 if heads == 8 else torch.cuda.get_device_properties(0).multi_processor_count
    )
    q = torch.zeros((batch, 1, heads, 512), device="cuda", dtype=dtype)
    # Distinct pool values expose selection of the wrong source descriptor.
    primary = torch.ones((129, 1, 512), device="cuda", dtype=dtype)
    extra = torch.full((5, 1, 512), 8, device="cuda", dtype=dtype)
    indices = torch.arange(129, device="cuda", dtype=torch.int32).repeat(batch, 1)
    extra_indices = torch.arange(5, device="cuda", dtype=torch.int32).repeat(batch, 1)
    lengths = torch.full((batch,), 127, device="cuda", dtype=torch.int32)
    extra_lengths = torch.full_like(lengths, 5)
    kv_scale = 0.5 if dtype == torch.float8_e4m3fn else 1.0
    wrapper = BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(
        q.device,
        batch,
        heads,
        max_topk=129,
        max_extra_topk=5,
        q_dtype=dtype,
        return_lse=True,
        use_attention_sinks=True,
        assume_valid_prefix=prefix,
    )

    # No packed routes or source padding: the kernel derives the boundary.
    metadata = dict(
        indices=indices,
        lengths=lengths,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
    )
    attention_sinks = torch.full((heads,), -torch.inf, device=q.device)
    out, lse = wrapper.run(
        q,
        primary,
        **metadata,
        extra_kv_cache=extra,
        attention_sinks=attention_sinks,
        softmax_scale=512 ** (-0.5) * kv_scale,
        output_scale=kv_scale,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(
            q,
            primary,
            **metadata,
            extra_kv_cache=extra,
            attention_sinks=attention_sinks,
            out=out,
            lse=lse,
            validate=False,
            softmax_scale=512 ** (-0.5) * kv_scale,
            output_scale=kv_scale,
        )
    for primary_length, extra_length in (
        (127, 5),
        (129, 5),
        (128, 5),
        (0, 5),
        (129, 0),
        (0, 0),
    ):
        lengths.fill_(primary_length)
        extra_lengths.fill_(extra_length)
        graph.replay()
        count = primary_length + extra_length
        expected = (
            kv_scale * (primary_length + 8 * extra_length) / count if count else 0
        )
        torch.testing.assert_close(
            out.float(), torch.full_like(out.float(), expected), rtol=0.01, atol=0.002
        )
        expected_lse = torch.tensor(float(count), device=q.device).log()
        torch.testing.assert_close(
            lse, expected_lse.expand_as(lse), rtol=1e-4, atol=2e-4
        )

    # An invalid first route must not redirect later rows to the other pool.
    # Sinks are graph-live inputs and need no metadata refresh either.
    lengths.fill_(129)
    extra_lengths.fill_(5)
    if not prefix:
        indices[:, 0] = -1
        extra_indices[:, 0] = -1
    attention_sinks.zero_()
    graph.replay()
    primary_count, extra_count = (129, 5) if prefix else (128, 4)
    count = primary_count + extra_count
    expected = kv_scale * (primary_count + 8 * extra_count) / (count + 1)
    torch.testing.assert_close(
        out.float(), torch.full_like(out.float(), expected), rtol=0.01, atol=0.002
    )
    expected_lse = torch.tensor(float(count), device=q.device).log()
    torch.testing.assert_close(lse, expected_lse.expand_as(lse), rtol=1e-4, atol=2e-4)


@pytest.mark.parametrize("heads", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("threshold", [0.0, 6.0])
def test_softmax_score_jumps(heads, dtype, threshold):
    batch = torch.cuda.get_device_properties(0).multi_processor_count + 1
    # The first two BK128 tiles initialize both softmax streams at zero.
    # The following two tiles straddle the six-log2 update boundary, checking
    # both exact rescaling (threshold=0.0) and deferred-anchor (threshold=6.0)
    # retained-anchor/rescaling paths.
    q = torch.zeros((batch, 1, heads, 512), device="cuda", dtype=dtype)
    q[..., 1] = 1
    swa = torch.zeros((1, 256, 512), device="cuda", dtype=q.dtype)
    kv = torch.zeros((384, 1, 512), device="cuda", dtype=q.dtype)
    kv[128:, :, 0] = 1
    si = (
        torch.arange(128, device="cuda", dtype=torch.int32)
        .view(1, 1, -1)
        .repeat(batch, 1, 1)
    )
    ci = (
        torch.arange(384, device="cuda", dtype=torch.int32)
        .view(1, 1, -1)
        .repeat(batch, 1, 1)
    )
    attention_sinks = torch.zeros(heads, device="cuda")
    attention_sinks[0], attention_sinks[1] = -torch.inf, torch.inf
    out = torch.empty_like(q, dtype=torch.bfloat16)
    lse = torch.empty(q.shape[:-1], device="cuda")
    w = BatchSparseMLADecodePagedTSWrapper()
    w.plan(
        q.device,
        batch,
        heads,
        q_dtype=q.dtype,
        max_topk=128,
        max_extra_topk=384,
        use_attention_sinks=True,
        return_lse=True,
        tuning=(
            None
            if threshold == 0.0
            else MLAAttentionTuning(softmax_rescale_threshold_log2=threshold)
        ),
    )
    softmax_scale = 0.6931471805599453
    meta = prepare_sparse_mla_indices(
        w,
        q,
        swa,
        si,
        extra_kv_cache=kv,
        extra_indices=ci,
    )
    w.run(
        q,
        swa,
        **meta,
        extra_kv_cache=kv,
        attention_sinks=attention_sinks,
        softmax_scale=softmax_scale,
        out=out,
        lse=lse,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w.run(
            q,
            swa,
            **meta,
            extra_kv_cache=kv,
            attention_sinks=attention_sinks,
            softmax_scale=softmax_scale,
            out=out,
            lse=lse,
            validate=False,
        )
    for delta in (5.5, 6.0, 6.5, 12.0):
        kv[128:, :, 1] = delta
        graph.replay()
        ref, ref_lse, bound = _reference(
            q,
            swa,
            kv,
            si,
            ci,
            attention_sinks=attention_sinks,
            softmax_scale=softmax_scale,
            p_scale=448.0 * 2.0**-threshold,
        )
        assert torch.isfinite(out).all()
        if dtype == torch.float8_e4m3fn:
            assert ((out.double() - ref).abs() <= bound).all()
        else:
            torch.testing.assert_close(out.double(), ref, atol=8e-4, rtol=0.01)
        torch.testing.assert_close(lse.double(), ref_lse, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "dtype,rows,heads,capacity,threshold",
    [
        pytest.param(torch.bfloat16, 74, 32, 1024, 6.0, id="bf16"),
        pytest.param(torch.float8_e4m3fn, 16, 128, 1024, 8.0, id="fp8"),
    ],
)
def test_softmax_rescale_threshold_log2(dtype, rows, heads, capacity, threshold):
    """An explicit threshold reaches the sparse kernels and replaces the default.

    softmax_scale = ln 2 makes one logit unit one binade. Successive 256-slot
    groups, repeating every 1024 slots, raise the row maximum by threshold - 2
    (kept anchor), by more than threshold (rescale) and by threshold - 2 again.
    E4M3 bounds use the ``448 * 2**-threshold`` probability scale.
    """
    torch.manual_seed(7)
    fp8 = dtype == torch.float8_e4m3fn
    q = (torch.randn(rows, 1, heads, 512, device="cuda") * 0.1).to(dtype)
    q[..., 0] = 1
    kv = torch.randn(capacity, 1, 512, device="cuda") * 0.1
    jump = 10.0 if fp8 else threshold + 3  # E4M3 represents 6, 16 and 22
    levels = (0.0, threshold - 2, threshold - 2 + jump, 2 * threshold - 4 + jump)
    for start in range(0, capacity, 256):
        kv[start : start + 256, :, 0] = levels[start // 256 % 4]
    kv = kv.to(dtype)
    indices = torch.arange(capacity, device="cuda", dtype=torch.int32).repeat(
        rows, 1, 1
    )
    attention_sinks = torch.randn(heads, device="cuda")
    attention_sinks[0], attention_sinks[1], attention_sinks[2] = (
        torch.inf,
        -torch.inf,
        15.0,
    )
    softmax_scale = 0.6931471805599453
    args = dict(
        max_topk=capacity, q_dtype=dtype, use_attention_sinks=True, return_lse=True
    )
    results = {}
    compile_specs = {}
    for value in (None, 0.0, threshold):
        wrapper = BatchSparseMLADecodePagedTSWrapper()
        wrapper.plan(
            q.device,
            rows,
            heads,
            **args,
            tuning=MLAAttentionTuning(softmax_rescale_threshold_log2=value),
        )
        compile_specs[value] = wrapper.state["compile_spec"]
        meta = prepare_sparse_mla_indices(wrapper, q, kv, indices)
        results[value] = wrapper.run(
            q, kv, **meta, attention_sinks=attention_sinks, softmax_scale=softmax_scale
        )
    out, lse = results[threshold]
    eager, eager_lse = batch_sparse_mla_decode_with_paged_kv_cache(
        q,
        kv,
        **meta,
        attention_sinks=attention_sinks,
        softmax_scale=softmax_scale,
        return_lse=True,
        tuning=MLAAttentionTuning(softmax_rescale_threshold_log2=threshold),
    )
    assert torch.equal(out, eager) and torch.equal(lse, eager_lse)
    ref, ref_lse, bound = _reference(
        q,
        kv,
        None,
        indices,
        attention_sinks=attention_sinks,
        softmax_scale=softmax_scale,
        p_scale=448.0 * 2.0**-threshold,
    )
    assert torch.isfinite(out).all()
    if fp8:
        assert ((out.double() - ref).abs() <= bound).all()
    else:
        torch.testing.assert_close(out.double(), ref, atol=8e-4, rtol=0.01)
    torch.testing.assert_close(lse.double(), ref_lse, atol=2e-4, rtol=1e-4)
    # None and 0.0 both select exact online-softmax rescaling across every
    # schedule, while a positive threshold compiles a distinct deferred-anchor
    # kernel.
    default_out, default_lse = results[None]
    assert torch.equal(results[0.0][0], default_out)
    assert torch.equal(results[0.0][1], default_lse)
    assert compile_specs[None] == compile_specs[0.0]
    assert compile_specs[threshold] != compile_specs[0.0]
    assert compile_specs[threshold].kernel.softmax_rescale_threshold_log2 == threshold


@pytest.mark.parametrize(
    "dtype,threshold",
    [(torch.float8_e4m3fn, 8.5), (torch.bfloat16, -1.0)],
)
def test_softmax_rescale_threshold_log2_rejected(dtype, threshold):
    """Values outside the per-dtype bound raise instead of being clamped."""
    with pytest.raises(ValueError, match="softmax_rescale_threshold_log2"):
        get_prims_ts_sparse_mla_decode_workspace_size(
            torch.device("cuda"),
            1,
            16,
            max_topk=128,
            q_dtype=dtype,
            tuning=MLAAttentionTuning(softmax_rescale_threshold_log2=threshold),
        )


@pytest.mark.parametrize(
    "heads,precision,rows,topk",
    [(h, "nvfp4", 160, 513) for h in (8, 12, 16, 32, 64, 128)]
    + [(16, "nvfp4", 4, 2049), (32, "nvfp4", 32, 513)]
    + [(h, p, 160, 513) for h in (64, 128) for p in ("fp8", "bf16")]
    # D576 FP8 head counts between qualified schedules run the next count's
    # Q tile with masked rows: H24 persistent M64 and short-list split (its
    # cluster schedule falls back to the raw count), H48 split M64, and H96
    # split M64 pairs and persistent 2CTA.
    + [
        (24, "fp8", 4, 513),
        (24, "fp8", 160, 2048),
        (48, "nvfp4", 4, 2048),
        (96, "nvfp4", 4, 2048),
        (96, "fp8", 160, 2048),
    ]
    # Long-list H12/H16 decode grids from a quarter wave up: split, just past
    # one wave and persistent eight-issuer Swap-AB on 148-212 SM devices.
    + [(12, "fp8", 64, 2048), (12, "fp8", 160, 2048), (16, "fp8", 320, 2048)],
)
def test_d576_sparse_graph(heads, precision, rows, topk, prefix=False):
    """Native352 cache mapping, tails, holes and live graph inputs on both families."""
    torch.manual_seed(123)
    q = (torch.randn(rows, 1, heads, 576, device="cuda") * 0.2).to(
        torch.bfloat16 if precision == "bf16" else torch.float8_e4m3fn
    )
    if precision == "nvfp4":
        cache = torch.randint(256, (16, 64, 352), dtype=torch.uint8, device="cuda")
        sf = (torch.rand(16, 64, 32, device="cuda") * 0.1 + 0.01).to(
            torch.float8_e4m3fn
        )
        rope = (torch.randn(16, 64, 64, device="cuda") * 0.2).to(torch.float8_e4m3fn)
        cache[..., 256:320] = rope.view(torch.uint8)
        cache[..., 320:] = (
            sf.view(torch.uint8).unflatten(-1, (8, 4)).transpose(-1, -2).flatten(-2)
        )
        packed = cache[..., :256]
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
        vals = lut[(codes & 7).long()] * torch.where((codes & 8) != 0, -1.0, 1.0)
        nope = (vals.unflatten(-1, (32, 16)) * sf.float()[..., None]).flatten(-2)
        ref_cache = torch.cat(
            (nope.clamp(-448, 448).to(torch.float8_e4m3fn).float(), rope.float()), -1
        )
    else:
        cache = (torch.randn(16, 64, 576, device="cuda") * 0.2).to(q.dtype)
        ref_cache = cache
    indices = torch.randint(1024, (rows, topk), device="cuda", dtype=torch.int32)
    lengths = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    boundary_lengths = torch.tensor([0, 1, 127, 128, 129, 512], device="cuda")
    lengths[: min(rows, 6)] = boundary_lengths[:rows]
    if not prefix:
        indices[min(6, rows - 1), 17::31] = -1
    w = BatchSparseMLADecodePagedTSWrapper()
    w.plan(
        q.device,
        rows,
        heads,
        max_topk=topk,
        q_dtype=q.dtype,
        qk_rope_head_dim=64,
        kv_cache_format="nvfp4.fp8rope" if precision == "nvfp4" else "native",
        assume_valid_prefix=prefix,
        return_lse=True,
    )
    out = torch.empty(rows, 1, heads, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(rows, 1, heads, device="cuda", dtype=torch.float32)

    def run():
        """Replay attention with caller-owned output buffers and live source metadata."""
        w.run(q, cache, indices, lengths, out=out, lse=lse, validate=False)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for changed in (False, True):
        if changed:
            q.copy_((q.float() * -0.5).to(q.dtype))
            indices.copy_(indices.roll(1, dims=0))
        graph.replay()
        ref, ref_lse, bound = _reference(
            q, ref_cache, None, indices, lengths=lengths, softmax_scale=576**-0.5
        )
        if precision == "bf16":
            torch.testing.assert_close(out.double(), ref, atol=1e-3, rtol=2e-2)
        else:
            assert bool(((out.double() - ref).abs() <= bound).all())
        torch.testing.assert_close(lse.double(), ref_lse, atol=2e-4, rtol=1e-4)


def test_d576_native_prefix_graph():
    """Keep the optimized hole-free native path under the shared D576 interface."""
    test_d576_sparse_graph(64, "fp8", 160, 513, prefix=True)


def make_nvfp4_cache(pages, page_size, rope_dim=0):
    """Token-interleaved bytes plus an independent nibble/scale FP8 oracle."""
    # One physical padding row per page checks the public stride contract.
    cache = torch.randint(
        256, (pages, page_size + 1, 288 + rope_dim), device="cuda", dtype=torch.uint8
    )[:, :page_size]
    scales = (torch.rand(pages, page_size, 32, device="cuda") * 0.1 + 0.01).to(
        torch.float8_e4m3fn
    )
    encoded_scales = scales.view(torch.uint8)
    if rope_dim:
        encoded_scales = (
            encoded_scales.unflatten(-1, (8, 4)).transpose(-1, -2).flatten(-2)
        )
    cache[..., 256 + rope_dim :] = encoded_scales
    packed = cache[..., :256]
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    values = lut[(codes & 7).long()] * torch.where((codes & 8) != 0, -1.0, 1.0)
    values = (values.unflatten(-1, (32, 16)) * scales.float()[..., None]).flatten(-2)
    values = values.clamp(-448, 448).to(torch.float8_e4m3fn)
    if rope_dim:
        rope = (torch.randn(pages, page_size, rope_dim, device="cuda") * 0.2).to(
            values.dtype
        )
        cache[..., 256 : 256 + rope_dim] = rope.view(torch.uint8)
        values = torch.cat((values.float(), rope.float()), -1)
    return cache, values


def make_tensor_fp8_cache(pages, page_size):
    """Per-tensor FP8 payload with padded physical pages and no scale trailer."""
    cache = torch.empty(
        pages, page_size + 1, 512, device="cuda", dtype=torch.float8_e4m3fn
    )[:, :page_size]
    cache.copy_(
        (torch.randn(pages, page_size, 512, device="cuda") * 0.2).to(cache.dtype)
    )
    return cache, cache.float()


@pytest.mark.parametrize(
    "heads,rows,topk,extra",
    [(h, 160, 513, 129) for h in (8, 16, 32, 64, 128)]
    + [
        (8, 2, 33, 17),
        (16, 4, 2049, 129),
        (32, 32, 513, 129),
        (64, 2, 129, 129),
        (128, 8, 513, 129),
        (64, 16, 2049, 129),
        # Swap-AB keeps two tiles per split at a power-of-two tile count.
        (16, 1, 512, 0),
        # Persistent D512 grids select the two-slot raw record ring.
        (64, 96, 1024, 0),
        (64, 80, 1024, 129),
        (16, 128, 1024, 129),
        (32, 96, 2048, 0),
    ],
)
def test_d512_nvfp4_sources_graph(
    heads,
    rows,
    topk,
    extra,
    rope_dim=0,
    primary_format="nvfp4",
    prefix=False,
    tuning=None,
):
    """Check packed-pool layouts, host source scales and optional probability scaling."""
    torch.manual_seed(124)
    q = (torch.randn(rows, 1, heads, 512 + rope_dim, device="cuda") * 0.2).to(
        torch.float8_e4m3fn
    )
    primary, primary_ref = (
        make_tensor_fp8_cache(16, 64)
        if primary_format == "fp8"
        else make_nvfp4_cache(16, 64, rope_dim)
    )
    secondary, secondary_ref = make_nvfp4_cache(32, 32, rope_dim)
    indices = torch.randint(1024, (rows, topk), device="cuda", dtype=torch.int32)
    extra_indices = torch.randint(1024, (rows, extra), device="cuda", dtype=torch.int32)

    # Physical-row coordinates account for each pool's independent page stride.
    def physical(ids, size):
        """Convert compact logical IDs to storage rows including each physical page's padding."""
        return ids // size * (size + 1) + ids % size

    indices = physical(indices, 64)
    extra_indices = physical(extra_indices, 32)
    lengths = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    extra_lengths = torch.full((rows,), extra, device="cuda", dtype=torch.int32)
    for i, (p, e) in enumerate(
        ((0, 0), (0, extra), (1, 1), (127, 128), (128, 0), (129, 129))
    ):
        if i < rows:
            lengths[i], extra_lengths[i] = min(p, topk), min(e, extra)
    # Invalid anchors must preserve the source tag, including during prefetch.
    if not prefix:
        indices[:, 0::31] = -1
        extra_indices[:, 0::17] = -1
    w = BatchSparseMLADecodePagedTSWrapper()
    w.plan(
        q.device,
        rows,
        heads,
        max_topk=topk,
        max_extra_topk=extra,
        q_dtype=q.dtype,
        kv_cache_format="nvfp4.fp8rope" if rope_dim else primary_format,
        extra_kv_cache_format="nvfp4.fp8rope" if rope_dim else "nvfp4",
        qk_rope_head_dim=rope_dim,
        return_lse=True,
        assume_valid_prefix=prefix,
        tuning=tuning,
    )
    primary_scale = 0.3 if primary_format == "fp8" else 1.0
    out = torch.empty(rows, 1, heads, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(rows, 1, heads, device="cuda", dtype=torch.float32)

    def run():
        """Run the selected cache recipe with a host primary scale and stable output storage."""
        w.run(
            q,
            primary,
            indices,
            lengths,
            extra_kv_cache=secondary if extra else None,
            extra_indices=extra_indices if extra else None,
            extra_lengths=extra_lengths if extra else None,
            kv_cache_scale=primary_scale,
            out=out,
            lse=lse,
            validate=False,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for changed in (False, True):
        if changed:
            if primary_format == "fp8":
                # Recapture the changed host scalar before mutating GPU inputs,
                # so replay still verifies live query/index/length reads.
                primary_scale = 1.7
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run()
            q.copy_((q.float() * -0.5).to(q.dtype))
            lengths.copy_(lengths.roll(1))
            extra_lengths.copy_(extra_lengths.roll(-1))
            indices.copy_(indices.roll(1, dims=0))
            extra_indices.copy_(extra_indices.roll(-1, dims=0))
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        graph.replay()
        logical_primary = torch.where(
            indices < 0, -1, indices // 65 * 64 + indices % 65
        )
        logical_extra = torch.where(
            extra_indices < 0, -1, extra_indices // 33 * 32 + extra_indices % 33
        )
        ref, ref_lse, bound = _reference(
            q,
            primary_ref.float() * primary_scale,
            secondary_ref,
            logical_primary,
            logical_extra,
            lengths=lengths,
            extra_lengths=extra_lengths,
            softmax_scale=(512 + rope_dim) ** -0.5,
            p_scale=448.0
            * 2.0
            ** -((tuning.softmax_rescale_threshold_log2 or 0.0) if tuning else 0.0),
        )
        assert bool(((out.double() - ref).abs() <= bound).all())
        torch.testing.assert_close(lse.double(), ref_lse, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("heads", [64, 128])
def test_d576_nvfp4_sources_graph(heads):
    """Check mixed-RoPE NVFP4 in both source pools under CUDA graph replay."""
    test_d512_nvfp4_sources_graph(heads, 160, 513, 129, rope_dim=64)


def test_nvfp4_format_contract():
    """Reject incompatible cache formats and compute dimensions before kernel preparation."""
    plan = dict(
        device="cuda",
        batch_size=1,
        num_qo_heads=8,
        max_topk=1,
        q_dtype=torch.float8_e4m3fn,
        kv_cache_format="nvfp4",
    )
    for changes, message in (
        ({"qk_rope_head_dim": 64}, "D512"),
        ({"q_dtype": torch.bfloat16}, "E4M3 Q"),
        ({"extra_kv_cache_format": "fp8"}, "fp8 primary/nvfp4 extra"),
        (
            {"kv_cache_format": "fp8", "extra_kv_cache_format": "fp8"},
            "fp8 primary/nvfp4 extra",
        ),
        ({"kv_cache_format": "nvfp4.fp8rope"}, "512 NoPE and 64 RoPE"),
    ):
        with pytest.raises(ValueError, match=message):
            get_prims_ts_sparse_mla_decode_workspace_size(**(plan | changes))


@pytest.mark.parametrize(
    "heads,rows,topk,extra",
    [(h, 160, 129, 513) for h in (8, 16, 32, 64, 128)]
    + [(8, 2, 33, 17), (16, 4, 129, 2049), (32, 32, 129, 513), (128, 32, 129, 2049)],
)
def test_tensor_fp8_nvfp4_sources_graph(heads, rows, topk, extra):
    """Check FP8-primary/NVFP4-extra attention with host scales and live source boundaries."""
    test_d512_nvfp4_sources_graph(heads, rows, topk, extra, primary_format="fp8")


def test_tensor_fp8_prefix_sources_graph():
    """Exercise the hole-free prefix contract with FP8 primary and NVFP4 extra."""
    test_d512_nvfp4_sources_graph(128, 160, 129, 513, primary_format="fp8", prefix=True)


@pytest.mark.parametrize(
    "heads,batch,queries,topk,extra,block,fmt,cache_format",
    [
        (64, 16, 8, 129, 513, 32, "ue8m0", "fp8"),
        (128, 32, 8, 128, 2048, 32, "ue8m0", "fp8"),
        (128, 32, 8, 2049, 129, 128, "fp32", "nvfp4"),
        (128, 4, 4, 2049, 129, 32, "ue8m0", "nvfp4"),
    ],
)
def test_nvfp4_output_quant_graph(
    heads, batch, queries, topk, extra, block, fmt, cache_format
):
    """Quantize final NVFP4 attention output across fused and split-reduction paths."""
    test_rope_quant_graph(
        torch.float8_e4m3fn,
        batch,
        queries,
        heads,
        topk,
        block,
        fmt,
        False,
        cache_format=cache_format,
        extra_topk=extra,
    )


@pytest.mark.parametrize("heads", [64, 128])
def test_tensor_fp8_nvfp4_rescale_threshold_graph(heads):
    """Keep tuned P scaling and source-unit correction consistent in both NVFP4 families."""
    test_d512_nvfp4_sources_graph(
        heads,
        160,
        129,
        513,
        primary_format="fp8",
        tuning=MLAAttentionTuning(softmax_rescale_threshold_log2=2.0),
    )


@pytest.mark.parametrize("heads,capacity", [(64, 32), (128, 32), (128, 153)])
def test_tensor_fp8_nvfp4_host_scales_packed_capacity_graph(heads, capacity):
    """One host-scale plan serves varying row counts; graphs retain captured scales."""
    from unittest.mock import patch
    import flashinfer.attention.prims_ts.variants.mla_decode as mla_decode_module

    torch.manual_seed(127)
    topk = 129
    query = (torch.randn(capacity + 1, heads, 512, device="cuda") * 0.2).to(
        torch.float8_e4m3fn
    )
    primary, primary_ref = make_tensor_fp8_cache(4, 64)
    extra, extra_ref = make_nvfp4_cache(4, 32)
    # The first page avoids a stride adapter while list capacities span tiles.
    indices = torch.randint(64, (capacity, topk), device="cuda", dtype=torch.int32)
    extra_indices = torch.randint(
        32, (capacity, topk), device="cuda", dtype=torch.int32
    )
    lengths = torch.full((capacity,), topk, device="cuda", dtype=torch.int32)
    wrapper = BatchSparseMLADecodePagedTSWrapper()
    owners = []
    with patch.object(
        mla_decode_module,
        "get_compiled_mla_decode",
        wraps=mla_launch.get_compiled_mla_decode,
    ) as compile_calls:
        wrapper.plan(
            "cuda",
            1,
            heads,
            max_topk=topk,
            max_extra_topk=topk,
            max_q_len=capacity,
            packed_query=True,
            q_dtype=query.dtype,
            kv_cache_format="fp8",
            extra_kv_cache_format="nvfp4",
            return_lse=True,
        )
        assert compile_calls.call_count == 1
        for rows in (1, 7, capacity // 2 + 1, capacity):
            qo_indptr = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
            kwargs = dict(
                qo_indptr=qo_indptr,
                extra_kv_cache=extra,
                extra_indices=extra_indices[:rows],
                extra_lengths=lengths[:rows],
                kv_cache_scale=0.5,
                softmax_scale=512**-0.5,
                output_scale=1.0,
            )
            out, lse = wrapper.run(
                query[:rows], primary, indices[:rows], lengths[:rows], **kwargs
            )

            def check():
                """Compare the current host-scale launch against the independent oracle."""
                ref, ref_lse, bound = _reference(
                    query[:rows],
                    primary_ref * kwargs["kv_cache_scale"],
                    extra_ref,
                    indices[:rows],
                    extra_indices[:rows],
                    lengths=lengths[:rows],
                    extra_lengths=lengths[:rows],
                    softmax_scale=kwargs["softmax_scale"],
                    output_scale=kwargs["output_scale"],
                )
                assert ((out.double() - ref).abs() <= bound).all()
                torch.testing.assert_close(lse.double(), ref_lse, atol=2e-4, rtol=1e-4)

            check()
            expected, expected_lse = out.clone(), lse.clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                wrapper.run(
                    query[:rows],
                    primary,
                    indices[:rows],
                    lengths[:rows],
                    out=out,
                    lse=lse,
                    validate=False,
                    **kwargs,
                )
            # Host values change at launch, with no new plan or compilation.
            kwargs.update(kv_cache_scale=0.25, softmax_scale=0.04, output_scale=0.75)
            wrapper.run(
                query[:rows],
                primary,
                indices[:rows],
                lengths[:rows],
                out=out,
                lse=lse,
                **kwargs,
            )
            check()
            graph.replay()
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            torch.testing.assert_close(lse, expected_lse, rtol=0, atol=0)
            owners.append((graph, out, lse, qo_indptr))
        assert compile_calls.call_count == 1
        for name in ("softmax_scale", "output_scale", "kv_cache_scale"):
            invalid = dict(kwargs, **{name: torch.tensor([1.0], device="cuda")})
            with pytest.raises(TypeError, match="same scalar/tensor type"):
                wrapper.run(query[:capacity], primary, indices, lengths, **invalid)
        with pytest.raises(ValueError, match="packed query total rows"):
            wrapper.run(query, primary, indices, lengths)


@pytest.mark.parametrize("cache_format", ["nvfp4", "nvfp4.fp8rope", "fp8"])
def test_quantized_kv_reuses_compiled_kernel_across_row_buckets(
    monkeypatch, cache_format
):
    """Row buckets that select the same profile reuse one compiled kernel."""

    compile_kernel = mla_launch.get_compiled_mla_decode
    kernels = []

    def record_kernel(spec):
        """Observe real cached kernels while preserving compilation and numerical execution."""
        compiled = compile_kernel(spec)
        kernels.append(compiled)
        return compiled

    _patch_mla(monkeypatch, "get_compiled_mla_decode", record_kernel)
    clusters = torch.cuda.get_device_properties("cuda").multi_processor_count // 2
    for rows in (clusters, clusters + 1, 2 * clusters + 1):
        test_d512_nvfp4_sources_graph(
            128,
            rows,
            129 if cache_format == "fp8" else 513,
            513 if cache_format == "fp8" else 129,
            rope_dim=64 if cache_format == "nvfp4.fp8rope" else 0,
            primary_format="fp8" if cache_format == "fp8" else "nvfp4",
        )
    assert len(kernels) == 3
    assert all(kernel is kernels[0] for kernel in kernels)


# Native FP8 reload regressions inherited from merged PR #6536.
_D576_SCALE = 1.0 / 16


def _d576_inputs(rows, heads, topk, holes=0.0, pool=1 << 15, seed=0):
    """Build deterministic native FP8 rows and selected storage-row lists with holes."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, 1, heads, 576, device="cuda", generator=g) * 0.5
    kv = torch.randn(pool, 576, device="cuda", generator=g) * 0.5
    indices = torch.stack(
        [torch.randperm(pool, device="cuda", generator=g)[:topk] for _ in range(rows)]
    ).int()
    indices[torch.rand(indices.shape, device="cuda", generator=g) < holes] = -1
    lengths = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    return q.to(torch.float8_e4m3fn), kv.to(torch.float8_e4m3fn), indices, lengths


def _check_d576(q, kv, indices, lengths, out, lse, threshold=0.0):
    """Compare D576 output and natural-log LSE against the independent FP64 oracle."""
    ref, ref_lse, bound = _reference(
        q,
        kv.reshape(-1, 1, 576),
        None,
        indices,
        lengths=lengths,
        softmax_scale=_D576_SCALE,
        p_scale=448.0 * 2.0**-threshold,
    )
    assert ((out.double() - ref).abs() <= bound).all()
    torch.testing.assert_close(lse.double(), ref_lse, atol=2e-4, rtol=1e-4)


def _d576_plan(rows, heads, topk, threshold=0.0, **kwargs):
    """Plan native FP8 sparse attention with explicit probability-rescale semantics."""
    w = BatchSparseMLADecodePagedTSWrapper()
    w.plan(
        torch.device("cuda"),
        rows,
        heads,
        max_topk=topk,
        q_dtype=torch.float8_e4m3fn,
        return_lse=True,
        tuning=MLAAttentionTuning(softmax_rescale_threshold_log2=threshold),
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        **kwargs,
    )
    return w


@pytest.mark.parametrize(
    "rows,heads,topk,holes,threshold,layout",
    [
        pytest.param(1, 64, 2048, 0.3, 0.0, "flat", id="one-token-split"),
        pytest.param(8, 64, 2048, 0.3, 8.0, "flat", id="skip-correction"),
        pytest.param(4, 128, 2048, 0.1, 0.0, "nhd4", id="h128"),
        pytest.param(300, 64, 2048, 0.0, 8.0, "flat", id="two-waves"),
        pytest.param(3, 64, 66, 0.1, 0.0, "flat", id="topk66"),
        pytest.param(40, 64, 136, 0.1, 0.0, "nhd3", id="topk136-unsplit"),
        pytest.param(3, 64, 1028, 0.2, 0.0, "hnd4", id="topk1028"),
        pytest.param(3, 64, 513, 0.2, 0.0, "padded3", id="padded-page-stride"),
    ],
)
def test_sparse_d576_graph(rows, heads, topk, holes, threshold, layout):
    q, kv, indices, lengths = _d576_inputs(rows, heads, topk, holes)
    reference_pool = kv
    views = {
        "flat": (kv, "NHD"),
        "nhd3": (kv.view(-1, 64, 576), "NHD"),
        "nhd4": (kv.view(-1, 64, 1, 576), "NHD"),
        "hnd4": (kv.view(-1, 1, 64, 576), "HND"),
    }
    if layout == "padded3":
        storage = torch.empty(
            kv.shape[0] // 64, 65, 576, dtype=kv.dtype, device=kv.device
        )
        storage[:, :64].copy_(kv.view(-1, 64, 576))
        views[layout] = (storage[:, :64], "NHD")
        indices = torch.where(indices < 0, -1, indices // 64 * 65 + indices % 64)
        reference_pool = storage.view(-1, 576)
    pool, kv_layout = views[layout]
    w = _d576_plan(rows, heads, topk, threshold, kv_layout=kv_layout)
    out = torch.empty(rows, 1, heads, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(rows, 1, heads, device="cuda")

    def run(checked=False):
        """Bind caller outputs and live routes for eager validation or graph capture."""
        w.run(
            q,
            pool,
            indices,
            lengths,
            softmax_scale=_D576_SCALE,
            out=out,
            lse=lse,
            validate=checked,
        )

    run(checked=True)
    _check_d576(q, reference_pool, indices, lengths, out, lse, threshold)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Replay reads the live routes: duplicated rows, a fully masked first
    # tile, ragged lengths and an empty last token.
    indices.copy_(indices.flip(-1))
    indices[:, 1::2] = indices[:, :-1:2]
    if topk > 128:
        indices[0, :128] = -1
    lengths[0] = topk
    lengths[1:] = torch.randint(1, topk + 1, (rows - 1,), device="cuda")
    lengths[-1] = 0
    graph.replay()
    torch.cuda.synchronize()
    _check_d576(q, reference_pool, indices, lengths, out, lse, threshold)
    assert torch.count_nonzero(out[-1]) == 0 and torch.isneginf(lse[-1]).all()


def test_sparse_d576_packed_query():
    """Packed MTP queries match the fixed [B, 2, H, 576] layout bitwise."""
    # Four tokens plan the same split (8, 4) as the one-token graph case.
    q, kv, indices, lengths = _d576_inputs(4, 64, 2048, 0.1)
    kwargs = dict(softmax_scale=_D576_SCALE)
    fixed = batch_sparse_mla_decode_with_paged_kv_cache(
        q.view(2, 2, 64, 576), kv, indices, lengths, **kwargs
    )
    offsets = torch.arange(0, 5, 2, device="cuda", dtype=torch.int32)
    packed = batch_sparse_mla_decode_with_paged_kv_cache(
        q.view(4, 64, 576), kv, indices, lengths, qo_indptr=offsets, **kwargs
    )
    assert torch.equal(packed, fixed.view(4, 64, 512))
    empty = batch_sparse_mla_decode_with_paged_kv_cache(
        q[:0].view(0, 64, 576),
        kv,
        indices[:0],
        lengths[:0],
        qo_indptr=torch.zeros_like(offsets),
        **kwargs,
    )
    assert empty.shape == (0, 64, 512)


@pytest.mark.parametrize("topk", [2048, 1028])
@pytest.mark.parametrize("split,head_dim_split", [(1, 1), (2, 4), (4, 2), (16, 4)])
def test_sparse_d576_forced_split(split, head_dim_split, topk):
    """Forced splits (incl. empty and one-tile splits, V head-dim splits) and
    the direct store agree with the reference, natural-log LSE included."""
    # Keep this accuracy case callable by the parallel prebuilder.
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            sparse_policy,
            "select_sparse_mla_d576_split",
            lambda *_: (split, head_dim_split),
        )
        q, kv, indices, lengths = _d576_inputs(6, 64, topk, 0.3)
        lengths[1:] = torch.randint(1, topk + 1, (5,), device="cuda")
        lengths[2] = 0
        w = _d576_plan(6, 64, topk)
        out, lse = w.run(q, kv, indices, lengths, softmax_scale=_D576_SCALE)
        _check_d576(q, kv, indices, lengths, out, lse)


def test_sparse_d576_split_policy():
    """E4M3 follows trtllm-gen: at least two tiles per split CTA within one wave
    (one tile for a top-k of one tile pair), then a V head-dim split while the
    grid fills at most a quarter / half of the SMs."""
    select = sparse_policy.select_sparse_mla_d576_split
    ctas = (1, 4, 5, 8, 9, 16, 18, 19, 37, 38, 74, 75, 96)
    assert [select(t, 2048, 148) for t in ctas] == [
        (8, 4),
        (8, 4),
        (8, 2),
        (8, 2),
        (8, 2),
        (8, 1),
        (8, 1),
        (4, 1),
        (4, 1),
        (2, 1),
        (2, 1),
        (1, 1),
        (1, 1),
    ]
    assert select(1, 512, 148) == (2, 4)  # two tile pairs
    # One tile pair: one tile per CTA while the V split applies, else no split.
    assert [select(t, 256, 148) for t in (1, 18, 32, 37, 38, 64)] == [
        (2, 4),
        (2, 4),
        (2, 2),
        (2, 2),
        (1, 1),
        (1, 1),
    ]
    assert select(1, 128, 148) == (1, 1)  # a single tile
    assert select(48, 2048, 148) == (2, 1)  # e.g. 24 tokens with 128 heads


@pytest.mark.parametrize(
    "change,match",
    [
        pytest.param(
            dict(output_quant_block_size=32), "fused output RoPE requires D512", id="oq"
        ),
        pytest.param(dict(kv="bf16"), "planned device and dtype", id="cache-dtype"),
        pytest.param(dict(kv="row512"), "576", id="cache-row"),
        pytest.param(dict(route=128), "outside pool", id="route-outside-pool"),
    ],
)
def test_sparse_d576_rejected(change, match):
    change = dict(change)
    heads, topk = change.pop("heads", 64), change.pop("topk", 64)
    q, kv, indices, lengths = _d576_inputs(2, heads, topk, pool=128)
    if change.pop("query", None):
        q = q.to(torch.bfloat16)
    kv = {"bf16": kv.to(torch.bfloat16), "row512": kv[:, :512].contiguous()}.get(
        change.pop("kv", None), kv
    )
    if "route" in change:
        indices[0, 3] = change.pop("route")
    if change.pop("extra", False):
        change.update(extra_kv_cache=kv, extra_indices=indices, extra_lengths=lengths)
    if change.pop("sinks", False):
        change["attention_sinks"] = torch.zeros(heads, device="cuda")
    with pytest.raises(ValueError, match=match):
        batch_sparse_mla_decode_with_paged_kv_cache(q, kv, indices, lengths, **change)


def test_sparse_d576_compile_capacity_bucket():
    """Capacities in one 128-key tile bucket resolve to one compiled kernel."""
    signatures = {
        mla_sparse.resolve_sparse_mla_plan(
            torch.device("cuda"),
            150,
            64,
            max_topk=topk,
            q_dtype=torch.float8_e4m3fn,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )[2].kernel_signature
        for topk in (132, 136, 256)
    }
    assert len(signatures) == 1


def test_sparse_d576_large_grid_workspace():
    """Large grids use the general sparse scheduler beyond the reload grid-z limit."""
    size = get_prims_ts_sparse_mla_decode_workspace_size(
        "cuda",
        65536,
        64,
        max_topk=2048,
        q_dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=64,
    )
    assert size > 0


def test_sparse_d576_capture_without_eager_run():
    """A planned D576 run can be captured directly: the Gather4 row maps are
    built by the kernel, with no host-side per-pool state."""
    q, kv, indices, lengths = _d576_inputs(4, 64, 2048, 0.1)
    w = _d576_plan(4, 64, 2048)
    out = torch.empty(4, 1, 64, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(4, 1, 64, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w.run(
            q,
            kv,
            indices,
            lengths,
            softmax_scale=_D576_SCALE,
            out=out,
            lse=lse,
            validate=False,
        )
    graph.replay()
    torch.cuda.synchronize()
    _check_d576(q, kv, indices, lengths, out, lse)


@pytest.mark.parametrize(
    "option,match",
    [
        (dict(num_output_groups=1), "require output_quant_block_size"),
    ],
)
def test_sparse_d576_rejects_d512_plan_options(option, match):
    with pytest.raises(ValueError, match=match):
        _d576_plan(2, 64, 64, **option)


def test_sparse_mla_global_scales_graph_replay(monkeypatch):
    """Global tensor scales preserve independent FP8 and NVFP4 source scaling."""
    kinds = (True, False, True)
    _patch_mla(
        monkeypatch,
        "select_sparse_mla_profile",
        lambda **_: sparse_policy.SparseMlaProfile(
            family="2cta",
            tile_size_q=128,
            split_kv=2,
            gather_issue_warps=1,
            balanced_registers=True,
        ),
    )
    torch.manual_seed(127)
    rows, heads, topk = 2, 128, 129
    query = (torch.randn(rows, heads, 512, device="cuda") * 0.2).to(torch.float8_e4m3fn)
    primary, primary_ref = make_tensor_fp8_cache(2, 64)
    extra, extra_ref = make_nvfp4_cache(2, 32)
    indices = torch.randint(64, (rows, topk), device="cuda", dtype=torch.int32)
    extra_indices = torch.randint(32, (rows, topk), device="cuda", dtype=torch.int32)
    lengths = torch.tensor([97, topk], device="cuda", dtype=torch.int32)
    extra_lengths = torch.tensor([topk, 71], device="cuda", dtype=torch.int32)
    indices[:, 3] = -1
    extra_indices[:, 7] = -1
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    sinks = torch.linspace(-2, 1, heads, device="cuda")
    values = (0.17, 0.75, 0.5)
    scales = tuple(
        torch.tensor(value, device="cuda") if kind else value
        for value, kind in zip(values, kinds, strict=True)
    )
    plan = dict(
        device=query.device,
        batch_size=1,
        num_qo_heads=heads,
        max_topk=topk,
        max_extra_topk=topk,
        packed_query=True,
        max_q_len=rows,
        q_dtype=query.dtype,
        kv_cache_format="fp8",
        extra_kv_cache_format="nvfp4",
        return_lse=True,
        use_attention_sinks=True,
        tuning=MLAAttentionTuning(0.0),
    )
    wrapper = BatchSparseMLADecodePagedTSWrapper()
    wrapper.plan(
        **plan,
        softmax_scale=scales[0],
        output_scale=scales[1],
        kv_cache_scale=scales[2],
    )
    out = torch.empty(rows, heads, 512, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(rows, heads, device="cuda", dtype=torch.float32)
    inputs = dict(
        extra_kv_cache=extra,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        qo_indptr=offsets,
        attention_sinks=sinks,
    )

    def run():
        wrapper.run(
            query, primary, indices, lengths, out=out, lse=lse, validate=False, **inputs
        )

    def check(current):
        ref, ref_lse, bound = _reference(
            query,
            primary_ref * current[2],
            extra_ref,
            indices,
            extra_indices,
            lengths=lengths,
            extra_lengths=extra_lengths,
            attention_sinks=sinks,
            softmax_scale=current[0],
            output_scale=current[1],
        )
        assert ((out.double() - ref).abs() <= bound).all()
        torch.testing.assert_close(lse.double(), ref_lse, atol=2e-4, rtol=1e-4)

    run()
    check(values)
    graph = torch.cuda.CUDAGraph()
    previous_sync_mode = torch.cuda.get_sync_debug_mode()
    # Graph setup may synchronize; guard only the attention call.
    with torch.cuda.graph(graph):
        try:
            torch.cuda.set_sync_debug_mode("error")
            run()
        finally:
            torch.cuda.set_sync_debug_mode(previous_sync_mode)
    changed = tuple(
        value * (1.5 if kind else 1.0)
        for value, kind in zip(values, kinds, strict=True)
    )
    for scale, kind, value in zip(scales, kinds, changed, strict=True):
        if kind:
            scale.fill_(value)
    graph.replay()
    check(changed)
    torch.cuda.synchronize()


# Row-persistent schedule (kernel/row_persistent/): SM107 sm_107a, 96 heads, D576 E4M3,
# an explicit softmax_rescale_threshold_log2 and launches of at least its row threshold.
def _row_persistent_target():
    if get_compute_capability(torch.device("cuda")) != (10, 7):
        return False
    from flashinfer.attention.prims_ts.common.hardware import (
        is_sm107a_compile_target,
    )

    return is_sm107a_compile_target()


_REQUIRES_ROW_PERSISTENT = pytest.mark.skipif(
    not torch.cuda.is_available() or not _row_persistent_target(),
    reason="the row-persistent schedule requires SM107 and an sm_107a CuTe DSL target",
)


@pytest.fixture
def row_persistent_launches(monkeypatch):
    """Record the row count of every row-persistent launch."""
    calls = []
    original = mla_launch.launch_mla_row_persistent

    def counting(*args, **kwargs):
        calls.append(kwargs["rows"])
        return original(*args, **kwargs)

    _patch_mla(monkeypatch, "launch_mla_row_persistent", counting)
    return calls


@pytest.fixture
def any_row_count(monkeypatch):
    """Let plans of any row count use the row-persistent schedule."""
    monkeypatch.setattr(
        sparse_policy, "resolve_row_persistent_min_rows", lambda *args: 1
    )


def _row_persistent_plan(rows, topk, threshold=4.0, residual=False, **kwargs):
    """Plan ``rows`` packed query rows (one batch) for the row-persistent schedule."""
    w = BatchSparseMLADecodePagedTSWrapper()
    w.plan(
        torch.device("cuda"),
        1,
        96,
        max_topk=topk,
        max_q_len=rows,
        packed_query=True,
        q_dtype=torch.float8_e4m3fn,
        tuning=MLAAttentionTuning(
            softmax_rescale_threshold_log2=threshold,
            fp8_probability_residual=residual,
        ),
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        **kwargs,
    )
    return w


def _check_row_persistent(
    q, pool, indices, lengths, out, threshold, scaled_pv=False, **kwargs
):
    # The scaled-PV exact path's integer anchors put the row maximum P in (224, 448].
    p_scale = 224.0 if scaled_pv else 448.0 * 2.0**-threshold
    ref, _, bound = _reference(
        q,
        pool.reshape(-1, 1, 576),
        None,
        indices,
        lengths=lengths,
        p_scale=p_scale,
        **kwargs,
    )
    assert torch.isfinite(out.float()).all()
    assert ((out.double() - ref).abs() <= bound).all()


@_REQUIRES_ROW_PERSISTENT
@pytest.mark.parametrize(
    "rows,topk,holes,layout",
    [
        pytest.param(3, 513, 0.2, "flat", id="ragged"),
        pytest.param(1, 128, 0.0, "flat", id="one-row"),
        pytest.param(40, 2048, 0.3, "nhd3", id="topk2048"),
        pytest.param(5, 513, 0.2, "hnd4", id="hnd4"),
        pytest.param(5, 513, 0.2, "padded3", id="padded-page-stride"),
    ],
)
def test_row_persistent_graph(
    rows, topk, holes, layout, any_row_count, row_persistent_launches
):
    """Eager and graph-replayed launches match the oracle on every page layout, with
    live routes and ragged and empty rows."""
    q, kv, indices, lengths = _d576_inputs(rows, 96, topk, holes, pool=4096)
    q = q.view(rows, 96, 576)
    reference_pool = kv
    views = {
        "flat": (kv, "NHD"),
        "nhd3": (kv.view(-1, 64, 576), "NHD"),
        "hnd4": (kv.view(-1, 1, 64, 576), "HND"),
    }
    if layout == "padded3":
        storage = torch.empty(
            kv.shape[0] // 64, 65, 576, dtype=kv.dtype, device=kv.device
        )
        storage[:, :64].copy_(kv.view(-1, 64, 576))
        views[layout] = (storage[:, :64], "NHD")
        indices = torch.where(indices < 0, -1, indices // 64 * 65 + indices % 64)
        reference_pool = storage.view(-1, 576)
    pool, kv_layout = views[layout]
    w = _row_persistent_plan(rows, topk, kv_layout=kv_layout)
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    out = torch.empty(rows, 96, 512, device="cuda", dtype=torch.bfloat16)

    def run(checked=False):
        w.run(
            q,
            pool,
            indices,
            lengths,
            qo_indptr=offsets,
            softmax_scale=_D576_SCALE,
            out=out,
            validate=checked,
        )

    run(checked=True)
    assert row_persistent_launches == [rows]
    _check_row_persistent(
        q, reference_pool, indices, lengths, out, 4.0, softmax_scale=_D576_SCALE
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    indices.copy_(indices.flip(-1))
    lengths[0] = topk
    lengths[1:] = torch.randint(0, topk + 1, (rows - 1,), device="cuda")
    graph.replay()
    first = out.clone()
    graph.replay()
    assert torch.equal(out.view(torch.int16), first.view(torch.int16))
    _check_row_persistent(
        q, reference_pool, indices, lengths, out, 4.0, softmax_scale=_D576_SCALE
    )


@_REQUIRES_ROW_PERSISTENT
@pytest.mark.parametrize("threshold", [4.0, 8.0])
def test_row_persistent_rescale_threshold(threshold, any_row_count):
    """Row maxima that rise by threshold - 2 keep the anchor, larger rises rescale O^T:
    in the middle of a row, on its last tile, and on two consecutive tiles.

    softmax_scale = ln 2 makes one logit unit one binade; each row has four 64-key tiles.
    """
    torch.manual_seed(11)
    t, jump = threshold, 10.0  # E4M3 represents every level below
    levels = (
        (0, t - 2, t - 2, t - 2),
        (0, t - 2 + jump, t - 2 + jump, t - 2 + jump),
        (0, 0, 0, t - 2 + jump),
        (0, t - 2 + jump, t - 2 + 2 * jump, t - 2 + 2 * jump),
    )
    rows, topk = len(levels), 256
    capacity = 513  # the plan capacity shared with the other row-persistent tests
    q = torch.randn(rows, 96, 576, device="cuda") * 0.1
    q[..., 0] = 1
    q[..., 512:] = 0
    kv = torch.randn(rows * topk, 576, device="cuda") * 0.1
    for r, row_levels in enumerate(levels):
        for tile, level in enumerate(row_levels):
            start = r * topk + tile * 64
            kv[start : start + 64, 0] = level
    q, kv = q.to(torch.float8_e4m3fn), kv.to(torch.float8_e4m3fn)
    indices = torch.full((rows, capacity), -1, device="cuda", dtype=torch.int32)
    indices[:, :topk] = torch.arange(rows * topk, device="cuda").view(rows, -1)
    lengths = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    softmax_scale = 0.6931471805599453
    w = _row_persistent_plan(rows, capacity, threshold)
    assert w.state["row_persistent"] is not None
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    out = w.run(q, kv, indices, lengths, qo_indptr=offsets, softmax_scale=softmax_scale)
    _check_row_persistent(
        q, kv, indices, lengths, out, threshold, softmax_scale=softmax_scale
    )


@_REQUIRES_ROW_PERSISTENT
@pytest.mark.parametrize("threshold", [4.0, 8.0])
def test_row_persistent_fp8_probability_residual(
    threshold, any_row_count, row_persistent_launches
):
    """Peaked rows put most E4M3 probabilities of the threshold-shifted window into
    subnormals; the E5M2 residual restores them. Flat rows (no subnormal tile) keep the
    E4M3-only result exactly, so the second PV group is skipped there."""
    torch.manual_seed(3)
    rows, topk = 40, 2048
    q = (torch.randn(rows, 96, 576, device="cuda") * 6).to(torch.float8_e4m3fn)
    pool = torch.randn(rows * topk, 576, device="cuda").to(torch.float8_e4m3fn)
    indices = torch.stack(
        [r * topk + torch.randperm(topk, device="cuda") for r in range(rows)]
    ).to(torch.int32)
    lengths = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    ref, _, bound = _reference(
        q,
        pool.reshape(-1, 1, 576),
        None,
        indices,
        lengths=lengths,
        softmax_scale=_D576_SCALE,
        p_scale=448.0 * 2.0**-threshold,
    )
    err = {}
    for residual in (False, True):
        w = _row_persistent_plan(rows, topk, threshold, residual=residual)
        assert w.state["row_persistent"].p_residual is residual
        out = w.run(
            q, pool, indices, lengths, qo_indptr=offsets, softmax_scale=_D576_SCALE
        )
        assert torch.isfinite(out.float()).all()
        err[residual] = (out.double() - ref).abs()
    assert row_persistent_launches == [rows, rows]
    assert (err[True] <= bound).all()
    assert err[True].max() <= 0.5 * err[False].max()

    # Flat rows: no tile has subnormal E4M3 P, so the residual path is bit-identical.
    flat = (torch.randn(rows, 96, 576, device="cuda") * 0.25).to(torch.float8_e4m3fn)
    outs = []
    for residual in (False, True):
        w = _row_persistent_plan(rows, topk, threshold, residual=residual)
        outs.append(
            w.run(
                flat,
                pool,
                indices,
                lengths,
                qo_indptr=offsets,
                softmax_scale=_D576_SCALE,
            )
        )
    assert torch.equal(outs[0], outs[1])


@_REQUIRES_ROW_PERSISTENT
def test_row_persistent_fp8_probability_residual_flushed(
    any_row_count, row_persistent_launches
):
    """Score-ordered keys: each row's first key sits 12 binades above 2047 background keys
    that carry a third of its mass. At T = 8 every background P (1.75 * 2**-12) rounds to
    E4M3 zero, so their tiles have no subnormal byte; the residual must still cover them.
    Output channel 1 holds only the background (V = 1 there, 0 for the first key); channel 0
    (about 8) carries BF16 output rounding of up to 2**-5 on every path."""
    torch.manual_seed(7)
    rows, topk, threshold = 40, 2048, 8.0
    q = torch.randn(rows, 96, 576, device="cuda") * 0.05
    q[..., 0] = 1
    q[..., 512:] = 0
    pool = torch.randn(rows * topk, 576, device="cuda") * 0.05
    pool[:, 0], pool[:, 1] = 0, 1
    first = torch.arange(rows, device="cuda") * topk
    pool[first, 0], pool[first, 1] = 12, 0
    q, pool = q.to(torch.float8_e4m3fn), pool.to(torch.float8_e4m3fn)
    indices = torch.arange(rows * topk, device="cuda", dtype=torch.int32).view(rows, -1)
    lengths = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    log2_scale = 0.6931471805599453  # scores in binades
    ref, _, bound = _reference(
        q,
        pool.reshape(-1, 1, 576),
        None,
        indices,
        lengths=lengths,
        softmax_scale=log2_scale,
        p_scale=448.0 * 2.0**-threshold,
    )
    err = {}
    for t, residual in ((threshold, False), (threshold, True), (0.0, False)):
        w = _row_persistent_plan(rows, topk, t, residual=residual)
        out = w.run(
            q, pool, indices, lengths, qo_indptr=offsets, softmax_scale=log2_scale
        )
        assert torch.isfinite(out.float()).all()
        err[t, residual] = (out.double() - ref).abs()
    # T = 0 alone is the split-KV exact path.
    assert row_persistent_launches == [rows, rows]
    background = {key: e[..., 1].max().item() for key, e in err.items()}
    assert background[threshold, False] > 0.25  # without the residual the mass is lost
    assert background[0.0, False] < 0.01
    assert (err[threshold, True] <= bound).all()  # loose: the E4M3 oracle bound
    # The E5M2 residual keeps the background to a few percent (measured 0.016 vs 0.38; the
    # exact path 0.0025: background keys only get E5M2's 2 mantissa bits).
    assert background[threshold, True] <= 0.1 * background[threshold, False]


@_REQUIRES_ROW_PERSISTENT
def test_row_persistent_residual_fallback_runs_exact(row_persistent_launches):
    """A residual plan below the row-persistent minimum runs split-KV exact (T = 0), since
    split-KV has no residual, rather than at the plan's T without it."""
    rows, topk = 8, 2048
    q, kv, indices, lengths = _d576_inputs(rows, 96, topk, pool=4096, seed=4)
    q = (q.float().view(rows, 96, 576) * 12).to(torch.float8_e4m3fn)
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    outs = {}
    for t, residual in ((8.0, True), (0.0, False), (8.0, False)):
        w = _row_persistent_plan(rows, topk, t, residual=residual)
        assert w.state["row_persistent"] is None
        outs[t, residual] = w.run(
            q, kv, indices, lengths, qo_indptr=offsets, softmax_scale=_D576_SCALE
        )
    assert row_persistent_launches == []
    assert torch.equal(outs[8.0, True], outs[0.0, False])
    assert not torch.equal(outs[8.0, True], outs[8.0, False])


@_REQUIRES_ROW_PERSISTENT
def test_row_persistent_residual_lse_fallback_runs_exact(
    any_row_count, row_persistent_launches
):
    """A residual plan that compiled the row-persistent schedule still runs split-KV
    exact (T = 0) for launches it cannot serve, here one with a caller ``lse``."""
    rows, topk = 8, 2048
    q, kv, indices, lengths = _d576_inputs(rows, 96, topk, pool=4096, seed=4)
    q = (q.float().view(rows, 96, 576) * 12).to(torch.float8_e4m3fn)
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    outs = {}
    for t, residual in ((8.0, True), (0.0, False), (8.0, False)):
        w = _row_persistent_plan(rows, topk, t, residual=residual)
        assert (w.state["row_persistent"] is not None) is (t > 0)
        lse = torch.empty(rows, 96, device="cuda")
        out = w.run(
            q,
            kv,
            indices,
            lengths,
            qo_indptr=offsets,
            softmax_scale=_D576_SCALE,
            lse=lse,
        )
        outs[t, residual] = (out, lse)
    assert row_persistent_launches == []
    assert torch.equal(outs[8.0, True][0], outs[0.0, False][0])
    assert torch.equal(outs[8.0, True][1], outs[0.0, False][1])
    assert not torch.equal(outs[8.0, True][0], outs[8.0, False][0])


def test_residual_fallback_threshold_follows_eligibility():
    """Residual plans build their split-KV kernel exact only when the SM107 H96
    row-persistent schedule could serve them; every other plan keeps T (SM100 / SM103,
    other head counts, a planned LSE). Nothing is compiled, so it also runs on the SM100 /
    SM103 lanes that skip the row-persistent tests."""
    sm107 = _row_persistent_target()

    def split_kv_threshold(heads, residual, **kwargs):
        w = BatchSparseMLADecodePagedTSWrapper()
        w.plan(
            torch.device("cuda"),
            1,
            heads,
            max_topk=2048,
            max_q_len=8,
            packed_query=True,
            q_dtype=torch.float8_e4m3fn,
            tuning=MLAAttentionTuning(
                softmax_rescale_threshold_log2=8.0,
                fp8_probability_residual=residual,
            ),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            compile=False,
            **kwargs,
        )
        return w.state["compile_spec"].kernel.softmax_rescale_threshold_log2

    assert split_kv_threshold(96, False) == 8.0
    assert split_kv_threshold(96, True) == (0.0 if sm107 else 8.0)
    assert split_kv_threshold(96, True, return_lse=True) == 8.0
    assert split_kv_threshold(32, True) == 8.0


@_REQUIRES_ROW_PERSISTENT
@pytest.mark.parametrize(
    "threshold, residual", [(4.0, False), (8.0, True), (0.0, True)]
)
def test_row_persistent_short_rows(threshold, residual, row_persistent_launches):
    """Rows of 0-2 tiles let softmax finish a row before the epilogue reads the previous
    row's normalization; repeated launches stay exact and identical. About twelve rows
    per CTA wrap the eight-entry row-id ring. T = 0 with the residual is the scaled-PV
    exact path; T = 8 with the residual uses peaked rows (Q x 6, about 3 binades of score
    spread) so that short tiles carry flushed P and run the second PV group (a smoke test
    of that group under the row-id ring: the bound tolerates a skipped residual; the
    flushed-P test checks that it is applied)."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows, topk = 12 * sms + 5, 128
    q, kv, indices, lengths = _d576_inputs(rows, 96, topk, 0.1, pool=4096)
    q = q.view(rows, 96, 576)
    if residual and threshold > 0:
        q = (q.float() * 6).to(torch.float8_e4m3fn)
    lengths = torch.randint(0, topk + 1, (rows,), device="cuda", dtype=torch.int32)
    w = _row_persistent_plan(rows, topk, threshold, residual=residual)
    assert w.state["row_persistent"].scaled_pv is (threshold == 0.0)
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    out = torch.empty(rows, 96, 512, device="cuda", dtype=torch.bfloat16)
    kwargs = dict(qo_indptr=offsets, softmax_scale=_D576_SCALE, out=out)
    w.run(q, kv, indices, lengths, **kwargs)
    first = out.clone()
    for _ in range(3):
        w.run(q, kv, indices, lengths, validate=False, **kwargs)
        assert torch.equal(out.view(torch.int16), first.view(torch.int16))
    assert row_persistent_launches == [rows] * 4
    sample = torch.arange(0, rows, 7, device="cuda")
    _check_row_persistent(
        q[sample],
        kv,
        indices[sample],
        lengths[sample],
        out[sample],
        threshold,
        scaled_pv=residual and threshold == 0.0,
        softmax_scale=_D576_SCALE,
    )


@_REQUIRES_ROW_PERSISTENT
@pytest.mark.parametrize("qmul", [6.0, 0.25])
def test_row_persistent_exact_scaled_pv(qmul, any_row_count, row_persistent_launches):
    """T = 0 with the residual: exact rescaling applied inside a block-scaled PV (no O^T
    rescales). Its error stays within the E4M3 bound and about at or below the exact
    path's (T = 0 alone, the other schedules; 10 % slack for the seed). Row 1 has a key
    aligned with head 0's query whose score is about 80 (qmul 0.25) or 220 (qmul 6)
    binades above its first tile's maximum,
    beyond the 32-binade reference range, so that head's reference moves (an O^T rescale);
    row 2 starts with two fully masked tiles."""
    torch.manual_seed(5)
    rows, topk = 40, 2048
    q = (torch.randn(rows, 96, 576, device="cuda") * qmul).to(torch.float8_e4m3fn)
    pool = torch.randn(rows * topk, 576, device="cuda").to(torch.float8_e4m3fn)
    indices = torch.stack(
        [r * topk + torch.randperm(topk, device="cuda") for r in range(rows)]
    ).to(torch.int32)
    spike = int(indices[1, 1000])
    lift = 1.0 if qmul > 1 else 8.0
    pool[spike, :512] = (torch.sign(q[1, 0, :512].float()) * lift).to(pool.dtype)
    pool[spike, 512:] = 0
    indices[2, :128] = -1
    lengths = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    ref, _, bound = _reference(
        q,
        pool.reshape(-1, 1, 576),
        None,
        indices,
        lengths=lengths,
        softmax_scale=_D576_SCALE,
        p_scale=224.0,
    )
    w = _row_persistent_plan(rows, topk, 0.0, residual=True)
    assert w.state["row_persistent"].scaled_pv
    out = w.run(q, pool, indices, lengths, qo_indptr=offsets, softmax_scale=_D576_SCALE)
    assert row_persistent_launches == [rows]
    exact = _row_persistent_plan(rows, topk, 0.0)
    assert exact.state["row_persistent"] is None
    out_exact = exact.run(
        q, pool, indices, lengths, qo_indptr=offsets, softmax_scale=_D576_SCALE
    )
    assert torch.isfinite(out.float()).all()
    err = (out.double() - ref).abs()
    assert (err <= bound).all()
    assert err.max() <= 1.1 * (out_exact.double() - ref).abs().max()


@_REQUIRES_ROW_PERSISTENT
@pytest.mark.parametrize(
    "threshold, residual", [(4.0, False), (8.0, True), (0.0, True)]
)
def test_row_persistent_takeover_graph(threshold, residual, row_persistent_launches):
    """About twelve rows per CTA through CLC take-over: multi-tile rows with corrections,
    tail tiles (top-k 513), holes and empty rows, eagerly and in graph replays with
    changed routes. T = 0 with the residual runs the anchor moves through the scaled PV."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows, topk = 12 * sms + 5, 513
    q, kv, indices, lengths = _d576_inputs(rows, 96, topk, 0.1, pool=8192, seed=3)
    # Channel 0 of every head scores pool rows 8190 / 8191 at +64 / +128 over the rest
    # (softmax_scale 1/16): every third row moves anchors on tile 1 (about 4.5 binades over
    # the first tile's maximum, so most heads but not all) and again on tile 4 (about 5.8),
    # each an O^T correction.
    q = q.float().view(rows, 96, 576)
    q[..., 0] = 1
    q = q.to(torch.float8_e4m3fn)
    kv[8190, 0], kv[8191, 0] = 64, 128
    g = torch.Generator(device="cuda").manual_seed(5)
    lengths = torch.randint(
        0, topk + 1, (rows,), device="cuda", dtype=torch.int32, generator=g
    )
    lengths[1::50] = 0
    lengths[::3] = topk
    indices[::3, 64], indices[::3, 4 * 64] = 8190, 8191
    w = _row_persistent_plan(rows, topk, threshold, residual=residual)
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    out = torch.empty(rows, 96, 512, device="cuda", dtype=torch.bfloat16)

    def run(checked=False):
        w.run(
            q,
            kv,
            indices,
            lengths,
            qo_indptr=offsets,
            softmax_scale=_D576_SCALE,
            out=out,
            validate=checked,
        )

    sample = torch.arange(0, rows, 11, device="cuda")

    def check():
        _check_row_persistent(
            q[sample],
            kv,
            indices[sample],
            lengths[sample],
            out[sample],
            threshold,
            scaled_pv=residual and threshold == 0.0,
            softmax_scale=_D576_SCALE,
        )

    run(checked=True)
    assert row_persistent_launches == [rows]
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for step in range(2):
        indices.copy_(indices.roll(1 + step, dims=0))
        lengths.copy_(lengths.roll(7))
        graph.replay()
        first = out.clone()
        graph.replay()
        assert torch.equal(out.view(torch.int16), first.view(torch.int16))
        check()


@_REQUIRES_ROW_PERSISTENT
def test_row_persistent_dispatch(row_persistent_launches):
    """One plan serves small launches, caller-LSE launches and tiny output scales with
    the split-KV schedules, and launches from the row threshold with the row-persistent
    one; graphs captured on both sides replay in turn."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    capacity, topk = (
        sparse_policy.resolve_row_persistent_min_rows(sms, 513) + 16,
        513,
    )
    q, kv, indices, lengths = _d576_inputs(capacity, 96, topk, 0.1, pool=4096)
    q = q.view(capacity, 96, 576)
    w = _row_persistent_plan(capacity, topk)
    graphs, outs = [], []
    for rows in (16, capacity):
        offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
        out = torch.empty(rows, 96, 512, device="cuda", dtype=torch.bfloat16)

        def run(rows=rows, offsets=offsets, out=out):
            w.run(
                q[:rows],
                kv,
                indices[:rows],
                lengths[:rows],
                qo_indptr=offsets,
                softmax_scale=_D576_SCALE,
                out=out,
                validate=False,
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graphs.append(graph)
        outs.append(out)
    assert row_persistent_launches == [capacity, capacity]
    for step in range(4):
        if step == 2:
            q.copy_((q.float() * 0.75).to(torch.float8_e4m3fn))
            lengths.copy_(lengths.roll(5))
        graphs[step % 2].replay()
        graphs[(step + 1) % 2].replay()
        for rows, out in zip((16, capacity), outs, strict=True):
            _check_row_persistent(
                q[:rows],
                kv,
                indices[:rows],
                lengths[:rows],
                out,
                4.0,
                softmax_scale=_D576_SCALE,
            )
    row_persistent_launches.clear()
    offsets = torch.tensor([0, capacity], device="cuda", dtype=torch.int32)
    lse = torch.empty(capacity, 96, device="cuda", dtype=torch.float32)
    w.run(
        q, kv, indices, lengths, qo_indptr=offsets, softmax_scale=_D576_SCALE, lse=lse
    )
    tiny = w.run(
        q,
        kv,
        indices,
        lengths,
        qo_indptr=offsets,
        softmax_scale=_D576_SCALE,
        output_scale=2.0**-140,
    )
    assert row_persistent_launches == []
    assert torch.isfinite(tiny.float()).all()


@_REQUIRES_ROW_PERSISTENT
def test_row_persistent_extreme_scales(any_row_count):
    """A 2**24 score scale keeps one live key at weight one (anchors are kept in
    dot-product units)."""
    q = torch.ones(1, 96, 576, device="cuda")
    # Heads 0 and 1 score +578 and -578 against pool row 0.
    q[0, 0, 0] = 3
    q[0, 1] = -q[0, 0]
    q = q.to(torch.float8_e4m3fn)
    pool = torch.ones(2, 576, device="cuda").to(torch.float8_e4m3fn)
    indices = torch.full((1, 128), -1, dtype=torch.int32, device="cuda")
    indices[0, 64] = 0
    lengths = torch.tensor([128], dtype=torch.int32, device="cuda")
    offsets = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    w = _row_persistent_plan(1, 128)
    out = w.run(
        q,
        pool,
        indices,
        lengths,
        qo_indptr=offsets,
        softmax_scale=2.0**24,
        output_scale=1.0,
    )
    torch.testing.assert_close(
        out.float(), torch.ones_like(out.float()), rtol=0, atol=0
    )


@_REQUIRES_ROW_PERSISTENT
def test_row_persistent_pdl_late_inputs(any_row_count):
    """With PDL, every launch reads Q, indices and lengths only after its dependency wait.

    A predecessor releases the kernel at entry, poisons Q (NaN), the indices (-1) and
    the lengths (0), and restores them about a millisecond later.
    """
    if not _pdl_window_is_open():
        pytest.skip("PDL dependents do not overlap their predecessor on this setup")
    rows, topk = 40, 513
    q, kv, indices, lengths = _d576_inputs(rows, 96, topk, 0.2, pool=4096)
    q = q.view(rows, 96, 576)
    w = _row_persistent_plan(rows, topk, enable_pdl=True)
    compiled = w.state["row_persistent_compiled"]
    predecessor = _pdl_predecessor()

    def late(*args):
        # Positional ABI: Q, pool, indices, lengths, out, softmax scale, output scale.
        poisons = ((args[0], 0xFF), (args[2], 0xFF), (args[3], 0))
        regions = [(_byte_span(t), value) for t, value in poisons]
        saved = [region.clone() for region, _ in regions]
        for region, value in regions:
            region.fill_(value)
        predecessor.restore_late(
            [region for region, _ in regions], saved, _PDL_SPIN_CYCLES
        )
        return compiled(*args)

    w.state["row_persistent_compiled"] = late
    offsets = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    out = torch.empty(rows, 96, 512, device="cuda", dtype=torch.bfloat16)

    def run():
        w.run(
            q,
            kv,
            indices,
            lengths,
            qo_indptr=offsets,
            softmax_scale=_D576_SCALE,
            out=out,
            validate=False,
        )

    run()
    torch.cuda.synchronize()
    _check_row_persistent(q, kv, indices, lengths, out, 4.0, softmax_scale=_D576_SCALE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    _check_row_persistent(q, kv, indices, lengths, out, 4.0, softmax_scale=_D576_SCALE)
