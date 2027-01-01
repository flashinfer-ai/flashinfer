# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SM90 FA3 query-head packing, including tails and retained CUDA graphs."""

from itertools import accumulate
import math

import pytest
import torch

import flashinfer
from flashinfer.jit.attention.variants import attention_sink_decl
from flashinfer.utils import ceil_div, get_device_sm_count, is_sm90a_supported


@pytest.fixture(autouse=True)
def require_hopper():
    if not torch.cuda.is_available() or not is_sm90a_supported(torch.device("cuda")):
        pytest.skip("Requires SM90a")
    torch.manual_seed(83)


def _indptr(lengths):
    return torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)


def _workspace():
    return torch.empty(8 << 20, device="cuda", dtype=torch.uint8)


def _make_wrapper(page_size, layout="NHD", backend="fa3", workspace=None, **kwargs):
    cls = (
        flashinfer.BatchPrefillWithRaggedKVCacheWrapper
        if page_size is None
        else flashinfer.BatchPrefillWithPagedKVCacheWrapper
    )
    return cls(
        _workspace() if workspace is None else workspace,
        layout,
        backend=backend,
        **kwargs,
    )


def _metadata(q_lens, kv_lens, page_size, shift=1):
    if page_size is None:
        return dict(qo_indptr=_indptr(q_lens), kv_indptr=_indptr(kv_lens))
    pages = [ceil_div(n, page_size) for n in kv_lens]
    return dict(
        qo_indptr=_indptr(q_lens),
        paged_kv_indptr=_indptr(pages),
        paged_kv_indices=torch.arange(sum(pages), dtype=torch.int32).roll(shift),
        paged_kv_last_page_len=torch.tensor(
            [(n - 1) % page_size + 1 if n else 0 for n in kv_lens], dtype=torch.int32
        ),
    )


def _kv_data(kv_lens, page_size, layout, heads, dim, dtype):
    if page_size is None:
        shape = (sum(kv_lens), heads, dim)
        if layout == "HND":
            shape = (heads, sum(kv_lens), dim)
    else:
        shape = (sum(ceil_div(n, page_size) for n in kv_lens), page_size, heads, dim)
        if layout == "HND":
            shape = (shape[0], heads, page_size, dim)
    return tuple(torch.randn(shape, dtype=dtype, device="cuda") for _ in range(2))


def _unpage(cache, metadata, kv_lens, layout):
    if "paged_kv_indices" not in metadata:
        return cache.transpose(0, 1) if layout == "HND" else cache
    ids = metadata["paged_kv_indices"].to(device=cache.device, dtype=torch.long)
    pages = cache.index_select(0, ids)
    if layout == "HND":
        pages = pages.transpose(1, 2)
    counts = metadata["paged_kv_indptr"].diff().tolist()
    return torch.cat(
        [
            chunk.flatten(0, 1)[:n]
            for chunk, n in zip(pages.split(counts), kv_lens, strict=True)
        ]
    )


def _check(q, kv, metadata, layout, kv_lens, out, lse, causal, window, cap):
    k, v = (_unpage(t, metadata, kv_lens, layout) for t in kv)
    group = q.size(1) // k.size(1)
    q_lens = metadata["qo_indptr"].diff().tolist()
    q_offset = kv_offset = 0
    for nq, nk in zip(q_lens, kv_lens, strict=True):
        rows = slice(q_offset, q_offset + nq)
        keys = slice(kv_offset, kv_offset + nk)
        q_offset += nq
        kv_offset += nk
        if not nq:
            continue
        query = q[rows].double().transpose(0, 1)
        key = k[keys].double().transpose(0, 1).repeat_interleave(group, 0)
        value = v[keys].double().transpose(0, 1).repeat_interleave(group, 0)
        scores = (query @ key.transpose(1, 2)) / q.size(-1) ** 0.5
        if cap:
            scores = cap * (scores / cap).tanh()
        right = torch.arange(nq, device=q.device)[:, None] + nk - nq
        pos = torch.arange(nk, device=q.device)
        if causal:
            scores.masked_fill_(pos > right, -torch.inf)
        if window >= 0:
            scores.masked_fill_(pos < right - window, -torch.inf)
        ref_lse = scores.logsumexp(-1).T
        ref_out = (scores.softmax(-1).nan_to_num() @ value).transpose(0, 1)
        tol = 0.015 if q.dtype == torch.bfloat16 else 0.002
        torch.testing.assert_close(out[rows].double(), ref_out, atol=tol, rtol=tol)
        torch.testing.assert_close(lse[rows].double(), ref_lse, atol=0.001, rtol=0.001)
        assert torch.count_nonzero(out[rows][ref_lse.isneginf()]) == 0


@pytest.mark.parametrize(
    "page_size,layout",
    [(p, l) for p in (None, 1, 16, 64) for l in ("NHD", "HND")],
)
@pytest.mark.parametrize(
    "group,dim,dtype,nq,nk,causal,window,cap,tile",
    [
        (8, 128, torch.float16, 8, 539, True, 97, 0.0, 64),
        (4, 64, torch.bfloat16, 16, 273, False, -1, 0.0, 64),
        (3, 256, torch.float16, 19, 175, True, 31, 2.0, 64),
        (6, 64, torch.bfloat16, 43, 389, False, -1, 0.0, 128),
        (3, 128, torch.float16, 64, 463, True, 97, 0.0, 128),
        (4, 256, torch.float16, 64, 235, True, 31, 2.0, 128),
        (6, 128, torch.bfloat16, 64, 497, False, 128, 2.0, 128),
        (1, 128, torch.float16, 64, 197, True, 97, 0.0, 128),
    ],
)
def test_hopper_pack_gqa(
    page_size, layout, group, dim, dtype, nq, nk, causal, window, cap, tile
):
    # Include an empty request, entirely masked tiles, and a partially masked tile.
    q_lens, kv_lens = [nq, 0, nq, 3], [nk, 13, 1, 0]
    if tile == 128 and group > 1:
        sm_count = get_device_sm_count(torch.device("cuda"))
        t128 = sum(ceil_div(q * group, 128) for q in q_lens)
        t64 = sum(ceil_div(q * group, 64) for q in q_lens)
        hk = max(2, ceil_div(sm_count + 1, t64))
        while (
            hk <= 64
            and ceil_div(hk * t64, sm_count) * 11 <= ceil_div(hk * t128, sm_count) * 20
        ):
            hk += 1
        if ceil_div(hk * t64, sm_count) * 11 <= ceil_div(hk * t128, sm_count) * 20:
            hk = 1
        if ceil_div(hk * t64, sm_count) * 11 <= ceil_div(hk * t128, sm_count) * 20:
            pytest.skip(f"no hk keeps CTA_Q=128 on sm_count={sm_count}")
    else:
        hk = 2
    hq = hk * group
    metadata = _metadata(q_lens, kv_lens, page_size)
    wrapper = _make_wrapper(page_size, layout, backend="fa3")
    wrapper.plan(
        **metadata,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=causal,
        window_left=window,
        logits_soft_cap=cap,
        q_data_type=dtype,
    )
    assert list(wrapper._plan_info)[8:11] == [0, tile, int(group > 1)]
    # Both physical strides differ from those of compact NHD tensors.
    shape = (sum(q_lens), hq + 1, dim + 8)
    q = torch.randn(shape, dtype=dtype, device="cuda")[:, :hq, :dim]
    storage = torch.full(shape, torch.nan, dtype=dtype, device="cuda")
    out = storage[:, :hq, :dim]
    kv = _kv_data(kv_lens, page_size, layout, hk, dim, dtype)
    args = kv if page_size is None else (kv,)
    _, lse = wrapper.run(q, *args, out=out, return_lse=True, lse_base="ln")
    _check(q, kv, metadata, layout, kv_lens, out, lse, causal, window, cap)
    assert storage[:, hq:].isnan().all()
    assert storage[:, :, dim:].isnan().all()


@pytest.mark.parametrize("page_size", [None, 16])
def test_packed_empty_kv(page_size):
    q_lens, kv_lens = [8, 0, 3], [0, 0, 0]
    metadata = _metadata(q_lens, kv_lens, page_size)
    q = torch.randn(sum(q_lens), 16, 128, device="cuda", dtype=torch.float16)
    kv = _kv_data(kv_lens, page_size, "NHD", 2, 128, q.dtype)
    wrapper = _make_wrapper(page_size, backend="fa3")
    if page_size is None:
        args = kv
    else:
        metadata["page_size"] = page_size
        args = (kv,)
    wrapper.plan(
        **metadata, num_qo_heads=16, num_kv_heads=2, head_dim_qk=128, causal=True
    )
    assert list(wrapper._plan_info)[8:11] == [0, 64, 1]
    out = torch.full_like(q, torch.nan)
    lse = torch.full(q.shape[:2], torch.nan, device=q.device)
    wrapper.run(q, *args, out=out, lse=lse, return_lse=True)
    assert torch.count_nonzero(out) == 0
    assert lse.isneginf().all()


@pytest.mark.parametrize("page_size", [None, 16])
def test_packed_rejects_misaligned_views(page_size):
    q_lens, kv_lens = [8], [64]
    hq, hk, dim = 16, 2, 128
    metadata = _metadata(q_lens, kv_lens, page_size)
    wrapper = _make_wrapper(page_size, backend="fa3")
    wrapper.plan(
        **metadata,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=torch.float16,
    )
    assert list(wrapper._plan_info)[8:11] == [0, 64, 1]
    kv = _kv_data(kv_lens, page_size, "NHD", hk, dim, torch.float16)
    args = kv if page_size is None else (kv,)
    aligned_q = torch.randn(8, hq, dim, dtype=torch.float16, device="cuda")
    # Unaligned base pointer and head stride (2 bytes off 16-byte boundary).
    bad_q = torch.randn(8, hq, dim + 1, dtype=torch.float16, device="cuda")[
        :, :, 1 : dim + 1
    ]
    with pytest.raises(Exception, match="PACK_GQA"):
        wrapper.run(bad_q, *args)
    # Non-unit innermost stride.
    strided_q = torch.randn(8, hq, dim * 2, dtype=torch.float16, device="cuda")[
        :, :, ::2
    ]
    with pytest.raises(Exception, match="PACK_GQA"):
        wrapper.run(strided_q, *args)
    # Misaligned output view.
    bad_out = torch.empty(8, hq, dim + 1, dtype=torch.float16, device="cuda")[
        :, :, 1 : dim + 1
    ]
    with pytest.raises(Exception, match="PACK_GQA"):
        wrapper.run(aligned_q, *args, out=bad_out)


@pytest.mark.parametrize("page_size", [None, 16])
def test_empty_query_validates_lse_shape(page_size):
    metadata = _metadata([0], [16], page_size)
    wrapper = _make_wrapper(page_size, backend="fa3")
    wrapper.plan(
        **metadata,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=16,
        num_kv_heads=2,
        head_dim_qk=128,
        causal=True,
    )
    q = torch.empty(0, 16, 128, device="cuda", dtype=torch.float16)
    kv = _kv_data([16], page_size, "NHD", 2, 128, q.dtype)
    args = kv if page_size is None else (kv,)
    out, lse = wrapper.run(q, *args, return_lse=True)
    assert out.shape == (0, 16, 128)
    assert lse.shape == (0, 16)
    bad_lse = torch.empty(1, 16, device="cuda", dtype=torch.float32)
    with pytest.raises((ValueError, RuntimeError)):
        wrapper.run(q, *args, lse=bad_lse, return_lse=True)


@pytest.mark.parametrize("page_size", [None, 16])
@pytest.mark.parametrize("nq,tile", [(8, 64), (16, 128)])
def test_packed_graph_replan(page_size, nq, tile):
    # Exceed SM count to exercise multi-phase barrier flips; keep CTA_Q=128 preferred for tile=128.
    sm_count = get_device_sm_count(torch.device("cuda"))
    hk, hq, dim = 8, 64, 128
    groups = max(1, (2 * sm_count) // hk // 4)
    if tile == 128:
        while (
            ceil_div(groups * 4 * hk * 2, sm_count) * 11
            <= ceil_div(groups * 4 * hk, sm_count) * 20
        ):
            groups += 1
    batch = groups * 4
    q_lens, kv_lens = [nq] * batch, [33, 0, 65, 47] * groups
    metadata = _metadata(q_lens, kv_lens, page_size)
    buffers = {
        name + "_buf": torch.empty_like(t, device="cuda")
        for name, t in metadata.items()
    }
    wrapper = _make_wrapper(
        page_size,
        backend="fa3" if page_size is None else "auto",
        use_cuda_graph=True,
        **buffers,
    )

    def plan(meta):
        wrapper.plan(
            **meta,
            **({} if page_size is None else dict(page_size=page_size)),
            num_qo_heads=hq,
            num_kv_heads=hk,
            head_dim_qk=dim,
            causal=True,
            q_data_type=torch.float16,
        )
        assert wrapper._backend == "fa3"
        return list(wrapper._plan_info)

    q = torch.randn(sum(q_lens), hq, dim, device="cuda", dtype=torch.float16)
    kv = _kv_data(kv_lens, page_size, "NHD", hk, dim, q.dtype)
    args = kv if page_size is None else (kv,)
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)

    def run():
        wrapper.run(q, *args, out=out, lse=lse, return_lse=True, lse_base="ln")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        initial = plan(metadata)
        assert initial[8:11] == [0, tile, 1]
        run()
        with torch.cuda.graph(graph, stream=stream):
            run()
        for phase, lens in enumerate(
            ([0, 4 * nq - 2, 2, 0] * groups, [1] * len(q_lens), q_lens)
        ):
            lengths = kv_lens[::-1] if phase != 2 else kv_lens
            meta = _metadata(lens, lengths, page_size, shift=phase + 2)
            assert plan(meta) == initial
            q.normal_()
            out.fill_(torch.nan)
            lse.fill_(torch.nan)
            graph.replay()
            _check(q, kv, meta, "NHD", lengths, out, lse, True, -1, 0)
            assert out[sum(lens) :].isnan().all()
            assert lse[sum(lens) :].isnan().all()
    stream.synchronize()


@pytest.mark.parametrize("page_size", [None, 16])
@pytest.mark.parametrize("batch,nq", [(32, 16), (16, 32)])
def test_packed_wave_occupancy_cta64(page_size, batch, nq):
    sm_count = get_device_sm_count(torch.device("cuda"))
    group, dim = 8, 128
    tiles_64_per_head = batch * ceil_div(nq * group, 64)
    hk = 1
    if tiles_64_per_head > sm_count:
        pytest.skip(
            f"requires >= {tiles_64_per_head} SMs for single-wave CTA_Q=64, got {sm_count}"
        )
    hq = hk * group
    q_lens = [nq] * batch
    # Run multiple KV stages through the 3-stage CTA_Q=64 pipeline.
    kv_lens = [512 + (i % 4) * 128 for i in range(batch)]
    metadata = _metadata(q_lens, kv_lens, page_size)
    wrapper = _make_wrapper(page_size, "NHD", backend="fa3")
    wrapper.plan(
        **metadata,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=torch.bfloat16,
    )
    assert wrapper._backend == "fa3"
    assert list(wrapper._plan_info)[8:11] == [0, 64, 1]
    q = torch.randn(sum(q_lens), hq, dim, dtype=torch.bfloat16, device="cuda")
    kv = _kv_data(kv_lens, page_size, "NHD", hk, dim, q.dtype)
    args = kv if page_size is None else (kv,)
    out, lse = wrapper.run(q, *args, return_lse=True, lse_base="ln")
    _check(q, kv, metadata, "NHD", kv_lens, out, lse, True, -1, 0.0)

    # Crossing into a second SM wave at CTA_Q=64 reverts to CTA_Q=128.
    hk_128 = ceil_div(sm_count + 1, tiles_64_per_head)
    wrapper.plan(
        **metadata,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hk_128 * group,
        num_kv_heads=hk_128,
        head_dim_qk=dim,
        causal=True,
        q_data_type=torch.bfloat16,
    )
    assert list(wrapper._plan_info)[8:11] == [0, 128, 1]


@pytest.mark.parametrize("page_size", [None, 16])
def test_packed_sparse_tail_wave_cta64(page_size):
    # Splitting CTA_Q=128 -> CTA_Q=64 selects 64 when both fit in the same SM
    # wave count (ceil_div(tiles_64, sm) <= ceil_div(tiles_128, sm)), and keeps
    # 128 once CTA_Q=64 spills into an extra wave.
    sm_count = get_device_sm_count(torch.device("cuda"))
    wrapper = _make_wrapper(page_size, "NHD", backend="fa3")
    for batch, expected_tile in [(sm_count // 2, 64), (sm_count // 2 + 1, 128)]:
        meta = _metadata([16] * batch, [32] * batch, page_size)
        wrapper.plan(
            **meta,
            **({} if page_size is None else dict(page_size=page_size)),
            num_qo_heads=8,
            num_kv_heads=1,
            head_dim_qk=128,
            causal=True,
            q_data_type=torch.bfloat16,
            disable_split_kv=True,
        )
        assert list(wrapper._plan_info)[8:11] == [0, expected_tile, 1]


def test_packed_schedule_capacity():
    workspace = _workspace()
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, backend="fa3")
    # The exact tile counts tie despite the many empty requests.
    wrapper.plan(_indptr([128, 0, 0, 0]), _indptr([1] * 4), 64, 8, 128)
    assert list(wrapper._plan_info)[8:11] == [0, 128, 0]
    # Packing would exceed the 4096-work limit per KV head.
    wrapper.plan(_indptr([64] * 1025), _indptr([1] * 1025), 64, 8, 128)
    assert list(wrapper._plan_info)[8:11] == [0, 128, 0]
    # Reserve only enough space for a single shared schedule.
    prefix = ceil_div((get_device_sm_count(workspace.device) + 1) * 4, 16) * 16
    wrapper.reset_workspace_buffer(
        workspace, torch.empty(prefix + 7 * 16, dtype=torch.uint8, device="cuda")
    )
    wrapper.plan(_indptr([8] * 4), _indptr([1] * 4), 64, 8, 128)
    assert list(wrapper._plan_info)[8:11] == [1, 128, 0]


@pytest.mark.parametrize("fp8", [False, True])
def test_per_head_variants_stay_unpacked(fp8):
    dtype = torch.float8_e4m3fn if fp8 else torch.float16
    jit_args = (
        None
        if fp8
        else [
            "batch_prefill_attention_sink_f16_swa_False_fa3",
            dtype,
            dtype,
            dtype,
            torch.int32,
            128,
            128,
            ["sink"],
            ["float"],
            ["sm_scale"],
            ["double"],
            "AttentionSink",
            attention_sink_decl["fa3"],
        ]
    )
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        _workspace(), backend="fa3", jit_args=jit_args
    )
    wrapper.plan(
        _indptr([8]),
        _indptr([128]),
        16,
        2,
        128,
        q_data_type=dtype,
        kv_data_type=dtype,
        o_data_type=torch.float16,
    )
    assert list(wrapper._plan_info)[8:11] == [0, 128, 0]
    q = torch.zeros(8, 16, 128, device="cuda", dtype=torch.half).to(dtype)
    k = torch.zeros(128, 2, 128, device=q.device, dtype=torch.half).to(dtype)
    v = torch.ones_like(k, dtype=torch.half).to(dtype)
    if fp8:
        scale = torch.ones(2, device=q.device)
        out = wrapper.run(q, k, v, torch.ones(16, device=q.device), scale, scale)
        ref = torch.ones_like(out)
    else:
        sink = torch.arange(16, device=q.device, dtype=torch.float32)
        out = wrapper.run(q, k, v, sink, 128**-0.5)
        ref = (128 / (128 + sink.exp()))[None, :, None].expand_as(out)
    torch.testing.assert_close(out.float(), ref.float(), atol=0.002, rtol=0.002)

    # Long KV context must also keep FP8 and custom variants (AttentionSink) unsplit.
    wrapper.plan(
        _indptr([8]),
        _indptr([2048]),
        16,
        2,
        128,
        q_data_type=dtype,
        kv_data_type=dtype,
        o_data_type=torch.float16,
    )
    assert list(wrapper._plan_info)[8:11] == [0, 128, 0]
    assert int(wrapper._plan_info[20]) == 0
    k_long = torch.zeros(2048, 2, 128, device=q.device, dtype=torch.half).to(dtype)
    v_long = torch.ones_like(k_long, dtype=torch.half).to(dtype)
    if fp8:
        out_long = wrapper.run(
            q, k_long, v_long, torch.ones(16, device=q.device), scale, scale
        )
        ref_long = torch.ones_like(out_long)
    else:
        out_long = wrapper.run(q, k_long, v_long, sink, 128**-0.5)
        ref_long = (2048 / (2048 + sink.exp()))[None, :, None].expand_as(out_long)
    torch.testing.assert_close(
        out_long.float(), ref_long.float(), atol=0.002, rtol=0.002
    )


def test_custom_variant_logical_coordinates():
    # One surviving key per row makes O identify the mask's key and LSE
    # identify the coordinates seen by the transform, across two KV tiles.
    variant = r"""
#include <flashinfer/attention/hopper/variants.cuh>
struct IndexedAttention : StandardAttention {
  using StandardAttention::StandardAttention;
  REGISTER_LOGITS_MASK(params, b, i, j, h, k, {
    return j == 200 * b + 6 * i + h + k;
  })
  REGISTER_LOGITS_TRANSFORM(params, logits, b, i, j, h, k, {
    return float(j + 16 * b + 2 * i + h + 4 * k);
  })
};
"""
    dtype = torch.float16
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        _workspace(),
        backend="fa3",
        jit_args=[
            "batch_prefill_indexed_attention_f16_fa3",
            dtype,
            dtype,
            dtype,
            torch.int32,
            128,
            128,
            [],
            [],
            ["sm_scale"],
            ["double"],
            "IndexedAttention",
            variant,
        ],
    )
    wrapper.plan(_indptr([8, 8]), _indptr([261, 261]), 16, 2, 128)
    assert list(wrapper._plan_info)[8:11] == [0, 128, 0]
    q = torch.zeros(16, 16, 128, device="cuda", dtype=dtype)
    k = torch.zeros(522, 2, 128, device="cuda", dtype=dtype)
    v = torch.arange(261, device=q.device, dtype=dtype).repeat(2)
    v = v[:, None, None].expand_as(k).contiguous()
    out, lse = wrapper.run(q, k, v, 1.0, return_lse=True, lse_base="ln")
    row = torch.arange(16, device=q.device)[:, None]
    batch, pos = row // 8, row % 8
    head = torch.arange(16, device=q.device)
    kv_head = head // 8
    key = 200 * batch + 6 * pos + head + kv_head
    score = key + 16 * batch + 2 * pos + head + 4 * kv_head
    torch.testing.assert_close(out, key.to(dtype)[:, :, None].expand_as(out))
    torch.testing.assert_close(lse, score.float(), atol=0.001, rtol=0.00001)


@pytest.mark.parametrize("page_size", [None, 16])
@pytest.mark.parametrize(
    "q_lens,kv_lens,hq,hk",
    [
        ([1, 512], [1024, 128], 8, 1),
        ([128, 128, 128, 128], [1024, 512, 256, 128], 16, 2),
        ([256, 1, 1, 1], [512, 1024, 256, 128], 4, 4),
    ],
)
def test_hopper_lpt_heterogeneous_schedule(page_size, q_lens, kv_lens, hq, hk):
    dim = 128
    dtype = torch.bfloat16
    metadata = _metadata(q_lens, kv_lens, page_size)
    wrapper = _make_wrapper(page_size, "NHD", backend="fa3")
    wrapper.plan(
        **metadata,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=dtype,
    )
    q = torch.randn(sum(q_lens), hq, dim, dtype=dtype, device="cuda")
    kv = _kv_data(kv_lens, page_size, "NHD", hk, dim, dtype)
    args = kv if page_size is None else (kv,)
    out, lse = wrapper.run(q, *args, return_lse=True, lse_base="ln")
    _check(q, kv, metadata, "NHD", kv_lens, out, lse, True, -1, 0.0)


@pytest.mark.parametrize("hq,hk", [(8, 8), (64, 8)])
def test_hopper_lpt_makespan_invariant(hq, hk):
    # Global LPT places each head's heavy 131k tile on its own SM without stacking light tiles.
    sm_count = get_device_sm_count(torch.device("cuda"))
    if sm_count < 72:
        pytest.skip("Requires at least 72 SMs for makespan separation check")
    q_lens, kv_lens = [1, 512], [131072, 16384]
    metadata = _metadata(q_lens, kv_lens, page_size=None)
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        _workspace(), "NHD", backend="fa3"
    )
    wrapper.plan(
        **metadata,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=128,
        causal=True,
        q_data_type=torch.bfloat16,
        disable_split_kv=True,
    )
    plan_info = list(wrapper._plan_info)
    kv_len_off = plan_info[4]
    work_indptr_off = plan_info[6]
    buf = wrapper._int_workspace_buffer
    work_indptr = (
        buf[work_indptr_off : work_indptr_off + (sm_count + 1) * 4]
        .view(torch.int32)
        .cpu()
        .tolist()
    )
    total_works = work_indptr[-1]
    kv_plan = (
        buf[kv_len_off : kv_len_off + total_works * 4].view(torch.int32).cpu().tolist()
    )
    per_sm_kv = [
        sum(kv_plan[work_indptr[s] : work_indptr[s + 1]]) for s in range(sm_count)
    ]
    assert max(per_sm_kv) == 131072
    heavy_sms = [
        work_indptr[s + 1] - work_indptr[s]
        for s in range(sm_count)
        if 131072 in kv_plan[work_indptr[s] : work_indptr[s + 1]]
    ]
    assert len(heavy_sms) == 8
    assert all(count == 1 for count in heavy_sms)


@pytest.mark.parametrize(
    "metadata_device,use_cuda_graph", [("cpu", False), ("cuda", True)]
)
@pytest.mark.parametrize(
    "batch,nq,hq,hk",
    [
        (32, 16, 8, 1),
        (2, 64, 32, 8),
    ],
)
def test_hopper_fa3_workspace_size_matches_plan(
    metadata_device, use_cuda_graph, batch, nq, hq, hk
):
    page_size = 16
    dim = 128
    q_lens = [nq] * batch
    kv_lens = [256] * batch
    metadata = _metadata(q_lens, kv_lens, page_size)
    if metadata_device == "cuda":
        metadata = {k: v.to("cuda") for k, v in metadata.items()}
    metadata_buffers = (
        {
            name + "_buf": torch.empty_like(value, device="cuda")
            for name, value in metadata.items()
        }
        if use_cuda_graph
        else {}
    )
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _workspace(),
        "NHD",
        backend="fa3",
        use_cuda_graph=use_cuda_graph,
        **metadata_buffers,
    )
    plan_inputs = dict(
        **metadata,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        page_size=page_size,
        causal=True,
        q_data_type=torch.bfloat16,
    )
    float_size, int_size = wrapper.workspace_size(**plan_inputs)
    if use_cuda_graph:
        assert float_size >= 0
    else:
        assert float_size == 0
    assert int_size > 0
    wrapper.reset_workspace_buffer(
        torch.empty(float_size, dtype=torch.uint8, device="cuda"),
        torch.empty(int_size, dtype=torch.uint8, device="cuda"),
    )
    wrapper.plan(**plan_inputs)
    assert wrapper._backend == "fa3"
    sm_count = get_device_sm_count(torch.device("cuda"))
    if use_cuda_graph and sm_count > 32:
        expected_cta_q = 128
    else:
        expected_cta_q = 64 if ceil_div(64, sm_count) <= ceil_div(32, sm_count) else 128
    assert list(wrapper._plan_info)[8:11] == [0, expected_cta_q, 1]
    q = torch.randn(sum(q_lens), hq, dim, dtype=torch.bfloat16, device="cuda")
    kv = _kv_data(kv_lens, page_size, "NHD", hk, dim, q.dtype)
    out, lse = wrapper.run(q, kv, return_lse=True, lse_base="ln")
    _check(
        q,
        kv,
        _metadata(q_lens, kv_lens, page_size),
        "NHD",
        kv_lens,
        out,
        lse,
        True,
        -1,
        0.0,
    )


def test_hopper_fa3_int64_seq_lens_workspace_size_and_plan():
    page_size, dim, hq, hk = 16, 128, 16, 2
    q_lens, kv_lens = [8, 4], [48, 32]
    meta_i32 = _metadata(q_lens, kv_lens, page_size)
    meta_i64 = {k: v.to(torch.int64) for k, v in meta_i32.items()}
    seq_lens = torch.tensor(kv_lens, dtype=torch.int32)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _workspace(), "NHD", backend="fa3"
    )
    plan_inputs = dict(
        **meta_i64,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        page_size=page_size,
        causal=True,
        q_data_type=torch.float16,
        seq_lens=seq_lens,
    )
    float_size, int_size = wrapper.workspace_size(**plan_inputs)
    assert float_size == 0 and int_size > 0
    wrapper.reset_workspace_buffer(
        torch.empty(float_size, dtype=torch.uint8, device="cuda"),
        torch.empty(int_size, dtype=torch.uint8, device="cuda"),
    )
    wrapper.plan(**plan_inputs)
    q = torch.randn(sum(q_lens), hq, dim, dtype=torch.float16, device="cuda")
    kv = _kv_data(kv_lens, page_size, "NHD", hk, dim, q.dtype)
    out, lse = wrapper.run(q, kv, return_lse=True, lse_base="ln")
    _check(q, kv, meta_i32, "NHD", kv_lens, out, lse, True, -1, 0.0)


@pytest.mark.parametrize("page_size", [None, 16])
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("group", [1, 8])
@pytest.mark.parametrize("causal", [True, False])
def test_hopper_fa3_split_kv_accuracy(page_size, dim, group, causal):
    hk = 1
    hq = hk * group
    q_lens = [1, 32] if group == 8 else [8, 16]
    kv_lens = [4096, 8192]
    meta = _metadata(q_lens, kv_lens, page_size)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = _make_wrapper(page_size, "NHD", backend="fa3", workspace=workspace)
    wrapper.plan(
        **meta,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=causal,
        q_data_type=torch.bfloat16,
    )
    assert len(wrapper._plan_info) == 21
    assert wrapper._plan_info[20] == 1  # split_kv active
    q = torch.randn(sum(q_lens), hq, dim, dtype=torch.bfloat16, device="cuda") * 0.2
    kv = _kv_data(kv_lens, page_size, "NHD", hk, dim, q.dtype)
    args = kv if page_size is None else (kv,)
    out, lse = wrapper.run(q, *args, return_lse=True, lse_base="ln")
    _check(q, kv, meta, "NHD", kv_lens, out, lse, causal, -1, 0.0)


@pytest.mark.parametrize("page_size", [None, 16])
def test_hopper_fa3_split_kv_mixed_empty_strided_pdl(page_size):
    # Mix a long prefill (split), short decodes (direct unsplit), a zero-KV req, and causal-empty Q.
    hq, hk, dim = 8, 1, 128
    q_lens = [128, 1, 1, 16, 4]
    kv_lens = [16384, 256, 0, 8, 4096]
    meta = _metadata(q_lens, kv_lens, page_size)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = _make_wrapper(page_size, "NHD", backend="fa3", workspace=workspace)
    wrapper.plan(
        **meta,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=torch.bfloat16,
    )
    assert wrapper._plan_info[20] == 1
    q = torch.randn(sum(q_lens), hq, dim, dtype=torch.bfloat16, device="cuda") * 0.2
    kv = _kv_data(kv_lens, page_size, "NHD", hk, dim, q.dtype)
    args = kv if page_size is None else (kv,)
    # Non-contiguous strided output (16B aligned for PACK_GQA) with enable_pdl=True.
    o_storage = torch.full(
        (sum(q_lens), hq + 2, dim + 16),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    out_view = o_storage[:, :hq, :dim]
    lse = torch.empty((sum(q_lens), hq), dtype=torch.float32, device="cuda")
    wrapper.run(
        q, *args, out=out_view, lse=lse, return_lse=True, lse_base="ln", enable_pdl=True
    )
    _check(q, kv, meta, "NHD", kv_lens, out_view, lse, True, -1, 0.0)


@pytest.mark.parametrize("page_size", [None, 16])
def test_hopper_fa3_split_kv_cuda_graph_and_fallback(page_size):
    hq, hk, dim = 8, 1, 128
    q_lens = [32, 1, 1, 1]
    kv_init = [8192, 512, 512, 512]
    max_kv = [16384, 4096, 4096, 4096]
    max_meta = _metadata(q_lens, max_kv, page_size)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    graph_buffers = {
        k + "_buf": torch.empty_like(v, device="cuda") for k, v in max_meta.items()
    }
    wrapper = _make_wrapper(
        page_size,
        "NHD",
        backend="fa3",
        workspace=workspace,
        use_cuda_graph=True,
        **graph_buffers,
    )

    def plan_with(kvs):
        m = _metadata(q_lens, kvs, page_size)
        wrapper.plan(
            **m,
            **({} if page_size is None else dict(page_size=page_size)),
            num_qo_heads=hq,
            num_kv_heads=hk,
            head_dim_qk=dim,
            causal=True,
            q_data_type=torch.bfloat16,
        )
        return m

    meta0 = plan_with(kv_init)
    plan0 = list(wrapper._plan_info)
    assert plan0[20] == 1
    assert plan0[19] == -1  # graph mode invariant sentinel

    q = torch.randn(sum(q_lens), hq, dim, dtype=torch.bfloat16, device="cuda") * 0.2
    kv_buf = _kv_data(max_kv, page_size, "NHD", hk, dim, q.dtype)
    kv_args = kv_buf if page_size is None else (kv_buf,)
    out = torch.empty_like(q)
    lse = torch.empty((sum(q_lens), hq), dtype=torch.float32, device="cuda")

    # Warmup then capture CUDA graph.
    wrapper.run(q, *kv_args, out=out, lse=lse, return_lse=True, lse_base="ln")
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        wrapper.run(q, *kv_args, out=out, lse=lse, return_lse=True, lse_base="ln")

    # Replay across unsplit (short KV), moderate split, and heavy split without re-capture.
    for kvs in ([256, 256, 256, 256], kv_init, max_kv):
        m = plan_with(kvs)
        assert list(wrapper._plan_info) == plan0
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        _check(q, kv_buf, m, "NHD", kvs, out, lse, True, -1, 0.0)

    # Verify disable_split_kv mismatch (including positive fixed_split_size) across
    # CUDA graph replans is rejected before mutating accepted-plan state.
    bad_meta = _metadata([16, 1, 1, 1], kv_init, page_size)
    for bad_kw in (dict(disable_split_kv=True), dict(fixed_split_size=16)):
        with pytest.raises(ValueError, match="disable_split_kv"):
            wrapper.plan(
                **bad_meta,
                **({} if page_size is None else dict(page_size=page_size)),
                num_qo_heads=hq,
                num_kv_heads=hk,
                head_dim_qk=dim,
                causal=True,
                q_data_type=torch.bfloat16,
                **bad_kw,
            )
        assert wrapper._qo_indptr_last == sum(q_lens)
        assert list(wrapper._plan_info) == plan0
    out_after, lse_after = wrapper.run(q, *kv_args, return_lse=True, lse_base="ln")
    _check(q, kv_buf, m, "NHD", max_kv, out_after, lse_after, True, -1, 0.0)

    # Verify disable_split_kv=True and tiny float workspace gracefully disable split-KV.
    tiny_ws = torch.empty(4096, dtype=torch.uint8, device="cuda")
    w_tiny = _make_wrapper(page_size, "NHD", backend="fa3", workspace=tiny_ws)
    w_tiny.plan(
        **meta0,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=torch.bfloat16,
    )
    assert w_tiny._plan_info[20] == 0

    w_dis = _make_wrapper(page_size, "NHD", backend="fa3", workspace=workspace)
    w_dis.plan(
        **meta0,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=torch.bfloat16,
        disable_split_kv=True,
    )
    assert w_dis._plan_info[20] == 0


def test_hopper_fa3_split_kv_workspace_size_exact_fit():
    page_size, hq, hk, dim = 16, 8, 1, 128
    q_lens, kv_lens = [32] * 4, [8192] * 4
    meta = _metadata(q_lens, kv_lens, page_size)
    generous_ws = torch.empty(32 << 20, device="cuda", dtype=torch.uint8)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        generous_ws, "NHD", backend="fa3"
    )
    plan_inputs = dict(
        **meta,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        page_size=page_size,
        causal=True,
        q_data_type=torch.bfloat16,
    )
    float_size, int_size = wrapper.workspace_size(**plan_inputs)
    assert float_size > 0 and int_size > 0
    wrapper.plan(**plan_inputs)
    sm_count = get_device_sm_count(torch.device("cuda"))
    work_off = int(wrapper._plan_info[6])
    generous_works = int(
        wrapper._int_workspace_buffer[work_off : work_off + (sm_count + 1) * 4]
        .view(torch.int32)[-1]
        .item()
    )
    wrapper.reset_workspace_buffer(
        torch.empty(float_size, dtype=torch.uint8, device="cuda"),
        torch.empty(int_size, dtype=torch.uint8, device="cuda"),
    )
    wrapper.plan(**plan_inputs)
    assert wrapper._plan_info[20] == 1
    exact_work_off = int(wrapper._plan_info[6])
    exact_works = int(
        wrapper._int_workspace_buffer[
            exact_work_off : exact_work_off + (sm_count + 1) * 4
        ]
        .view(torch.int32)[-1]
        .item()
    )
    assert exact_works == generous_works
    q = torch.randn(sum(q_lens), hq, dim, dtype=torch.bfloat16, device="cuda") * 0.2
    kv = _kv_data(kv_lens, page_size, "NHD", hk, dim, q.dtype)
    out, lse = wrapper.run(q, kv, return_lse=True, lse_base="ln")
    _check(q, kv, meta, "NHD", kv_lens, out, lse, True, -1, 0.0)


def test_hopper_fa3_split_kv_decode_wrapper_and_log2_nondividing():
    # Verify BatchDecodeWithPagedKVCacheWrapper(backend="fa3") passes disable_split_kv cleanly,
    # plus non-dividing group_size=3, lse_base="log2", and return_lse=False on Split-KV.
    page_size, hq, hk, dim = 16, 12, 4, 128
    batch = 2
    kv_lens = [4096, 2048]
    meta = _metadata([1] * batch, kv_lens, page_size)
    dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True, backend="fa3"
    )
    dec_ws = dec.workspace_size(
        meta["paged_kv_indptr"],
        meta["paged_kv_indices"],
        meta["paged_kv_last_page_len"],
        hq,
        hk,
        dim,
        page_size,
        q_data_type=torch.bfloat16,
    )
    assert dec_ws[1] > 0
    dec.plan(
        meta["paged_kv_indptr"],
        meta["paged_kv_indices"],
        meta["paged_kv_last_page_len"],
        hq,
        hk,
        dim,
        page_size,
        q_data_type=torch.bfloat16,
    )
    q_dec = torch.randn(batch, hq, dim, dtype=torch.bfloat16, device="cuda") * 0.2
    kv_dec = _kv_data(kv_lens, page_size, "NHD", hk, dim, q_dec.dtype)
    out_dec = dec.run(q_dec, kv_dec)
    assert torch.isfinite(out_dec).all()

    # Non-dividing GQA group=3 with lse_base="log2" and return_lse=False.
    meta3 = _metadata([16, 16], kv_lens, page_size)
    w3 = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _workspace(), "NHD", backend="fa3"
    )
    w3.plan(
        **meta3,
        num_qo_heads=3,
        num_kv_heads=1,
        head_dim_qk=dim,
        page_size=page_size,
        causal=True,
        q_data_type=torch.bfloat16,
    )
    assert w3._plan_info[20] == 1
    q3 = torch.randn(32, 3, dim, dtype=torch.bfloat16, device="cuda") * 0.2
    kv3 = _kv_data(kv_lens, page_size, "NHD", 1, dim, q3.dtype)
    out_log2, lse_log2 = w3.run(q3, kv3, return_lse=True, lse_base="log2")
    out_nolse = w3.run(q3, kv3, return_lse=False)
    torch.testing.assert_close(out_nolse, out_log2, rtol=0, atol=0)
    _check(
        q3,
        kv3,
        meta3,
        "NHD",
        kv_lens,
        out_log2,
        lse_log2 * math.log(2.0),
        True,
        -1,
        0.0,
    )


def _poison_paged_tail(kv, metadata, kv_lens, page_size, layout):
    """Fill unused tail slots in each request's last page with NaN."""
    if page_size is None or page_size <= 1:
        return
    indptr = metadata["paged_kv_indptr"].tolist()
    indices = metadata["paged_kv_indices"].tolist()
    for i, nk in enumerate(kv_lens):
        if nk <= 0:
            continue
        last_len = (nk - 1) % page_size + 1
        if last_len < page_size:
            last_page = indices[indptr[i + 1] - 1]
            for cache in kv:
                if layout == "NHD":
                    cache[last_page, last_len:, :, :] = float("nan")
                else:
                    cache[last_page, :, last_len:, :] = float("nan")


def _kv_data_with_nan_guard(
    kv_lens, page_size, layout, heads, dim, dtype, metadata, scale=0.25
):
    """Allocate paged KV caches with NaN guard pages and NaN-filled last-page tails."""
    used_pages = sum(ceil_div(n, page_size) for n in kv_lens)
    total_pages = used_pages + 2
    shape = (
        (total_pages, page_size, heads, dim)
        if layout == "NHD"
        else (total_pages, heads, page_size, dim)
    )
    kv = tuple(
        torch.full(shape, float("nan"), dtype=dtype, device="cuda") for _ in range(2)
    )
    for cache in kv:
        if used_pages > 0:
            cache[:used_pages].normal_(std=scale)
    _poison_paged_tail(kv, metadata, kv_lens, page_size, layout)
    return kv


@pytest.mark.parametrize("page_size", [1, 8, 15, 16, 32, 48, 64, 128])
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("causal", [True, False])
def test_hopper_paged_page_sizes_and_nan_tail(page_size, dim, layout, causal):
    hq, hk = 16, 2
    dtype = torch.float16
    q_lens = [16, 1, 32, 7]
    if page_size == 1:
        kv_lens = [257, 319, 143, 192]
    elif page_size in (8, 15):
        kv_lens = [256 + 1, 256 + 7, 128 + 7, 256]
    else:
        base = ceil_div(256, page_size) * page_size
        kv_lens = [base + 1, base + 7, base + 15, base]
    meta = _metadata(q_lens, kv_lens, page_size)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _workspace(), layout, backend="fa3"
    )
    wrapper.plan(
        **meta,
        page_size=page_size,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=causal,
        q_data_type=dtype,
    )
    q = torch.randn(sum(q_lens), hq, dim, dtype=dtype, device="cuda") * 0.25
    kv = _kv_data_with_nan_guard(kv_lens, page_size, layout, hk, dim, dtype, meta)
    out, lse = wrapper.run(q, kv, return_lse=True, lse_base="ln")
    assert torch.isfinite(out).all()
    _check(q, kv, meta, layout, kv_lens, out, lse, causal, -1, 0.0)


@pytest.mark.parametrize("page_size", [1, 16, 32, 64, 128])
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_hopper_paged_split_kv_nan_tail(page_size, dim, layout):
    hq, hk = 8, 1
    dtype = torch.bfloat16
    q_lens = [16, 1]
    kv_lens = [4096 + 1, 4096 + 15]
    meta = _metadata(q_lens, kv_lens, page_size)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace, layout, backend="fa3"
    )
    wrapper.plan(
        **meta,
        page_size=page_size,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=dtype,
    )
    assert wrapper._plan_info[20] == 1  # split_kv active
    q = torch.randn(sum(q_lens), hq, dim, dtype=dtype, device="cuda") * 0.2
    kv = _kv_data_with_nan_guard(
        kv_lens, page_size, layout, hk, dim, dtype, meta, scale=0.2
    )
    out, lse = wrapper.run(q, kv, return_lse=True, lse_base="ln")
    assert torch.isfinite(out).all()
    _check(q, kv, meta, layout, kv_lens, out, lse, True, -1, 0.0)


@pytest.mark.parametrize("layout", ["NHD", "HND"])
@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("split_kv", [False, True])
def test_hopper_paged_empty_req_and_equal_strided_kv(layout, dim, split_kv):
    page_size = 16
    dtype = torch.float16
    if split_kv:
        hq, hk = 8, 1
        q_lens = [16, 1, 8, 0]
        kv_lens = [4096 + 15, 0, 256 + 7, 16]
    else:
        hq, hk = 16, 2
        q_lens = [16, 1, 8, 0, 12]
        kv_lens = [256 + 1, 0, 16 + 7, 32, 0]
    meta = _metadata(q_lens, kv_lens, page_size)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace, layout, backend="fa3"
    )
    wrapper.plan(
        **meta,
        page_size=page_size,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=dtype,
    )
    assert wrapper._plan_info[20] == int(split_kv)

    used_pages = sum(ceil_div(n, page_size) for n in kv_lens)
    pool_pages = used_pages + 2
    if layout == "NHD":
        storage_shape = (pool_pages * 2, page_size + 2, hk + 1, dim + 8)
        k_storage = torch.full(storage_shape, float("nan"), dtype=dtype, device="cuda")
        v_storage = torch.full(storage_shape, float("nan"), dtype=dtype, device="cuda")
        k_cache = k_storage[::2, :page_size, :hk, :dim]
        v_cache = v_storage[::2, :page_size, :hk, :dim]
    else:
        storage_shape = (pool_pages * 2, hk + 1, page_size + 2, dim + 8)
        k_storage = torch.full(storage_shape, float("nan"), dtype=dtype, device="cuda")
        v_storage = torch.full(storage_shape, float("nan"), dtype=dtype, device="cuda")
        k_cache = k_storage[::2, :hk, :page_size, :dim]
        v_cache = v_storage[::2, :hk, :page_size, :dim]

    k_cache[:used_pages].normal_(std=0.2)
    v_cache[:used_pages].normal_(std=0.2)
    kv = (k_cache, v_cache)
    _poison_paged_tail(kv, meta, kv_lens, page_size, layout)

    q = torch.randn(sum(q_lens), hq, dim, dtype=dtype, device="cuda") * 0.2
    out, lse = wrapper.run(q, kv, return_lse=True, lse_base="ln")
    assert torch.isfinite(out).all()
    _check(q, kv, meta, layout, kv_lens, out, lse, True, -1, 0.0)


@pytest.mark.parametrize("dim", [64, 128, 256])
@pytest.mark.parametrize("page_size", [16, 32, 64])
@pytest.mark.parametrize("regime", ["mha_unpack", "pack_cta64", "pack_cta128"])
def test_hopper_paged_uniform_tile_regimes(dim, page_size, regime):
    dtype = torch.bfloat16
    if regime == "mha_unpack":
        hq, hk = 4, 4
        q_lens = [192, 64, 13]
        kv_lens = [512 + 13, 64 + 1, 16 + 7]
    elif regime == "pack_cta64":
        hq, hk = 16, 2
        q_lens = [1, 2, 1, 3]
        kv_lens = [320 + 5, 16 + 1, 7, 128 + 15]
    else:
        # 5 CTA_Q=128 tiles (< SM count even on 16/18-SM MIG partitions) with max_kv >= 1024
        # keeps split-over-Q64 active and selects [128, 1] across all Hopper SM counts.
        hq, hk = 8, 1
        q_lens = [32, 17, 1]
        kv_lens = [1024 + 9, 80 + 3, 16 + 1]
    meta = _metadata(q_lens, kv_lens, page_size)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _workspace(), "NHD", backend="fa3"
    )
    wrapper.plan(
        **meta,
        page_size=page_size,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=dtype,
    )
    if regime == "mha_unpack":
        assert wrapper._plan_info[10] == 0
    elif regime == "pack_cta64":
        assert wrapper._plan_info[9:11] == [64, 1]
    else:
        assert wrapper._plan_info[9:11] == [128, 1]
    q = torch.randn(sum(q_lens), hq, dim, dtype=dtype, device="cuda") * 0.2
    kv = _kv_data_with_nan_guard(
        kv_lens, page_size, "NHD", hk, dim, dtype, meta, scale=0.2
    )
    out, lse = wrapper.run(q, kv, return_lse=True, lse_base="ln")
    assert torch.isfinite(out).all()
    _check(q, kv, meta, "NHD", kv_lens, out, lse, True, -1, 0.0)


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_hopper_paged_cuda_graph_dynamic_kv_and_splits(dim, layout):
    page_size = 16
    hq, hk = 16, 2
    dtype = torch.bfloat16
    q_lens = [16, 1, 8, 1]
    kv_init = [4096 + 7, 1024 + 1, 256 + 15, 0]
    max_kv = [8192, 4096, 2048, 512]
    max_meta = _metadata(q_lens, max_kv, page_size)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    graph_buffers = {
        k + "_buf": torch.empty_like(v, device="cuda") for k, v in max_meta.items()
    }
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace,
        layout,
        backend="fa3",
        use_cuda_graph=True,
        **graph_buffers,
    )

    def plan_with(kvs, shift):
        m = _metadata(q_lens, kvs, page_size, shift=shift)
        wrapper.plan(
            **m,
            page_size=page_size,
            num_qo_heads=hq,
            num_kv_heads=hk,
            head_dim_qk=dim,
            causal=True,
            q_data_type=dtype,
        )
        return m

    meta0 = plan_with(kv_init, shift=1)
    plan0 = list(wrapper._plan_info)
    assert plan0[20] == 1  # split_kv reserved for graph capture
    assert plan0[19] == -1  # graph combine sentinel

    q = torch.randn(sum(q_lens), hq, dim, dtype=dtype, device="cuda") * 0.2
    kv_clean = _kv_data(max_kv, page_size, layout, hk, dim, dtype)
    kv_buf = tuple(t.clone() for t in kv_clean)
    _poison_paged_tail(kv_buf, meta0, kv_init, page_size, layout)
    out = torch.empty_like(q)
    lse = torch.empty((sum(q_lens), hq), dtype=torch.float32, device="cuda")

    wrapper.run(q, kv_buf, out=out, lse=lse, return_lse=True, lse_base="ln")
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        wrapper.run(q, kv_buf, out=out, lse=lse, return_lse=True, lse_base="ln")

    sm_count = get_device_sm_count(torch.device("cuda"))
    work_off = int(plan0[6])
    seen_works = []
    phases = (
        [16 + 1, 1, 16 + 15, 0],
        [2048 + 7, 512 + 15, 64 + 1, 16],
        max_kv,
        [0, 0, 0, 0],
    )
    for phase_idx, kvs in enumerate(phases):
        m = plan_with(kvs, shift=phase_idx + 2)
        assert list(wrapper._plan_info) == plan0
        total_works = int(
            wrapper._int_workspace_buffer[work_off : work_off + (sm_count + 1) * 4]
            .view(torch.int32)[-1]
            .item()
        )
        seen_works.append(total_works)
        for dst, src in zip(kv_buf, kv_clean, strict=True):
            dst.copy_(src)
        _poison_paged_tail(kv_buf, m, kvs, page_size, layout)
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        _check(q, kv_buf, m, layout, kvs, out, lse, True, -1, 0.0)
    assert seen_works[0] < seen_works[1] <= seen_works[2]


@pytest.mark.parametrize("page_size", [None, 16])
def test_hopper_l2_grouped_multi_wave_and_makespan(page_size):
    sm_count = get_device_sm_count(torch.device("cuda"))
    hq, hk, dim = 64, 8, 128
    dtype = torch.bfloat16
    # Multi-wave chunked prefill proxy: 4 Q-tiles per (req, kv_head), > 1 SM wave.
    batch = 8 if 8 * hk * 4 > sm_count else ceil_div(sm_count + 1, hk * 4)
    q_lens = [64] * batch
    kv_lens = [768 + 7] * batch
    meta = _metadata(q_lens, kv_lens, page_size)
    wrapper = _make_wrapper(page_size, "NHD", backend="fa3")
    wrapper.plan(
        **meta,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=dtype,
    )
    plan_info = list(wrapper._plan_info)
    assert plan_info[8:11] == [0, 128, 1]
    assert plan_info[20] == 0

    buf = wrapper._int_workspace_buffer
    qtile_off, head_off, work_off, batch_off = (
        int(plan_info[0]),
        int(plan_info[5]),
        int(plan_info[6]),
        int(plan_info[7]),
    )
    work_indptr = (
        buf[work_off : work_off + (sm_count + 1) * 4].view(torch.int32).cpu().tolist()
    )
    total_works = work_indptr[-1]
    assert total_works == batch * hk * 4
    qo_tiles = (
        buf[qtile_off : qtile_off + total_works * 4].view(torch.int32).cpu().tolist()
    )
    heads = buf[head_off : head_off + total_works * 4].view(torch.int32).cpu().tolist()
    reqs = buf[batch_off : batch_off + total_works * 4].view(torch.int32).cpu().tolist()

    wave1_by_pair = {}
    for sm in range(sm_count):
        if work_indptr[sm] < work_indptr[sm + 1]:
            w0 = work_indptr[sm]
            wave1_by_pair.setdefault((reqs[w0], heads[w0]), set()).add(qo_tiles[w0])
    full_groups_in_wave1 = sum(
        1 for tiles in wave1_by_pair.values() if tiles == {0, 1, 2, 3}
    )
    assert full_groups_in_wave1 >= sm_count // 4

    q = torch.randn(sum(q_lens), hq, dim, dtype=dtype, device="cuda") * 0.2
    if page_size is None:
        kv = _kv_data(kv_lens, None, "NHD", hk, dim, dtype)
        args = kv
    else:
        kv = _kv_data_with_nan_guard(
            kv_lens, page_size, "NHD", hk, dim, dtype, meta, scale=0.2
        )
        args = (kv,)
    out, lse = wrapper.run(q, *args, return_lse=True, lse_base="ln")
    assert torch.isfinite(out).all()
    _check(q, kv, meta, "NHD", kv_lens, out, lse, True, -1, 0.0)

    # Heterogeneous mixed batch: heavy 16k req must keep optimal LPT makespan.
    if sm_count >= 72:
        het_q = [64] + [1] * 7
        het_kv = [16384] + [512] * 7
        het_meta = _metadata(het_q, het_kv, page_size)
        wrapper.plan(
            **het_meta,
            **({} if page_size is None else dict(page_size=page_size)),
            num_qo_heads=hq,
            num_kv_heads=hk,
            head_dim_qk=dim,
            causal=True,
            q_data_type=dtype,
            disable_split_kv=True,
        )
        h_plan = list(wrapper._plan_info)
        h_cta_q = int(h_plan[9])
        h_kv_off, h_work_off = int(h_plan[4]), int(h_plan[6])
        h_work_indptr = (
            buf[h_work_off : h_work_off + (sm_count + 1) * 4]
            .view(torch.int32)
            .cpu()
            .tolist()
        )
        h_total = h_work_indptr[-1]
        h_kv_plan = (
            buf[h_kv_off : h_kv_off + h_total * 4].view(torch.int32).cpu().tolist()
        )
        per_sm_kv = [
            sum(h_kv_plan[h_work_indptr[s] : h_work_indptr[s + 1]])
            for s in range(sm_count)
        ]
        assert max(per_sm_kv) == 16384
        heavy_sms = [
            h_work_indptr[s + 1] - h_work_indptr[s]
            for s in range(sm_count)
            if 16384 in h_kv_plan[h_work_indptr[s] : h_work_indptr[s + 1]]
        ]
        expected_heavy_sms = ceil_div(64 * (hq // hk), h_cta_q) * hk
        assert len(heavy_sms) == expected_heavy_sms
        assert all(count == 1 for count in heavy_sms)


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("page_size", [None, 16])
def test_hopper_rescale_o_fast_skip_exactness(dim, page_size):
    # Exercise both warp-uniform fast-skip (scores_scale == 1.0f across all lanes
    # when the peak occurs in the last KV tile) and non-skip (row_max increases while
    # sweeping KV tiles backwards) for HEAD_DIM_VO >= 128.
    hq, hk = 16, 2
    dtype = torch.float16
    q_lens = [32, 16]
    kv_lens = [512, 512]
    meta = _metadata(q_lens, kv_lens, page_size)
    wrapper = _make_wrapper(page_size, "NHD", backend="fa3")
    wrapper.plan(
        **meta,
        **({} if page_size is None else dict(page_size=page_size)),
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=dtype,
    )
    q = torch.randn(sum(q_lens), hq, dim, dtype=dtype, device="cuda").abs() * 0.2 + 0.5
    # Flip sign on odd heads of Req 1 so within the same warp row-slice, even heads
    # keep their max while odd heads update row_max (exercises mixed-lane __all_sync=false).
    q[32:, 1::2].neg_()
    k_flat = torch.randn(sum(kv_lens), hk, dim, dtype=dtype, device="cuda") * 0.05 - 0.2
    v_flat = torch.randn(sum(kv_lens), hk, dim, dtype=dtype, device="cuda") * 0.25
    # Req 0: strong peak in last 64 keys -> row_max never increases on earlier tiles.
    k_flat[512 - 64 : 512] = 2.0
    # Req 1: higher keys toward position 0 -> even rows update row_max every tile.
    ramp = torch.linspace(2.0, -0.5, 512, dtype=dtype, device="cuda")[:, None, None]
    k_flat[512:] = ramp.expand(512, hk, dim)

    if page_size is None:
        kv = (k_flat, v_flat)
        args = kv
    else:
        num_pages = sum(ceil_div(n, page_size) for n in kv_lens)
        k_paged = torch.empty(
            (num_pages, page_size, hk, dim), dtype=dtype, device="cuda"
        )
        v_paged = torch.empty_like(k_paged)
        ids = meta["paged_kv_indices"].to(device="cuda", dtype=torch.long)
        k_paged[ids] = k_flat.view(num_pages, page_size, hk, dim)
        v_paged[ids] = v_flat.view(num_pages, page_size, hk, dim)
        kv = (k_paged, v_paged)
        args = (kv,)

    out, lse = wrapper.run(q, *args, return_lse=True, lse_base="ln")
    assert torch.isfinite(out).all()
    _check(q, kv, meta, "NHD", kv_lens, out, lse, True, -1, 0.0)


@pytest.mark.parametrize("page_size", [None, 16])
def test_hopper_fa3_fixed_split_size_batch_invariance(page_size):
    hq, hk, dim = 8, 1, 128
    q_len, kv_len = 16, 8192
    q4 = torch.randn(4 * q_len, hq, dim, dtype=torch.bfloat16, device="cuda") * 0.2
    kv4 = _kv_data([kv_len] * 4, page_size, "NHD", hk, dim, q4.dtype)
    meta4 = _metadata([q_len] * 4, [kv_len] * 4, page_size, shift=0)
    meta1 = _metadata([q_len], [kv_len], page_size, shift=0)
    if page_size is None:
        kv1 = (kv4[0][:kv_len].contiguous(), kv4[1][:kv_len].contiguous())
        args1, args4 = kv1, kv4
    else:
        pages1 = ceil_div(kv_len, page_size)
        kv1 = (kv4[0][:pages1].contiguous(), kv4[1][:pages1].contiguous())
        args1, args4 = (kv1,), (kv4,)

    extra = {} if page_size is None else dict(page_size=page_size)
    ws = torch.empty(32 << 20, dtype=torch.uint8, device="cuda")

    w1 = _make_wrapper(page_size, "NHD", backend="fa3", workspace=ws)
    plan1 = dict(
        **meta1,
        **extra,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=torch.bfloat16,
        fixed_split_size=16,
    )
    if page_size is not None:
        float_sz, int_sz = w1.workspace_size(**plan1)
        assert float_sz == 0 and int_sz > 0
        w1.reset_workspace_buffer(
            torch.empty(float_sz, dtype=torch.uint8, device="cuda"),
            torch.empty(int_sz, dtype=torch.uint8, device="cuda"),
        )
    w1.plan(**plan1)
    assert w1._plan_info[20] == 0
    out1, lse1 = w1.run(q4[:q_len], *args1, return_lse=True, lse_base="ln")

    w4 = _make_wrapper(page_size, "NHD", backend="fa3", workspace=ws)
    w4.plan(
        **meta4,
        **extra,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=torch.bfloat16,
        fixed_split_size=16,
    )
    assert w4._plan_info[20] == 0
    out4, lse4 = w4.run(q4, *args4, return_lse=True, lse_base="ln")

    w_dis = _make_wrapper(page_size, "NHD", backend="fa3", workspace=ws)
    w_dis.plan(
        **meta1,
        **extra,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        q_data_type=torch.bfloat16,
        disable_split_kv=True,
    )
    assert w_dis._plan_info[20] == 0
    out_dis, lse_dis = w_dis.run(q4[:q_len], *args1, return_lse=True, lse_base="ln")

    assert torch.equal(out1, out4[:q_len])
    assert torch.equal(lse1, lse4[:q_len])
    assert torch.equal(out1, out_dis)
    assert torch.equal(lse1, lse_dis)


@pytest.mark.parametrize("block_row", [8, 16])
def test_hopper_fa3_block_sparse_gqa(block_row):
    hq, hk, dim = 16, 2, 128
    block_col = 16
    num_blocks_row = 16
    num_blocks_col = 16
    m_len = num_blocks_row * block_row
    n_len = num_blocks_col * block_col

    indptr_list = [0]
    indices_list = []
    for br in range(num_blocks_row):
        cols = [bc for bc in range(num_blocks_col) if (br + bc) % 3 == 0]
        indices_list.extend(cols)
        indptr_list.append(len(indices_list))
    indptr = torch.tensor(indptr_list, dtype=torch.int32, device="cuda")
    indices = torch.tensor(indices_list, dtype=torch.int32, device="cuda")

    q = torch.randn(m_len, hq, dim, dtype=torch.float16, device="cuda") * 0.2
    k = torch.randn(n_len, hk, dim, dtype=torch.float16, device="cuda") * 0.2
    v = torch.randn(n_len, hk, dim, dtype=torch.float16, device="cuda") * 0.2

    w_fa3 = flashinfer.sparse.BlockSparseAttentionWrapper(_workspace(), backend="fa3")
    w_fa3.plan(
        indptr,
        indices,
        m_len,
        n_len,
        block_row,
        block_col,
        hq,
        hk,
        dim,
        q_data_type=torch.float16,
    )
    assert w_fa3._plan_info[10] == 1  # PACK_GQA active
    assert w_fa3._plan_info[20] == 0  # split-KV disabled on sparse
    o_fa3 = w_fa3.run(q, k, v)

    w_fa2 = flashinfer.sparse.BlockSparseAttentionWrapper(_workspace(), backend="fa2")
    w_fa2.plan(
        indptr,
        indices,
        m_len,
        n_len,
        block_row,
        block_col,
        hq,
        hk,
        dim,
        q_data_type=torch.float16,
    )
    o_fa2 = w_fa2.run(q, k, v)
    torch.testing.assert_close(o_fa3, o_fa2, atol=1e-2, rtol=1e-2)


def test_hopper_fa3_variable_block_sparse_gqa():
    pytest.importorskip("einops")
    hq, hk, dim = 16, 2, 128
    block_row_sz = torch.tensor(
        [[16, 8, 24, 16], [12, 20, 16, 16]], dtype=torch.int32, device="cuda"
    )
    block_col_sz = torch.tensor(
        [[16, 32, 16, 32, 16, 16], [24, 16, 24, 16, 24, 24]],
        dtype=torch.int32,
        device="cuda",
    )
    block_mask_map = torch.tensor(
        [
            [[(h + r + c) % 2 == 0 for c in range(6)] for r in range(4)]
            for h in range(hk)
        ],
        dtype=torch.bool,
        device="cuda",
    )
    qo_len = int(block_row_sz[0].sum().item())
    kv_len = int(block_col_sz[0].sum().item())

    q = torch.randn(hq, qo_len, dim, dtype=torch.float16, device="cuda") * 0.2
    k = torch.randn(hk, kv_len, dim, dtype=torch.float16, device="cuda") * 0.2
    v = torch.randn(hk, kv_len, dim, dtype=torch.float16, device="cuda") * 0.2

    w_fa3 = flashinfer.sparse.VariableBlockSparseAttentionWrapper(
        _workspace(), backend="fa3"
    )
    w_fa3.plan(
        block_mask_map,
        block_row_sz,
        block_col_sz,
        hq,
        hk,
        dim,
        q_data_type=torch.float16,
    )
    assert w_fa3._plan_info[10] == 1  # PACK_GQA active
    assert w_fa3._plan_info[20] == 0  # split-KV disabled on sparse
    o_fa3 = w_fa3.run(q, k, v)

    w_fa2 = flashinfer.sparse.VariableBlockSparseAttentionWrapper(
        _workspace(), backend="fa2"
    )
    w_fa2.plan(
        block_mask_map,
        block_row_sz,
        block_col_sz,
        hq,
        hk,
        dim,
        q_data_type=torch.float16,
    )
    o_fa2 = w_fa2.run(q, k, v)
    torch.testing.assert_close(o_fa3, o_fa2, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("page_size", [16, 32])
def test_hopper_paged_sliding_window_fast_path(dim, page_size):
    hq, hk = 16, 2
    dtype = torch.bfloat16
    q_lens = [32, 7]
    kv_lens = [512 + 9, 128 + 5]
    window_left = 96
    meta = _metadata(q_lens, kv_lens, page_size)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _workspace(), "NHD", backend="fa3"
    )
    wrapper.plan(
        **meta,
        page_size=page_size,
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=dim,
        causal=True,
        window_left=window_left,
        q_data_type=dtype,
    )
    q = torch.randn(sum(q_lens), hq, dim, dtype=dtype, device="cuda") * 0.2
    kv = _kv_data_with_nan_guard(
        kv_lens, page_size, "NHD", hk, dim, dtype, meta, scale=0.2
    )
    out, lse = wrapper.run(q, kv, return_lse=True, lse_base="ln")
    assert torch.isfinite(out).all()
    _check(q, kv, meta, "NHD", kv_lens, out, lse, True, window_left, 0.0)
