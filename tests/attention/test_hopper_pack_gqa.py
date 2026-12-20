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

import pytest
import torch

import flashinfer
import flashinfer.prefill as fp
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
        # Use enough KV heads so CTA_Q=64 would add an SM wave and CTA_Q=128 stays selected.
        tiles_64_per_head = sum(ceil_div(q * group, 64) for q in q_lens)
        sm_count = get_device_sm_count(torch.device("cuda"))
        hk = max(2, ceil_div(sm_count + 1, tiles_64_per_head))
    else:
        hk = 2
    hq = hk * group
    metadata = _metadata(q_lens, kv_lens, page_size)
    if page_size is None:
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            _workspace(), layout, backend="fa3"
        )
    else:
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _workspace(), layout, backend="fa3"
        )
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
    assert list(wrapper._plan_info)[8:] == [0, tile, int(group > 1)]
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
    if page_size is None:
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            _workspace(), backend="fa3"
        )
        args = kv
    else:
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _workspace(), backend="fa3"
        )
        metadata["page_size"] = page_size
        args = (kv,)
    wrapper.plan(
        **metadata, num_qo_heads=16, num_kv_heads=2, head_dim_qk=128, causal=True
    )
    assert list(wrapper._plan_info)[8:] == [0, 64, 1]
    out = torch.full_like(q, torch.nan)
    lse = torch.full(q.shape[:2], torch.nan, device=q.device)
    wrapper.run(q, *args, out=out, lse=lse, return_lse=True)
    assert torch.count_nonzero(out) == 0
    assert lse.isneginf().all()


@pytest.mark.parametrize("page_size", [None, 16])
@pytest.mark.parametrize("nq,tile", [(8, 64), (16, 128)])
def test_packed_graph_replan(page_size, nq, tile):
    # More work than SMs exercises the second and later barrier phases.
    # Choose batch so CTA_Q=128 stays preferred (11 * waves(64) > 20 * waves(128))
    # across arbitrary Hopper SM counts, including smaller MIG partitions.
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
    if page_size is None:
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            _workspace(), use_cuda_graph=True, backend="fa3", **buffers
        )
    else:
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _workspace(), use_cuda_graph=True, backend="auto", **buffers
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
        assert initial[8:] == [0, tile, 1]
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


def test_short_query_auto_admission(monkeypatch):
    monkeypatch.setattr(fp, "get_device_sm_count", lambda _: 132)
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(_workspace())

    def route(lengths, group=8, hk=8, dim=128):
        return wrapper._determine_auto_backend(
            _indptr(lengths),
            0,
            False,
            False,
            torch.float16,
            torch.float16,
            dim,
            dim,
            group * hk,
            hk,
        )

    assert route([8] * 8) == "fa3"
    assert route([7] * 8) == "fa2"
    assert route([8] * 7) == "fa2"
    assert route([8] + [1] * 7) == "fa2"
    # Exactly half full, then one fewer token with the same tile count.
    assert route([8] * 2 + [3] * 4 + [2] * 2) == "fa3"
    assert route([8] * 2 + [3] * 3 + [2] * 3) == "fa2"
    assert route([64] * 4, group=2, hk=16, dim=256) == "fa3"
    # Wave-occupancy CTA_Q=64 lifts B=2, q=64, G=4, hk=8 from 32@128 to 64@64 on 132 SMs.
    assert route([64] * 1, group=4) == "fa2"
    assert route([64] * 2, group=4) == "fa3"
    assert route([64] * 4, group=4) == "fa3"

    # H20 (78 SMs): B=32/q=16 and B=16/q=32 lift from 32@128 to 64@64 tiles and route to FA3,
    # while small-Q decode/MTP (q <= 4) stay on FA2.
    monkeypatch.setattr(fp, "get_device_sm_count", lambda _: 78)
    assert route([1], group=8, hk=1) == "fa2"
    assert route([1] * 16, group=8, hk=1) == "fa2"
    assert route([4] * 16, group=8, hk=1) == "fa2"
    assert route([16] * 8, group=8, hk=1) == "fa2"
    assert route([16] * 32, group=8, hk=1) == "fa3"
    assert route([32] * 16, group=8, hk=1) == "fa3"
    assert route([64] * 16, group=8, hk=1) == "fa3"


@pytest.mark.parametrize("page_size", [None, 16])
@pytest.mark.parametrize("batch,nq", [(32, 16), (16, 32)])
def test_packed_wave_occupancy_cta64(page_size, batch, nq):
    sm_count = get_device_sm_count(torch.device("cuda"))
    group, dim = 8, 128
    # Choose hk so CTA_Q=64 fits in 1 wave (64 tiles <= sm_count) even when nq * group > 64.
    tiles_64_per_head = batch * ceil_div(nq * group, 64)
    hk = 1
    if tiles_64_per_head > sm_count:
        pytest.skip(
            f"requires >= {tiles_64_per_head} SMs for single-wave CTA_Q=64, got {sm_count}"
        )
    assert tiles_64_per_head <= sm_count
    hq = hk * group
    q_lens = [nq] * batch
    # Use kv_len > 3 * CTA_KV so the 3-stage zero-bubble CTA_Q=64 loop executes multiple steps.
    kv_lens = [512 + (i % 4) * 128 for i in range(batch)]
    metadata = _metadata(q_lens, kv_lens, page_size)
    if page_size is None:
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            _workspace(), "NHD", backend="fa3"
        )
    else:
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _workspace(), "NHD", backend="auto"
        )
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
    assert list(wrapper._plan_info)[8:] == [0, 64, 1]
    q = torch.randn(sum(q_lens), hq, dim, dtype=torch.bfloat16, device="cuda")
    kv = _kv_data(kv_lens, page_size, "NHD", hk, dim, q.dtype)
    args = kv if page_size is None else (kv,)
    out, lse = wrapper.run(q, *args, return_lse=True, lse_base="ln")
    _check(q, kv, metadata, "NHD", kv_lens, out, lse, True, -1, 0.0)

    # Once adding KV heads makes CTA_Q=64 cross into an extra SM wave with
    # 11 * waves(64) > 20 * waves(128), CTA_Q=128 is kept.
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
    assert list(wrapper._plan_info)[8:] == [0, 128, 1]

    # When CTA_Q=128 leaves a sparse final wave (e.g., 4 waves at 128 vs 7 at 64:
    # 11 * 7 <= 20 * 4), wave-cost selection prefers CTA_Q=64.
    if batch == 32 and nq == 16:
        # Construct tiles_128 = 3 * sm_count + 1 -> w128 = 4, w64 = 7 (11*7 <= 20*4).
        q_wave = [64] * 4
        t128_per_hk = 4 * ceil_div(64 * group, 128)  # 16
        hk_wave = ceil_div(3 * sm_count + 1, t128_per_hk)
        if ceil_div(hk_wave * t128_per_hk * 2, sm_count) * 11 <= (
            ceil_div(hk_wave * t128_per_hk, sm_count) * 20
        ):
            meta_wave = _metadata(q_wave, [256] * 4, page_size)
            wrapper.plan(
                **meta_wave,
                **({} if page_size is None else dict(page_size=page_size)),
                num_qo_heads=hk_wave * group,
                num_kv_heads=hk_wave,
                head_dim_qk=dim,
                causal=True,
                q_data_type=torch.bfloat16,
            )
            assert list(wrapper._plan_info)[8:] == [0, 64, 1]


def test_packed_schedule_capacity():
    workspace = _workspace()
    wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, backend="fa3")
    # The exact tile counts tie despite the many empty requests.
    wrapper.plan(_indptr([128, 0, 0, 0]), _indptr([1] * 4), 64, 8, 128)
    assert list(wrapper._plan_info)[8:] == [0, 128, 0]
    # Packing would exceed the 4096-work limit per KV head.
    wrapper.plan(_indptr([64] * 1025), _indptr([1] * 1025), 64, 8, 128)
    assert list(wrapper._plan_info)[8:] == [0, 128, 0]
    # Reserve only enough space for a single shared schedule.
    prefix = ceil_div((get_device_sm_count(workspace.device) + 1) * 4, 16) * 16
    wrapper.reset_workspace_buffer(
        workspace, torch.empty(prefix + 7 * 16, dtype=torch.uint8, device="cuda")
    )
    wrapper.plan(_indptr([8] * 4), _indptr([1] * 4), 64, 8, 128)
    assert list(wrapper._plan_info)[8:] == [1, 128, 0]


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
    assert list(wrapper._plan_info)[8:] == [0, 128, 0]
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
    assert list(wrapper._plan_info)[8:] == [0, 128, 0]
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
    if page_size is None:
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            _workspace(), "NHD", backend="fa3"
        )
    else:
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _workspace(), "NHD", backend="fa3"
        )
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
    # Mixed decode + chunked-prefill batch (1 long-KV decode + 1 short-KV prefill):
    # Global LPT schedules all 8 heads (8 Q heads unpacked or 8 KV heads packed)
    # of the 131k tile first across separate SMs, keeping max per-SM KV load at
    # 131072 instead of stacking light tiles beneath later heads' 131k tiles.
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
        backend="auto",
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
    assert float_size == 0
    assert int_size > 0
    wrapper.reset_workspace_buffer(
        torch.empty(float_size, dtype=torch.uint8, device="cuda"),
        torch.empty(int_size, dtype=torch.uint8, device="cuda"),
    )
    wrapper.plan(**plan_inputs)
    assert wrapper._backend == "fa3"
    sm_count = get_device_sm_count(torch.device("cuda"))
    expected_cta_q = (
        64 if ceil_div(64, sm_count) * 11 <= ceil_div(32, sm_count) * 20 else 128
    )
    assert list(wrapper._plan_info)[8:] == [0, expected_cta_q, 1]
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
