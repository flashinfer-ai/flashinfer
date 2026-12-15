"""cuDNN paged decode with an FP8 query and FP8 KV cache (caller-side Q quantization)."""

import math

import pytest
import torch

import flashinfer
import flashinfer.cudnn.decode as cudnn_decode
from flashinfer.utils import get_compute_capability

FP8 = torch.float8_e4m3fn


# Architectures whose cuDNN SDPA engines serve paged FP8 decode.
_FP8_DECODE_MAJORS = (10, 12)


def _fp8_decode_supported():
    if not cudnn_decode.CUDNN_AVAILABLE or not torch.cuda.is_available():
        return False
    return get_compute_capability(torch.device("cuda"))[0] in _FP8_DECODE_MAJORS


pytestmark = pytest.mark.skipif(
    not _fp8_decode_supported(),
    reason="cuDNN paged FP8 decode needs the cuDNN graph backend on SM10x / SM12x",
)


def _quantize(x):
    scale = x.abs().amax().float().clamp(min=1e-6).item() / 448.0
    return (x.float() / scale).to(FP8), scale


def _paged_case(
    batch_size,
    kv_len,
    page_size,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    q_len_per_req=1,
    kv_layout="HND",
    seed=0,
):
    gen = torch.Generator().manual_seed(seed)
    pages_per_seq = -(-kv_len // page_size)
    total_pages = batch_size * pages_per_seq
    kv_lens = torch.randint(
        max(q_len_per_req, kv_len // 2),
        kv_len + 1,
        (batch_size,),
        generator=gen,
        dtype=torch.int32,
    )
    kv_lens[0] = kv_len
    pages = (kv_lens + page_size - 1) // page_size
    indptr = torch.zeros(batch_size + 1, dtype=torch.int32)
    indptr[1:] = torch.cumsum(pages, 0)
    indices = torch.randperm(total_pages, generator=gen, dtype=torch.int32)[
        : int(indptr[-1])
    ]
    last_page_len = kv_lens - (pages - 1) * page_size
    if kv_layout == "HND":
        shape = (total_pages, 2, num_kv_heads, page_size, head_dim)
    else:
        shape = (total_pages, 2, page_size, num_kv_heads, head_dim)
    kv = torch.randn(shape, generator=gen).cuda()
    q = torch.randn(
        batch_size * q_len_per_req, num_qo_heads, head_dim, generator=gen
    ).cuda()
    return q, kv, indptr.cuda(), indices.cuda(), last_page_len.cuda(), kv_lens


def _reference(
    q,
    kv_hnd,
    indptr,
    indices,
    kv_lens,
    scale,
    q_len_per_req=1,
    window_left=-1,
    sinks=None,
):
    """fp32 decode on dequantized inputs; kv_hnd is [pages, 2, H_kv, page, D]."""
    rows, num_qo_heads, head_dim = q.shape
    num_kv_heads = kv_hnd.shape[2]
    group = num_qo_heads // num_kv_heads
    out = torch.empty(rows, num_qo_heads, head_dim, device=q.device)
    lse = torch.empty(rows, num_qo_heads, device=q.device)
    for b in range(len(kv_lens)):
        kv_len = int(kv_lens[b])
        pages = indices[int(indptr[b]) : int(indptr[b + 1])].long()
        k, v = (
            kv_hnd[pages, i]
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim)[:, :kv_len]
            .repeat_interleave(group, 0)
            for i in (0, 1)
        )
        for i in range(q_len_per_req):
            r = b * q_len_per_req + i
            hi = kv_len - q_len_per_req + i + 1
            lo = max(0, hi - 1 - window_left) if window_left >= 0 else 0
            s = torch.einsum("hd,hld->hl", q[r], k[:, lo:hi]) * scale
            if sinks is not None:
                s = torch.cat([s, sinks.view(-1, 1)], -1)
            lse[r] = torch.logsumexp(s, -1) * math.log2(math.e)
            p = torch.softmax(s, -1)
            if sinks is not None:
                p = p[:, :-1]
            out[r] = torch.einsum("hl,hld->hd", p, v[:, lo:hi])
    return out, lse


def _assert_close_fp8(out, ref):
    # sdpa_fp8 quantizes P to FP8 before P @ V; errors are relative to |V|.
    # Single elements reach ~0.1 at |V| ~ 3; the mean bound keeps it strict.
    torch.testing.assert_close(out.float(), ref, rtol=5e-2, atol=1e-1)
    assert (out.float() - ref).abs().mean().item() < 1e-2


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("q_len_per_req", [1, 4])
@pytest.mark.parametrize("o_dtype", [torch.bfloat16, torch.float16])
def test_cudnn_decode_fp8_matches_reference(head_dim, q_len_per_req, o_dtype):
    batch_size, kv_len, page_size, hq, hkv = 4, 700, 16, 32, 8
    q, kv, indptr, indices, _, kv_lens = _paged_case(
        batch_size, kv_len, page_size, hq, hkv, head_dim, q_len_per_req
    )
    q8, q_scale = _quantize(q)
    kv8, kv_scale = _quantize(kv)
    tables = torch.zeros(
        batch_size, -(-kv_len // page_size), dtype=torch.int32, device="cuda"
    )
    for b in range(batch_size):
        p = indices[int(indptr[b]) : int(indptr[b + 1])]
        tables[b, : p.numel()] = p
    workspace = torch.empty(128 << 20, dtype=torch.uint8, device="cuda")
    scale = head_dim**-0.5
    out, lse = cudnn_decode.cudnn_batch_decode_with_kv_cache(
        q8,
        kv8[:, 0],
        kv8[:, 1],
        scale,
        workspace,
        max_sequence_kv=tables.shape[1] * page_size,
        actual_seq_lens_kv=kv_lens.cuda().view(-1, 1, 1, 1),
        block_tables=tables,
        q_len_per_req=q_len_per_req,
        return_lse=True,
        q_scale=q_scale,
        # Scalar tensors are bound as runtime descales.
        k_scale=torch.tensor([kv_scale], device="cuda"),
        v_scale=kv_scale,
        o_data_type=o_dtype,
    )
    assert out.dtype == o_dtype
    ref, ref_lse = _reference(
        q8.float() * q_scale,
        kv8.float() * kv_scale,
        indptr,
        indices,
        kv_lens,
        scale,
        q_len_per_req,
    )
    _assert_close_fp8(out, ref)
    torch.testing.assert_close(lse, ref_lse, rtol=1e-2, atol=1e-2)


def test_cudnn_decode_fp8_scales_do_not_rebuild_graph(monkeypatch):
    q, kv, indptr, indices, _, kv_lens = _paged_case(2, 256, 16, 8, 2, 128)
    q8, _ = _quantize(q)
    kv8, _ = _quantize(kv)
    tables = torch.arange(32, dtype=torch.int32, device="cuda").view(2, 16)
    lens = torch.full((2, 1, 1, 1), 256, dtype=torch.int32, device="cuda")
    workspace = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")

    def run(q_scale):
        return cudnn_decode.cudnn_batch_decode_with_kv_cache(
            q8,
            kv8[:, 0],
            kv8[:, 1],
            0.1,
            workspace,
            max_sequence_kv=256,
            actual_seq_lens_kv=lens,
            block_tables=tables,
            q_scale=q_scale,
        )

    base = run(1.0)
    builds = []
    make = cudnn_decode._make_decode_graph
    monkeypatch.setattr(
        cudnn_decode,
        "_make_decode_graph",
        lambda *a, **k: builds.append(1) or make(*a, **k),
    )
    # A zero query descale makes every score equal: the uniform mean of V.
    uniform = run(torch.zeros(1, device="cuda"))
    assert not builds
    v = kv8[:32, 1].float().view(2, 16, 2, 16, 128).permute(0, 2, 1, 3, 4)
    expected = v.reshape(2, 2, 256, 128).mean(2).repeat_interleave(4, 1)
    torch.testing.assert_close(uniform.float(), expected, rtol=5e-2, atol=5e-2)
    assert not torch.allclose(base.float(), uniform.float())


def test_cudnn_decode_fp8_scalar_scale_is_ordered_across_streams():
    """A Python-scalar descale first used on a stalled stream must not be served,
    unfilled, to a second stream that runs ahead of it."""
    q, kv, *_ = _paged_case(2, 256, 16, 8, 2, 128)
    q8, q_scale = _quantize(q)
    kv8, kv_scale = _quantize(kv)
    tables = torch.arange(32, dtype=torch.int32, device="cuda").view(2, 16)
    lens = torch.full((2, 1, 1, 1), 256, dtype=torch.int32, device="cuda")
    # One workspace per stream: the two executions may overlap on the device.
    workspace, stalled_workspace = (
        torch.empty(64 << 20, dtype=torch.uint8, device="cuda") for _ in range(2)
    )
    # Distinct from every other test's scale, so the cache has no entry yet.
    fresh_q_scale = q_scale * 1.0009765625

    def run(scale, ws=workspace):
        return cudnn_decode.cudnn_batch_decode_with_kv_cache(
            q8,
            kv8[:, 0],
            kv8[:, 1],
            0.1,
            ws,
            max_sequence_kv=256,
            actual_seq_lens_kv=lens,
            block_tables=tables,
            q_scale=scale,
            k_scale=kv_scale,
            v_scale=kv_scale,
        )

    expected = run(torch.tensor([fresh_q_scale], device="cuda"))  # builds the graph
    stalled, ahead = torch.cuda.Stream(), torch.cuda.Stream()
    stalled.wait_stream(torch.cuda.current_stream())
    ahead.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stalled):
        # NaN-poison this stream's small-block pool so an unfilled scalar reads NaN.
        poison = [torch.full((1,), float("nan"), device="cuda") for _ in range(64)]
        del poison
        torch.cuda._sleep(200_000_000)
        run(fresh_q_scale, stalled_workspace)
    with torch.cuda.stream(ahead):
        out = run(fresh_q_scale)
    torch.cuda.synchronize()
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out, expected)


def _wrapper(kv_layout, use_cuda_graph=False, batch_size=None, num_indices=None):
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
    kwargs = {}
    if use_cuda_graph:
        kwargs = dict(
            use_cuda_graph=True,
            paged_kv_indptr_buffer=torch.empty(
                batch_size + 1, dtype=torch.int32, device="cuda"
            ),
            paged_kv_indices_buffer=torch.empty(
                num_indices, dtype=torch.int32, device="cuda"
            ),
            paged_kv_last_page_len_buffer=torch.empty(
                batch_size, dtype=torch.int32, device="cuda"
            ),
        )
    return flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout, backend="cudnn", **kwargs
    )


@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
@pytest.mark.parametrize("q_len_per_req", [1, 3])
def test_cudnn_wrapper_fp8_matches_reference(kv_layout, q_len_per_req):
    batch_size, kv_len, page_size, hq, hkv, d = 4, 900, 16, 32, 8, 128
    q, kv, indptr, indices, last, kv_lens = _paged_case(
        batch_size, kv_len, page_size, hq, hkv, d, q_len_per_req, kv_layout
    )
    q8, q_scale = _quantize(q)
    kv8, kv_scale = _quantize(kv)
    wrapper = _wrapper(kv_layout)
    wrapper.plan(
        indptr,
        indices,
        last,
        hq,
        hkv,
        d,
        page_size,
        q_data_type=FP8,
        kv_data_type=FP8,
        o_data_type=torch.bfloat16,
        q_len_per_req=q_len_per_req,
    )
    out = wrapper.run(q8, kv8, q_scale=q_scale, k_scale=kv_scale, v_scale=kv_scale)
    assert out.dtype == torch.bfloat16
    kv_hnd = kv8.float() * kv_scale
    if kv_layout == "NHD":
        kv_hnd = kv_hnd.transpose(2, 3)
    ref, _ = _reference(
        q8.float() * q_scale, kv_hnd, indptr, indices, kv_lens, d**-0.5, q_len_per_req
    )
    _assert_close_fp8(out, ref)


def test_cudnn_wrapper_fp8_cuda_graph_replays_scale_tensor():
    """A captured FP8 run reads the q_scale tensor's value at every replay."""
    batch_size, kv_len, page_size, hq, hkv, d = 4, 512, 16, 16, 4, 128
    q, kv, indptr, indices, last, kv_lens = _paged_case(
        batch_size, kv_len, page_size, hq, hkv, d
    )
    q8, q_scale = _quantize(q)
    kv8, kv_scale = _quantize(kv)
    wrapper = _wrapper("HND", True, batch_size, indices.numel())
    wrapper.plan(
        indptr,
        indices,
        last,
        hq,
        hkv,
        d,
        page_size,
        q_data_type=FP8,
        kv_data_type=FP8,
        o_data_type=torch.bfloat16,
    )
    q_scale_t = torch.tensor([q_scale], device="cuda")
    out = torch.empty(q8.shape, dtype=torch.bfloat16, device="cuda")
    kwargs = dict(q_scale=q_scale_t, k_scale=kv_scale, v_scale=kv_scale, out=out)
    wrapper.run(q8, kv8, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q8, kv8, **kwargs)
    for factor in (1.0, 0.25):
        q_scale_t.fill_(q_scale * factor)
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        ref, _ = _reference(
            q8.float() * q_scale * factor,
            kv8.float() * kv_scale,
            indptr,
            indices,
            kv_lens,
            d**-0.5,
        )
        _assert_close_fp8(out, ref)


def test_cudnn_wrapper_fp8_captured_scalar_scales_add_no_kernels():
    """Python-float scales warmed up eagerly are served from the cache inside a
    capture (a side stream), so a replay launches no scale-fill kernels."""
    from torch.profiler import ProfilerActivity, profile

    batch_size, kv_len, page_size, hq, hkv, d = 2, 256, 16, 8, 2, 128
    q, kv, indptr, indices, last, _ = _paged_case(
        batch_size, kv_len, page_size, hq, hkv, d
    )
    q8, q_scale = _quantize(q)
    kv8, kv_scale = _quantize(kv)
    wrapper = _wrapper("HND", True, batch_size, indices.numel())
    wrapper.plan(
        indptr,
        indices,
        last,
        hq,
        hkv,
        d,
        page_size,
        q_data_type=FP8,
        kv_data_type=FP8,
        o_data_type=torch.bfloat16,
    )
    out = torch.empty(q8.shape, dtype=torch.bfloat16, device="cuda")
    kwargs = dict(q_scale=q_scale, k_scale=kv_scale, v_scale=kv_scale, out=out)
    wrapper.run(q8, kv8, **kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q8, kv8, **kwargs)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        graph.replay()
        torch.cuda.synchronize()
    fills = [e.name for e in prof.events() if "Fill" in e.name]
    assert not fills, fills


def test_cudnn_wrapper_fp8_late_cold_miss_keeps_captured_scale(monkeypatch):
    """Two cold misses race on one scale value: the first publishes and a graph
    captures its pointer; the second (whose lookup missed before that publish)
    must not replace the entry, or the captured buffer is freed and reused."""
    batch_size, kv_len, page_size, hq, hkv, d = 2, 256, 16, 8, 2, 128
    q, kv, indptr, indices, last, kv_lens = _paged_case(
        batch_size, kv_len, page_size, hq, hkv, d
    )
    q8, q_scale = _quantize(q)
    kv8, kv_scale = _quantize(kv)
    wrapper = _wrapper("HND", True, batch_size, indices.numel())
    wrapper.plan(
        indptr,
        indices,
        last,
        hq,
        hkv,
        d,
        page_size,
        q_data_type=FP8,
        kv_data_type=FP8,
        o_data_type=torch.bfloat16,
    )
    out = torch.empty(q8.shape, dtype=torch.bfloat16, device="cuda")
    fresh = q_scale * 1.000244140625  # not used anywhere else
    kwargs = dict(q_scale=fresh, k_scale=kv_scale, v_scale=kv_scale, out=out)
    wrapper.run(q8, kv8, **kwargs)  # first cold miss publishes the entry
    first = next(t for k, t in cudnn_decode._scalar_scales.items() if k[1] == fresh)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q8, kv8, **kwargs)
    torch.cuda.synchronize()

    class StaleLookup(dict):
        """The second miss: its lookup ran before the first publish."""

        def get(self, key, default=None):
            return default if key[1] == fresh else super().get(key, default)

    monkeypatch.setattr(
        cudnn_decode, "_scalar_scales", StaleLookup(cudnn_decode._scalar_scales)
    )
    second = cudnn_decode._device_scalar(fresh, first.device)
    assert second is first
    assert dict.get(cudnn_decode._scalar_scales, (first.device, fresh)) is first
    del first, second
    # Grab any freed small blocks with NaN, then replay the capture.
    poison = [torch.full((1,), float("nan"), device="cuda") for _ in range(256)]
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    del poison
    ref, _ = _reference(
        q8.float() * fresh, kv8.float() * kv_scale, indptr, indices, kv_lens, d**-0.5
    )
    _assert_close_fp8(out, ref)


def test_cudnn_wrapper_fp8_first_scalar_scale_use_inside_capture():
    """A scale value first seen during capture is filled on the capture stream
    (no host sync, which would invalidate the capture) and is not cached."""
    batch_size, kv_len, page_size, hq, hkv, d = 2, 256, 16, 8, 2, 128
    q, kv, indptr, indices, last, kv_lens = _paged_case(
        batch_size, kv_len, page_size, hq, hkv, d
    )
    q8, q_scale = _quantize(q)
    kv8, kv_scale = _quantize(kv)
    wrapper = _wrapper("HND", True, batch_size, indices.numel())
    wrapper.plan(
        indptr,
        indices,
        last,
        hq,
        hkv,
        d,
        page_size,
        q_data_type=FP8,
        kv_data_type=FP8,
        o_data_type=torch.bfloat16,
    )
    out = torch.empty(q8.shape, dtype=torch.bfloat16, device="cuda")
    # Warm up with tensor scales so the graph is built but no Python-float
    # scale has been cached yet.
    warm = torch.tensor([q_scale], device="cuda")
    wrapper.run(q8, kv8, q_scale=warm, k_scale=warm, v_scale=warm, out=out)
    fresh = q_scale * 1.00048828125  # not used anywhere else
    assert not any(key[1] == fresh for key in cudnn_decode._scalar_scales)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q8, kv8, q_scale=fresh, k_scale=kv_scale, v_scale=kv_scale, out=out)
    assert not any(key[1] == fresh for key in cudnn_decode._scalar_scales)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    ref, _ = _reference(
        q8.float() * fresh, kv8.float() * kv_scale, indptr, indices, kv_lens, d**-0.5
    )
    _assert_close_fp8(out, ref)


@pytest.mark.parametrize(
    "plan_kwargs",
    [
        # Mixed bf16 query x FP8 cache: quantize the query instead.
        dict(q_data_type=torch.bfloat16, kv_data_type=FP8),
        # FP8 output is not served.
        dict(q_data_type=FP8, kv_data_type=FP8),
        dict(q_data_type=FP8, kv_data_type=torch.bfloat16, o_data_type=torch.bfloat16),
    ],
)
def test_cudnn_wrapper_fp8_rejects_unsupported_contracts(plan_kwargs):
    q, kv, indptr, indices, last, _ = _paged_case(2, 64, 16, 8, 2, 128)
    with pytest.raises(NotImplementedError, match="cudnn decode backend"):
        _wrapper("HND").plan(indptr, indices, last, 8, 2, 128, 16, **plan_kwargs)


def test_cudnn_decode_fp8_rejects_mixed_and_half_scales():
    q, kv, *_ = _paged_case(2, 64, 16, 8, 2, 128)
    kv8, _ = _quantize(kv)
    tables = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    lens = torch.full((2, 1, 1, 1), 64, dtype=torch.int32, device="cuda")
    workspace = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    common = dict(max_sequence_kv=64, actual_seq_lens_kv=lens, block_tables=tables)
    with pytest.raises(ValueError, match="takes an FP8 query"):
        cudnn_decode.cudnn_batch_decode_with_kv_cache(
            q.bfloat16(), kv8[:, 0], kv8[:, 1], 0.1, workspace, **common
        )
    kv16 = kv.bfloat16()
    with pytest.raises(ValueError, match="FP8 inputs only"):
        cudnn_decode.cudnn_batch_decode_with_kv_cache(
            q.bfloat16(),
            kv16[:, 0],
            kv16[:, 1],
            0.1,
            workspace,
            q_scale=2.0,
            **common,
        )
    with pytest.raises(ValueError, match="scalar float32"):
        cudnn_decode.cudnn_batch_decode_with_kv_cache(
            _quantize(q)[0],
            kv8[:, 0],
            kv8[:, 1],
            0.1,
            workspace,
            q_scale=torch.ones(2, device="cuda"),
            **common,
        )


def test_cudnn_decode_fp8_rejects_sinks():
    q, kv, *_ = _paged_case(2, 64, 16, 8, 2, 128)
    kv8, _ = _quantize(kv)
    tables = torch.arange(8, dtype=torch.int32, device="cuda").view(2, 4)
    lens = torch.full((2, 1, 1, 1), 64, dtype=torch.int32, device="cuda")
    workspace = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    with pytest.raises(NotImplementedError, match="sinks"):
        cudnn_decode.cudnn_batch_decode_with_kv_cache(
            _quantize(q)[0],
            kv8[:, 0],
            kv8[:, 1],
            0.1,
            workspace,
            max_sequence_kv=64,
            actual_seq_lens_kv=lens,
            block_tables=tables,
            sinks=torch.zeros(8, device="cuda"),
        )
