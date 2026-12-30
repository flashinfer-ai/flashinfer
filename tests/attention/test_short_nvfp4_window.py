# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

import sys

import pytest
import torch

import flashinfer
from flashinfer.utils import get_compute_capability

requires_sm103 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) != (10, 3),
    reason="SM103 NVFP4 context",
)


@requires_sm103
@pytest.mark.parametrize("batch,width", [(1, 8), (2, 6), (4, 3), (8, 8)])
@pytest.mark.parametrize("page_size", [64, 128, 256, 512, 1024])
def test_short_nvfp4_window_graph(batch, width, page_size, monkeypatch):
    """Check both edges, eviction, variable offsets and swizzled V scales."""
    pytest.importorskip("triton")
    import flashinfer.triton.short_window as sw

    called = []
    original = sw.short_window

    def record(*args):
        called.append(True)
        return original(*args)

    monkeypatch.setattr(sw, "short_window", record)
    device = "cuda"
    fp8 = torch.float8_e4m3fn
    left = 8191
    tokens = batch * width
    query = torch.ones((tokens, 8, 256), dtype=fp8, device=device)
    result = torch.empty_like(query)
    capacity = 8192 // page_size + 2
    shape = (capacity * batch + 1, 2, 2, page_size)
    kv = torch.zeros((*shape, 128), dtype=torch.uint8, device=device)
    sf = torch.ones((*shape, 16), dtype=fp8, device=device)
    # Physical page zero is not resident in any of the windows.
    sf[0].view(torch.uint8).fill_(127)
    table = torch.zeros((batch, 2048), dtype=torch.int32, device=device)
    starts = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    lengths = torch.zeros(batch, dtype=torch.int32, device=device)
    pages = torch.zeros_like(starts)
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device=device)

    def run():
        flashinfer.prefill.trtllm_batch_context_with_kv_cache(
            query=query,
            out=result,
            kv_cache=kv.unbind(1),
            kv_cache_sf=sf.unbind(1),
            workspace_buffer=workspace,
            block_tables=table,
            seq_lens=lengths,
            batch_size=batch,
            max_q_len=width,
            max_kv_len=2048 * page_size,
            cum_seq_lens_q=starts,
            cum_seq_lens_kv=pages,
            causal=False,
            window_left=left,
            window_right=left,
            bmm1_scale=1 / 16,
            bmm2_scale=2.0,
        )

    def prepare(shift):
        table.zero_()
        kv.zero_()
        kv[:, 1].fill_(0x22)  # Two E2M1 ones.
        sf[1:].fill_(1)
        ref = torch.full(query.shape, -1.0, device=device)
        base = 0
        for i in range(batch):
            n = width if shift == 0 else (width - i) % (width + 1)
            # Cross the 64-token boundary on successive replays.
            end = 65536 + n + shift - i
            lengths[i] = end
            starts[i + 1] = base + n
            first = end - n - left
            begin, stop = first // page_size, (end + page_size - 1) // page_size
            p = ((i + shift) % batch) * capacity + 1
            table[i, begin:stop] = torch.arange(p, p + stop - begin, device=device)
            if n == 0:
                continue
            # A single high-scoring key dominates at each KV head. Head
            # zero tests the moving left edge, head one the non-causal end.
            for h, pos in enumerate((first + n // 2, end - 1)):
                page = p + pos // page_size - begin
                t = pos % page_size
                kv[page, 0, h, t].fill_(0x77)
                kv[page, 1, h, t].fill_(0x44)  # Two E2M1 twos.
                sf[page, 1, h].view(-1, 16, 4)[t // 4, ::2, t % 4] = 2
                active = n if h else n // 2 + 1
                view = ref[base : base + n, h * 4 : h * 4 + 4]
                view.fill_(2)
                view[:active].fill_(4)
                view[:active].view(active, 4, 16, 16)[:, :, ::2].fill_(8)
            base += n
        pages[1:] = ((lengths + page_size - 1) // page_size).cumsum(0)
        return ref

    prepare(0)
    run()
    assert called
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for shift in [1, 2, 63, 64, page_size - 1, page_size, 0]:
        ref = prepare(shift)
        result.fill_(-1)
        graph.replay()
        torch.testing.assert_close(result.float(), ref, atol=0, rtol=0)


def _random_window_inputs(batch, width, page_size, seed):
    torch.manual_seed(seed)
    device = "cuda"
    fp8 = torch.float8_e4m3fn
    cols = 40960 // page_size
    pages = batch * cols + 1
    kv = torch.randint(256, (pages, 2, 2, page_size, 128), device=device)
    kv = kv.to(torch.uint8)
    sf = torch.rand(pages, 2, 2, page_size, 16, device=device) * 0.25 + 0.0625
    sf = sf.to(fp8)
    # Every logical page maps to a distinct, permuted physical page.
    table = torch.randperm(pages - 1, device=device)[: batch * cols] + 1
    table = table.view(batch, cols).int()
    lengths = torch.randint(width, 40960, (batch,), device=device).int()
    lengths[0] = 40960
    counts = torch.randint(1, width + 1, (batch,), device=device).int()
    counts[0] = width
    starts = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    starts[1:] = counts.cumsum(0)
    cu_kv = torch.zeros_like(starts)
    cu_kv[1:] = ((lengths + page_size - 1) // page_size).cumsum(0)
    query = torch.randn(int(starts[-1]), 8, 256, device=device).to(fp8)
    return query, kv, sf, table, lengths, starts, cu_kv


def _window_context(query, kv, sf, table, lengths, starts, cu_kv, width, **kwargs):
    args = dict(
        query=query,
        kv_cache=kv.unbind(1),
        kv_cache_sf=sf.unbind(1),
        workspace_buffer=torch.zeros(128 << 20, dtype=torch.uint8, device="cuda"),
        block_tables=table,
        seq_lens=lengths,
        max_q_len=width,
        max_kv_len=table.size(1) * kv.size(3),
        bmm1_scale=1 / 16,
        bmm2_scale=2.0,
        batch_size=lengths.numel(),
        cum_seq_lens_q=starts,
        cum_seq_lens_kv=cu_kv,
        causal=False,
        window_left=8191,
        window_right=8191,
    )
    args.update(kwargs)
    return flashinfer.prefill.trtllm_batch_context_with_kv_cache(**args)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _decode_pages(data, scales, value):
    """Decode [pages, tokens, 128] NVFP4 bytes with E4M3 scales to FP32."""
    lut = torch.tensor(_E2M1 + tuple(-x for x in _E2M1), device=data.device)
    pages, tokens = data.shape[:2]
    pairs = torch.stack((lut[(data & 15).long()], lut[(data >> 4).long()]), -1)
    scales = scales.float()
    if value:
        # V scales interleave four adjacent tokens at each scale index.
        scales = scales.view(pages, tokens // 4, 16, 4).transpose(-1, -2)
    scales = scales.reshape(pages, tokens, 16, 1)
    return (pairs.view(pages, tokens, 16, 16) * scales).view(pages * tokens, 256)


def _window_reference(query, kv, sf, table, lengths, starts, left, qk, v_scale):
    out = torch.empty(query.shape, device=query.device)
    for b in range(lengths.numel()):
        end, lo, hi = int(lengths[b]), int(starts[b]), int(starts[b + 1])
        pages = table[b, : (end + kv.size(3) - 1) // kv.size(3)].long()
        k = [_decode_pages(kv[pages, 0, g], sf[pages, 0, g], False) for g in (0, 1)]
        v = [_decode_pages(kv[pages, 1, g], sf[pages, 1, g], True) for g in (0, 1)]
        for i in range(hi - lo):
            first = max(0, end - (hi - lo) + i - left)
            for h in range(8):
                keys, vals = k[h // 4][first:end], v[h // 4][first:end]
                p = torch.softmax(keys @ query[lo + i, h].float() * qk, 0)
                out[lo + i, h] = p @ vals * v_scale
    return out


@requires_sm103
@pytest.mark.parametrize("batch,width", [(1, 8), (3, 5), (8, 2)])
@pytest.mark.parametrize("page_size", [64, 256])
def test_short_nvfp4_window_matches_reference(batch, width, page_size, monkeypatch):
    """Random pages and scales: both routes match an FP32 reference equally."""
    pytest.importorskip("triton")
    inputs = _random_window_inputs(batch, width, page_size, seed=batch * page_size)
    query, kv, sf, table, lengths, starts, _ = inputs
    ref = _window_reference(query, kv, sf, table, lengths, starts, 8191, 1 / 16, 2.0)
    split = _window_context(*inputs, width).float()
    # Without the module, the call takes the original TRTLLM-gen route.
    monkeypatch.setitem(sys.modules, "flashinfer.triton.short_window", None)
    original = _window_context(*inputs, width).float()
    split_error = ((split - ref).norm() / ref.norm()).item()
    original_error = ((original - ref).norm() / ref.norm()).item()
    print(f"relative L2 error: split {split_error:.4f}, original {original_error:.4f}")
    assert split.isfinite().all()
    # FP8 output rounding alone gives about 0.036.
    assert split_error < 0.045
    assert split_error < original_error * 1.25


@requires_sm103
@pytest.mark.parametrize(
    "change,routed",
    [
        ({}, True),
        ({"window_left": 8190, "window_right": 8190}, False),
        ({"window_right": 7}, False),
        ({"bmm2_scale": "tensor"}, False),
        ({"return_lse": True}, False),
    ],
)
def test_short_nvfp4_window_routing(change, routed, monkeypatch):
    """Only the qualified shape takes the split-window kernel."""
    pytest.importorskip("triton")
    import flashinfer.triton.short_window as sw

    called = []
    original = sw.short_window

    def record(*args):
        called.append(True)
        return original(*args)

    monkeypatch.setattr(sw, "short_window", record)
    inputs = _random_window_inputs(2, 4, 64, seed=7)
    if change.get("bmm2_scale") == "tensor":
        change = {"bmm2_scale": torch.tensor([2.0], device="cuda")}
    _window_context(*inputs, 4, **change)
    assert bool(called) == routed


@requires_sm103
@pytest.mark.parametrize("qk_scale", [1 / 16, 1e6])
def test_short_nvfp4_window_large_qk_scale(qk_scale, monkeypatch):
    """Uneven splits keep their weights when a large scale inflates the peak."""
    pytest.importorskip("triton")
    import flashinfer.triton.short_window as sw

    called = []
    original = sw.short_window

    def record(*args):
        called.append(True)
        return original(*args)

    monkeypatch.setattr(sw, "short_window", record)
    device = "cuda"
    fp8 = torch.float8_e4m3fn
    # Uniform scores over 65 keys: a full 64-token page with V = 0 and one
    # token on the next page with V = 2.
    kv = torch.zeros((3, 2, 2, 64, 128), dtype=torch.uint8, device=device)
    kv[1:, 0].fill_(0x22)  # K: E2M1 ones.
    kv[2, 1, :, 0].fill_(0x44)  # V: E2M1 twos at token 64.
    sf = torch.ones((3, 2, 2, 64, 16), dtype=fp8, device=device)
    query = torch.ones((2, 8, 256), dtype=fp8, device=device)
    out = flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        query=query,
        kv_cache=kv.unbind(1),
        kv_cache_sf=sf.unbind(1),
        workspace_buffer=torch.zeros(128 << 20, dtype=torch.uint8, device=device),
        block_tables=torch.tensor([[1, 2]], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([65], dtype=torch.int32, device=device),
        max_q_len=2,
        max_kv_len=128,
        bmm1_scale=qk_scale,
        bmm2_scale=1.0,
        batch_size=1,
        cum_seq_lens_q=torch.tensor([0, 2], dtype=torch.int32, device=device),
        cum_seq_lens_kv=torch.tensor([0, 2], dtype=torch.int32, device=device),
        causal=False,
        window_left=8191,
        window_right=8191,
    )
    assert called
    expected = torch.full(out.shape, 2 / 65, device=device)
    torch.testing.assert_close(out.float(), expected, rtol=0.07, atol=0)
