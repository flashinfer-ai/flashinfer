# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
import pytest
import torch


@pytest.mark.parametrize("pages,heads", [(3, 1), (1, 3), (1, 1)])
def test_packed_v_singleton_strides(pages, heads):
    from flashinfer.attention.kernels.mixed_kv_fmha import _normalize_packed_v_strides

    # Offset and padded row stride must survive the reinterpretation.
    raw = torch.arange(pages * heads * 64 * 68, dtype=torch.int32).byte()
    v = raw.reshape(pages, heads, 64, 68)[..., 2:66]
    odd = v
    for axis in (0, 1):
        if odd.size(axis) == 1:
            odd = odd.squeeze(axis).unsqueeze(-1).movedim(-1, axis)
    with pytest.raises(RuntimeError):
        odd.view(torch.uint16)
    assert _normalize_packed_v_strides(v) is v
    words = _normalize_packed_v_strides(odd).view(torch.uint16)
    assert words.data_ptr() == v.data_ptr()
    assert torch.equal(words, v.view(torch.uint16))


@pytest.mark.parametrize("offset,row_stride", [(1, 64), (0, 65)])
def test_packed_v_rejects_misaligned_live_rows(offset, row_stride):
    from flashinfer.attention.kernels.mixed_kv_fmha import _normalize_packed_v_strides

    raw = torch.empty(64 * row_stride + 1, dtype=torch.uint8)
    v = raw.as_strided((1, 1, 64, 64), (1, 1, row_stride, 1), offset)
    with pytest.raises(RuntimeError):
        _normalize_packed_v_strides(v).view(torch.uint16)


def _decode_v(packed, sf):
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
    )
    codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2)
    raw = lut[codes.long()] * sf.float().repeat_interleave(16, -1)
    return raw.clamp(-448, 448).to(torch.float8_e4m3fn).float()


def _reference(q, k, v, sf, table, lens, indptr, qk_scale, v_scale):
    output = []
    for seq, length in enumerate(lens.tolist()):
        lo, hi = indptr[seq : seq + 2].tolist()
        if hi == lo:
            continue
        rows = torch.arange(length, device=q.device)
        p = table[seq, rows // k.size(2)].long()
        t = rows % k.size(2)
        ks = k.float()[p, :, t].repeat_interleave(q.size(1) // k.size(1), 1)
        vs = _decode_v(v, sf)[p, :, t].repeat_interleave(q.size(1) // k.size(1), 1)
        scores = torch.einsum("qhd,khd->qhk", q[lo:hi].float(), ks) * qk_scale
        pos = torch.arange(length - (hi - lo), length, device=q.device)
        scores.masked_fill_(rows[None, None, :] > pos[:, None, None], -torch.inf)
        output.append(torch.einsum("qhk,khd->qhd", scores.softmax(-1), vs) * v_scale)
    return torch.cat(output)


def _writer_scale_layout(logical):
    pages, heads, tokens, groups = logical.shape
    # Independent tensor permutation: the token lane becomes the innermost axis.
    return (
        logical.reshape(pages, heads, tokens // 4, 4, 4, groups // 4)
        .permute(0, 1, 2, 4, 5, 3)
        .reshape_as(logical)
    )


def test_compact_context_graph(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103a compact context")
    from flashinfer.attention.kernels import mixed_kv_fmha as kernel

    torch.manual_seed(43)
    dev, fp8 = "cuda", torch.float8_e4m3fn
    b, nq = 12, 128
    q = torch.randn(nq, 8, 128, device=dev).to(fp8)
    k = torch.randn(11, 1, 64, 128, device=dev).to(fp8)
    v = torch.randint(256, (11, 1, 64, 64), device=dev, dtype=torch.uint8)
    logical = (torch.rand(11, 1, 64, 8, device=dev) + 0.25).to(fp8)
    sf = _writer_scale_layout(logical)
    table = torch.randint(11, (b, 40), device=dev, dtype=torch.int32)
    lens = torch.full((b,), 173, device=dev, dtype=torch.int32)
    ptr = torch.zeros(b + 1, device=dev, dtype=torch.int32)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    assert kernel._compact_context_grid(b, nq, nq, 8)
    args = (q, k, v, sf, table, lens, ptr, nq, out, 0.085, 0.75)
    ptr[1:] = nq
    kernel.run(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernel.run(*args)
    for sizes in (
        [1, 5, 0, 7, 0, 0, 115, 0, 0, 0, 0, 0],
        [0, 0, 9, 0, 0, 0, 1, 0, 110, 0, 0, 8],
    ):
        torch.cumsum(torch.tensor(sizes, device=dev, dtype=ptr.dtype), 0, out=ptr[1:])
        table.copy_(table.roll(2, 0))
        out.fill_(float("nan"))
        graph.replay()
        compact = out.clone()
        out.fill_(float("nan"))
        with monkeypatch.context() as m:
            m.setattr(kernel, "_compact_context_grid", lambda *args: 0)
            kernel.run(*args)
        assert torch.equal(compact, out)
        ref = _reference(q, k, v, logical, table, lens, ptr, 0.085, 0.75)
        assert (compact.float() - ref).norm() / ref.norm() < 0.055


def test_compact_context_batch_sizes_reuse_kernel(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103a compact context")
    from flashinfer.attention.kernels import mixed_kv_fmha as kernel

    dev, fp8 = "cuda", torch.float8_e4m3fn
    q = torch.zeros((128, 8, 128), device=dev, dtype=fp8)
    k = torch.zeros((1, 1, 64, 128), device=dev, dtype=fp8)
    v = torch.full((1, 1, 64, 64), 0x22, device=dev, dtype=torch.uint8)
    sf = torch.ones((1, 1, 64, 8), device=dev, dtype=fp8)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    table = torch.zeros((64, 40), device=dev, dtype=torch.int32)
    lens = torch.full((64,), 131, device=dev, dtype=torch.int32)
    ptr = torch.zeros((65,), device=dev, dtype=torch.int32)
    original = kernel._paged_mixed_qmul_fmha
    compiled = []

    class Capture:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled.append(original[grid](*args, **kwargs))
                return compiled[-1]

            return launch

    monkeypatch.setattr(kernel, "_paged_mixed_qmul_fmha", Capture())
    for b in (8, 9, 16, 31, 32, 63, 64):
        assert kernel._compact_context_grid(b, 128, 128, 8)
        ptr.zero_()
        ptr[b] = q.shape[0]
        out.fill_(float("nan"))
        kernel.run(q, k, v, sf, table[:b], lens[:b], ptr[: b + 1], 128, out, 0.125, 1.0)
        assert torch.all((out.float() - 1).abs() < 0.015)
    assert len(compiled) == 7 and all(x is compiled[0] for x in compiled)


@pytest.mark.parametrize("poison", ["key", "value_scale"])
@pytest.mark.parametrize("kv_heads", [1, 2])
def test_bulk_decode_partial_page_graph(poison, kv_heads):
    _check_bulk_partial_page(poison, kv_heads, 8, 128)


@pytest.mark.parametrize(("hk", "hq"), [(1, 4), (1, 8), (2, 16)])
def test_h256_bulk_decode_partial_page_graph(hk, hq):
    _check_bulk_partial_page("both", hk, hq, 256)


def _check_bulk_partial_page(poison, kv_heads, hq, d):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103a bulk decode")
    from flashinfer.attention.mixed_kv import paged_fp8_k_nvfp4_v_fmha

    dev, fp8 = "cuda", torch.float8_e4m3fn
    table = (torch.arange(40, device=dev, dtype=torch.int32) % 3).repeat(8, 1)
    lens = torch.zeros(8, device=dev, dtype=torch.int32)
    ptr = torch.ones(9, device=dev, dtype=torch.int32)
    ptr[0] = 0
    k = torch.zeros(3, kv_heads, 64, d, device=dev, dtype=fp8)
    v = torch.full((3, kv_heads, 64, d // 2), 0x22, device=dev, dtype=torch.uint8)
    sf = torch.ones(3, kv_heads, 64, d // 16, device=dev, dtype=fp8)
    q = torch.ones(1, hq, d, device=dev, dtype=fp8)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    expected = torch.ones_like(out)
    if d == 256:
        # Different values in the two MMA tiles expose duplicate half-page reads.
        v[..., d // 4 :].fill_(0x44)
        expected[..., d // 2 :] = 2.0

    def run():
        return paged_fp8_k_nvfp4_v_fmha(
            q,
            k,
            v,
            sf,
            table,
            lens,
            ptr,
            max_q_len=1,
            out=out,
            qk_scale=0.125,
            v_scale=1.0,
        )

    lens[0] = 64
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for length in (1, 63, 64, 65, 129):
        page, last = divmod(length - 1, 64)
        lens[0] = length
        if poison in ("key", "both"):
            k.zero_()
            k.view(torch.uint8)[page, :, last + 1 :] = 0x7F
        if poison in ("value_scale", "both"):
            logical = torch.ones_like(sf, dtype=torch.float32)
            logical[page, :, last + 1 :] = float("nan")
            sf.copy_(_writer_scale_layout(logical.to(fp8)))
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0.01, atol=0.003)


@pytest.mark.parametrize("dim", [128, 256])
def test_scale_addresses_match_writer_tiles(dim):
    groups = dim // 16
    token = torch.arange(64)[:, None]
    group = torch.arange(groups)[None, :]
    logical = (100 * token + group).view(1, 1, 64, groups)
    stored = _writer_scale_layout(logical)
    # Address arithmetic from vLLM's swizzle_scale_offset(t, s, scale_dim).
    t = 4 * (token // 4) + group // (groups // 4)
    s = (group % (groups // 4)) * 4 + token % 4
    torch.testing.assert_close(stored[0, 0, t, s], logical[0, 0])
    assert not torch.equal(stored, logical)


def test_ragged_reducer_reuses_code_across_live_batch_sizes():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103")
    from flashinfer.attention.kernels.mixed_kv_bulk_decode import _finish_ragged

    kernels = []
    for b in (65, 97, 128, 255, 512, 767):
        h, d, s = 8, 128, 2
        parts = torch.randn(s, b, h, d, device="cuda")
        l = torch.ones(s, b, h, device="cuda")
        m = torch.zeros_like(l)
        ptr = torch.arange(b + 1, device="cuda", dtype=torch.int32)
        lens = torch.ones_like(ptr[:-1])
        out = torch.empty_like(parts[0], dtype=torch.bfloat16)
        kernels.append(
            _finish_ragged[(b, h)](
                parts,
                l,
                m,
                ptr,
                lens,
                out,
                1.0,
                *out.stride()[:2],
                h,
                d,
                s,
                num_warps=4,
            )
        )
        torch.testing.assert_close(out, parts.mean(0).to(out.dtype), atol=0, rtol=0)
    assert all(k is kernels[0] for k in kernels)


def test_reference_nibble_order_and_saturation():
    x = torch.tensor(
        [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2, dtype=torch.uint8
    )
    y = _decode_v(x, torch.tensor([1.0, 128.0]).to(torch.float8_e4m3fn))
    assert y[:16].tolist() == [
        0,
        0.5,
        1,
        1.5,
        2,
        3,
        4,
        6,
        0,
        -0.5,
        -1,
        -1.5,
        -2,
        -3,
        -4,
        -6,
    ]
    assert y[23].item() == 448 and y[-1].item() == -448


@pytest.mark.parametrize("d,group", [(128, 1), (128, 4), (256, 8)])
def test_ragged_attention_and_graph_replay(d, group):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires a QMUL-capable Blackwell GPU")
    from flashinfer.attention.mixed_kv import paged_fp8_k_nvfp4_v_fmha

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(42)
    pages, heads, page = 8, 2, 64
    # vLLM packs three differently strided views inside each physical page.
    sizes = [heads * page * n for n in (d, d // 2, d // 16)]
    storage = torch.empty((pages, sum(sizes) + 128), device=device, dtype=torch.uint8)
    k, v, sf, _ = storage.split(sizes + [128], dim=1)
    fp8 = torch.float8_e4m3fn
    k = k.view(pages, heads, page, d).view(fp8)
    v = v.view(pages, heads, page, d // 2)
    sf = sf.view(pages, heads, page, d // 16).view(fp8)
    k.copy_(torch.randn(k.shape, generator=rng, device=device))
    v.random_(0, 256, generator=rng)
    logical_sf = (torch.rand(sf.shape, generator=rng, device=device) + 0.0625).to(fp8)
    sf.copy_(_writer_scale_layout(logical_sf))
    q = torch.randn((37, heads * group, d), generator=rng, device=device).to(fp8)
    out = torch.empty_like(q, dtype=torch.bfloat16)
    table = torch.tensor(
        [[6, 5, 2], [0, 4, 3], [7, 1, 2]], device=device, dtype=torch.int32
    )
    lens = torch.tensor([65, 1, 129], device=device, dtype=torch.int32)
    ptr = torch.tensor([0, 36, 37, 37], device=device, dtype=torch.int32)
    scales = dict(qk_scale=0.8 / d**0.5, v_scale=1.75)

    def run():
        return paged_fp8_k_nvfp4_v_fmha(
            q, k, v, sf, table, lens, ptr, max_q_len=36, out=out, **scales
        )

    def check():
        ref = _reference(q, k, v, logical_sf, table, lens, ptr, **scales)
        err = (out.float() - ref).norm() / ref.norm()
        assert out.isfinite().all() and err < 0.055, err
        # A single valid KV has unit probability; no softmax error can mask
        # a nibble, scale, or lane-order bug in this case.
        if lens[1].item() == 1:
            torch.testing.assert_close(
                out[-1], ref[-1].bfloat16(), rtol=0.008, atol=0.003
            )

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for lengths, offsets in [
        ([73, 65, 1], [0, 15, 37, 37]),
        ([1, 2, 132], [0, 1, 1, 37]),
    ]:
        table.copy_(table.roll(1, dims=0))
        lens.copy_(torch.tensor(lengths, device=device, dtype=torch.int32))
        ptr.copy_(torch.tensor(offsets, device=device, dtype=torch.int32))
        out.fill_(torch.nan)
        graph.replay()
        check()


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize(
    ("width", "batch", "hk"),
    [
        (3, 4, 2),
        (160, 4, 2),
        (136, 1, 2),
        (3, 16, 2),
        (160, 64, 2),
        (625, 16, 8),
        (625, 8, 2),
        (168, 1, 1),
        (168, 2, 1),
        (40, 3, 1),
        (168, 4, 1),
        (33, 5, 1),
        (168, 6, 1),
        (168, 7, 1),
        (169, 1, 1),
        (168, 16, 1),
        (168, 64, 1),
        (4116, 1, 1),
        (4200, 8, 1),
        (168, 128, 1),
        (168, 992, 1),
    ],
)
def test_short_decode_graph(layout, width, batch, hk):
    _check_short_decode_graph(layout, width, batch, hk, 8 if hk == 1 else 4 * hk, 128)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize(
    ("width", "batch", "hk", "hq"),
    [
        (128, 1, 1, 4),
        (160, 4, 2, 16),
        (128, 8, 1, 8),
        (128, 16, 2, 16),
        (128, 24, 2, 16),  # Three KV splits in the HND bulk decoder.
        (512, 32, 1, 4),
        (4096, 1, 1, 4),
        (4096, 32, 1, 8),
        (1024, 32, 2, 16),
        (4096, 1, 2, 16),
        (4096, 32, 2, 16),
    ],
)
def test_h256_short_decode_graph(layout, width, batch, hk, hq):
    from unittest.mock import patch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("requires SM103 H256 split decode")
    from flashinfer.attention.kernels import mixed_kv_bulk_decode, mixed_kv_decode

    use_bulk = (batch >= 8 or width > 512) and (hk == 1 or layout == "HND")
    with (
        patch.object(
            mixed_kv_bulk_decode, "run", wraps=mixed_kv_bulk_decode.run
        ) as bulk,
        patch.object(
            mixed_kv_decode, "run_decode", wraps=mixed_kv_decode.run_decode
        ) as split,
    ):
        _check_short_decode_graph(layout, width, batch, hk, hq, 256)
        assert bulk.called == use_bulk
        assert split.called == (not use_bulk and width <= 512)


@pytest.mark.parametrize(
    ("d", "hk", "hq", "width", "batch", "layout", "use_bulk"),
    [
        (256, 4, 24, 160, 1, "HND", True),
        (256, 2, 12, 512, 16, "HND", True),
        (256, 1, 6, 4096, 32, "NHD", True),
        (256, 1, 3, 160, 4, "HND", True),
        (256, 2, 12, 160, 4, "NHD", False),
        (256, 1, 6, 159, 4, "HND", False),
        (128, 8, 64, 160, 1, "HND", True),
        (128, 4, 32, 256, 16, "HND", True),
        (128, 2, 16, 256, 36, "HND", True),
        (128, 1, 8, 256, 64, "NHD", True),
        (128, 2, 16, 256, 64, "NHD", False),
        (128, 4, 32, 257, 16, "HND", False),
        (128, 2, 16, 256, 65, "HND", True),
        (128, 2, 16, 256, 512, "HND", True),
        (128, 1, 8, 256, 128, "NHD", True),
        (128, 4, 32, 255, 128, "HND", False),
        (128, 2, 16, 256, 513, "HND", False),
    ],
)
def test_sharded_decode_dispatch(d, hk, hq, width, batch, layout, use_bulk):
    from unittest.mock import patch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires a QMUL-capable Blackwell GPU")
    from flashinfer.attention.kernels import mixed_kv_bulk_decode as bulk

    use_bulk = use_bulk and torch.cuda.get_device_capability() == (10, 3)
    with patch.object(bulk, "run", wraps=bulk.run) as dispatch:
        _check_short_decode_graph(layout, width, batch, hk, hq, d, use_bulk)
        assert dispatch.called == use_bulk


def _check_short_decode_graph(layout, width, batch, hk, hq, d, expected_bulk=None):
    from flashinfer.attention.mixed_kv import paged_fp8_k_nvfp4_v_fmha

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires a QMUL-capable Blackwell GPU")
    dev = "cuda"
    fp8 = torch.float8_e4m3fn
    torch.manual_seed(21)

    def allocate(d, dtype):
        if layout == "HND":
            return torch.empty((12, hk, 64, d), device=dev, dtype=dtype)
        return torch.empty((12, 64, hk, d), device=dev, dtype=dtype).transpose(1, 2)

    k = allocate(d, fp8)
    k.copy_(torch.randn(k.shape, device=dev))
    v = allocate(d // 2, torch.uint8).random_(0, 256)
    if hk == 1 and layout == "NHD":
        # A sharded single-head V can have a nominal one-byte head stride.
        v = v.squeeze(1).unsqueeze(-1).movedim(-1, 1)
    sf = allocate(d // 16, fp8)
    logical = (torch.rand(sf.shape, device=dev) + 0.0625).to(fp8)
    sf.copy_(_writer_scale_layout(logical))
    table = torch.tensor(
        [[6, 7, 9], [9, 1, 3], [7, 5, 2], [1, 0, 4]], device=dev, dtype=torch.int32
    )
    table = table.repeat((batch + 3) // 4, (width + 2) // 3)[
        :batch, :width
    ].contiguous()
    states = (
        [([min(8192, width * 64)], [0, 1]), ([min(8703, width * 64 - 1)], [0, 1])]
        if batch == 1
        else [
            ([129, 0, 65, 1], [0, 1, 1, 2, 3]),
            ([0, 66, 1, width * 64 - 39], [0, 0, 1, 2, 3]),
        ]
    )
    if width == 4116:
        # One graph spans a short request and a partial final page past 256K.
        states = [([129], [0, 1]), ([256511], [0, 1])]
    if d == 256 and batch == 1 and width == 4096:
        states = [([129], [0, 1]), ([255999], [0, 1])]
    if batch in (2, 3):
        from itertools import accumulate

        states = []
        for l in ([65, 0, 33][:batch], [0, 98, 1][:batch]):
            states.append((l, list(accumulate((n > 0 for n in l), initial=0))))
    if batch > 4:
        pad = batch - 4
        (l0, p0), (l1, p1) = states
        states = [
            (l0 + [0] * pad, p0 + [p0[-1]] * pad),
            ([0] * pad + l1, [0] * pad + p1),
        ]
    lengths, offsets = states[0]
    q = torch.randn((offsets[-1], hq, d), device=dev).to(fp8)
    if d == 128 and torch.cuda.get_device_capability() == (10, 3):
        from flashinfer.attention.kernels.mixed_kv_bulk_decode import supported

        if expected_bulk is None:
            expected_bulk = (
                hk == 1 and 32 < width <= (4200 if batch <= 32 else 168)
            ) or (
                hk in (2, 8) and layout == "HND" and batch >= 8 and 32 < width <= 1024
            )
        assert supported(q, k, v, sf, table) == expected_bulk
    lens = torch.tensor(lengths, device=dev, dtype=torch.int32)
    ptr = torch.tensor(offsets, device=dev, dtype=torch.int32)
    out = torch.empty_like(q, dtype=torch.bfloat16)

    def run():
        return paged_fp8_k_nvfp4_v_fmha(
            q,
            k,
            v,
            sf,
            table,
            lens,
            ptr,
            max_q_len=1,
            out=out,
            qk_scale=0.073,
            v_scale=1.8,
        )

    run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    for l, p in states:
        lens.copy_(torch.tensor(l, device=dev))
        ptr.copy_(torch.tensor(p, device=dev))
        table.copy_(table.roll(1, 1))
        out.fill_(torch.nan)
        g.replay()
        ref = _reference(q, k, v, logical, table, lens, ptr, 0.073, 1.8)
        assert (
            torch.isfinite(out).all()
            and (out.float() - ref).norm() / ref.norm() < 0.055
        )
