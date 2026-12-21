"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Tests for dsa_indexer_logits(backend="sm80"): the ragged and paged FP8 scorers
``s[t, j] = k_scale[j] * sum_h w[t, h] * relu(q[t, h] . k[j])`` against an
fp64 reference, independence of the result from the key-range split, and the
argument checks.
"""

import math

import numpy as np
import pytest
import torch

from flashinfer.dsa_indexer import dsa_indexer_logits
from flashinfer.experimental.sm80_dsa_indexer import dsa_indexer_logits as sm80_logits

requires_sm8x = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8,
    reason="backend='sm80' needs an SM8x GPU",
)

H, D = 8, 128
FP8_MAX = 448.0


def _quant_k(x):
    amax = x.abs().float().amax(-1, keepdim=True).clamp(min=1e-4)
    sf = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    return (x / sf).to(torch.float8_e4m3fn), sf.squeeze(-1)


def _q(n, gen):
    return (torch.randn(n, H, D, generator=gen) * 2).to(torch.float8_e4m3fn)


def _w(n, gen):
    return torch.rand(n, H, generator=gen) * 0.1 - 0.02  # negative weights too


def _ref(q, k, k_scale, w):
    """fp64 scores of one row: q [H, D], k [n, D] fp8, w [H] -> [n]."""
    s = (q.double() @ k.double().T).clamp(min=0)
    return (w.double()[:, None] * s).sum(0) * k_scale.double()


def _build_paged(k, k_scale, lens, bs, gen):
    """Shuffled pages: per page bs*D fp8 values, then bs fp32 scales."""
    maxb = max(math.ceil(n / bs) for n in lens)
    nb = len(lens) * maxb + 3
    perm = torch.randperm(nb, generator=gen).tolist()
    cache = torch.zeros(nb, bs * (D + 4), dtype=torch.uint8)
    table = torch.zeros(len(lens), maxb, dtype=torch.int32)
    off = p = 0
    for b, n in enumerate(lens):
        for r in range(math.ceil(n / bs)):
            blk, p = perm[p], p + 1
            table[b, r] = blk
            m = min(bs, n - r * bs)
            t0 = off + r * bs
            cache[blk, : m * D] = (
                k[t0 : t0 + m].contiguous().view(torch.uint8).reshape(-1)
            )
            cache[blk, bs * D : bs * D + m * 4] = (
                k_scale[t0 : t0 + m].contiguous().view(torch.uint8).reshape(-1)
            )
        off += n
    return cache.view(nb, bs, 1, D + 4), table


def _assert_close(got, ref):
    err = (got.double().cpu() - ref).abs()
    denom = ref.abs().clamp(min=1e-30)
    assert err.max().item() <= 1e-5 * max(ref.abs().max().item(), 1e-30), (
        err.max().item()
    )
    # Per-element relative check for entries well above rounding noise floor.
    big = ref.abs() >= 1e-4 * max(ref.abs().max().item(), 1e-30)
    if big.any():
        assert (err[big] <= 1e-4 * denom[big]).all()


@requires_sm8x
@pytest.mark.parametrize("rows,keys", [(33, 64), (100, 300), (257, 2000), (515, 513)])
def test_ragged_matches_reference(rows, keys):
    gen = torch.Generator().manual_seed(rows * 7919 + keys)
    k, k_scale = _quant_k(torch.randn(keys, D, generator=gen) * 3)
    q, w = _q(rows, gen), _w(rows, gen)
    starts = torch.randint(0, keys // 2, (rows,), generator=gen)
    lens = torch.randint(0, keys // 2, (rows,), generator=gen)
    lens[::7] = 0  # empty rows
    ends = (starts + lens).clamp(max=keys)
    lens = ends - starts
    max_k = max(int(lens.max()), 1)
    dev = "cuda"
    args = [t.to(dev) for t in (q, k, w, starts.int(), ends.int())] + [k_scale.to(dev)]
    q_d, k_d, w_d, st_d, en_d, ks_d = args
    out, second = dsa_indexer_logits(
        q_d, k_d, w_d, st_d, en_d, max_row_keys=max_k, backend="sm80", k_scale=ks_d
    )
    assert second is None and out.shape == (rows, max_k)
    got = torch.cat([out[i, : int(lens[i])].cpu() for i in range(rows)])
    ref = torch.cat(
        [
            _ref(q[i], k[starts[i] : ends[i]], k_scale[starts[i] : ends[i]], w[i])
            for i in range(rows)
        ]
    )
    _assert_close(got, ref)
    # the result does not depend on how the key range is split
    out1 = sm80_logits(
        q_d, k_d, ks_d, w_d, st_d, en_d, max_row_keys=max_k, num_splits=1
    )
    for i in range(rows):
        n = int(lens[i])
        assert torch.equal(out[i, :n], out1[i, :n])


@requires_sm8x
@pytest.mark.parametrize(
    "ctx_rows,bs",
    [
        ([[65], [1], [200], [64], [130]], 64),
        ([[70, 71], [2, 3], [200, 199], [64, 64], [130, 0]], 64),
        ([[100, 101, 102, 103], [32, 33, 34, 35], [7, 7, 7, 7]], 32),
        ([[16, 17], [15, 16], [1, 2]], 16),
    ],
)
def test_paged_matches_reference(ctx_rows, bs):
    gen = torch.Generator().manual_seed(len(ctx_rows) * 131 + bs)
    batch, n = len(ctx_rows), len(ctx_rows[0])
    lens = [max(r) for r in ctx_rows]
    k, k_scale = _quant_k(torch.randn(sum(lens), D, generator=gen) * 3)
    cache, table = _build_paged(k, k_scale, lens, bs, gen)
    q = _q(batch * n, gen).view(batch, n, H, D)
    w = _w(batch * n, gen)
    ctx = torch.tensor(ctx_rows, dtype=torch.int32)
    width = max(lens) + 5
    dev = "cuda"
    out, second = dsa_indexer_logits(
        q.to(dev),
        cache.to(dev),
        w.to(dev),
        None,
        None,
        max_row_keys=width,
        backend="sm80",
        block_table=table.to(dev),
        context_lens=ctx.to(dev),
    )
    assert second is None and out.shape == (batch * n, width)
    off, got, ref = 0, [], []
    for b, total in enumerate(lens):
        for j in range(n):
            length = ctx_rows[b][j]
            got.append(out[b * n + j, :length].cpu())
            ref.append(
                _ref(
                    q[b, j],
                    k[off : off + length],
                    k_scale[off : off + length],
                    w[b * n + j],
                )
            )
        off += total
    _assert_close(torch.cat(got), torch.cat(ref))


@requires_sm8x
def test_ragged_out_of_range_bounds_and_sliced_out():
    # bounds outside [0, N] are clamped; out may be a column slice of a wider buffer
    gen = torch.Generator().manual_seed(5)
    rows, keys, width = 64, 100, 90
    k, k_scale = _quant_k(torch.randn(keys, D, generator=gen) * 3)
    q, w = _q(rows, gen), _w(rows, gen)
    starts = torch.randint(-5, keys + 5, (rows,), generator=gen)
    ends = torch.randint(0, keys + 20, (rows,), generator=gen)
    ends[::5] = 2**31 - 1
    dev = "cuda"
    sentinel = -12345.0
    buf = torch.full((rows, width + 7), sentinel, device=dev)
    out = buf[:, :width]
    got_out, _ = dsa_indexer_logits(
        q.to(dev),
        k.to(dev),
        w.to(dev),
        starts.int().to(dev),
        ends.int().to(dev),
        max_row_keys=width,
        backend="sm80",
        k_scale=k_scale.to(dev),
        out=out,
    )
    assert got_out.data_ptr() == out.data_ptr()
    lo = starts.clamp(min=0)
    hi = ends.clamp(max=keys)
    for i in range(rows):
        n = max(min(int(hi[i]) - int(lo[i]), width), 0)
        if n:
            ref = _ref(q[i], k[lo[i] : lo[i] + n], k_scale[lo[i] : lo[i] + n], w[i])
            _assert_close(buf[i, :n], ref)
        assert (buf[i, n:] == sentinel).all()  # nothing written beyond the row's keys


@requires_sm8x
@pytest.mark.parametrize("num_splits", [1, 2])
def test_ragged_int_max_row_end(num_splits):
    # row_ends = INT_MAX (nothing to clamp to but N) must not overflow the split arithmetic
    gen = torch.Generator().manual_seed(7)
    rows, keys = 40, 150
    k, k_scale = _quant_k(torch.randn(keys, D, generator=gen) * 3)
    q, w = _q(rows, gen), _w(rows, gen)
    starts = torch.randint(0, keys, (rows,), generator=gen, dtype=torch.int32)
    ends = torch.full((rows,), 2**31 - 1, dtype=torch.int32)
    got = sm80_logits(
        q.cuda(),
        k.cuda(),
        k_scale.cuda(),
        w.cuda(),
        starts.cuda(),
        ends.cuda(),
        max_row_keys=keys,
        num_splits=num_splits,
    ).cpu()
    for i in range(rows):
        s0 = int(starts[i])
        _assert_close(got[i, : keys - s0], _ref(q[i], k[s0:], k_scale[s0:], w[i]))


def _unit_dot_inputs(rows, keys, dot, ksc):
    """q . k == dot on every head and key (one element each, dot an exact e4m3 value), k_scale == ksc."""
    q = torch.zeros(rows, H, D)
    q[:, :, 0] = dot
    k = torch.zeros(keys, D)
    k[:, 0] = 1.0
    k_scale = torch.full((keys,), ksc)
    return q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn), k_scale


_FMAX = float(torch.finfo(torch.float32).max)
# (w per head, q . k, k_scale, ragged, paged).  The module is compiled with use_fast_math=False (no FTZ)
# and scales q/k by 2^-4 into normal FP16.  Ragged scales w by 2^8 (|w| <= FLT_MAX / 2^8); paged scales
# w and k_scale by 2^4 each (|w|, |k_scale| <= FLT_MAX / 16).
_RMAX = _FMAX / 256  # the ragged weight bound
_PMAX = _FMAX / 16  # the paged w / k_scale bound
_EXACT_CASES = [
    ([_RMAX] + [0.0] * (H - 1), 1.0, 1.0, True, False),  # the ragged contract boundary
    ([_RMAX, -4e33] + [0.0] * (H - 2), 1.0, 1.0, True, False),
    ([5e33] + [0.0] * (H - 1), 1.0, 0.25, True, True),
    ([1e33] + [0.0] * (H - 1), 4.0, 1.0, True, True),
    ([1e-30] * H, 1.0, 1.0, True, True),
    (
        [1.0 + 2.0**-23] + [0.0] * (H - 1),
        1.0,
        2.0**-126,
        True,
        True,
    ),  # normal result at the bottom of the range
    (
        [2.0**-126] + [0.0] * (H - 1),
        1.0,
        2.0**126,
        True,
        False,
    ),  # smallest normal w (ragged)
    (
        [2.0**-126] + [0.0] * (H - 1),
        1.0,
        2.0**122,
        True,
        True,
    ),  # smallest normal w (paged k_scale <= _PMAX)
    ([3.0] * H, 0.5, 1.5, True, True),
    (
        [_PMAX] + [0.0] * (H - 1),
        1.0,
        1.0,
        False,
        True,
    ),  # the paged contract boundary (w)
    (
        [1.0] + [0.0] * (H - 1),
        1.0,
        _PMAX,
        True,
        True,
    ),  # the paged contract boundary (k_scale)
    (
        [2.0**-118] + [0.0] * (H - 1),
        1.0,
        1.0,
        True,
        True,
    ),  # smallest former paged head term
    ([_PMAX, -_PMAX] + [0.0] * (H - 2), 1.0, 1.0, False, True),
    # near cancellation: head sum 2^-118 times k_scale 2^100
    (
        [2.0**-95 * (1.0 + 2.0**-23), -(2.0**-95)] + [0.0] * (H - 2),
        1.0,
        2.0**100,
        True,
        True,
    ),
    (
        [-(2.0**-95), 2.0**-95 * (1.0 + 2.0**-23)] + [0.0] * (H - 2),
        1.0,
        2.0**100,
        True,
        True,
    ),
]


def _exact_logit(wrow, dot, ksc):
    """Plain sequential fp32 evaluation.  The kernel adds the heads as a tree, so every case below must
    give the same sum in both orders (<= 2 nonzero terms, or equal terms whose 8-fold sum is exact)."""
    f32 = np.float32
    s = f32(0)
    with np.errstate(all="ignore"):
        for wv in wrow:
            s = f32(s + f32(f32(wv) * f32(dot)))
        out = f32(s * f32(ksc))
    for v in (s, out):
        assert v == 0 or (np.isfinite(v) and abs(v) >= np.finfo(np.float32).tiny)
    return float(out)


@requires_sm8x
@pytest.mark.parametrize("wrow,dot,ksc,ragged,paged", _EXACT_CASES)
def test_weight_range_bit_exact(wrow, dot, ksc, ragged, paged):
    rows, keys = 40, 100
    q, k, k_scale = _unit_dot_inputs(rows, keys, dot, ksc)
    w = torch.tensor(wrow, dtype=torch.float32).expand(rows, H).contiguous()
    expect = torch.full((rows, keys), _exact_logit(wrow, dot, ksc), dtype=torch.float32)
    starts = torch.zeros(rows, dtype=torch.int32)
    ends = torch.full((rows,), keys, dtype=torch.int32)
    if ragged:
        got = sm80_logits(
            q.cuda(),
            k.cuda(),
            k_scale.cuda(),
            w.cuda(),
            starts.cuda(),
            ends.cuda(),
            max_row_keys=keys,
        ).cpu()
        assert torch.equal(got.view(torch.int32), expect.view(torch.int32))
    if not paged:
        return
    # paged form: one request, one key page set, next_n = 2
    gen = torch.Generator().manual_seed(13)
    cache, table = _build_paged(k, k_scale, [keys], 64, gen)
    q2, w2 = q[:2].view(1, 2, H, D), w[:2]
    ctx = torch.tensor([[keys, keys]], dtype=torch.int32)
    out, _ = dsa_indexer_logits(
        q2.cuda(),
        cache.cuda(),
        w2.cuda(),
        None,
        None,
        max_row_keys=keys,
        backend="sm80",
        block_table=table.cuda(),
        context_lens=ctx.cuda(),
    )
    assert torch.equal(out.cpu().view(torch.int32), expect[:2].view(torch.int32))


@requires_sm8x
def test_out_rows_must_not_overlap():
    gen = torch.Generator().manual_seed(17)
    rows, keys = 8, 64
    q, w = _q(rows, gen).cuda(), _w(rows, gen).cuda()
    k, k_scale = _quant_k(torch.randn(keys, D, generator=gen))
    k, k_scale = k.cuda(), k_scale.cuda()
    starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    ends = torch.full((rows,), keys, dtype=torch.int32, device="cuda")
    expanded = torch.zeros(1, keys, device="cuda").expand(
        rows, keys
    )  # every row aliases row 0
    aliased = torch.zeros(rows * keys, device="cuda").as_strided(
        (rows, keys), (keys - 1, 1)
    )
    for bad in (expanded, aliased):
        with pytest.raises(ValueError):
            sm80_logits(q, k, k_scale, w, starts, ends, max_row_keys=keys, out=bad)
    lens = [keys] * 4
    kk, ksc = _quant_k(torch.randn(sum(lens), D, generator=gen))
    cache, table = _build_paged(kk, ksc, lens, 64, gen)
    qp, wp = _q(4, gen).view(4, 1, H, D).cuda(), _w(4, gen).cuda()
    ctx = torch.full((4, 1), keys, dtype=torch.int32, device="cuda")
    for bad in (expanded[:4], aliased[:4]):
        with pytest.raises(ValueError):
            dsa_indexer_logits(
                qp,
                cache.cuda(),
                wp,
                None,
                None,
                max_row_keys=keys,
                backend="sm80",
                block_table=table.cuda(),
                context_lens=ctx,
                out=bad,
            )


@requires_sm8x
def test_paged_narrow_width_and_out_checks():
    gen = torch.Generator().manual_seed(9)
    lens = [150, 40]
    k, k_scale = _quant_k(torch.randn(sum(lens), D, generator=gen) * 3)
    cache, table = _build_paged(k, k_scale, lens, 64, gen)
    q, w = _q(2, gen).view(2, 1, H, D), _w(2, gen)
    ctx = torch.tensor([[150], [40]], dtype=torch.int32)
    dev = "cuda"
    args = (q.to(dev), cache.to(dev), w.to(dev), None, None)
    kw = dict(backend="sm80", block_table=table.to(dev), context_lens=ctx.to(dev))
    width = 100  # narrower than the first request's context
    out, _ = dsa_indexer_logits(*args, max_row_keys=width, **kw)
    assert out.shape == (2, width)
    _assert_close(out[0].cpu(), _ref(q[0, 0], k[:width], k_scale[:width], w[0]))
    _assert_close(out[1, :40].cpu(), _ref(q[1, 0], k[150:190], k_scale[150:190], w[1]))
    with pytest.raises(ValueError):  # out narrower than max_row_keys
        dsa_indexer_logits(*args, max_row_keys=120, out=out, **kw)


@requires_sm8x
def test_every_sm8x_device():
    # the ragged kernel's shared memory limit is per device: use each one first-hand
    devices = [
        i
        for i in range(torch.cuda.device_count())
        if torch.cuda.get_device_capability(i)[0] == 8
    ]
    gen = torch.Generator().manual_seed(11)
    rows, keys = 40, 200
    k, k_scale = _quant_k(torch.randn(keys, D, generator=gen) * 3)
    q, w = _q(rows, gen), _w(rows, gen)
    starts = torch.zeros(rows, dtype=torch.int32)
    ends = torch.full((rows,), keys, dtype=torch.int32)
    ref = torch.stack([_ref(q[i], k, k_scale, w[i]) for i in range(rows)])
    for i in devices:
        d = f"cuda:{i}"
        out, _ = dsa_indexer_logits(
            q.to(d),
            k.to(d),
            w.to(d),
            starts.to(d),
            ends.to(d),
            max_row_keys=keys,
            backend="sm80",
            k_scale=k_scale.to(d),
        )
        _assert_close(out.cpu(), ref)


@requires_sm8x
def test_argument_checks():
    dev = "cuda"
    gen = torch.Generator().manual_seed(0)
    q = _q(4, gen).to(dev)
    k, k_scale = _quant_k(torch.randn(16, D, generator=gen))
    k, k_scale, w = k.to(dev), k_scale.to(dev), _w(4, gen).to(dev)
    starts = torch.zeros(4, dtype=torch.int32, device=dev)
    ends = torch.full((4,), 16, dtype=torch.int32, device=dev)
    kw = dict(max_row_keys=16)
    with pytest.raises(ValueError):  # sm80 needs the head weights
        dsa_indexer_logits(
            q, k, None, starts, ends, backend="sm80", k_scale=k_scale, **kw
        )
    with pytest.raises(ValueError):  # and the key scales in the ragged form
        dsa_indexer_logits(q, k, w, starts, ends, backend="sm80", **kw)
    with pytest.raises(ValueError):  # every tensor must live on the device of q
        dsa_indexer_logits(
            q, k, w.cpu(), starts, ends, backend="sm80", k_scale=k_scale, **kw
        )
    with pytest.raises(ValueError):  # sm90 has neither
        dsa_indexer_logits(
            q, k, None, starts, ends, backend="sm90", k_scale=k_scale, **kw
        )
    with pytest.raises(ValueError):
        dsa_indexer_logits(q, k, w, starts, ends, backend="sm90", **kw)
    with pytest.raises(ValueError):
        dsa_indexer_logits(q, k, None, starts, ends, backend="nope", **kw)


@pytest.mark.parametrize(
    "batch,width,next_n,expect",
    [
        (8, 32768, 1, 31),
        (64, 4096, 1, 3),
        (1, 131072, 1, 252),
        (4, 16384, 4, 94),
        (252, 4096, 1, 1),
        (3, 64, 2, 1),
    ],
)
def test_paged_splits_fill_resident_waves(monkeypatch, batch, width, next_n, expect):
    from flashinfer.experimental.sm80_dsa_indexer import _api

    monkeypatch.setattr(_api, "_num_sms", lambda device_index: 126)
    got = _api._paged_splits(batch, width, next_n, 0)
    assert got == expect
    slots = _api._PAGED_CTAS_PER_SM[next_n] * 126
    assert 1 <= got <= max(1, -(-width // 64))
    if got > 1:  # a split grid keeps >= 3/4 of whole waves of the resident slots busy
        waves = -(-batch * got // slots)
        assert batch * got * 4 >= 3 * waves * slots


@requires_sm8x
def test_e4m3_all_bytes_subnormal_and_nan():
    """Every finite E4M3 byte (including subnormals 0x01..0x07) matches torch exactly via
    normal FP16 scaling, and NaN bytes (0x7f / 0xff) propagate as NaN rather than finite values."""
    dev = "cuda"
    all_b = torch.arange(256, dtype=torch.uint8, device=dev)
    q = torch.zeros((1, H, D), dtype=torch.uint8, device=dev)
    q[0, 0, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn).view(torch.uint8)
    k = torch.zeros((256, D), dtype=torch.uint8, device=dev)
    k[:, 0] = all_b
    qf, kf = q.view(torch.float8_e4m3fn), k.view(torch.float8_e4m3fn)
    w = torch.zeros((1, H), dtype=torch.float32, device=dev)
    w[0, 0] = 1.0
    ks = torch.ones((256,), dtype=torch.float32, device=dev)
    starts = torch.zeros((1,), dtype=torch.int32, device=dev)
    ends = torch.full((1,), 256, dtype=torch.int32, device=dev)
    out, _ = dsa_indexer_logits(
        qf, kf, w, starts, ends, max_row_keys=256, k_scale=ks, backend="sm80"
    )
    finite_mask = (all_b & 0x7F) != 0x7F
    nan_mask = ~finite_mask
    ref = kf[finite_mask, 0].float().clamp(min=0.0)
    assert torch.equal(out[0, finite_mask], ref)
    assert torch.isnan(out[0, nan_mask]).all()


@requires_sm8x
def test_subnormal_weights_not_flushed():
    """Non-FTZ compilation preserves subnormal w and k_scale before power-of-two scaling."""
    dev = "cuda"
    # Max E4M3 dot product: 128 * 448 * 448 = 25,690,112 ~ 2^24.6; w = 2^-140 yields normal term.
    q = torch.full((1, H, D), 448.0, dtype=torch.float8_e4m3fn, device=dev)
    k = torch.full((16, D), 448.0, dtype=torch.float8_e4m3fn, device=dev)
    w = torch.zeros((1, H), dtype=torch.float32, device=dev)
    w[0, 0] = 2.0**-140
    ks = torch.ones((16,), dtype=torch.float32, device=dev)
    starts = torch.zeros((1,), dtype=torch.int32, device=dev)
    ends = torch.full((1,), 16, dtype=torch.int32, device=dev)
    out, _ = dsa_indexer_logits(
        q, k, w, starts, ends, max_row_keys=16, k_scale=ks, backend="sm80"
    )
    expected = float(D) * 448.0 * 448.0 * (2.0**-140)
    assert (out[0] > 0).all()
    torch.testing.assert_close(out[0], torch.full((16,), expected, device=dev))
    # Paged path with the same subnormal weight.
    cache, bt = _build_paged(
        k.cpu(), ks.cpu(), [16], 16, torch.Generator().manual_seed(0)
    )
    ctx = torch.full((1, 1), 16, dtype=torch.int32, device=dev)
    pout, _ = dsa_indexer_logits(
        q.unsqueeze(1),
        cache.to(dev),
        w,
        None,
        None,
        block_table=bt.to(dev),
        context_lens=ctx,
        max_row_keys=16,
        backend="sm80",
    )
    assert (pout[0] > 0).all()
    torch.testing.assert_close(pout[0], torch.full((16,), expected, device=dev))


@requires_sm8x
def test_output_input_overlap_rejected():
    from flashinfer.experimental.sm80_dsa_indexer import (
        dsa_indexer_logits as sm80_ragged,
        dsa_indexer_logits_paged as sm80_paged,
    )

    dev = "cuda"
    buf = torch.zeros((4096,), dtype=torch.float32, device=dev)
    q = torch.zeros((1, H, D), dtype=torch.float8_e4m3fn, device=dev)
    k = torch.zeros((128, D), dtype=torch.float8_e4m3fn, device=dev)
    w = buf[:H].view(1, H)
    ks = torch.ones((128,), dtype=torch.float32, device=dev)
    starts = torch.zeros((1,), dtype=torch.int32, device=dev)
    ends = torch.full((1,), 128, dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="overlap"):
        sm80_ragged(
            q,
            k,
            ks,
            w,
            starts,
            ends,
            max_row_keys=128,
            out=buf[:128].view(1, 128),
            num_splits=2,
        )

    cache = torch.zeros((1, 16, 1, D + 4), dtype=torch.uint8, device=dev)
    ctx = torch.full((1, 1), 16, dtype=torch.int32, device=dev)
    bt = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="overlap"):
        sm80_paged(
            q.unsqueeze(1), cache, w, ctx, bt, out=buf[:16].view(1, 16), num_splits=2
        )


@requires_sm8x
def test_paged_context_lens_and_page_id_guards():
    dev = "cuda"
    bs = 16
    q = torch.full((1, 1, H, D), 1.0, dtype=torch.float8_e4m3fn, device=dev)
    w = torch.full((1, H), 1.0, dtype=torch.float32, device=dev)
    k_cpu = torch.full((bs, D), 1.0, dtype=torch.float8_e4m3fn)
    ks_cpu = torch.ones((bs,), dtype=torch.float32)
    cache, valid_bt = _build_paged(
        k_cpu, ks_cpu, [bs], bs, torch.Generator().manual_seed(0)
    )
    cache = cache.to(dev)
    valid_pid = int(valid_bt[0, 0])
    invalid_pid = cache.shape[0] + 10
    # INT_MAX context_len + invalid page ID (>= num_pages) must not crash, OOB, or touch tail.
    bt = torch.tensor([[valid_pid, invalid_pid]], dtype=torch.int32, device=dev)
    ctx = torch.tensor([[2**31 - 1]], dtype=torch.int32, device=dev)
    sentinel = -123.0
    out = torch.full((1, 64), sentinel, dtype=torch.float32, device=dev)
    dsa_indexer_logits(
        q,
        cache,
        w,
        None,
        None,
        block_table=bt,
        context_lens=ctx,
        max_row_keys=64,
        out=out,
        backend="sm80",
    )
    expected_valid = float(H * D)
    assert torch.equal(out[0, :bs], torch.full((bs,), expected_valid, device=dev))
    assert (out[0, bs : 2 * bs] == 0.0).all()
    assert (out[0, 2 * bs :] == sentinel).all()
    # Negative page IDs (-1, INT_MIN) and negative context_lens must not OOB or crash.
    bt_neg = torch.tensor([[valid_pid, -1, -(2**31)]], dtype=torch.int32, device=dev)
    out_neg = torch.full((1, 64), sentinel, dtype=torch.float32, device=dev)
    dsa_indexer_logits(
        q,
        cache,
        w,
        None,
        None,
        block_table=bt_neg,
        context_lens=ctx,
        max_row_keys=64,
        out=out_neg,
        backend="sm80",
    )
    assert torch.equal(out_neg[0, :bs], torch.full((bs,), expected_valid, device=dev))
    assert (out_neg[0, bs : 3 * bs] == 0.0).all()
    assert (out_neg[0, 3 * bs :] == sentinel).all()
    ctx_neg = torch.tensor([[-5]], dtype=torch.int32, device=dev)
    out_cn = torch.full((1, 64), sentinel, dtype=torch.float32, device=dev)
    dsa_indexer_logits(
        q,
        cache,
        w,
        None,
        None,
        block_table=bt_neg,
        context_lens=ctx_neg,
        max_row_keys=64,
        out=out_cn,
        backend="sm80",
    )
    assert (out_cn == sentinel).all()


@requires_sm8x
def test_paged_sliced_b1_and_split_invariance_and_cuda_graph():
    """Contiguous size-1 slices (B=1/next_n=1), paged split invariance, disjoint/DLPack overlap
    checks, empty shapes, invalid Python args, subnormal k_scale, paged E4M3 all bytes, CUDA graph
    capture/replay, and current_device preservation."""
    from flashinfer.experimental.sm80_dsa_indexer import (
        dsa_indexer_logits as sm80_ragged,
        dsa_indexer_logits_paged as sm80_paged,
    )

    dev = "cuda"
    cur_dev = torch.cuda.current_device()
    gen = torch.Generator().manual_seed(42)
    # B=1, next_n=1/2 contiguous slices from pre-allocated static buffers.
    q_buf = _q(16, gen).view(4, 4, H, D).to(dev)
    w_buf = torch.rand((4, 16), dtype=torch.float32, generator=gen).to(dev)
    k_cpu, ks_cpu = _quant_k(torch.randn(192, D, generator=gen))
    cache, bt = _build_paged(k_cpu, ks_cpu, [192], 64, gen)
    cache, bt = cache.to(dev), bt.to(dev)
    ctx_buf = torch.tensor([[150, 140], [10, 20]], dtype=torch.int32, device=dev)
    for nt in (1, 2):
        qs = q_buf[:1, :nt]
        ws = w_buf[:1, :H] if nt == 1 else w_buf[:nt, :H].contiguous()
        assert qs.is_contiguous() and ws.is_contiguous()
        if nt == 1:
            assert ws.stride(0) == 16
        cs = ctx_buf[:1, :nt]
        out1 = sm80_paged(qs, cache, ws, cs, bt, max_row_keys=192, num_splits=1)
        out4 = sm80_paged(qs, cache, ws, cs, bt, max_row_keys=192, num_splits=4)
        outd = sm80_paged(qs, cache, ws, cs, bt, max_row_keys=192)
        for j in range(nt):
            length = int(cs[0, j].item())
            assert torch.equal(out1[j, :length], out4[j, :length])
            assert torch.equal(out1[j, :length], outd[j, :length])
            _assert_close(
                out1[j, :length],
                _ref(qs[0, j].cpu(), k_cpu[:length], ks_cpu[:length], ws[j].cpu()),
            )

    # DLPack sub-storage overlap must be rejected; disjoint slices of one buffer must pass.
    buf = torch.zeros((4096,), dtype=torch.float32, device=dev)
    w_view = buf[:H].view(1, H)
    out_dl = torch.from_dlpack(buf[4 : 4 + 128].view(1, 128))
    qr = q_buf[:1, 0]
    kr = k_cpu[:128].to(dev)
    ksr = ks_cpu[:128].to(dev)
    starts = torch.zeros((1,), dtype=torch.int32, device=dev)
    ends = torch.full((1,), 128, dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="overlap"):
        sm80_ragged(
            qr,
            kr,
            ksr,
            w_view,
            starts,
            ends,
            max_row_keys=128,
            out=out_dl,
            num_splits=2,
        )
    out_disjoint = buf[256 : 256 + 128].view(1, 128)
    sm80_ragged(
        qr,
        kr,
        ksr,
        w_view,
        starts,
        ends,
        max_row_keys=128,
        out=out_disjoint,
        num_splits=2,
    )

    # Zero-size inputs return cleanly without crashing.
    out_e = sm80_ragged(
        qr[:0], kr, ksr, w_view[:0], starts[:0], ends[:0], max_row_keys=16
    )
    assert out_e.shape == (0, 16)
    out_e2 = sm80_ragged(qr, kr[:0], ksr[:0], w_view, starts, ends, max_row_keys=16)
    assert out_e2.shape == (1, 16)
    out_ep = sm80_paged(
        qr.unsqueeze(1)[:0],
        cache[:0],
        w_view[:0],
        ctx_buf[:0, :1],
        bt[:0, :0],
        max_row_keys=16,
    )
    assert out_ep.shape == (0, 16)

    # Invalid num_splits / block_size / cache stride / block_table stride / negative max_row_keys
    # raise ValueError even on empty shapes (before C++ / JIT).
    for bad_s in (0, -1, 70000, True):
        with pytest.raises(ValueError, match="num_splits"):
            sm80_ragged(
                qr[:0],
                kr,
                ksr,
                w_view[:0],
                starts[:0],
                ends[:0],
                max_row_keys=16,
                num_splits=bad_s,
            )
        with pytest.raises(ValueError, match="num_splits"):
            sm80_paged(
                qr.unsqueeze(1)[:0],
                cache,
                w_view[:0],
                ctx_buf[:0, :1],
                bt[:0, :0],
                max_row_keys=16,
                num_splits=bad_s,
            )
    with pytest.raises(ValueError, match="block_size"):
        sm80_paged(
            qr.unsqueeze(1)[:0],
            cache[:, :8],
            w_view[:0],
            ctx_buf[:0, :1],
            bt[:0],
            max_row_keys=16,
        )
    bt_bad = torch.zeros((2, 2), dtype=torch.int32, device=dev).T[:0]
    with pytest.raises(ValueError, match="unit column stride"):
        sm80_paged(
            qr.unsqueeze(1)[:0],
            cache,
            w_view[:0],
            ctx_buf[:0, :1],
            bt_bad,
            max_row_keys=16,
        )
    with pytest.raises(ValueError, match="max_row_keys"):
        sm80_paged(
            qr.unsqueeze(1),
            cache,
            w_view,
            ctx_buf[:1, :1],
            bt,
            max_row_keys=-5,
            out=out_disjoint,
        )

    # Non-power-of-two and subnormal k_scale check (ragged & paged).
    k_sub = torch.full((16, D), 448.0, dtype=torch.float8_e4m3fn)
    ks_sub = torch.full((16,), 2.0**-140 * 1.5, dtype=torch.float32)
    q_sub = torch.full((1, H, D), 448.0, dtype=torch.float8_e4m3fn, device=dev)
    w_one = torch.zeros((1, H), dtype=torch.float32, device=dev)
    w_one[0, 0] = 1.0
    exp_sub = float(D) * 448.0 * 448.0 * float(ks_sub[0].item())
    r_sub = sm80_ragged(
        q_sub,
        k_sub.to(dev),
        ks_sub.to(dev),
        w_one,
        starts,
        torch.full((1,), 16, dtype=torch.int32, device=dev),
        max_row_keys=16,
    )
    torch.testing.assert_close(r_sub[0], torch.full((16,), exp_sub, device=dev))
    c_sub, bt_sub = _build_paged(k_sub, ks_sub, [16], 16, gen)
    p_sub = sm80_paged(
        q_sub.unsqueeze(1),
        c_sub.to(dev),
        w_one,
        torch.full((1, 1), 16, dtype=torch.int32, device=dev),
        bt_sub.to(dev),
        max_row_keys=16,
    )
    torch.testing.assert_close(p_sub[0], torch.full((16,), exp_sub, device=dev))

    # Paged all-256 E4M3 bytes including subnormals and NaNs.
    all_b = torch.arange(256, dtype=torch.uint8)
    qp_b = torch.zeros((1, 1, H, D), dtype=torch.uint8, device=dev)
    qp_b[0, 0, 0, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn).view(torch.uint8)
    kp_b = torch.zeros((256, D), dtype=torch.uint8)
    kp_b[:, 0] = all_b
    cp_b, btp_b = _build_paged(
        kp_b.view(torch.float8_e4m3fn), torch.ones((256,)), [256], 64, gen
    )
    out_pb = sm80_paged(
        qp_b.view(torch.float8_e4m3fn),
        cp_b.to(dev),
        w_one,
        torch.full((1, 1), 256, dtype=torch.int32, device=dev),
        btp_b.to(dev),
        max_row_keys=256,
    )
    finite_mask = (all_b.to(dev) & 0x7F) != 0x7F
    ref_pb = (
        kp_b.view(torch.float8_e4m3fn).to(dev)[finite_mask, 0].float().clamp(min=0.0)
    )
    assert torch.equal(out_pb[0, finite_mask], ref_pb)
    assert torch.isnan(out_pb[0, ~finite_mask]).all()

    # CUDA graph capture and replay for both ragged and paged.
    g_out_r = torch.empty((1, 128), dtype=torch.float32, device=dev)
    ref_gr = sm80_ragged(qr, kr, ksr, w_view, starts, ends, max_row_keys=128)
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        sm80_ragged(qr, kr, ksr, w_view, starts, ends, max_row_keys=128, out=g_out_r)
    g_out_r.zero_()
    gr.replay()
    assert torch.equal(g_out_r, ref_gr)

    g_out_p = torch.empty((1, 192), dtype=torch.float32, device=dev)
    ref_gp = sm80_paged(
        qr.unsqueeze(1), cache, w_view, ctx_buf[:1, :1], bt, max_row_keys=192
    )
    gp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gp):
        sm80_paged(
            qr.unsqueeze(1),
            cache,
            w_view,
            ctx_buf[:1, :1],
            bt,
            max_row_keys=192,
            out=g_out_p,
        )
    g_out_p.zero_()
    gp.replay()
    valid_ctx = int(ctx_buf[0, 0].item())
    assert torch.equal(g_out_p[:, :valid_ctx], ref_gp[:, :valid_ctx])
    assert (g_out_p[:, valid_ctx:] == 0.0).all()

    assert torch.cuda.current_device() == cur_dev
