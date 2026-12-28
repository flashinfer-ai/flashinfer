# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Correctness tests of the experimental SM120 DSA indexer top-k backend
# (dsa_indexer_det_topk(..., backend="sm120")), ragged (prefill) and paged
# (decode) forms, FP8 and MXFP4.
#
# The inputs are small integers and powers of two, so every product and sum
# of the score is exact in FP32 whatever the accumulation order: the FP64
# reference gives the kernels' score bits, and the selection (score
# descending, then the larger key id) is compared exactly, ties included.

import warnings

import pytest
import torch

from flashinfer.api_logging import ExperimentalWarning
from flashinfer.dsa_indexer import dsa_indexer_det_topk
from flashinfer.experimental import sm120_dsa_indexer as sm120
from flashinfer.utils import is_sm120f_supported

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm120f_supported(torch.device("cuda")),
    reason="backend='sm120' requires an SM12x GPU and CUDA 12.9 or newer",
)

_D = 128
# e2m1 code -> value (bit 3: sign).
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


@pytest.fixture(autouse=True)
def _quiet_experimental():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        yield


class _Keys:
    """Exact-valued keys or queries of one format: ``data`` in the kernel's
    layout, ``scale`` its scales and ``value`` the dequantized FP64 values."""

    def __init__(self, data, scale, value):
        self.data, self.scale, self.value = data, scale, value


def _fp8(shape, gen, dev, with_scale, zero=None, crowd=False):
    # Integers in [-7, 7] are exact in e4m3; per-row scales are powers of two.
    # crowd: 5 to 7 at scale 1 (scores within ~2% of each other).
    lo, hi = (5, 8) if crowd else (-7, 8)
    v = torch.randint(lo, hi, (*shape, _D), generator=gen, device=dev).double()
    if zero is not None:
        v[zero] = 0
    scale = None
    if with_scale:
        scale = torch.exp2(
            torch.randint(
                0 if crowd else -2, 1 if crowd else 2, shape, generator=gen, device=dev
            ).double()
        )
    value = v * scale[..., None] if with_scale else v
    data = v.to(torch.float8_e4m3fn)
    return _Keys(data, scale.float() if with_scale else None, value)


def _fp4(shape, gen, dev, zero=None, crowd=False):
    # Random e2m1 codes, block scales 2^0 or 2^1 (ue8m0 127 or 128). crowd:
    # codes 5 to 7 (3, 4, 6) at scale 1.
    code = torch.randint(
        5 if crowd else 0, 8 if crowd else 16, (*shape, _D), generator=gen, device=dev
    )
    if zero is not None:
        code[zero] = 0
    exp = torch.randint(
        127, 128 if crowd else 129, (*shape, 4), generator=gen, device=dev
    )
    lut = torch.tensor(_E2M1, dtype=torch.float64, device=dev)
    mag = lut[code & 7] * torch.where(code >= 8, -1.0, 1.0)
    blk = torch.exp2(exp.double() - 127).repeat_interleave(32, dim=-1)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    sf = (exp[..., 0] | exp[..., 1] << 8 | exp[..., 2] << 16 | exp[..., 3] << 24).to(
        torch.int64
    )
    sf = torch.where(sf >= 2**31, sf - 2**32, sf).to(torch.int32)
    return _Keys(packed, sf, mag * blk)


def _keys(fp4, shape, gen, dev, zero_frac=0.0, crowd=False):
    # All-zero keys score 0: long runs of ties.
    z = torch.rand(shape, generator=gen, device=dev) < zero_frac if zero_frac else None
    if fp4:
        return _fp4(shape, gen, dev, z, crowd)
    return _fp8(shape, gen, dev, True, z, crowd)


def _queries(fp4, shape, gen, dev):
    return _fp4(shape, gen, dev) if fp4 else _fp8(shape, gen, dev, False)


def _weights(shape, gen, dev):
    return torch.randint(-2, 3, shape, generator=gen, device=dev).float() * 0.5


def _scores(qv, w, kv):
    """FP64 scores of query rows qv [R, H, D] (weights w [R, H]) against keys
    kv [N, D]: [R, N]."""
    dots = torch.einsum("rhd,nd->rhn", qv, kv).clamp_min(0)
    return torch.einsum("rhn,rh->rn", dots, w.double())


def _check_row(idx, sc, row_scores, top_k, sorted_ids, what):
    """The row's exact top min(top_k, n) of row_scores [n] (score descending,
    then the larger id), then -1."""
    n = row_scores.numel()
    want = min(top_k, n)
    ids = torch.arange(n, device=row_scores.device)
    order = torch.argsort(ids, descending=True, stable=True)
    order = order[torch.argsort(row_scores[order], descending=True, stable=True)]
    ref = torch.sort(order[:want]).values.int()
    got = idx[:want]
    if sorted_ids:
        assert torch.equal(got, ref), f"{what}: ids"
    else:
        assert torch.equal(torch.sort(got).values, ref), f"{what}: ids"
    assert bool((idx[want:] == -1).all()), f"{what}: padding"
    assert torch.equal(sc[:want], row_scores[got.long()].float()), f"{what}: scores"
    assert bool((sc[want:] == -torch.inf).all()), f"{what}: padding scores"


# ---------------------------------------------------------------------------
# Ragged (prefill) form
# ---------------------------------------------------------------------------


def _visible(lq, lk, u, offset, ratio):
    if offset is None:
        offset = lk - lq if ratio == 1 else 0
    return max(0, min(lk, (offset + u + 1) // ratio))


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", [(64, 512), (32, 2048)])
@pytest.mark.parametrize(
    "seg_q,seg_k,offsets,ratio,zero_frac",
    [
        ([300, 1, 77], [9000, 5000, 77], None, 1, 0.0),
        ([200], [30000], None, 1, 0.9),
        ([64, 50], [4000, 20000], [100, -7], 1, 0.0),
        ([128], [3000], [11000], 4, 0.0),
        # Rows past the resident route's 16K keys: the sampled-threshold scan.
        ([96], [120000], None, 1, 0.0),
        # Both routes in one call: short and long segments, a query block
        # straddling them; rows crossing 16K keys within a segment.
        ([6, 64, 33], [5000, 40000, 2000], None, 1, 0.0),
        # Few resident blocks beside the scan, and enough to fill the GPU.
        ([128, 128, 5, 128], [20000, 70000, 3000, 30000], None, 1, 0.0),
        ([1500, 30], [9000, 60000], None, 1, 0.0),
        ([64], [30000], [16384 - 32], 1, 0.0),
        # Whole waves and a split rest (H64, up to 192 SMs), rows past 16K keys.
        ([384], [20000], None, 1, 0.0),
        ([1000], [36000], None, 1, 0.9),
        # Resident rows whose k-th score is one value tied past the list
        # (mostly zero keys).
        ([300], [12000], None, 1, 0.95),
        # A fresh chunk: rows of 1-2048 keys, the tail's from registers (and
        # with ties: mostly zero keys).
        ([2048], [2048], None, 1, 0.0),
        ([2048], [2048], None, 1, 0.9),
    ],
)
def test_ragged(fp4, heads, top_k, seg_q, seg_k, offsets, ratio, zero_frac):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(sum(seg_q) + heads + top_k)
    T, Tkv = sum(seg_q), sum(seg_k)
    q = _queries(fp4, (T, heads), gen, dev)
    k = _keys(fp4, (Tkv,), gen, dev, zero_frac)
    w = _weights((T, heads), gen, dev)
    cu_q = torch.tensor([0, *torch.tensor(seg_q).cumsum(0).tolist()], dtype=torch.int32)
    cu_k = torch.tensor([0, *torch.tensor(seg_k).cumsum(0).tolist()], dtype=torch.int32)
    offs = (
        None
        if offsets is None
        else torch.tensor(offsets, dtype=torch.int64, device=dev)
    )
    idx, sc = dsa_indexer_det_topk(
        q.data,
        k.data,
        w,
        cu_q.to(dev),
        cu_k.to(dev),
        top_k=top_k,
        backend="sm120",
        k_scale=k.scale,
        q_scale=q.scale,
        q_causal_offsets=offs,
        ratio=ratio,
    )
    for s, (lq, lk) in enumerate(zip(seg_q, seg_k, strict=True)):
        q0, k0 = int(cu_q[s]), int(cu_k[s])
        full = _scores(q.value[q0 : q0 + lq], w[q0 : q0 + lq], k.value[k0 : k0 + lk])
        for u in range(lq):
            n = _visible(lq, lk, u, None if offsets is None else offsets[s], ratio)
            _check_row(
                idx[q0 + u],
                sc[q0 + u],
                full[u, :n],
                top_k,
                True,
                f"segment {s} row {u}",
            )


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", [(64, 512), (32, 2048)])
@pytest.mark.parametrize(
    "seg_q,seg_k",
    [
        ([300, 1, 77], [9000, 5000, 77]),  # resident, short rows
        ([64, 50], [4000, 20000]),  # resident, long rows
        ([96], [120000]),  # sampled-threshold scan
    ],
)
def test_ragged_indices_only(fp4, heads, top_k, seg_q, seg_k):
    """return_scores=False: the same indices, no scores."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(sum(seg_k) + heads)
    T, Tkv = sum(seg_q), sum(seg_k)
    q = _queries(fp4, (T, heads), gen, dev)
    k = _keys(fp4, (Tkv,), gen, dev)
    w = _weights((T, heads), gen, dev)
    cu_q = torch.tensor([0, *torch.tensor(seg_q).cumsum(0).tolist()], dtype=torch.int32)
    cu_k = torch.tensor([0, *torch.tensor(seg_k).cumsum(0).tolist()], dtype=torch.int32)

    def run(**kw):
        return dsa_indexer_det_topk(
            q.data,
            k.data,
            w,
            cu_q.to(dev),
            cu_k.to(dev),
            top_k=top_k,
            backend="sm120",
            k_scale=k.scale,
            q_scale=q.scale,
            **kw,
        )

    idx, _ = run()
    idx2, sc2 = run(return_scores=False)
    assert sc2 is None
    assert torch.equal(idx, idx2)
    with pytest.raises(ValueError, match="return_scores"):
        run(scores=torch.empty(T, top_k, device=dev), return_scores=False)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", [(64, 512), (32, 2048)])
def test_ragged_cuda_graph(fp4, heads, top_k, monkeypatch):
    """One capture replays over new segment boundaries of the same buffers:
    each query block takes its route (resident or scan) on the device. Scan
    chunks of 64 rows: several chunks per call."""
    from flashinfer.experimental.sm120_dsa_indexer import _api

    monkeypatch.setattr(_api, "_SCAN_ROWS", 64)
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(heads + top_k)
    T, Tkv = 200, 60000
    q = _queries(fp4, (T, heads), gen, dev)
    k = _keys(fp4, (Tkv,), gen, dev)
    w = _weights((T, heads), gen, dev)
    cu_q = torch.zeros(4, dtype=torch.int32, device=dev)
    cu_k = torch.zeros(4, dtype=torch.int32, device=dev)
    idx = torch.empty(T, top_k, dtype=torch.int32, device=dev)
    sc = torch.empty(T, top_k, dtype=torch.float32, device=dev)

    def bounds(seg_q, seg_k):
        cu_q.copy_(torch.tensor([0, *torch.tensor(seg_q).cumsum(0).tolist()]))
        cu_k.copy_(torch.tensor([0, *torch.tensor(seg_k).cumsum(0).tolist()]))

    def run():
        dsa_indexer_det_topk(
            q.data,
            k.data,
            w,
            cu_q,
            cu_k,
            top_k=top_k,
            backend="sm120",
            k_scale=k.scale,
            q_scale=q.scale,
            indices=idx,
            scores=sc,
        )

    bounds([100, 50, 50], [40000, 15000, 5000])
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for seg_q, seg_k in (
        ([100, 50, 50], [40000, 15000, 5000]),
        ([10, 180, 10], [2000, 50000, 8000]),
        ([190, 5, 5], [58000, 1000, 1000]),
        ([60, 70, 70], [3000, 9000, 48000]),
    ):
        bounds(seg_q, seg_k)
        graph.replay()
        torch.cuda.synchronize()
        q0 = k0 = 0
        for s_, (lq, lk) in enumerate(zip(seg_q, seg_k, strict=True)):
            full = _scores(
                q.value[q0 : q0 + lq], w[q0 : q0 + lq], k.value[k0 : k0 + lk]
            )
            for u in range(lq):
                n = _visible(lq, lk, u, None, 1)
                _check_row(
                    idx[q0 + u], sc[q0 + u], full[u, :n], top_k, True, f"{s_}/{u}"
                )
            q0, k0 = q0 + lq, k0 + lk


# (role, fp4, heads) of the schedule tests: plain rows in every format and
# head count, candidate rows in one.
_SCHEDULE_CASES = [
    ("keys", False, 32),
    ("keys", False, 64),
    ("keys", True, 32),
    ("keys", True, 64),
    ("source", False, 32),
    ("consumer", False, 32),
]


def _role_kwargs(role, T, C, bs, n_blocks, gen, dev):
    """candidate_out (filled by source rows, else -1) and the call's kwargs."""
    out = torch.full((T, C), -1, dtype=torch.int32, device=dev)
    if role == "source":
        return out, None, dict(candidate_out=out, candidate_block_size=bs)
    if role == "consumer":
        cand = torch.randint(
            0, n_blocks, (T, C), generator=gen, device=dev, dtype=torch.int32
        )
        return out, cand, dict(candidate_blocks=cand, candidate_block_size=bs)
    return out, None, {}


@pytest.mark.parametrize("role,fp4,heads", _SCHEDULE_CASES)
@pytest.mark.parametrize("whole", [True, False], ids=["waves", "partial"])
def test_ragged_cuda_graph_rest(role, fp4, heads, whole):
    """One resident class: the blocks past its whole waves (or all of them)
    leave the waves or stay, decided on the device. One capture replayed with
    short rows (stay) and long rows (leave) gives the bits of both forced
    choices."""
    from flashinfer.experimental.sm120_dsa_indexer import _api

    dev = torch.device("cuda")
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    block_q = 128 // heads
    # Whole waves and a quarter wave, or half a wave.
    T = (sms + max(1, sms // 4) if whole else max(1, sms // 2)) * block_q
    top_k, bs, C, Tkv = 512, 8, 256, 15000
    gen = torch.Generator(device=dev).manual_seed(heads + T + len(role))
    q = _queries(fp4, (T, heads), gen, dev)
    k = _keys(fp4, (Tkv,), gen, dev)
    w = _weights((T, heads), gen, dev)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=dev)
    cu_k = torch.zeros(2, dtype=torch.int32, device=dev)
    offs = torch.zeros(1, dtype=torch.int64, device=dev)
    idx = torch.empty(T, top_k, dtype=torch.int32, device=dev)
    sc = torch.empty(T, top_k, dtype=torch.float32, device=dev)
    out, _, kw = _role_kwargs(role, T, C, bs, Tkv // bs, gen, dev)

    def run():
        dsa_indexer_det_topk(
            q.data,
            k.data,
            w,
            cu_q,
            cu_k,
            top_k=top_k,
            backend="sm120",
            k_scale=k.scale,
            q_scale=q.scale,
            q_causal_offsets=offs,
            indices=idx,
            scores=sc,
            max_seqlen_k=Tkv,
            **kw,
        )

    def result():
        torch.cuda.synchronize()
        return idx.clone(), sc.view(torch.int32).clone(), out.sort(1).values

    cu_k[1] = T
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for c in (0, Tkv - T, 4000, 0, Tkv - T):
        cu_k[1] = T + c
        offs[0] = c
        graph.replay()
        got = result()
        for rule in ("always", "never"):
            _api._REST_RULE = rule
            try:
                run()
            finally:
                _api._REST_RULE = None
            assert all(torch.equal(a, b) for a, b in zip(result(), got, strict=True)), (
                f"chunk {c}: {rule}"
            )
        if role == "keys":
            full = _scores(q.value, w, k.value[: T + c])
            for u in range(0, T, max(1, T // 64)):
                n = _visible(T, T + c, u, c, 1)
                _check_row(idx[u], sc[u], full[u, :n], top_k, True, f"{c}/{u}")


def _rest_rules_agree(run, result, what):
    """The call's bits with the rest left to the device, forced to leave and
    forced to stay."""
    from flashinfer.experimental.sm120_dsa_indexer import _api

    run()
    got = result()
    for rule in ("always", "never"):
        _api._REST_RULE = rule
        try:
            run()
        finally:
            _api._REST_RULE = None
        assert all(torch.equal(a, b) for a, b in zip(result(), got, strict=True)), (
            f"{what}: {rule}"
        )


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
def test_ragged_rest_longer_class(fp4):
    """One segment whose rows see 16K-32K keys: the second class alone, with
    fewer blocks than SMs, so every block is in the rest and no waves launch
    before the split launch."""
    dev = torch.device("cuda")
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    heads, top_k, Tkv = 32, 512, 24000
    T = max(1, sms // 2) * (128 // heads)
    gen = torch.Generator(device=dev).manual_seed(T + fp4)
    q = _queries(fp4, (T, heads), gen, dev)
    k = _keys(fp4, (Tkv,), gen, dev)
    w = _weights((T, heads), gen, dev)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=dev)
    cu_k = torch.tensor([0, Tkv], dtype=torch.int32, device=dev)
    idx = torch.empty(T, top_k, dtype=torch.int32, device=dev)
    sc = torch.empty(T, top_k, dtype=torch.float32, device=dev)

    def run():
        dsa_indexer_det_topk(
            q.data,
            k.data,
            w,
            cu_q,
            cu_k,
            top_k=top_k,
            backend="sm120",
            k_scale=k.scale,
            q_scale=q.scale,
            indices=idx,
            scores=sc,
        )

    def result():
        torch.cuda.synchronize()
        return idx.clone(), sc.view(torch.int32).clone()

    full = _scores(q.value, w, k.value)
    for it in range(8):
        _rest_rules_agree(run, result, f"call {it}")
        for u in range(0, T, max(1, T // 32)):
            n = _visible(T, Tkv, u, None, 1)
            _check_row(idx[u], sc[u], full[u, :n], top_k, True, f"{it}/{u}")


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
def test_ragged_rest_straddling_blocks(fp4):
    """Requests of a few rows over 10K keys each, one class: blocks straddle
    two requests, so a block's key span exceeds the class's cap while every
    row fits it. Such blocks in the rest are still scored when they leave."""
    dev = torch.device("cuda")
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    heads, top_k, lq, ctx = 32, 512, 6, 10000
    block_q = 128 // heads
    # Whole waves and a quarter wave of blocks.
    n_seg = ((sms + max(1, sms // 4)) * block_q + lq - 1) // lq
    seg_q, seg_k = [lq] * n_seg, [ctx + lq] * n_seg
    T, Tkv = sum(seg_q), sum(seg_k)
    gen = torch.Generator(device=dev).manual_seed(n_seg + fp4)
    q = _queries(fp4, (T, heads), gen, dev)
    k = _keys(fp4, (Tkv,), gen, dev)
    w = _weights((T, heads), gen, dev)
    cu_q = torch.arange(0, T + 1, lq, dtype=torch.int32, device=dev)
    cu_k = torch.arange(0, Tkv + 1, ctx + lq, dtype=torch.int32, device=dev)
    offs = torch.full((n_seg,), ctx, dtype=torch.int64, device=dev)
    idx = torch.empty(T, top_k, dtype=torch.int32, device=dev)
    sc = torch.empty(T, top_k, dtype=torch.float32, device=dev)

    def run():
        dsa_indexer_det_topk(
            q.data,
            k.data,
            w,
            cu_q,
            cu_k,
            top_k=top_k,
            backend="sm120",
            k_scale=k.scale,
            q_scale=q.scale,
            q_causal_offsets=offs,
            indices=idx,
            scores=sc,
            max_seqlen_k=ctx + lq,
        )

    def result():
        torch.cuda.synchronize()
        return idx.clone(), sc.view(torch.int32).clone()

    _rest_rules_agree(run, result, "straddling")
    # The last segments: their blocks are in the rest.
    for s_ in range(n_seg - 8, n_seg):
        q0, k0 = s_ * lq, s_ * (ctx + lq)
        full = _scores(
            q.value[q0 : q0 + lq], w[q0 : q0 + lq], k.value[k0 : k0 + ctx + lq]
        )
        for u in range(lq):
            n = _visible(lq, ctx + lq, u, ctx, 1)
            _check_row(idx[q0 + u], sc[q0 + u], full[u, :n], top_k, True, f"{s_}/{u}")


def test_ragged_scratch_bound():
    """The scratch is bounded by the rows, not the keys: a 16K-row call of
    long rows (the scan, in chunks) and short rows (resident) stays within
    ragged_scratch_bytes."""
    from flashinfer.experimental.sm120_dsa_indexer import ragged_scratch_bytes

    dev = torch.device("cuda")
    T, C, heads, top_k = 16384, 16384, 32, 2048
    q = torch.zeros(T, heads, _D, device=dev).to(torch.float8_e4m3fn)
    k = torch.zeros(C + T, _D, device=dev).to(torch.float8_e4m3fn)
    k_scale = torch.ones(C + T, device=dev)
    w = torch.ones(T, heads, device=dev)
    cu_q = torch.tensor([0, T], dtype=torch.int32, device=dev)
    cu_k = torch.tensor([0, C + T], dtype=torch.int32, device=dev)
    idx = torch.empty(T, top_k, dtype=torch.int32, device=dev)
    offs = torch.tensor([C - 4096], dtype=torch.int64, device=dev)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    dsa_indexer_det_topk(
        q,
        k,
        w,
        cu_q,
        cu_k,
        top_k=top_k,
        backend="sm120",
        k_scale=k_scale,
        q_causal_offsets=offs,
        indices=idx,
        return_scores=False,
    )
    torch.cuda.synchronize()
    used = torch.cuda.max_memory_allocated() - base
    bound = ragged_scratch_bytes(T, top_k, heads, dev)
    # The caching allocator rounds each of the ~20 tensors up to 512 bytes.
    assert used <= bound + 20 * 512, (used, bound)
    assert bound < 1 << 30
    # Candidate roles: a word (source) or a bit (consumer) per row per block.
    bs, C = 8, 2048
    for role, kw in (
        (
            "source",
            dict(candidate_out=torch.empty(T, C, dtype=torch.int32, device=dev)),
        ),
        (
            "consumer",
            dict(candidate_blocks=torch.zeros(T, C, dtype=torch.int32, device=dev)),
        ),
    ):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        dsa_indexer_det_topk(
            q,
            k,
            w,
            cu_q,
            cu_k,
            top_k=top_k,
            backend="sm120",
            k_scale=k_scale,
            q_causal_offsets=offs,
            indices=idx,
            return_scores=False,
            candidate_block_size=bs,
            **kw,
        )
        torch.cuda.synchronize()
        used = torch.cuda.max_memory_allocated() - base
        bound = ragged_scratch_bytes(
            T,
            top_k,
            heads,
            dev,
            candidate=role,
            max_seqlen_k=k.shape[0],
            candidate_block_size=bs,
        )
        assert used <= bound + 24 * 512, (role, used, bound)


def _ragged_call(fp4, heads, top_k, seg_q, seg_k, seed, **kw):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    T, Tkv = sum(seg_q), sum(seg_k)
    q = _queries(fp4, (T, heads), gen, dev)
    k = _keys(fp4, (Tkv,), gen, dev)
    w = _weights((T, heads), gen, dev)
    cu = [
        torch.tensor(
            [0, *torch.tensor(x).cumsum(0).tolist()], dtype=torch.int32, device=dev
        )
        for x in (seg_q, seg_k)
    ]
    idx, sc = dsa_indexer_det_topk(
        q.data,
        k.data,
        w,
        cu[0],
        cu[1],
        top_k=top_k,
        backend="sm120",
        k_scale=k.scale,
        q_scale=q.scale,
        **kw,
    )
    return q, k, w, idx, sc


@pytest.mark.parametrize("top_k", [1, 1000, 4096])
def test_ragged_top_k(top_k):
    seg_q, seg_k = [64, 32], [5000, 20000]
    q, k, w, idx, sc = _ragged_call(False, 32, top_k, seg_q, seg_k, top_k)
    q0 = k0 = 0
    for s_, (lq, lk) in enumerate(zip(seg_q, seg_k, strict=True)):
        full = _scores(q.value[q0 : q0 + lq], w[q0 : q0 + lq], k.value[k0 : k0 + lk])
        for u in range(lq):
            n = _visible(lq, lk, u, None, 1)
            _check_row(idx[q0 + u], sc[q0 + u], full[u, :n], top_k, True, f"{s_}/{u}")
        q0, k0 = q0 + lq, k0 + lk


@pytest.mark.parametrize(
    "where,fp4",
    [("k_scale", False), ("w", False), ("w", True)],
    ids=["k_scale-fp8", "w-fp8", "w-mxfp4"],
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf")], ids=["nan", "inf"])
@pytest.mark.parametrize("heads,top_k", [(64, 512), (32, 2048)])
@pytest.mark.parametrize(
    "lq,lk",
    [
        (40, 9000),  # resident, a split rest only
        (1536, 9000),  # resident, whole waves (up to 192 SMs)
        (40, 40000),  # resident, long rows
        (40, 70000),  # sampled-threshold scan
    ],
)
def test_ragged_nonfinite_order(where, fp4, bad, heads, top_k, lq, lk):
    """One non-finite key scale or head weight: a NaN score ranks last, as
    -inf, and every other score keeps its place."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(lq + lk + heads)
    q = _queries(fp4, (lq, heads), gen, dev)
    k = _keys(fp4, (lk,), gen, dev)
    w = _weights((lq, heads), gen, dev)
    full = _scores(q.value, w, k.value)
    key, row = 5, lq // 2
    key_terms = (q.value @ k.value[key]).clamp_min(0) * w.double()
    if where == "k_scale":
        k.scale[key] = bad
    else:
        w[row, 3] = bad
    # Zeroed: a slot the kernels leave unwritten then reads as key 0.
    idx, sc = dsa_indexer_det_topk(
        q.data,
        k.data,
        w,
        torch.tensor([0, lq], dtype=torch.int32, device=dev),
        torch.tensor([0, lk], dtype=torch.int32, device=dev),
        top_k=top_k,
        indices=torch.zeros(lq, top_k, dtype=torch.int32, device=dev),
        backend="sm120",
        k_scale=k.scale,
        q_scale=q.scale,
    )
    assert not bool(sc.isnan().any())
    for u in range(lq):
        n = _visible(lq, lk, u, None, 1)
        ref = full[u, :n]
        if where == "k_scale":
            if bad != bad:
                ref[key] = -torch.inf
            elif bool((key_terms[u] > 0).all()):
                ref[key] = torch.inf
            elif bool((key_terms[u] <= 0).all()):
                ref[key] = -torch.inf
            else:
                # Mixed-sign head terms: partial * +inf can yield +inf, -inf,
                # or NaN depending on lane reduction grouping.
                first = bool((idx[u] == key).any())
                ref[key] = torch.inf if first else -torch.inf
        elif u == row and bad != bad:
            ref[:] = -torch.inf  # every key's score is NaN
        elif u == row:
            # Every key's score is +-inf or NaN: only the ids' form is fixed.
            assert bool((idx[u, 1:] > idx[u, :-1]).all()), f"row {u}: ids"
            assert int(idx[u, 0]) >= 0 and int(idx[u, -1]) < n, f"row {u}: ids"
            continue
        _check_row(idx[u], sc[u], ref, top_k, True, f"row {u}")


@pytest.mark.parametrize("bs", [8, 16])
@pytest.mark.parametrize(
    "lq,lk",
    [
        (40, 9000),  # resident, a split rest only
        (1536, 9000),  # resident, whole waves (up to 192 SMs)
        (40, 70000),  # sampled-threshold scan
    ],
)
def test_ragged_candidate_out_nan_blocks(bs, lq, lk):
    """Every visible block with a NaN score is listed in candidate_out, though
    the row's own top-k ranks that score last."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(lq + lk + bs)
    q = _queries(False, (lq, 32), gen, dev)
    k = _keys(False, (lk,), gen, dev)
    w = _weights((lq, 32), gen, dev)
    bad = torch.arange(20, device=dev) * (lk // bs // 21) + 3  # blocks
    k.scale[bad * bs + 5] = torch.nan
    out = torch.full((lq, 64), -7, dtype=torch.int32, device=dev)
    dsa_indexer_det_topk(
        q.data,
        k.data,
        w,
        torch.tensor([0, lq], dtype=torch.int32, device=dev),
        torch.tensor([0, lk], dtype=torch.int32, device=dev),
        top_k=2048,
        backend="sm120",
        k_scale=k.scale,
        q_scale=q.scale,
        candidate_out=out,
        candidate_block_size=bs,
    )
    visible = torch.tensor([_visible(lq, lk, u, None, 1) for u in range(lq)])
    seen = visible.to(dev)[:, None] > bad * bs + 5
    listed = (out[:, :, None] == bad).any(dim=1)
    assert bool(seen.any())
    assert bool((listed | ~seen).all())


@pytest.mark.parametrize("heads,top_k", [(64, 512), (32, 2048)])
@pytest.mark.parametrize(
    "lq,lk",
    [
        (40, 9000),  # resident, a split rest only
        (1536, 9000),  # resident, whole waves (up to 192 SMs)
        (40, 40000),  # resident, long rows
        (40, 70000),  # sampled-threshold scan
    ],
)
def test_ragged_inf_scale_positive_selected(heads, top_k, lq, lk):
    """Deterministic positive inputs with +inf k_scale must select key 5 with
    +inf score independently of the returned indices."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(lq + lk + heads)
    q = _fp8((lq, heads), gen, dev, with_scale=False, crowd=True)
    k = _fp8((lk,), gen, dev, with_scale=True, crowd=True)
    w = torch.ones((lq, heads), device=dev)
    full = _scores(q.value, w, k.value)
    key = 5
    k.scale[key] = float("inf")
    idx, sc = dsa_indexer_det_topk(
        q.data,
        k.data,
        w,
        torch.tensor([0, lq], dtype=torch.int32, device=dev),
        torch.tensor([0, lk], dtype=torch.int32, device=dev),
        top_k=top_k,
        indices=torch.zeros(lq, top_k, dtype=torch.int32, device=dev),
        backend="sm120",
        k_scale=k.scale,
        q_scale=q.scale,
    )
    assert not bool(sc.isnan().any())
    assert bool((idx == key).any(dim=1).all())
    for u in range(lq):
        n = _visible(lq, lk, u, None, 1)
        ref = full[u, :n].clone()
        ref[key] = torch.inf
        _check_row(idx[u], sc[u], ref, top_k, True, f"row {u}")


@pytest.mark.parametrize("bad", [float("nan"), float("-inf")], ids=["nan", "ninf"])
@pytest.mark.parametrize(
    "lk,top_k,n_finite",
    [
        (3000, 2500, 2048),  # rowsel_row<1, true>
        (5000, 4096, 3500),  # rowsel_row<2, true>
        (9000, 2048, 1500),  # rowsel_row<4, true>
    ],
)
def test_ragged_split_rowsel_nan_no_padded_ids(bad, lk, top_k, n_finite):
    """Split rows whose real -inf / NaN tail ties with padded slots past len
    must never emit padded IDs >= len."""
    dev = torch.device("cuda")
    lq, heads = 16, 32
    gen = torch.Generator(device=dev).manual_seed(lk + top_k)
    q = _fp8((lq, heads), gen, dev, with_scale=False, crowd=True)
    k = _fp8((lk,), gen, dev, with_scale=True, crowd=True)
    w = torch.ones((lq, heads), device=dev)
    full = _scores(q.value, w, k.value)
    k.scale[n_finite:] = bad
    idx, sc = dsa_indexer_det_topk(
        q.data,
        k.data,
        w,
        torch.tensor([0, lq], dtype=torch.int32, device=dev),
        torch.tensor([0, lk], dtype=torch.int32, device=dev),
        top_k=top_k,
        backend="sm120",
        k_scale=k.scale,
        q_scale=q.scale,
    )
    assert not bool(sc.isnan().any())
    for u in range(lq):
        n = _visible(lq, lk, u, None, 1)
        ref = full[u, :n].clone()
        ref[n_finite:] = -torch.inf
        _check_row(idx[u], sc[u], ref, top_k, True, f"row {u}")


def test_ragged_scan_nan_tie_wins_larger_id():
    """A short row scanned alongside a long segment (tau == -inf, no exact
    fallback) must normalize NaN after store_block_max so a larger-ID NaN wins
    the -inf tie while its block remains prioritized in candidate_out."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(2999)
    q = _fp8((41, 32), gen, dev, with_scale=False, crowd=True)
    k = _fp8((73000,), gen, dev, with_scale=True, crowd=True)
    w = torch.ones((41, 32), device=dev)
    full0 = _scores(q.value[0:1], w[0:1], k.value[0:3000])
    k.scale[2000:2999] = float("-inf")
    k.scale[2999] = float("nan")
    out = torch.full((41, 64), -7, dtype=torch.int32, device=dev)
    idx, sc = dsa_indexer_det_topk(
        q.data,
        k.data,
        w,
        torch.tensor([0, 1, 41], dtype=torch.int32, device=dev),
        torch.tensor([0, 3000, 73000], dtype=torch.int32, device=dev),
        top_k=2048,
        backend="sm120",
        k_scale=k.scale,
        q_scale=q.scale,
        candidate_out=out,
        candidate_block_size=8,
    )
    assert not bool(sc.isnan().any())
    ref = full0[0, :3000].clone()
    ref[2000:] = -torch.inf
    _check_row(idx[0], sc[0], ref, 2048, True, "row 0")
    assert bool((out[0] == (2999 // 8)).any())


def test_ragged_max_seqlen_k():
    """A bound on the segments' keys changes the launches, not the result; a
    bound of 0 (or no keys at all) leaves every row padding."""
    seg_q, seg_k = [64, 32], [5000, 20000]
    _, _, _, idx, sc = _ragged_call(False, 64, 512, seg_q, seg_k, 3)
    _, _, _, idx2, sc2 = _ragged_call(
        False, 64, 512, seg_q, seg_k, 3, max_seqlen_k=20000
    )
    assert torch.equal(idx, idx2) and torch.equal(sc, sc2)
    for kw, seg_k0 in (({"max_seqlen_k": 0}, seg_k), ({}, [0, 0])):
        _, _, _, idx, sc = _ragged_call(False, 64, 512, seg_q, seg_k0, 3, **kw)
        assert bool((idx == -1).all()) and bool((sc == -torch.inf).all())


def test_ragged_validation():
    dev = torch.device("cuda")
    q = torch.zeros(4, 32, _D, device=dev).to(torch.float8_e4m3fn)
    k = torch.zeros(64, _D, device=dev).to(torch.float8_e4m3fn)
    w = torch.zeros(4, 32, device=dev)
    ks = torch.ones(64, device=dev)
    cu_q = torch.tensor([0, 4], dtype=torch.int32, device=dev)
    cu_k = torch.tensor([0, 64], dtype=torch.int32, device=dev)

    def call(**kw):
        args = dict(top_k=16, backend="sm120", k_scale=ks)
        args.update(kw)
        cq = args.pop("cu_q", cu_q)
        return dsa_indexer_det_topk(args.pop("q", q), k, w, cq, cu_k, **args)

    with pytest.raises(ValueError, match="top_k"):
        call(top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        call(top_k=4097)
    with pytest.raises(ValueError, match="heads"):
        call(q=torch.zeros(4, 16, _D, device=dev).to(torch.float8_e4m3fn))
    with pytest.raises(ValueError, match="ratio"):
        call(ratio=0)
    with pytest.raises(ValueError, match="softmax_scale"):
        call(softmax_scale=0.1)
    with pytest.raises(ValueError, match="k_scale"):
        call(k_scale=None)
    with pytest.raises(ValueError, match="cu_seqlens"):
        call(cu_q=None)


# ---------------------------------------------------------------------------
# Paged (decode) form
# ---------------------------------------------------------------------------


class _Paged:
    """A paged indexer cache ([num_pages, P, row + 4] bytes: P key rows, then
    their P scales) holding each request's keys at shuffled pages."""

    def __init__(
        self,
        fp4,
        B,
        max_len,
        P,
        gen,
        dev,
        zero_frac=0.0,
        crowd=False,
        page_stride=None,
        page_offset=0,
    ):
        row = _D // 2 if fp4 else _D
        blocks = (max_len + P - 1) // P
        num_pages = B * blocks + 3
        self.keys = _keys(fp4, (num_pages * P,), gen, dev, zero_frac, crowd)
        page_bytes = P * (row + 4)
        if page_stride is None:
            cache = torch.zeros(num_pages, page_bytes, dtype=torch.uint8, device=dev)
        else:
            # Pages page_stride bytes apart, each at page_offset, the storage
            # ending with the last page; the bytes between pages are poisoned.
            pool = torch.full(
                ((num_pages - 1) * page_stride + page_offset + page_bytes,),
                0xFF,
                dtype=torch.uint8,
                device=dev,
            )
            cache = pool.as_strided(
                (num_pages, page_bytes), (page_stride, 1), page_offset
            )
            cache.zero_()
        cache[:, : P * row] = self.keys.data.view(torch.uint8).reshape(
            num_pages, P * row
        )
        cache[:, P * row :] = self.keys.scale.view(torch.uint8).reshape(
            num_pages, P * 4
        )
        self.cache = cache.as_strided(
            (num_pages, P, row + 4), (cache.stride(0), row + 4, 1)
        )
        perm = torch.randperm(num_pages, generator=gen, device=dev)[: B * blocks]
        self.table = perm.int().view(B, blocks)
        self.P = P

    def request_keys(self, b, n):
        """FP64 values of request b's first n keys."""
        pages = self.table[b, : (n + self.P - 1) // self.P].long()
        rows = (
            pages[:, None] * self.P + torch.arange(self.P, device=pages.device)
        ).reshape(-1)
        return self.keys.value[rows[:n]]


def _decode_inputs(fp4, B, next_n, heads, lens, gen, dev):
    q = _queries(fp4, (B, next_n, heads), gen, dev)
    w = _weights((B * next_n, heads), gen, dev)
    # Row j of a request sees one key more than row j - 1 (the MTP layout).
    ctx = torch.tensor(
        [[max(0, L - next_n + 1 + j) for j in range(next_n)] for L in lens],
        dtype=torch.int32,
        device=dev,
    )
    return q, w, ctx


def _run_decode(q, w, ctx, paged, top_k, **kw):
    return dsa_indexer_det_topk(
        q.data,
        paged.cache,
        w,
        None,
        None,
        top_k=top_k,
        backend="sm120",
        q_scale=q.scale,
        block_table=paged.table,
        context_lens=ctx,
        **kw,
    )


def _check_decode(idx, sc, q, w, ctx, paged, top_k):
    B, next_n = ctx.shape
    for b in range(B):
        n_max = int(ctx[b].max())
        keys = paged.request_keys(b, n_max)
        rows = slice(b * next_n, (b + 1) * next_n)
        full = _scores(q.value[b], w[rows], keys)
        for j in range(next_n):
            r = b * next_n + j
            n = int(ctx[b, j])
            _check_row(idx[r], sc[r], full[j, :n], top_k, False, f"request {b} row {j}")


# (heads, top_k) as served: 64 heads keep 512, 32 heads 2048.
_HK = [(64, 512), (32, 2048)]


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", _HK)
@pytest.mark.parametrize(
    "B,next_n,lens,P,zero_frac",
    [
        # Rows longer than one CTA selects (several CTAs each), and short.
        (1, 1, [70000], 64, 0.0),
        (1, 2, [1500], 64, 0.0),
        (1, 2, [70000], 64, 0.0),
        # Long rows of near-equal scores (crowded bins), beside a short one.
        (1, 1, [100000], 64, 0.98),
        (2, 1, [90000, 20000], 64, 0.0),
        # Several requests, long and short rows mixed.
        (8, 2, [5000, 20000, 9000, 70000, 100, 30000, 8193, 64000], 64, 0.0),
        (4, 2, [40000, 3000, 0, 12000], 32, 0.98),
        # More requests than SMs leave free: CTAs span several requests.
        (37, 2, list(range(1000, 38000, 1000)), 64, 0.0),
        (200, 1, [(i * 7919) % 20000 for i in range(200)], 64, 0.0),
        # More long rows than SMs: a long-row CTA takes several rows.
        (100, 2, [17000] * 100, 64, 0.0),
    ],
)
def test_paged(fp4, heads, top_k, B, next_n, lens, P, zero_frac):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(B * 131 + next_n + heads + top_k)
    paged = _Paged(fp4, B, max(lens), P, gen, dev, zero_frac)
    q, w, ctx = _decode_inputs(fp4, B, next_n, heads, lens, gen, dev)
    idx, sc = _run_decode(q, w, ctx, paged, top_k)
    _check_decode(idx, sc, q, w, ctx, paged, top_k)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", _HK)
@pytest.mark.parametrize(
    "gap_after,page_offset", [(256, 0), (1024, 512)], ids=["padded", "offset"]
)
def test_paged_strided_pages(fp4, heads, top_k, gap_after, page_offset):
    """Pages further apart than their bytes (padded pages, or pages at an
    offset inside larger blocks), the storage ending with the last page."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(heads + top_k + gap_after)
    lens = [9000, 300, 20000]
    P = 64
    page_bytes = P * ((_D // 2 if fp4 else _D) + 4)
    paged = _Paged(
        fp4,
        len(lens),
        max(lens),
        P,
        gen,
        dev,
        page_stride=page_offset + page_bytes + gap_after,
        page_offset=page_offset,
    )
    q, w, ctx = _decode_inputs(fp4, len(lens), 2, heads, lens, gen, dev)
    idx, sc = _run_decode(q, w, ctx, paged, top_k)
    _check_decode(idx, sc, q, w, ctx, paged, top_k)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", _HK)
@pytest.mark.parametrize("next_n", [3, 4, 6])
def test_paged_verify(fp4, heads, top_k, next_n):
    """Speculative-decoding verify: next_n draft rows per request (units of
    one or two rows sharing the request's block table row)."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(next_n * 17 + heads)
    lens = [90000, 3000, 200, 40000]
    paged = _Paged(fp4, len(lens), max(lens), 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, len(lens), next_n, heads, lens, gen, dev)
    idx, sc = _run_decode(q, w, ctx, paged, top_k)
    _check_decode(idx, sc, q, w, ctx, paged, top_k)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", _HK)
@pytest.mark.parametrize("next_n", [1, 2])
@pytest.mark.parametrize(
    "lens",
    [
        [512, 300, 1, 0],
        [2048, 1500, 129, 2000],
        [2000, 60000, 3000, 511],
        [9216, 5000, 2700, 8193],
        [8000, 6000, 3000, 4500],
    ],
    ids=["short", "within", "mixed", "lean", "bins"],
)
def test_paged_within_top_k(fp4, heads, top_k, next_n, lens):
    """Rows of at most top_k keys (every key selected) beside rows of a few
    thousand keys, alone or beside longer requests."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(next_n + heads + len(lens))
    paged = _Paged(fp4, len(lens), max(lens), 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, len(lens), next_n, heads, lens, gen, dev)
    idx, sc = _run_decode(q, w, ctx, paged, top_k)
    _check_decode(idx, sc, q, w, ctx, paged, top_k)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", _HK)
@pytest.mark.parametrize(
    "lens",
    [[2500, 2300, 2560, 1000], [9000, 7000, 4000, 2600], [2500, 40000, 2300, 9000]],
    ids=["short", "lean", "mixed"],
)
def test_paged_crowded_scores(fp4, heads, top_k, lens):
    """Scores within ~2% of each other beside a few zero scores: the
    selection's histogram bins (over the whole key range) crowd and narrow."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(heads + top_k)
    paged = _Paged(fp4, len(lens), max(lens), 64, gen, dev, 0.002, crowd=True)
    q, w, ctx = _decode_inputs(fp4, len(lens), 2, heads, lens, gen, dev)
    # Positive queries and weights: every head's dot product counts.
    if fp4:
        q.data = q.data & 0x77
    else:
        q.data = q.data.float().abs().to(torch.float8_e4m3fn)
    q.value = q.value.abs()
    w = w.abs() + 0.5
    idx, sc = _run_decode(q, w, ctx, paged, top_k)
    _check_decode(idx, sc, q, w, ctx, paged, top_k)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
def test_paged_long_rows(fp4):
    """Several long rows (each over several selection CTAs) in one batch."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(11)
    lens = [140000, 80000, 3000, 140000, 100, 90000, 75000, 20000]
    paged = _Paged(fp4, 8, max(lens), 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, 8, 2, 32, lens, gen, dev)
    idx, sc = _run_decode(q, w, ctx, paged, 2048)
    _check_decode(idx, sc, q, w, ctx, paged, 2048)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", _HK)
@pytest.mark.parametrize(
    "B,next_n,lens",
    [
        (1, 1, [70000]),
        (1, 2, [1500]),
        (8, 2, [5000, 20000, 9000, 70000, 100, 30000, 8193, 64000]),
        (37, 2, list(range(1000, 38000, 1000))),
        (4, 6, [90000, 3000, 200, 40000]),
    ],
)
def test_paged_indices_only(fp4, heads, top_k, B, next_n, lens):
    """return_scores=False: the same index sets, no scores."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(B * 7 + next_n + heads)
    paged = _Paged(fp4, B, max(lens), 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, B, next_n, heads, lens, gen, dev)
    idx, _ = _run_decode(q, w, ctx, paged, top_k)
    idx2, sc2 = _run_decode(q, w, ctx, paged, top_k, return_scores=False)
    assert sc2 is None
    assert torch.equal(torch.sort(idx, 1).values, torch.sort(idx2, 1).values)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
def test_paged_no_pdl(fp4):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(7)
    lens = [30000, 2000]
    paged = _Paged(fp4, 2, max(lens), 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, 2, 2, 32, lens, gen, dev)
    idx, sc = _run_decode(q, w, ctx, paged, 2048, enable_pdl=False)
    _check_decode(idx, sc, q, w, ctx, paged, 2048)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", _HK)
def test_paged_cuda_graph(fp4, heads, top_k):
    """One capture replays over new contents and lengths of the same buffers:
    the kernel plans its split from the lengths on the device."""
    dev = torch.device("cuda")
    B, next_n, max_len = 8, 2, 70000
    gen = torch.Generator(device=dev).manual_seed(heads + top_k)
    paged = _Paged(fp4, B, max_len, 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, B, next_n, heads, [max_len] * B, gen, dev)
    idx = torch.empty(B * next_n, top_k, dtype=torch.int32, device=dev)
    sc = torch.empty(B * next_n, top_k, dtype=torch.float32, device=dev)

    def run():
        _run_decode(q, w, ctx, paged, top_k, indices=idx, scores=sc)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for lo, hi in ((1, max_len), (1, 2000), (60000, max_len), (0, 1)):
        q2 = _queries(fp4, (B, next_n, heads), gen, dev)
        q.data.copy_(q2.data)
        if fp4:
            q.scale.copy_(q2.scale)
        q.value = q2.value
        Lb = torch.randint(
            lo, hi + 1, (B, 1), generator=gen, device=dev, dtype=torch.int32
        )
        ctx.copy_((Lb - next_n + 1 + torch.arange(next_n, device=dev)).clamp_min(0))
        graph.replay()
        torch.cuda.synchronize()
        _check_decode(idx, sc, q, w, ctx, paged, top_k)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize(
    "B,next_n", [(4, 1), (8, 2)], ids=["one-row-units", "two-row-units"]
)
def test_paged_cuda_graph_long_short(fp4, B, next_n):
    """Replays alternating long, short and mixed rows: a row's long-row state
    (double-buffered by its own epoch) must not carry over a short call."""
    dev = torch.device("cuda")
    heads, top_k, max_len = 32, 2048, 70000
    gen = torch.Generator(device=dev).manual_seed(B * 3 + next_n)
    paged = _Paged(fp4, B, max_len, 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, B, next_n, heads, [max_len] * B, gen, dev)
    idx = torch.empty(B * next_n, top_k, dtype=torch.int32, device=dev)
    sc = torch.empty(B * next_n, top_k, dtype=torch.float32, device=dev)

    def run():
        _run_decode(q, w, ctx, paged, top_k, indices=idx, scores=sc)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    ranges = [(60000, max_len), (1, 2000), (60000, max_len), (1, max_len), (1, 2000)]
    ranges += [(17000, max_len), (60000, max_len)]
    for lo, hi in ranges:
        Lb = torch.randint(
            lo, hi + 1, (B, 1), generator=gen, device=dev, dtype=torch.int32
        )
        ctx.copy_((Lb - next_n + 1 + torch.arange(next_n, device=dev)).clamp_min(0))
        graph.replay()
        torch.cuda.synchronize()
        _check_decode(idx, sc, q, w, ctx, paged, top_k)


def test_paged_validation():
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(0)
    paged = _Paged(False, 1, 1000, 64, gen, dev)
    q, w, ctx = _decode_inputs(False, 1, 17, 32, [1000], gen, dev)
    with pytest.raises(ValueError, match="next_n"):
        _run_decode(q, w, ctx, paged, 512)
    with pytest.raises(ValueError, match="block_table and context_lens"):
        dsa_indexer_det_topk(
            q.data, paged.cache, w, None, None, backend="sm120", context_lens=ctx
        )
    q, w, ctx = _decode_inputs(False, 1, 1, 32, [1000], gen, dev)
    with pytest.raises(ValueError, match="ragged form only"):
        _run_decode(q, w, ctx, paged, 512, ratio=2)
    with pytest.raises(ValueError, match="top_k"):
        _run_decode(q, w, ctx, paged, 0)
    # A page whose bytes are not contiguous (rows strided apart).
    gapped = paged.cache.new_zeros(
        paged.cache.shape[0], paged.P, 2 * paged.cache.shape[2]
    )[:, :, : paged.cache.shape[2]]
    with pytest.raises(ValueError, match="contiguous bytes"):
        sm120.dsa_indexer_det_topk_paged(
            q.data, gapped, w, ctx, paged.table, max_context_len=1000
        )
    with pytest.raises(ValueError, match="capacity"):
        sm120.dsa_indexer_det_topk_paged(
            q.data,
            paged.cache,
            w,
            ctx,
            paged.table,
            max_context_len=paged.table.shape[1] * paged.P + 1,
        )


@pytest.mark.parametrize("top_k", [1, 4096])
def test_paged_top_k(top_k):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(top_k)
    lens = [5000, 20000]
    paged = _Paged(False, 2, max(lens), 64, gen, dev)
    q, w, ctx = _decode_inputs(False, 2, 2, 32, lens, gen, dev)
    idx, sc = _run_decode(q, w, ctx, paged, top_k)
    _check_decode(idx, sc, q, w, ctx, paged, top_k)


# ---------------------------------------------------------------------------
# Paged form with candidate blocks (DeepSeek-V4.1 consumer layers)
# ---------------------------------------------------------------------------


def _candidate_lists(ctx, C, bs, gen, dev):
    """Per row, C entries as a source layer may publish them: shuffled, with
    duplicates, -1 padding, blocks past the row, and the newest block."""
    rows = ctx.numel()
    out = torch.full((rows, C), -1, dtype=torch.int32, device=dev)
    for r, n in enumerate(ctx.reshape(-1).tolist()):
        nb = (n + bs - 1) // bs
        if nb == 0:
            out[r, : C // 4] = torch.randint(
                0, 50, (C // 4,), generator=gen, device=dev
            )
            continue
        if nb <= C:
            picks = torch.randperm(nb, generator=gen, device=dev)
        else:
            picks = torch.randperm(nb, generator=gen, device=dev)[: C - C // 8]
            picks[0] = nb - 1
        k = picks.numel()
        out[r, :k] = picks.int()
        extra = C - k
        if extra > 0:
            dup = picks[torch.randint(0, k, (extra,), generator=gen, device=dev)]
            past = torch.randint(nb, nb + 100, (extra,), generator=gen, device=dev)
            kind = torch.randint(0, 3, (extra,), generator=gen, device=dev)
            out[r, k:] = torch.where(
                kind == 0, dup, torch.where(kind == 1, past, -1)
            ).int()
        out[r] = out[r, torch.randperm(C, generator=gen, device=dev)]
    return out


def _check_candidates(idx, sc, q, w, ctx, paged, cand, bs, top_k):
    B, next_n = ctx.shape
    for b in range(B):
        n_max = int(ctx[b].max())
        keys = paged.request_keys(b, n_max)
        rows = slice(b * next_n, (b + 1) * next_n)
        full = _scores(q.value[b], w[rows], keys)
        for j in range(next_n):
            r = b * next_n + j
            n = int(ctx[b, j])
            listed = cand[r][(cand[r] >= 0)].long()
            keep = torch.zeros(n, dtype=torch.bool, device=idx.device)
            blocks_of = torch.arange(n, device=idx.device) // bs
            if n:
                keep = torch.isin(blocks_of, listed)
            ids = keep.nonzero().squeeze(1)
            # The listed keys as one row; positions map back through ids.
            pos = idx[r].clone()
            hit = pos >= 0
            lookup = torch.full((max(n, 1),), -1, dtype=torch.long, device=idx.device)
            lookup[ids] = torch.arange(ids.numel(), device=idx.device)
            assert bool((pos[hit] < n).all()), f"request {b} row {j}: past the row"
            mapped = lookup[pos[hit].long()]
            assert bool((mapped >= 0).all()), f"request {b} row {j}: unlisted key"
            pos[hit] = mapped.int()
            _check_row(pos, sc[r], full[j, ids], top_k, False, f"request {b} row {j}")


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", _HK)
@pytest.mark.parametrize(
    "next_n,lens,P,bs,C",
    [
        # DeepSeek-V4.1: 2048 blocks of 8 keys; rows below, at and past 16K.
        (1, [60000, 16384, 3000, 0, 16385, 100000], 64, 8, 2048),
        (2, [60000, 900, 30000, 16383], 64, 8, 2048),
        (1, [5000, 40000], 32, 16, 512),
        (2, [70000, 12000], 128, 64, 256),
    ],
)
def test_paged_candidates(fp4, heads, top_k, next_n, lens, P, bs, C):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(len(lens) * 17 + next_n + bs + heads)
    B = len(lens)
    paged = _Paged(fp4, B, max(lens), P, gen, dev)
    q, w, ctx = _decode_inputs(fp4, B, next_n, heads, lens, gen, dev)
    cand = _candidate_lists(ctx, C, bs, gen, dev)
    idx, sc = _run_decode(
        q, w, ctx, paged, top_k, candidate_blocks=cand, candidate_block_size=bs
    )
    _check_candidates(idx, sc, q, w, ctx, paged, cand, bs, top_k)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
def test_paged_candidates_all_blocks(fp4):
    """A row that lists every block of its keys ranks like the plain form."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(5)
    lens = [16384, 9000, 2049, 100]
    paged = _Paged(fp4, len(lens), max(lens), 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, len(lens), 1, 32, lens, gen, dev)
    cand = _candidate_lists(ctx, 2048, 8, gen, dev)
    got, got_s = _run_decode(q, w, ctx, paged, 512, candidate_blocks=cand)
    ref, ref_s = _run_decode(q, w, ctx, paged, 512)
    for r in range(len(lens)):
        assert torch.equal(torch.sort(got[r]).values, torch.sort(ref[r]).values)
        assert torch.equal(torch.sort(got_s[r]).values, torch.sort(ref_s[r]).values)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
def test_paged_candidates_cuda_graph(fp4):
    """One capture replays over new lists, lengths and queries."""
    dev = torch.device("cuda")
    B, next_n, max_len, C, bs, top_k = 8, 2, 70000, 2048, 8, 512
    gen = torch.Generator(device=dev).manual_seed(23)
    paged = _Paged(fp4, B, max_len, 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, B, next_n, 32, [max_len] * B, gen, dev)
    cand = _candidate_lists(ctx, C, bs, gen, dev)
    idx = torch.empty(B * next_n, top_k, dtype=torch.int32, device=dev)
    sc = torch.empty(B * next_n, top_k, dtype=torch.float32, device=dev)

    def run():
        _run_decode(
            q, w, ctx, paged, top_k, indices=idx, scores=sc, candidate_blocks=cand
        )

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for lo, hi in ((1, max_len), (1, 2000), (60000, max_len), (0, 1)):
        q2 = _queries(fp4, (B, next_n, 32), gen, dev)
        q.data.copy_(q2.data)
        if fp4:
            q.scale.copy_(q2.scale)
        q.value = q2.value
        Lb = torch.randint(
            lo, hi + 1, (B, 1), generator=gen, device=dev, dtype=torch.int32
        )
        ctx.copy_((Lb - next_n + 1 + torch.arange(next_n, device=dev)).clamp_min(0))
        cand.copy_(_candidate_lists(ctx, C, bs, gen, dev))
        graph.replay()
        torch.cuda.synchronize()
        _check_candidates(idx, sc, q, w, ctx, paged, cand, bs, top_k)


def test_paged_candidates_validation():
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(3)
    paged = _Paged(False, 1, 1000, 64, gen, dev)
    q, w, ctx = _decode_inputs(False, 1, 1, 32, [1000], gen, dev)
    cand = torch.zeros(1, 2048, dtype=torch.int32, device=dev)
    for bs in (4, 12, 128):
        with pytest.raises(ValueError, match="candidate_block_size"):
            _run_decode(
                q, w, ctx, paged, 512, candidate_blocks=cand, candidate_block_size=bs
            )
    with pytest.raises(ValueError, match="at most"):
        _run_decode(
            q, w, ctx, paged, 512, candidate_blocks=cand, candidate_block_size=16
        )
    with pytest.raises(ValueError, match="int32"):
        _run_decode(q, w, ctx, paged, 512, candidate_blocks=cand.long())
    # Lists of another row count, or on another device.
    for bad in (cand.view(2, 1024), cand.cpu()):
        with pytest.raises(ValueError, match="candidate_blocks"):
            _run_decode(q, w, ctx, paged, 512, candidate_blocks=bad)
    # No rows: empty outputs.
    idx, _ = dsa_indexer_det_topk(
        q.data[:0],
        paged.cache,
        w[:0],
        None,
        None,
        top_k=512,
        backend="sm120",
        block_table=paged.table[:0],
        context_lens=ctx[:0],
        candidate_blocks=cand[:0],
    )
    assert idx.shape == (0, 512)


# DeepSeek-V4.1 candidate rows: segments off the 128-key and block grids, both
# routes, block rows longer than one selection CTA's.
_RAGGED_CAND = [
    ([37, 3, 13, 9], [16418, 8, 70014, 9], 8, 2048),
    ([6, 12, 5], [5000, 140003, 2001], 8, 2048),
    ([33, 7], [40001, 20003], 16, 512),
    # Replay rows (128 a request): two classes, each split.
    ([128, 64], [41000, 24000], 8, 2048),
]


def _ragged_cand_inputs(fp4, heads, seg_q, seg_k, gen, dev):
    T, Tkv = sum(seg_q), sum(seg_k)
    q = _queries(fp4, (T, heads), gen, dev)
    k = _keys(fp4, (Tkv,), gen, dev)
    w = _weights((T, heads), gen, dev)
    cu_q = [0, *torch.tensor(seg_q).cumsum(0).tolist()]
    cu_k = [0, *torch.tensor(seg_k).cumsum(0).tolist()]
    vis = torch.tensor(
        [
            _visible(lq, lk, u, None, 1)
            for lq, lk in zip(seg_q, seg_k, strict=True)
            for u in range(lq)
        ],
        dtype=torch.int32,
        device=dev,
    )
    return q, k, w, cu_q, cu_k, vis


def _ragged_cand_call(q, k, w, cu_q, cu_k, top_k, dev, **kw):
    return dsa_indexer_det_topk(
        q.data,
        k.data,
        w,
        torch.tensor(cu_q, dtype=torch.int32, device=dev),
        torch.tensor(cu_k, dtype=torch.int32, device=dev),
        top_k=top_k,
        backend="sm120",
        k_scale=k.scale,
        q_scale=q.scale,
        **kw,
    )


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", [(64, 512), (32, 2048)])
@pytest.mark.parametrize("seg_q,seg_k,bs,C", _RAGGED_CAND)
def test_ragged_candidate_source(fp4, heads, top_k, seg_q, seg_k, bs, C):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(sum(seg_q) + heads + bs)
    q, k, w, cu_q, cu_k, vis = _ragged_cand_inputs(fp4, heads, seg_q, seg_k, gen, dev)
    out = torch.full((sum(seg_q), C), 7, dtype=torch.int32, device=dev)
    # Twice: long block rows keep selection state across calls.
    for _ in range(2):
        idx, sc = _ragged_cand_call(
            q, k, w, cu_q, cu_k, top_k, dev, candidate_out=out, candidate_block_size=bs
        )
        for s, lq in enumerate(seg_q):
            q0, k0 = cu_q[s], cu_k[s]
            full = _scores(
                q.value[q0 : q0 + lq], w[q0 : q0 + lq], k.value[k0 : cu_k[s + 1]]
            )
            for u in range(lq):
                r, n = q0 + u, int(vis[q0 + u])
                what = f"segment {s} row {u}"
                _check_row(idx[r], sc[r], full[u, :n], top_k, True, what)
                _check_source_row(out[r], full[u, :n], bs, C, what)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", [(64, 512), (32, 2048)])
@pytest.mark.parametrize("seg_q,seg_k,bs,C", _RAGGED_CAND)
def test_ragged_candidates(fp4, heads, top_k, seg_q, seg_k, bs, C):
    """Each row ranks its visible keys with every unlisted block's keys at
    -inf; the lists hold at least top_k visible keys or all the row's."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(sum(seg_q) + heads + bs + 1)
    q, k, w, cu_q, cu_k, vis = _ragged_cand_inputs(fp4, heads, seg_q, seg_k, gen, dev)
    cand = _candidate_lists(vis, C, bs, gen, dev)
    idx, sc = _ragged_cand_call(
        q, k, w, cu_q, cu_k, top_k, dev, candidate_blocks=cand, candidate_block_size=bs
    )
    for s, lq in enumerate(seg_q):
        q0, k0 = cu_q[s], cu_k[s]
        full = _scores(
            q.value[q0 : q0 + lq], w[q0 : q0 + lq], k.value[k0 : cu_k[s + 1]]
        )
        for u in range(lq):
            r, n = q0 + u, int(vis[q0 + u])
            listed = cand[r][cand[r] >= 0].long()
            keep = torch.isin(torch.arange(n, device=dev) // bs, listed)
            row = full[u, :n].clone()
            row[~keep] = -torch.inf
            _check_row(idx[r], sc[r], row, top_k, True, f"segment {s} row {u}")


@pytest.mark.parametrize("role,fp4,heads", _SCHEDULE_CASES)
def test_ragged_schedules_bitwise(role, fp4, heads):
    """Queued and split classes, in one capture replayed with the contexts
    swapped, give the bits of the serial unsplit launches, also on a 64-SM
    partition. Some consumer rows list fewer keys than top_k."""
    from flashinfer.experimental.sm120_dsa_indexer import _api
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    dev = torch.device("cuda")
    top_k, bs, C = 512, 8, 2048
    # Three classes: two of at least the SMs' blocks (queued), one of fewer
    # (split).
    seg_q = [1024, 64, 800]
    ctx_sets = ([8000, 24000, 40000], [9000, 20000, 36000])
    max_k = max(c + lq for cs in ctx_sets for c, lq in zip(cs, seg_q, strict=True))
    T = sum(seg_q)
    Tkv = max(sum(c + lq for c, lq in zip(cs, seg_q, strict=True)) for cs in ctx_sets)
    gen = torch.Generator(device=dev).manual_seed(41 + heads + fp4)
    q = _queries(fp4, (T, heads), gen, dev)
    k = _keys(fp4, (Tkv,), gen, dev)
    w = _weights((T, heads), gen, dev)
    cu_q = torch.tensor(
        [0, *torch.tensor(seg_q).cumsum(0).tolist()], dtype=torch.int32, device=dev
    )
    cu_k = torch.zeros(len(seg_q) + 1, dtype=torch.int32, device=dev)
    offs = torch.zeros(len(seg_q), dtype=torch.int64, device=dev)
    idx = torch.empty(T, top_k, dtype=torch.int32, device=dev)
    sc = torch.empty(T, top_k, dtype=torch.float32, device=dev)
    out, cand, kw = _role_kwargs(role, T, C, bs, max_k // bs, gen, dev)
    if cand is not None:
        cand[::7, 5:] = -1

    def run():
        dsa_indexer_det_topk(
            q.data,
            k.data,
            w,
            cu_q,
            cu_k,
            top_k=top_k,
            backend="sm120",
            k_scale=k.scale,
            q_scale=q.scale,
            q_causal_offsets=offs,
            indices=idx,
            scores=sc,
            max_seqlen_k=max_k,
            **kw,
        )

    def contexts(cs):
        ends = torch.tensor([c + lq for c, lq in zip(cs, seg_q, strict=True)])
        cu_k.copy_(torch.tensor([0, *ends.cumsum(0).tolist()]))
        offs.copy_(torch.tensor(cs))

    def result():
        # candidate_out rows hold their blocks in no particular order.
        torch.cuda.synchronize()
        return idx.clone(), sc.view(torch.int32).clone(), out.sort(1).values

    contexts(ctx_sets[0])
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # The 64-SM partition only where the device has more SMs.
    streams = None
    if torch.cuda.get_device_properties(dev).multi_processor_count > 64:
        streams, _ = split_device_green_ctx_by_sm_count(
            torch.device("cuda", torch.cuda.current_device()), [64]
        )
    for cs in (ctx_sets[1], ctx_sets[0]):
        contexts(cs)
        graph.replay()
        got = result()
        _api._RES_CONCURRENT = _api._CLASS_SPLIT = _api._QUEUE = False
        try:
            run()
        finally:
            _api._RES_CONCURRENT = _api._CLASS_SPLIT = _api._QUEUE = True
        assert all(torch.equal(a, b) for a, b in zip(result(), got, strict=True)), (
            f"{cs}: serial"
        )
        if streams is not None:
            streams[0].wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(streams[0]):
                run()
            torch.cuda.current_stream().wait_stream(streams[0])
            assert all(torch.equal(a, b) for a, b in zip(result(), got, strict=True)), (
                f"{cs}: partition"
            )
        k0 = 0
        for s_, (c, lq) in enumerate(zip(cs, seg_q, strict=True)):
            q0 = int(cu_q[s_])
            full = _scores(
                q.value[q0 : q0 + lq], w[q0 : q0 + lq], k.value[k0 : k0 + c + lq]
            )
            for u in (0, 7, lq - 1):
                r, n = q0 + u, _visible(lq, c + lq, u, c, 1)
                what = f"{cs}/{s_}/{u}"
                row = full[u, :n].clone()
                if role == "consumer":
                    listed = cand[r][cand[r] >= 0].long()
                    row[
                        ~torch.isin(torch.arange(n, device=dev) // bs, listed)
                    ] = -torch.inf
                _check_row(idx[r], sc[r], row, top_k, True, what)
                if role == "source":
                    _check_source_row(out[r], full[u, :n], bs, C, what)
            k0 += c + lq


def test_paged_candidates_small_partition():
    """On fewer SMs than next_n, a request's rows no longer get a CTA each; each
    row must still read its own request's block table row."""
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    dev = torch.device("cuda")
    streams, resources = split_device_green_ctx_by_sm_count(
        torch.device("cuda", torch.cuda.current_device()), [8]
    )
    if int(resources[0].sm.smCount) >= 16:
        pytest.skip("no partition below 16 SMs")
    gen = torch.Generator(device=dev).manual_seed(29)
    lens, next_n = [30000, 5000, 20000], 16
    paged = _Paged(False, len(lens), max(lens), 64, gen, dev)
    q, w, ctx = _decode_inputs(False, len(lens), next_n, 32, lens, gen, dev)
    cand = _candidate_lists(ctx, 2048, 8, gen, dev)
    stream = streams[0]
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        idx, sc = _run_decode(q, w, ctx, paged, 512, candidate_blocks=cand)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    _check_candidates(idx, sc, q, w, ctx, paged, cand, 8, 512)


def _check_source_row(out, scores, bs, C, what):
    """out: the row's top min(C, blocks) blocks by block score (the largest
    score of its keys; the newest block first), ties to the larger block, in
    any order, then -1."""
    n = scores.numel()
    nb = (n + bs - 1) // bs
    if nb == 0:
        assert bool((out == -1).all()), what
        return
    padded = torch.full((nb * bs,), -torch.inf, device=out.device)
    padded[:n] = scores.float()
    score = padded.view(nb, bs).amax(1)
    score[nb - 1] = torch.inf
    order = torch.argsort(torch.arange(nb, device=out.device), descending=True)
    order = order[torch.argsort(score[order], descending=True, stable=True)]
    want = min(C, nb)
    ref = torch.sort(order[:want]).values.int()
    assert torch.equal(torch.sort(out[:want]).values, ref), f"{what}: blocks"
    assert bool((out[want:] == -1).all()), f"{what}: padding"


def _check_source(out, q, w, ctx, paged, bs, C):
    B, next_n = ctx.shape
    for b in range(B):
        n_max = int(ctx[b].max())
        keys = paged.request_keys(b, n_max)
        rows = slice(b * next_n, (b + 1) * next_n)
        full = _scores(q.value[b], w[rows], keys).float()
        for j in range(next_n):
            n = int(ctx[b, j])
            _check_source_row(
                out[b * next_n + j], full[j, :n], bs, C, f"request {b} row {j}"
            )


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
@pytest.mark.parametrize("heads,top_k", _HK)
@pytest.mark.parametrize(
    "next_n,lens,bs,C",
    [
        # DeepSeek-V4.1: 2048 blocks of 8 keys. Rows of at most C blocks (all
        # published), more, and more than one selection CTA's blocks.
        (1, [60000, 16384, 3000, 0, 5, 16385, 140000], 8, 2048),
        (2, [60000, 900, 30000, 140000], 8, 2048),
        (1, [5000, 40000, 20001], 16, 512),
    ],
)
def test_paged_candidate_source(fp4, heads, top_k, next_n, lens, bs, C):
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(len(lens) * 31 + next_n + bs + heads)
    B = len(lens)
    paged = _Paged(fp4, B, max(lens), 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, B, next_n, heads, lens, gen, dev)
    out = torch.full((B * next_n, C), 7, dtype=torch.int32, device=dev)
    idx, sc = _run_decode(
        q, w, ctx, paged, top_k, candidate_out=out, candidate_block_size=bs
    )
    _check_decode(idx, sc, q, w, ctx, paged, top_k)
    _check_source(out, q, w, ctx, paged, bs, C)


@pytest.mark.parametrize("fp4", [False, True], ids=["fp8", "mxfp4"])
def test_paged_candidate_source_cuda_graph(fp4):
    """One capture replays over new lengths and queries, block rows longer than
    one selection CTA's included (their state persists across replays)."""
    dev = torch.device("cuda")
    B, next_n, max_len, C, bs, top_k = 4, 2, 150000, 2048, 8, 512
    gen = torch.Generator(device=dev).manual_seed(41)
    paged = _Paged(fp4, B, max_len, 64, gen, dev)
    q, w, ctx = _decode_inputs(fp4, B, next_n, 32, [max_len] * B, gen, dev)
    idx = torch.empty(B * next_n, top_k, dtype=torch.int32, device=dev)
    sc = torch.empty(B * next_n, top_k, dtype=torch.float32, device=dev)
    out = torch.empty(B * next_n, C, dtype=torch.int32, device=dev)

    def run():
        _run_decode(q, w, ctx, paged, top_k, indices=idx, scores=sc, candidate_out=out)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for lo, hi in (
        (140000, max_len),
        (1, 2000),
        (1, max_len),
        (140000, max_len),
        (0, 1),
    ):
        q2 = _queries(fp4, (B, next_n, 32), gen, dev)
        q.data.copy_(q2.data)
        if fp4:
            q.scale.copy_(q2.scale)
        q.value = q2.value
        Lb = torch.randint(
            lo, hi + 1, (B, 1), generator=gen, device=dev, dtype=torch.int32
        )
        ctx.copy_((Lb - next_n + 1 + torch.arange(next_n, device=dev)).clamp_min(0))
        graph.replay()
        torch.cuda.synchronize()
        _check_decode(idx, sc, q, w, ctx, paged, top_k)
        _check_source(out, q, w, ctx, paged, bs, C)


def test_paged_candidate_source_validation():
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(4)
    paged = _Paged(False, 1, 1000, 64, gen, dev)
    q, w, ctx = _decode_inputs(False, 1, 1, 32, [1000], gen, dev)
    out = torch.empty(1, 2048, dtype=torch.int32, device=dev)
    cand = torch.zeros(1, 2048, dtype=torch.int32, device=dev)
    with pytest.raises(ValueError, match="mutually exclusive"):
        _run_decode(q, w, ctx, paged, 512, candidate_blocks=cand, candidate_out=out)
    for bad in (
        torch.empty(1, 2048, dtype=torch.int32),
        torch.empty(1, 4097, dtype=torch.int32, device=dev),
        torch.empty(1, 2048, dtype=torch.int64, device=dev),
        torch.empty(2, 2048, dtype=torch.int32, device=dev),
        torch.empty(1, 4096, dtype=torch.int32, device=dev)[:, ::2],
    ):
        with pytest.raises(ValueError, match="candidate_out"):
            _run_decode(q, w, ctx, paged, 512, candidate_out=bad)
    for bs in (4, 32):
        with pytest.raises(ValueError, match="candidate_block_size"):
            _run_decode(
                q, w, ctx, paged, 512, candidate_out=out, candidate_block_size=bs
            )


@pytest.mark.parametrize("kind", ["nan", "inf"])
@pytest.mark.parametrize("C", [1, 2, 5])
@pytest.mark.parametrize("lens", [[3000, 900], [140000, 50]], ids=["short", "long"])
def test_paged_nonfinite_scores(kind, C, lens):
    """Keys whose score is NaN or +inf (a non-finite key scale). A NaN key
    ranks last, a +inf key first; a block holding either ranks first, as the
    newest block does. With more such blocks than C, a row still publishes
    exactly C of them, the larger first, and every row's ids stay in range."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(C * 7 + len(lens))
    B, bs, top_k = len(lens), 8, 512
    paged = _Paged(False, B, max(lens), 64, gen, dev)
    q, w, ctx = _decode_inputs(False, B, 1, 32, lens, gen, dev)
    q.data = q.data.float().abs().to(torch.float8_e4m3fn)  # every head counts
    w = w.abs() + 0.5
    scale = {"nan": [0, 0, 0xC0, 0x7F], "inf": [0, 0, 0x80, 0x7F]}[kind]
    pinned = []
    flat = paged.cache.view(paged.cache.shape[0], -1)
    for b, n in enumerate(lens):
        nb = (n + bs - 1) // bs
        picks = torch.randperm(nb - 1, generator=gen, device=dev)[:4].tolist()
        pinned.append(set(picks) | {nb - 1})
        for blk in picks:
            key = blk * bs + 3
            page = int(paged.table[b, key // paged.P])
            at = paged.P * _D + (key % paged.P) * 4
            flat[page, at : at + 4] = torch.tensor(scale, dtype=torch.uint8, device=dev)
    out = torch.full((B, C), 7, dtype=torch.int32, device=dev)
    idx, _ = _run_decode(q, w, ctx, paged, top_k, candidate_out=out)
    torch.cuda.synchronize()
    for b, n in enumerate(lens):
        got = idx[b][idx[b] >= 0]
        assert bool((idx[b] >= -1).all() & (idx[b] < n).all()), f"row {b}: ids"
        assert got.numel() == min(top_k, n) == got.unique().numel(), f"row {b}"
        assert (
            sorted(out[b].tolist(), reverse=True) == sorted(pinned[b], reverse=True)[:C]
        )


@pytest.mark.parametrize("kind", ["scale_nan", "scale_inf", "scale_max", "w_nan"])
@pytest.mark.parametrize(
    "rows,top_k",
    [(40, 2048), (1504, 512)],
    ids=["small_t", "many_rows"],
)
def test_ragged_nonfinite_scores(kind, rows, top_k):
    """Non-finite k_scale or w in the ragged form must keep every row valid
    (K distinct ascending ids), emit no NaN scores, and never write past
    indices (issue #11429)."""
    dev = torch.device("cuda")
    num_keys = 9000
    gen = torch.Generator(device=dev).manual_seed(0)
    q = torch.randn(rows, 32, _D, generator=gen, device=dev).to(torch.float8_e4m3fn)
    k = torch.randn(num_keys, _D, generator=gen, device=dev).to(torch.float8_e4m3fn)
    w = torch.randn(rows, 32, generator=gen, device=dev)
    k_scale = torch.rand(num_keys, generator=gen, device=dev) + 0.5
    if kind == "scale_nan":
        k_scale[5] = float("nan")
    elif kind == "scale_inf":
        k_scale[5] = float("inf")
    elif kind == "scale_max":
        k_scale[5] = 3.4e38
    else:
        w[0, 0] = float("nan")
    cu_q = torch.tensor([0, rows], dtype=torch.int32, device=dev)
    cu_k = torch.tensor([0, num_keys], dtype=torch.int32, device=dev)

    guard = torch.full((rows * top_k + 64,), -7, dtype=torch.int32, device=dev)
    indices = guard[: rows * top_k].view(rows, top_k)
    ids, scores = dsa_indexer_det_topk(
        q=q,
        k=k,
        w=w,
        k_scale=k_scale,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        top_k=top_k,
        indices=indices,
        return_scores=True,
        backend="sm120",
    )
    torch.cuda.synchronize()
    assert int((guard[rows * top_k :] != -7).sum()) == 0
    assert bool((ids >= 0).all() & (ids < num_keys).all())
    assert bool((ids[:, 1:] > ids[:, :-1]).all())
    assert not bool(torch.isnan(scores).any())
