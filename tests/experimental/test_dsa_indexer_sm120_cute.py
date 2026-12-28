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

# Correctness tests of backend="sm120_cute" of dsa_indexer_det_topk: the ragged
# FP8 form with four heads.
#
# Two references. The exact one uses small integers and powers of two, so every
# score is exact in FP32 whatever the accumulation order, and an FP64 score with
# the documented ranking (score descending, then the larger id) gives the ids.
# The other is backend="sm120" on q and w zero-padded to 32 heads, whose ids
# must match on arbitrary inputs, rounding included.

import sys
import threading
import warnings

import pytest
import torch

from flashinfer.api_logging import ExperimentalWarning
from flashinfer.dsa_indexer import dsa_indexer_det_topk
from flashinfer.utils import is_sm120f_supported

pytest.importorskip("cutlass", reason="backend='sm120_cute' needs CuTe DSL")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm120f_supported(torch.device("cuda")),
    reason="backend='sm120_cute' requires an SM12x GPU and CUDA 12.9 or newer",
)

_H, _D, _K = 4, 128, 2048


@pytest.fixture(autouse=True)
def _quiet_experimental():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        yield


def _gen(seed):
    return torch.Generator("cuda").manual_seed(seed)


def _cu(lens):
    return torch.tensor([0, *lens], device="cuda").cumsum(0).int()


def _exact_inputs(T, Tkv, seed, zero_frac=0.0):
    """Integers in [-7, 7], power-of-two scales, half-integer weights. All-zero
    keys score 0: long runs of ties."""
    g = _gen(seed)
    q = torch.randint(-7, 8, (T, _H, _D), generator=g, device="cuda").float()
    k = torch.randint(-7, 8, (Tkv, _D), generator=g, device="cuda").float()
    if zero_frac:
        k[torch.rand(Tkv, generator=g, device="cuda") < zero_frac] = 0
    s = torch.exp2(torch.randint(-2, 2, (Tkv,), generator=g, device="cuda").float())
    w = torch.randint(-2, 3, (T, _H), generator=g, device="cuda").float() * 0.5
    return q, k, w, s


def _float_inputs(T, Tkv, seed, crowd=False):
    """Random e4m3 values. crowd: scores within a few percent of each other, so
    that a rounding difference changes which keys make the cut."""
    g = _gen(seed)
    q = torch.randn(T, _H, _D, generator=g, device="cuda")
    k = torch.randn(Tkv, _D, generator=g, device="cuda")
    s = torch.rand(Tkv, generator=g, device="cuda") + 0.5
    w = torch.randn(T, _H, generator=g, device="cuda") * _D**-0.5
    if crowd:
        q, k = 1 + 0.1 * q, 1 + 0.1 * k
        s, w = 1 + 0.01 * (s - 1), w.abs() + 0.1
    return q, k, w, s


def _run(q, k, w, s, cu_q, cu_k, backend="sm120_cute", **kw):
    if backend == "sm120":
        q = torch.nn.functional.pad(q, (0, 0, 0, 32 - _H))
        w = torch.nn.functional.pad(w, (0, 32 - _H))
    idx, scores = dsa_indexer_det_topk(
        q.to(torch.float8_e4m3fn),
        k.to(torch.float8_e4m3fn),
        w,
        cu_q,
        cu_k,
        top_k=_K,
        k_scale=s,
        return_scores=False,
        backend=backend,
        **kw,
    )
    assert scores is None
    return idx


def _check_exact(idx, q, k, w, s, seg_q, seg_k, offsets=None, ratio=1):
    q0 = k0 = 0
    for i, (lq, lk) in enumerate(zip(seg_q, seg_k, strict=True)):
        qs, ws = q[q0 : q0 + lq].double(), w[q0 : q0 + lq].double()
        ks = k[k0 : k0 + lk].double()
        dots = torch.einsum("rhd,nd->rhn", qs, ks).clamp_min(0)
        full = torch.einsum("rhn,rh->rn", dots, ws) * s[k0 : k0 + lk].double()
        offset = offsets[i] if offsets is not None else (lk - lq if ratio == 1 else 0)
        for u in range(lq):
            n = max(0, min(lk, (offset + u + 1) // ratio))
            # stable sort of the reversed row: ties go to the larger id
            order = torch.argsort(full[u, :n].flip(0), descending=True, stable=True)
            want = torch.full((_K,), -1, dtype=torch.int32, device="cuda")
            m = min(_K, n)
            want[:m] = torch.sort(n - 1 - order[:m]).values.int()
            assert torch.equal(idx[q0 + u], want), f"segment {i} row {u}"
        q0, k0 = q0 + lq, k0 + lk


def _count_slow_rows(monkeypatch):
    """Record (rows retried, rows handed to the fallback) of each call."""
    from flashinfer.experimental.dsa_indexer_sm120_cute import _api
    from flashinfer.experimental.dsa_indexer_sm120_cute import kernels as K

    fns, seen = _api._compile(torch.cuda.current_device()), []
    info = {}
    real_view = _api._view

    def view(t):
        info["last"] = t
        out = real_view(t)
        info[id(out)] = t
        return out

    def fallback(*args):
        state = info[id(args[6])].view(-1, K.INFO)
        rows = args[9] - args[8]
        mode = state[:rows, K.I_MODE]
        # args[10]: the mode of the rows that the fallback takes
        seen.append((int((mode >= K.M_RETRY).sum()), int((mode == args[10]).sum())))
        fns.fallback(*args)

    monkeypatch.setattr(_api, "_view", view)
    monkeypatch.setattr(_api, "_compile", lambda _: fns._replace(fallback=fallback))
    return seen


@pytest.mark.parametrize(
    "seg_q,seg_k,offsets,ratio,zero_frac",
    [
        ([300, 1, 77], [9000, 5000, 77], None, 1, 0.0),
        ([200], [30000], None, 1, 0.9),
        ([64, 50], [4000, 20000], [100, -7], 1, 0.0),
        ([128], [3000], [11000], 4, 0.0),
        ([96], [120000], None, 1, 0.0),
        # empty query and key segments
        ([0, 40, 0, 30, 9], [100, 6000, 0, 2048, 0], None, 1, 0.0),
        # rows of 1 to 2,048 keys: every visible key, then padding
        ([2048], [2048], None, 1, 0.0),
        # around the list capacity and top_k
        ([200], [4068], None, 1, 0.0),
        ([64], [2080], None, 1, 0.95),
        # past 262,144 keys: a thinner sample
        ([33], [300000], None, 1, 0.0),
    ],
)
def test_exact(seg_q, seg_k, offsets, ratio, zero_frac):
    x = _exact_inputs(sum(seg_q), sum(seg_k), sum(seg_k), zero_frac)
    offs = None if offsets is None else torch.tensor(offsets, device="cuda")
    idx = _run(*x, _cu(seg_q), _cu(seg_k), q_causal_offsets=offs, ratio=ratio)
    _check_exact(idx, *x, seg_q, seg_k, offsets, ratio)


@pytest.mark.parametrize("crowd", [False, True])
@pytest.mark.parametrize(
    "seg_q,seg_k", [([2816], [2816]), ([500, 300], [40000, 9000]), ([700], [130000])]
)
def test_matches_padded_sm120(seg_q, seg_k, crowd):
    x = _float_inputs(sum(seg_q), sum(seg_k), sum(seg_k) + crowd, crowd)
    cu = _cu(seg_q), _cu(seg_k)
    assert torch.equal(_run(*x, *cu), _run(*x, *cu, backend="sm120"))


@pytest.mark.parametrize("kind", ["no_positive_weight", "zero_weight", "zero_keys"])
def test_zero_ties_need_no_retry(kind, monkeypatch):
    """Rows cut among thousands of zero scores are split by key position."""
    seen = _count_slow_rows(monkeypatch)
    seg_q, seg_k = [70, 30], [60000, 20000]
    q, k, w, s = _exact_inputs(100, 80000, 3, 0.98 if kind == "zero_keys" else 0.0)
    if kind == "no_positive_weight":
        w = -w.abs()
    elif kind == "zero_weight":
        w = torch.zeros_like(w)
    idx = _run(q, k, w, s, _cu(seg_q), _cu(seg_k))
    assert seen == [(0, 0)]
    _check_exact(idx, q, k, w, s, seg_q, seg_k)


def test_random_weights_need_no_retry(monkeypatch):
    """About one row in 16 has no positive weight."""
    seen = _count_slow_rows(monkeypatch)
    x = _float_inputs(700, 130000, 12)
    assert int((x[2] <= 0).all(1).sum()) > 20
    cu = _cu([700]), _cu([130000])
    idx = _run(*x, *cu)
    assert seen == [(0, 0)]
    assert torch.equal(idx, _run(*x, *cu, backend="sm120"))


def _tied_inputs(T, Tkv, kind):
    """Every score of a row is k_scale times the row's weight sum, exactly."""
    q, k, w, s = _exact_inputs(T, Tkv, 3)
    q[:], k[:], s[:], w = 0, 0, 1.0, w.abs() + 0.5
    q[:, :, 0], k[:, 0] = 1, 1
    if kind == "close_scores":
        # 64 values, about Tkv / 64 keys each, that share their leading 16 bits
        s += torch.randint(0, 64, (Tkv,), generator=_gen(1), device="cuda") * 2.0**-14
        w[:] = 0.25
    elif kind == "some_rows":
        w[::3] = 0
    return q, k, w, s


@pytest.mark.parametrize("kind", ["equal_scores", "close_scores", "some_rows"])
@pytest.mark.parametrize(
    "seg_q,seg_k",
    # a second sample of one key in 16, 32 and 64; more rows than K.RETRY_CTAS
    [
        ([40, 30], [25000, 15000]),
        ([40], [140000]),
        ([33], [300000]),
        ([1200], [9000]),
    ],
)
def test_other_ties_are_retried(kind, seg_q, seg_k, monkeypatch):
    """Thousands of equal scores other than zero overflow the first list."""
    seen = _count_slow_rows(monkeypatch)
    x = _tied_inputs(sum(seg_q), sum(seg_k), kind)
    idx = _run(*x, _cu(seg_q), _cu(seg_k))
    assert seen[0][0] >= sum(seg_q) // 2 and seen[0][1] == 0
    _check_exact(idx, *x, seg_q, seg_k)


@pytest.mark.parametrize("retry_rank", [None, 20, 1200])
@pytest.mark.parametrize("rank", [20, 1200], ids=["short_list", "overflow"])
def test_missed_thresholds(rank, retry_rank, monkeypatch):
    """A threshold that lists too few or too many keys changes speed only: the
    row is retried, and goes to the fallback if that misses too."""
    from flashinfer.experimental.dsa_indexer_sm120_cute import _api

    seen = _count_slow_rows(monkeypatch)
    monkeypatch.setattr(_api, "_sample_plan", lambda *_: (4, rank))
    if retry_rank is not None:
        monkeypatch.setattr(_api, "_retry_plan", lambda *_: (4, retry_rank))
    x = _exact_inputs(70, 40000, 4)
    idx = _run(*x, _cu([40, 30]), _cu([25000, 15000]))
    assert seen[0][0] >= 35
    assert seen[0][1] == 0 if retry_rank is None else seen[0][1] >= 35
    _check_exact(idx, *x, [40, 30], [25000, 15000])


def test_typical_rows_need_no_retry(monkeypatch):
    seen = _count_slow_rows(monkeypatch)
    q, k, w, s = _float_inputs(500, 60000, 5)
    _run(q, k, w.abs(), s, _cu([500]), _cu([60000]))
    assert seen == [(0, 0)]


def test_row_blocks(monkeypatch):
    """Calls whose scratch exceeds the limit run in blocks of rows."""
    from flashinfer.experimental.dsa_indexer_sm120_cute import _api

    x = _exact_inputs(150, 9000, 6)
    monkeypatch.setattr(_api, "_SCRATCH_LIMIT", 65 * 4 * 8200)
    idx = _run(*x, _cu([100, 50]), _cu([5000, 4000]))
    _check_exact(idx, *x, [100, 50], [5000, 4000])


def test_max_seqlen_k_and_caller_output():
    x = _exact_inputs(90, 9000, 7)
    cu = _cu([30, 30, 30]), _cu([3000, 3000, 3000])
    out = torch.empty(90, _K, dtype=torch.int32, device="cuda")
    idx = _run(*x, *cu, max_seqlen_k=3000, indices=out)
    assert idx is out
    assert torch.equal(idx, _run(*x, *cu))
    _check_exact(idx, *x, [30] * 3, [3000] * 3)


def test_cuda_graph():
    """One capture replays over new contents and segment boundaries."""
    T, Tkv = 200, 60000
    x = list(_exact_inputs(T, Tkv, 8))
    q8, k8 = (t.to(torch.float8_e4m3fn) for t in x[:2])
    cu_q, cu_k = _cu([100, 50, 50]), _cu([40000, 15000, 5000])
    idx = torch.empty(T, _K, dtype=torch.int32, device="cuda")

    def run():
        dsa_indexer_det_topk(
            q8, k8, x[2], cu_q, cu_k, top_k=_K, k_scale=x[3],
            indices=idx, return_scores=False, backend="sm120_cute",
        )  # fmt: skip

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for i, (seg_q, seg_k) in enumerate(
        [
            ([100, 50, 50], [40000, 15000, 5000]),
            ([10, 180, 10], [2000, 50000, 8000]),
            ([190, 5, 5], [58000, 1000, 1000]),
        ]
    ):
        new = _tied_inputs(T, Tkv, "some_rows") if i == 1 else _exact_inputs(T, Tkv, 20)
        q8.copy_(new[0])
        k8.copy_(new[1])
        x[2].copy_(new[2])
        x[3].copy_(new[3])
        cu_q.copy_(_cu(seg_q))
        cu_k.copy_(_cu(seg_k))
        graph.replay()
        torch.cuda.synchronize()
        _check_exact(idx, *new, seg_q, seg_k)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_scales_keep_the_structure(value):
    q, k, w, s = _float_inputs(40, 9000, 9)
    s[::3] = value
    idx = _run(q, k, w, s, _cu([40]), _cu([9000]))
    assert bool((idx >= 0).all()) and bool((idx[:, 1:] > idx[:, :-1]).all())
    assert bool((idx[:, -1] <= torch.arange(8960, 9000, device="cuda")).all())


def test_nan_keys_on_the_samples(monkeypatch):
    """Few NaN keys, but on enough sampled positions to be both thresholds: they
    rank first and the best finite keys follow."""
    from flashinfer.experimental.dsa_indexer_sm120_cute import kernels as K

    def sampled(i, seed):
        x = (i * K.HASH_1) & 0xFFFFFFFF ^ seed
        x = ((x ^ (x >> 15)) * K.HASH_2) & 0xFFFFFFFF
        return 16 * i + ((x >> 17) & 15)

    seen = _count_slow_rows(monkeypatch)
    q, k, w, s = _exact_inputs(4, 60000, 3)
    w = w.abs() + 0.5
    s[[sampled(i, seed) for i in range(100, 300) for seed in (0, K.RETRY_SEED)]] = (
        float("nan")
    )
    assert int(s.isnan().sum()) < _K
    idx = _run(q, k, w, s, _cu([4]), _cu([60000]))
    assert seen == [(4, 4)]
    # torch sorts NaN above every number, as the kernels do
    _check_exact(idx, q, k, w, s, [4], [60000])


def test_first_call(monkeypatch):
    """Two threads that share the first call, under another default dtype."""
    from flashinfer.experimental.dsa_indexer_sm120_cute import _api

    x = _exact_inputs(40, 9000, 12)
    cu = _cu([40]), _cu([9000])
    out = {}
    monkeypatch.setattr(_api, "_kernels", {})
    graph = torch.cuda.graph(torch.cuda.CUDAGraph())
    with pytest.raises(RuntimeError, match="before capturing"), graph:
        _run(*x, *cu)

    def call(i):
        try:
            out[i] = _run(*x, *cu)
        except Exception as e:  # raised again in the main thread
            out[i] = e

    threads = [threading.Thread(target=call, args=(i,)) for i in range(2)]
    torch.set_default_dtype(torch.float16)
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        torch.set_default_dtype(torch.float32)
    for i in range(2):
        if isinstance(out[i], Exception):
            raise out[i]
        _check_exact(out[i], *x, [40], [9000])


def test_missing_cute_dsl(monkeypatch):
    import flashinfer.experimental.dsa_indexer_sm120_cute as backend
    from flashinfer.experimental.dsa_indexer_sm120_cute import _api, kernels

    # as in a new process without the package, where nothing is imported yet
    monkeypatch.setattr(_api, "_kernels", {})
    monkeypatch.delattr(backend, "kernels")
    monkeypatch.delitem(sys.modules, kernels.__name__)
    monkeypatch.setitem(sys.modules, "cutlass", None)
    with pytest.raises(RuntimeError, match="pip install 'nvidia-cutlass-dsl"):
        _run(*_exact_inputs(4, 3000, 1), _cu([4]), _cu([3000]))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_tensors_on_another_device():
    x = _exact_inputs(40, 9000, 13)
    cu = _cu([40]), _cu([9000])
    with torch.cuda.device(1):
        idx = _run(*(t.cuda(0) for t in x), *cu)
    _check_exact(idx, *x, [40], [9000])
    idx = _run(*(t.to("cuda:1") for t in (*x, *cu)))
    assert idx.device.index == 1
    _check_exact(idx.cuda(0), *x, [40], [9000])


def test_offsets_past_the_segment():
    """Every key is visible from there on, up to the largest int64."""
    x = _exact_inputs(90, 9000, 14)
    cu = _cu([30, 60]), _cu([3000, 6000])
    want = _run(*x, *cu, q_causal_offsets=torch.tensor([3000, 6000], device="cuda"))
    for offset in (10**6, 2**63 - 1):
        offsets = torch.full((2,), offset, device="cuda")
        for ratio in (1, 2**31 - 1) if offset > 2**62 else (1,):
            idx = _run(*x, *cu, q_causal_offsets=offsets, ratio=ratio)
            assert torch.equal(idx, want), (offset, ratio)


def test_boundaries_past_the_keys():
    """Segments that leave the keys, or end before they start, count as the part
    inside, and nothing outside `indices` is written."""
    T, Tkv = 4 * 32, 9000
    x = _exact_inputs(T, Tkv, 16)
    cu_q = _cu([32] * 4)
    guard = torch.full((3 * T, _K), -777, dtype=torch.int32, device="cuda")
    offsets = torch.full((4,), 10**6, device="cuda")
    for bounds in (
        [0, 3000, 6000, 8000, Tkv + 5000],
        [0, 3000, Tkv + 1, 5000, Tkv],
        [-4000, 5000, -1, 2**31 - 1, 6000],
        [0, 5000, -(2**31), 9000, Tkv],
    ):
        cu_k = torch.tensor(bounds, dtype=torch.int32, device="cuda")
        ends = [min(max(b, 0), Tkv) for b in bounds]
        for kw in ({}, {"q_causal_offsets": offsets}):
            guard.fill_(-777)
            _run(*x, cu_q, cu_k, indices=guard[T : 2 * T], **kw)
            for i, (lo, hi) in enumerate(zip(ends, ends[1:], strict=False)):
                rows = slice(32 * i, 32 * (i + 1))
                q, k, w, s = x[0][rows], x[1][lo:hi], x[2][rows], x[3][lo:hi]
                n = max(0, hi - lo)
                off = [10**6] if kw else None
                _check_exact(guard[T : 2 * T][rows], q, k, w, s, [32], [n], off)
            assert bool((guard[:T] == -777).all() and (guard[2 * T :] == -777).all())


def test_views_and_grad():
    """Strided or misaligned inputs, and inputs that require grad."""

    def strided(t):
        wide = torch.zeros(2 * t.shape[0], *t.shape[1:], dtype=t.dtype, device="cuda")
        wide[::2] = t
        return wide[::2]

    def strided_fp8(t):  # converting to FP8 last would make it contiguous
        t = t.to(torch.float8_e4m3fn).view(torch.uint8)
        return strided(t).view(torch.float8_e4m3fn)

    def misaligned(t):
        flat = torch.zeros(t.numel() + 4, dtype=torch.float8_e4m3fn, device="cuda")
        flat[4:] = t.to(torch.float8_e4m3fn).flatten()
        return flat[4:].view(t.shape)

    q, k, w, s = x = _exact_inputs(90, 9000, 15)
    seg_q, seg_k, offsets = [30, 60], [3000, 6000], [2900, 5900]
    cu = _cu(seg_q), _cu(seg_k)
    offs = torch.tensor(offsets, device="cuda")
    fp8 = strided_fp8(q), strided_fp8(k)
    assert not fp8[0].is_contiguous() and not fp8[1].is_contiguous()
    idx = _run(*fp8, *map(strided, (w, s, *cu)), q_causal_offsets=strided(offs))
    _check_exact(idx, *x, seg_q, seg_k, offsets)
    idx = _run(misaligned(q), misaligned(k), w, s, *cu, q_causal_offsets=offs)
    _check_exact(idx, *x, seg_q, seg_k, offsets)
    idx = _run(q, k, w.clone().requires_grad_(), s.clone().requires_grad_(), *cu)
    _check_exact(idx, *x, seg_q, seg_k)


def test_no_rows_and_no_keys():
    q, k, w, s = _float_inputs(5, 10, 10)
    assert _run(q[:0], k, w[:0], s, _cu([0]), _cu([10])).shape == (0, _K)
    assert bool((_run(q, k[:0], w, s[:0], _cu([5]), _cu([0])) == -1).all())


def test_validation():
    q, k, w, s = _float_inputs(8, 3000, 11)
    q8, k8 = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
    args = (q8, k8, w, _cu([8]), _cu([3000]))
    ok = dict(k_scale=s, return_scores=False, backend="sm120_cute")

    def bad(match, *a, **kw):
        with pytest.raises(ValueError, match=match):
            dsa_indexer_det_topk(*(a or args), **{**ok, **kw})

    bad("indices only", return_scores=True)
    bad("top_k", top_k=1024)
    bad("k_scale", k_scale=None)
    bad("q_scale", q_scale=torch.zeros(8, _H, dtype=torch.int32, device="cuda"))
    bad("ragged form only", block_table=args[3], context_lens=args[3])
    bad("candidate", candidate_blocks=torch.zeros(8, 4, dtype=torch.int32))
    bad("enable_pdl", enable_pdl=True)
    bad("ratio", ratio=0)
    bad("ratio", ratio=2**31)
    bad("float8_e4m3fn", q, k8, *args[2:])
    bad("takes q", q8[:, :2], k8, w[:, :2], *args[3:])
    bad("requires w", q8, k8, None, *args[3:])
    bad("int32", q8, k8, w, args[3].long(), args[4])
    bad("indices", indices=torch.empty(8, 16, dtype=torch.int32, device="cuda"))
    bad("k_scale", k_scale=s[:-1])
    bad("k_scale", k_scale=s.half())
    bad("device", q8, k8, w, args[3], args[4].cpu())
    # every input in turn is a view of the first bytes of indices' memory
    raw = torch.zeros(8 * _K, dtype=torch.int32, device="cuda")
    inputs = dict(q=q8, k=k8[:512], w=w, cu_seqlens_q=args[3], cu_seqlens_k=_cu([512]))
    inputs |= dict(k_scale=s[:512], q_causal_offsets=torch.tensor([504]).cuda())
    for name, t in inputs.items():
        view = raw.view(torch.uint8)[: t.numel() * t.element_size()]
        view = view.view(t.dtype).view(t.shape)
        call = {**inputs, name: view, "indices": raw.view(8, _K)}
        with pytest.raises(ValueError, match="overlap"):
            dsa_indexer_det_topk(
                **call, top_k=_K, return_scores=False, backend="sm120_cute"
            )


@pytest.mark.parametrize(
    "name",
    [
        "q",
        "k",
        "w",
        "cu_seqlens_q",
        "cu_seqlens_k",
        "k_scale",
        "q_causal_offsets",
        "indices",
    ],
)
def test_negative_views(name):
    """The storage of a lazy negative view, such as x.conj().imag, holds the
    opposite sign, and the kernels read and write storage."""
    q, k, w, s = _float_inputs(8, 3000, 16)
    call = dict(q=q.to(torch.float8_e4m3fn), k=k.to(torch.float8_e4m3fn), w=w)
    call |= dict(cu_seqlens_q=_cu([8]), cu_seqlens_k=_cu([3000]), k_scale=s)
    call |= dict(q_causal_offsets=torch.tensor([2992], device="cuda"))
    call |= dict(indices=torch.zeros(8, _K, dtype=torch.int32, device="cuda"))
    call[name] = torch._neg_view(call[name])
    with pytest.raises(ValueError, match=f"{name} must not be a lazy negative view"):
        dsa_indexer_det_topk(
            **call, top_k=_K, return_scores=False, backend="sm120_cute"
        )
