# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""cuDNN's batch-invariant attention class behind ``batch_invariant=True`` (``backend="auto"``; ``"auto"`` on SM90).

A segment ``(request, q_lo, kv_len)`` runs request tokens ``[q_lo, kv_len)`` over keys ``[0, kv_len)``, so a full prefill,
a chunked prefill, a decode step and a multi-token decode step of one token are all segments. Every (request, token) row
must carry the same output and LSE bytes in every wrapper and batch composition, and stay close to an fp32 reference. The
bits are cuDNN's class, not FlashInfer's ``attention.bf16``; they are compared only with themselves."""

import contextlib
import functools
import math
import sys

import pytest
import torch

import flashinfer
from flashinfer.attention.batch_invariant import cudnn as cudnn_class
from flashinfer.batch_invariant import BatchInvariantUnsupportedError

H_Q, H_KV = 8, 2
# custom masks and D256 are SM10x members (SM12x's rows serve fp16 / bf16 at D64 / D128); each feature is also probed
_SM10X = ((10, 0), (10, 3), (10, 7))
# low-bit KV caches: SM90 (cuDNN-FE #3355 / #3365 / #3366) and SM10x
_LOW_BIT = ((9, 0),) + _SM10X
_FP8_KV = _LOW_BIT
_HALF_ONLY = ((12, 0), (12, 1))
# where ``backend="auto"`` runs cuDNN's class
_CUDNN_ROUTED = ((9, 0), (10, 0), (10, 3), (10, 7), (12, 0), (12, 1))


def _cudnn_routed(cc) -> bool:
    return cc in _CUDNN_ROUTED


LENGTHS = (1100, 517, 64, 3)


def _skip_unless_available():
    if not torch.cuda.is_available() or not cudnn_class.available(torch.device("cuda")):
        pytest.skip(
            "needs cuDNN-FE with the batch-invariant SDPA class on this architecture"
        )


@pytest.fixture
def real_routing():
    """Opt out of ``_cudnn_class``: the wrappers route as shipped."""


@pytest.fixture(autouse=True)
def _cudnn_class(request, monkeypatch):
    if "real_routing" not in request.fixturenames:
        from flashinfer.attention.batch_invariant import wrappers

        monkeypatch.setattr(wrappers, "ATTENTION_ARCHS", ())


@pytest.fixture(autouse=True)
def _available():
    _skip_unless_available()


def _problem(d, dtype, lengths=LENGTHS, seed=0, kv_dtype=None):
    """Per request (q, k, v); K and V are stored as ``kv_dtype`` (default ``dtype``)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    reqs = []
    for n in lengths:
        q, k, v = (
            torch.randn(n, h, d, generator=gen, device="cuda")
            for h in (H_Q, H_KV, H_KV)
        )
        reqs.append((q.to(dtype), k.to(kv_dtype or dtype), v.to(kv_dtype or dtype)))
    return reqs


def _ws():
    return torch.empty(128 << 20, dtype=torch.uint8, device="cuda")


def _paged(reqs, segments, page, layout, d, dtype, fields=(1, 2)):
    """A shared pool per field of ``reqs`` (``[n, H_KV, ...]`` per request) with every segment's pages in a random order;
    spare pages and rows past a length hold NaN (float fields) or random bytes (uint8 fields)."""
    gen = torch.Generator().manual_seed(7)
    counts = [-(-kv // page) for _, _, kv in segments]
    total = sum(counts) + 3
    order = torch.randperm(total, generator=gen).tolist()
    pools = []
    for f in fields:
        x = reqs[0][f]
        shape = (total, page, H_KV) if layout == "NHD" else (total, H_KV, page)
        shape += tuple(x.shape[2:])
        if x.dtype == torch.uint8:
            pool = torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)
            pools.append(pool.cuda())
        else:
            pools.append(torch.full(shape, float("nan"), dtype=x.dtype, device="cuda"))
    indptr, indices, last = [0], [], []
    used = 0
    for (r, _, kv), n in zip(segments, counts, strict=False):
        for p in range(n):
            phys = order[used]
            used += 1
            indices.append(phys)
            lo, hi = p * page, min(kv, (p + 1) * page)
            for pool, f in zip(pools, fields, strict=True):
                src = reqs[r][f]
                if layout == "NHD":
                    pool[phys, : hi - lo] = src[lo:hi]
                else:
                    pool[phys, :, : hi - lo] = src[lo:hi].transpose(0, 1)
        indptr.append(indptr[-1] + n)
        last.append(kv - (n - 1) * page if n else 0)
    i32 = dict(dtype=torch.int32, device="cuda")
    return (
        tuple(pools),
        torch.tensor(indptr, **i32),
        torch.tensor(indices, **i32),
        torch.tensor(last, **i32),
    )


def _rows(segments, out, lse):
    rows, at = {}, 0
    for r, lo, kv in segments:
        for t in range(lo, kv):
            rows[(r, t)] = (out[at].clone(), lse[at].clone())
            at += 1
    return rows


def _run(
    kind,
    reqs,
    segments,
    d,
    dtype,
    *,
    page=16,
    layout="NHD",
    causal=True,
    window=-1,
    sinks=None,
    lse_base="log2",
    k_scale=None,
    v_scale=None,
    swizzle=False,
    kv_page_size=None,
):
    """One wrapper over ``segments``; returns ``{(request, token): (out [H_q, d], lse [H_q])}``. The KV dtype is the
    stored K's (``_problem(kv_dtype=)``); ``k_scale`` / ``v_scale`` are the per-tensor scales of an fp8 or NVFP4 cache.
    Requests of five fields carry ``kv_cache_sf`` (``_nvfp4_problem`` / ``_th_problem``); ``swizzle`` stores the NVFP4 V
    block scales in the 4-token swizzle."""
    kv_dtype = reqs[0][1].dtype
    scales = dict(k_scale=k_scale, v_scale=v_scale)
    scaled = len(reqs[0]) == 5
    fmt = dict(v_sf_swizzled=True) if swizzle else {}
    if scaled and kv_dtype != torch.uint8:
        fmt["use_token_head_sf"] = True
    q = torch.cat([reqs[r][0][lo:kv] for r, lo, kv in segments])
    q_lens = [kv - lo for _, lo, kv in segments]
    qo_indptr = torch.tensor(
        [0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device="cuda"
    )
    common = dict(
        num_qo_heads=H_Q, num_kv_heads=H_KV, window_left=window, q_data_type=dtype
    )
    if kind == "ragged":
        w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            _ws(), layout, backend="auto", batch_invariant=True
        )
        k = torch.cat([reqs[r][1][:kv] for r, _, kv in segments])
        v = torch.cat([reqs[r][2][:kv] for r, _, kv in segments])
        if layout == "HND":  # head-major ragged K / V: [Hkv, tokens, D]
            k, v = (x.transpose(0, 1).contiguous() for x in (k, v))
        kv_indptr = torch.tensor(
            [0] + list(torch.tensor([kv for *_, kv in segments]).cumsum(0)),
            dtype=torch.int32,
            device="cuda",
        )
        w.plan(
            qo_indptr,
            kv_indptr,
            head_dim_qk=d,
            causal=causal,
            kv_data_type=kv_dtype,
            **common,
            **fmt,
            **({} if kv_page_size is None else dict(kv_page_size=kv_page_size)),
        )
        if sinks is not None:
            w._sinks = sinks
        if scaled:  # per-(token, KV head) scales, token-major like K / V
            scales["kv_cache_sf"] = tuple(
                torch.cat([reqs[r][i][:kv] for r, _, kv in segments]) for i in (3, 4)
            )
        out, lse = w.run(q, k, v, return_lse=True, lse_base=lse_base, **scales)
        return _rows(segments, out, lse)
    pools, indptr, indices, last = _paged(
        reqs, segments, page, layout, d, dtype, (1, 2, 3, 4) if scaled else (1, 2)
    )
    cache = pools[:2]
    if scaled:
        k_sf, v_sf = pools[2:]
        if swizzle and page % 4 == 0:  # other page sizes are refused at plan()
            v_sf = _swizzle_v_sf(v_sf, layout)
        scales["kv_cache_sf"] = (k_sf, v_sf)
    if kind == "decode":
        q_len = q_lens[0]
        assert all(n == q_len for n in q_lens)
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _ws(), layout, backend="auto", batch_invariant=True
        )
        w.plan(
            indptr,
            indices,
            last,
            H_Q,
            H_KV,
            d,
            page,
            data_type=kv_dtype,
            q_data_type=dtype,
            window_left=window,
            q_len_per_req=q_len,
            is_causal=causal,
            **fmt,
        )
        out, lse = w.run(q, cache, return_lse=True, sinks=sinks, **scales)
    else:
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _ws(), layout, backend="auto", batch_invariant=True
        )
        w.plan(
            qo_indptr,
            indptr,
            indices,
            last,
            head_dim_qk=d,
            page_size=page,
            causal=causal,
            kv_data_type=kv_dtype,
            **common,
            **fmt,
        )
        out, lse = w.run(
            q, cache, return_lse=True, sinks=sinks, lse_base=lse_base, **scales
        )
    return _rows(segments, out, lse)


def _reference(
    reqs, d, r, t, causal=True, window=-1, sinks=None, k_scale=1.0, v_scale=1.0
):
    """fp32 output and natural-log LSE of request ``r``'s token ``t`` over its first ``kv`` keys (``t < kv``), with the
    stored K / V dequantized by the per-tensor scales."""
    q, k, v = (x.float() for x in reqs[r])
    k, v = k * k_scale, v * v_scale
    kv = k.shape[0] if not causal else t + 1
    lo = 0 if window < 0 else max(0, t - window)
    kk = torch.repeat_interleave(k[lo:kv], H_Q // H_KV, dim=1)
    vv = torch.repeat_interleave(v[lo:kv], H_Q // H_KV, dim=1)
    s = torch.einsum("hd,khd->hk", q[t], kk) / math.sqrt(d)
    if sinks is not None:
        s = torch.cat([s, sinks.float()[:, None]], dim=1)
        vv = torch.cat([vv, torch.zeros_like(vv[:1])], dim=0)
    lse = torch.logsumexp(s, dim=1)
    return torch.einsum("hk,khd->hd", torch.softmax(s, dim=1), vv), lse


def _bits(rows):
    return {
        key: tuple(
            x.view(torch.int16 if x.dtype != torch.float32 else torch.int32)
            for x in val
        )
        for key, val in rows.items()
    }


def _assert_same(a, b, label):
    for key in a.keys() & b.keys():
        for x, y in zip(a[key], b[key], strict=True):
            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), (
                f"{label}: row {key} differs"
            )


def _full(lengths):
    return [(r, 0, n) for r, n in enumerate(lengths)]


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_phases_agree_and_match_reference(d, dtype):
    reqs = _problem(d, dtype)
    full = _full(LENGTHS)
    reference = _run("prefill", reqs, full, d, dtype)
    phases = {
        "ragged prefill": _run("ragged", reqs, full, d, dtype),
        "paged prefill HND page 64": _run(
            "prefill", reqs, full, d, dtype, page=64, layout="HND"
        ),
        "chunked prefill": _run(
            "prefill", reqs, [(r, n // 2, n) for r, n in enumerate(LENGTHS)], d, dtype
        ),
        "decode": _run(
            "decode",
            reqs,
            [(r, n - 1, n) for r, n in enumerate(LENGTHS)],
            d,
            dtype,
            page=8,
        ),
        "multi-token decode": _run(
            "decode",
            reqs,
            [(r, n - 3, n) for r, n in enumerate(LENGTHS)],
            d,
            dtype,
            page=32,
        ),
    }
    for label, rows in phases.items():
        _assert_same(reference, rows, label)
    for r, t in [(0, 0), (0, 511), (0, 512), (0, 1099), (1, 516), (2, 63), (3, 2)]:
        o_ref, lse_ref = _reference(reqs, d, r, t)
        o, lse = reference[(r, t)]
        torch.testing.assert_close(o.float(), o_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            lse, lse_ref * (1 / math.log(2)), atol=1e-3, rtol=1e-3
        )


@pytest.mark.parametrize("page", [1, 2, 4])
@pytest.mark.parametrize("q_len", [1, 2])
@pytest.mark.parametrize("d", [64, 128])
def test_small_page_decode_matches_prefill(page, q_len, d):
    """Decode over pages of 1 / 2 / 4 keys (SGLang's default page size is 1): the same bits as the prefill reference,
    alone or batched."""
    dtype = torch.bfloat16
    reqs = _problem(d, dtype)
    reference = _run("prefill", reqs, _full(LENGTHS), d, dtype)
    tail = [(r, n - q_len, n) for r, n in enumerate(LENGTHS)]
    try:
        batched = _run("decode", reqs, tail, d, dtype, page=page)
    except BatchInvariantUnsupportedError as e:
        pytest.skip(f"cuDNN's class does not serve decode at page {page} here: {e}")
    _assert_same(reference, batched, f"decode page {page}")
    _assert_same(batched, _run("decode", reqs, tail[:1], d, dtype, page=page), "alone")


@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_kv_phases_agree_and_match_reference(d, kv_dtype, dtype):
    """An fp8 cache with per-tensor scales: one class over every wrapper, page size and batch, close to the reference on
    the dequantized cache. ``k_scale`` enters the score scale; ``v_scale`` multiplies the output and not the LSE."""
    cc = torch.cuda.get_device_capability()
    if cc not in _FP8_KV:
        pytest.skip("cuDNN's class takes an fp8 KV cache on SM90 / SM10x")
    if not cudnn_class.sm100_fp8_kv(cc):
        pytest.skip("this cuDNN-FE has no fp8-KV batch-invariant SDPA")
    if d == 256 and not cudnn_class.sm100_fp8_kv_d256(cc):
        pytest.skip("fp8 KV at head_dim 256 is SM10x with cuDNN-FE #3466")
    reqs = _problem(d, dtype, kv_dtype=kv_dtype)
    sc = dict(k_scale=0.75, v_scale=1.25)
    full = _full(LENGTHS)
    reference = _run("prefill", reqs, full, d, dtype, **sc)
    phases = {
        "ragged prefill": _run("ragged", reqs, full, d, dtype, **sc),
        "paged prefill HND page 64": _run(
            "prefill", reqs, full, d, dtype, page=64, layout="HND", **sc
        ),
        "chunked prefill": _run(
            "prefill",
            reqs,
            [(r, n // 2, n) for r, n in enumerate(LENGTHS)],
            d,
            dtype,
            **sc,
        ),
        "decode page 16": _run(
            "decode",
            reqs,
            [(r, n - 1, n) for r, n in enumerate(LENGTHS)],
            d,
            dtype,
            **sc,
        ),
        "decode batch reversed page 8": _run(
            "decode",
            reqs,
            [(r, n - 1, n) for r, n in enumerate(LENGTHS)][::-1],
            d,
            dtype,
            page=8,
            **sc,
        ),
        "multi-token decode": _run(
            "decode",
            reqs,
            [(r, n - 3, n) for r, n in enumerate(LENGTHS)],
            d,
            dtype,
            page=32,
            **sc,
        ),
    }
    for label, rows in phases.items():
        _assert_same(reference, rows, label)
    unit_v = _run("prefill", reqs, full, d, dtype, k_scale=0.75)
    for key, (_o, lse) in reference.items():
        assert torch.equal(lse.view(torch.int32), unit_v[key][1].view(torch.int32))
    for r, t in [(0, 0), (0, 511), (0, 512), (0, 1099), (1, 516), (2, 63), (3, 2)]:
        o_ref, lse_ref = _reference(reqs, d, r, t, **sc)
        o, lse = reference[(r, t)]
        torch.testing.assert_close(o.float(), o_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            lse, lse_ref * (1 / math.log(2)), atol=1e-3, rtol=1e-3
        )


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _skip_unless_low_bit(probe, what):
    cc = torch.cuda.get_device_capability()
    if cc not in (_FP8_KV if probe is cudnn_class.sm100_fp8_kv else _LOW_BIT):
        pytest.skip(f"cuDNN's class does not take {what} on this architecture")
    if not probe(cc):
        pytest.skip(f"this cuDNN-FE's batch-invariant SDPA does not serve {what}")


def _nvfp4_problem(d, dtype, lengths=LENGTHS, seed=0):
    """Per request ``(q, k_packed, v_packed, k_sf, v_sf)``: e2m1 nibbles (``[n, H_KV, d / 2]`` uint8, the low nibble the
    even element) and e4m3 block scales (``[n, H_KV, d / 16]`` uint8 bytes), and the fp32 dequantized ``(q, k, v)``."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    lut = torch.tensor(_E2M1, device="cuda")
    reqs, deq = [], []
    for n in lengths:
        q = (torch.randn(n, H_Q, d, generator=gen, device="cuda") * 0.5).to(dtype)
        kv = []
        for _ in range(2):
            packed = torch.randint(
                0,
                256,
                (n, H_KV, d // 2),
                generator=gen,
                device="cuda",
                dtype=torch.uint8,
            )
            sf = torch.rand(n, H_KV, d // 16, generator=gen, device="cuda") * 0.9 + 0.1
            sf = sf.to(torch.float8_e4m3fn)
            nib = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).long()
            sign = torch.where(nib >= 8, -1.0, 1.0)
            kv.append(
                (
                    packed,
                    sf.view(torch.uint8),
                    lut[nib & 7] * sign * sf.float().repeat_interleave(16, -1),
                )
            )
        reqs.append((q, kv[0][0], kv[1][0], kv[0][1], kv[1][1]))
        deq.append((q, kv[0][2], kv[1][2]))
    return reqs, deq


def _th_problem(d, dtype, kv_dtype, lengths=LENGTHS, seed=0, unit=False):
    """Per request ``(q, k, v, k_sf, v_sf)``: an fp8 cache with float32 scales per (token, KV head) ``[n, H_KV]``, spread
    over 2^-2 .. 2^2 (1 with ``unit``), and the fp32 scaled ``(q, k, v)``."""
    gen = torch.Generator(device="cuda").manual_seed(seed + 1)
    reqs, deq = [], []
    for q, k, v in _problem(d, dtype, lengths, seed, kv_dtype=kv_dtype):
        n = q.shape[0]
        ks, vs = (
            torch.ones(n, H_KV, device="cuda")
            if unit
            else torch.exp2(torch.rand(n, H_KV, generator=gen, device="cuda") * 4 - 2)
            * 1.0123
            for _ in range(2)
        )
        reqs.append((q, k, v, ks, vs))
        deq.append((q, k.float() * ks[..., None], v.float() * vs[..., None]))
    return reqs, deq


def _swizzle_v_sf(sf, layout):
    """FlashInfer's 4-token swizzle of a paged cache's V block scales: the scale of block ``s`` (of ``S``) of the token at
    page offset ``t`` is stored at token ``(t // 4) * 4 + s // (S / 4)``, block ``(s % (S / 4)) * 4 + t % 4``."""
    x = sf if layout == "HND" else sf.transpose(1, 2)
    _, _, N, S = x.shape
    per = S // 4
    t = torch.arange(N, device=x.device)[:, None]
    s = torch.arange(S, device=x.device)[None, :]
    out = torch.empty_like(x)
    out[:, :, (t // 4) * 4 + s // per, (s % per) * 4 + t % 4] = x
    return (out if layout == "HND" else out.transpose(1, 2)).contiguous()


def _low_bit_phases(reqs, d, dtype, **kw):
    """The wrappers and batches every low-bit class serves, against the paged prefill of ``kw``."""
    tail = lambda k: [(r, n - k, n) for r, n in enumerate(LENGTHS)]  # noqa: E731
    return {
        "paged prefill HND page 64": _run(
            "prefill", reqs, _full(LENGTHS), d, dtype, page=64, layout="HND", **kw
        ),
        "chunked prefill": _run(
            "prefill",
            reqs,
            [(r, n // 2, n) for r, n in enumerate(LENGTHS)],
            d,
            dtype,
            **kw,
        ),
        "decode page 16": _run("decode", reqs, tail(1), d, dtype, **kw),
        "decode batch reversed page 8": _run(
            "decode", reqs, tail(1)[::-1], d, dtype, page=8, **kw
        ),
        "decode alone HND page 32": _run(
            "decode", reqs, tail(1)[:1], d, dtype, page=32, layout="HND", **kw
        ),
        "multi-token decode": _run("decode", reqs, tail(3), d, dtype, page=32, **kw),
    }


def _assert_close_to_reference(deq, rows, d, k_scale=1.0, v_scale=1.0):
    for r, t in [(0, 0), (0, 511), (0, 512), (0, 1099), (1, 516), (2, 63), (3, 2)]:
        o_ref, lse_ref = _reference(deq, d, r, t, k_scale=k_scale, v_scale=v_scale)
        o, lse = rows[(r, t)]
        torch.testing.assert_close(o.float(), o_ref, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(
            lse, lse_ref * (1 / math.log(2)), atol=1e-3, rtol=1e-3
        )


@pytest.mark.parametrize("swizzle", [False, True])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_nvfp4_kv_phases_agree_and_match_reference(d, dtype, swizzle):
    """An NVFP4 cache (``kv_data_type=torch.uint8``, ``kv_cache_sf`` e4m3 block scales) with per-tensor scales: one class
    over every wrapper, page size and batch, the same bits with linear and swizzled V scales, close to the reference on the
    dequantized cache. With a cuDNN-FE that serves NVFP4 over ragged K / V (#4012), the ragged wrapper too."""
    _skip_unless_low_bit(cudnn_class.sm100_nvfp4_kv, "an NVFP4 KV cache")
    reqs, deq = _nvfp4_problem(d, dtype)
    sc = dict(k_scale=0.75, v_scale=1.25)
    reference = _run("prefill", reqs, _full(LENGTHS), d, dtype, **sc)
    _assert_close_to_reference(deq, reference, d, **sc)
    phases = _low_bit_phases(reqs, d, dtype, swizzle=swizzle, **sc)
    if not swizzle and cudnn_class.sm100_ragged_nvfp4_kv(
        torch.cuda.get_device_capability(), d
    ):
        phases["ragged prefill"] = _run("ragged", reqs, _full(LENGTHS), d, dtype, **sc)
        phases["ragged prefill, batch reversed"] = _run(
            "ragged", reqs, _full(LENGTHS)[::-1], d, dtype, **sc
        )
        phases["ragged chunked prefill"] = _run(
            "ragged",
            reqs,
            [(r, n // 2, n) for r, n in enumerate(LENGTHS)],
            d,
            dtype,
            **sc,
        )
    for label, rows in phases.items():
        _assert_same(reference, rows, label)
    if swizzle:
        rows = _run("prefill", reqs, _full(LENGTHS), d, dtype, swizzle=True, **sc)
        _assert_same(reference, rows, "paged prefill, swizzled V scales")


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_token_head_scales_phases_agree_and_match_reference(d, kv_dtype):
    """An fp8 cache with per-(token, KV head) scales (``use_token_head_sf=True``, ``kv_cache_sf`` float32): one class over
    every wrapper, page size and batch, close to the reference on the scaled cache; with every scale 1, the bits of the
    fp8 class without scales."""
    _skip_unless_low_bit(cudnn_class.sm100_token_head_kv, "per-(token, KV head) scales")
    dtype = torch.bfloat16
    reqs, deq = _th_problem(d, dtype, kv_dtype)
    reference = _run("prefill", reqs, _full(LENGTHS), d, dtype)
    _assert_close_to_reference(deq, reference, d)
    phases = _low_bit_phases(reqs, d, dtype)
    if cudnn_class.sm100_ragged_token_head_kv(torch.cuda.get_device_capability()):
        phases["ragged prefill"] = _run("ragged", reqs, _full(LENGTHS), d, dtype)
        phases["ragged prefill, batch reversed"] = _run(
            "ragged", reqs, _full(LENGTHS)[::-1], d, dtype
        )
    for label, rows in phases.items():
        _assert_same(reference, rows, label)
    unit, _ = _th_problem(d, dtype, kv_dtype, unit=True)
    plain = [r[:3] for r in unit]
    for kind, segments in (
        ("prefill", _full(LENGTHS)),
        ("decode", [(r, n - 1, n) for r, n in enumerate(LENGTHS)]),
    ):
        _assert_same(
            _run(kind, plain, segments, d, dtype),
            _run(kind, unit, segments, d, dtype),
            f"{kind}: unit per-key scales against the fp8 class",
        )


@pytest.mark.parametrize(
    "cc,caps,served",
    [
        ((9, 0), {}, False),
        ((10, 0), {}, True),
        ((9, 0), {"ragged_kv_descales": frozenset({"token_head"})}, True),
        ((10, 0), {"ragged_kv_descales": frozenset()}, False),
    ],
    ids=[
        "sm90_older_frontend",
        "sm100_older_frontend",
        "sm90_row_lists_it",
        "sm100_row_omits_it",
    ],
)
def test_ragged_token_head_probe_reads_the_row(cc, caps, served, monkeypatch):
    """Per-key scales over ragged K / V follow the row's ``ragged_kv_descales``; a cuDNN-FE from before the field served
    them on SM100 / SM103 only."""
    binder = getattr(
        getattr(cudnn_class._cudnn(), "_pybind_module", None), "_SdpaThdBinder", None
    )
    if not getattr(binder, "supports_ragged_kv_scale_th", False):
        pytest.skip("this cuDNN-FE binds no per-key scales over ragged K / V")
    monkeypatch.setattr(cudnn_class, "sm100_token_head_kv", lambda *cc: True)
    monkeypatch.setattr(
        cudnn_class, "_bi_capabilities", lambda *cc: type("Caps", (), caps)()
    )
    assert cudnn_class.sm100_ragged_token_head_kv(cc) is served


@pytest.mark.parametrize(
    "case",
    [
        "nvfp4_custom_mask",
        "th_custom_mask",
        "th_ragged",
        "nvfp4_ragged",
        "fp8_swizzle",
        "swizzle_page_6",
        "fp8_page_4_sm90",
        "th_k_scale",
        "nvfp4_without_sf",
        "nvfp4_older_frontend",
        "th_older_frontend",
    ],
)
def test_low_bit_outside_the_class_raises(case, monkeypatch):
    """Low-bit caches outside cuDNN's class are refused with the typed error, at plan() or at run()."""
    cc = torch.cuda.get_device_capability()
    if cc not in _LOW_BIT:
        pytest.skip("cuDNN's class takes low-bit KV caches on SM90 / SM10x")
    if not (cudnn_class.sm100_nvfp4_kv(cc) and cudnn_class.sm100_token_head_kv(cc)):
        pytest.skip(
            "this cuDNN-FE's batch-invariant SDPA does not serve NVFP4 / per-key scales"
        )
    d, dtype = 128, torch.bfloat16
    if case.endswith("older_frontend"):
        name = "sm100_nvfp4_kv" if case.startswith("nvfp4") else "sm100_token_head_kv"
        monkeypatch.setattr(cudnn_class, name, lambda *cc: False)
    if case == "th_ragged":  # a cuDNN-FE without per-key scales over ragged K / V
        monkeypatch.setattr(
            cudnn_class, "sm100_ragged_token_head_kv", lambda *cc: False
        )
    if case == "nvfp4_ragged":  # a cuDNN-FE without NVFP4 over ragged K / V
        monkeypatch.setattr(cudnn_class, "sm100_ragged_nvfp4_kv", lambda *cc: False)
    nv = case.startswith("nvfp4") or "swizzle" in case
    if nv:
        reqs, _ = _nvfp4_problem(d, dtype, lengths=(40, 24))
    else:
        reqs, _ = _th_problem(d, dtype, torch.float8_e4m3fn, lengths=(40, 24))
    if case == "fp8_page_4_sm90" and cc != (9, 0):
        pytest.skip("SM10x serve low-bit KV at pages below 8")
    if case in ("fp8_swizzle", "fp8_page_4_sm90"):
        reqs = _problem(d, dtype, lengths=(40, 24), kv_dtype=torch.float8_e4m3fn)
    i32 = dict(dtype=torch.int32, device="cuda")
    with pytest.raises(BatchInvariantUnsupportedError):
        if case in ("th_ragged", "nvfp4_ragged"):
            w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
                _ws(), "NHD", backend="auto", batch_invariant=True
            )
            low_bit = (
                dict(kv_data_type=torch.float8_e4m3fn, use_token_head_sf=True)
                if case == "th_ragged"
                else dict(kv_data_type=torch.uint8)
            )
            w.plan(
                torch.tensor([0, 40, 64], **i32),
                torch.tensor([0, 40, 64], **i32),
                num_qo_heads=H_Q,
                num_kv_heads=H_KV,
                head_dim_qk=d,
                causal=True,
                q_data_type=dtype,
                **low_bit,
            )
            return
        if case.endswith("custom_mask"):
            w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                _ws(), "NHD", backend="auto", batch_invariant=True
            )
            w.plan(
                torch.tensor([0, 4], **i32),
                torch.tensor([0, 1], **i32),
                torch.tensor([0], **i32),
                torch.tensor([4], **i32),
                num_qo_heads=H_Q,
                num_kv_heads=H_KV,
                head_dim_qk=d,
                page_size=16,
                q_data_type=dtype,
                kv_data_type=torch.uint8 if nv else torch.float8_e4m3fn,
                use_token_head_sf=not nv,
                custom_mask=torch.ones(16, dtype=torch.bool, device="cuda"),
            )
            return
        segments = [(0, 39, 40), (1, 23, 24)]
        kw = {}
        if case == "fp8_swizzle":
            kw = dict(swizzle=True)
        elif case == "swizzle_page_6":
            kw = dict(swizzle=True, page=6)
        elif case == "fp8_page_4_sm90":
            kw = dict(page=4)
        elif case == "th_k_scale":
            kw = dict(k_scale=0.5)
        elif case == "nvfp4_without_sf":
            reqs = [r[:3] for r in reqs]
        _run("decode", reqs, segments, d, dtype, **kw)


def test_low_bit_fingerprints():
    """Each low-bit member has its own receipt; the scale values and the V block-scale layout do not enter it. A member
    the installed cuDNN-FE's row does not serve has no receipt, as plan() refuses it."""
    cc = torch.cuda.get_device_capability()
    if cc not in _LOW_BIT:
        pytest.skip("cuDNN's class takes low-bit KV caches on SM90 / SM10x")
    members = (
        (None, False, True),
        (torch.float8_e4m3fn, False, cudnn_class.sm100_fp8_kv(cc)),
        (torch.float8_e4m3fn, True, cudnn_class.sm100_token_head_kv(cc)),
        ("e5m2th", False, cudnn_class.sm100_token_head_kv(cc)),
        (torch.uint8, False, cudnn_class.sm100_nvfp4_kv(cc)),
    )
    tags = set()
    for kv, th, served in members:
        if served:
            tags.add(cudnn_class.fingerprint(128, kv_dtype=kv, use_token_head_sf=th))
        else:
            with pytest.raises(BatchInvariantUnsupportedError, match="cuDNN-FE"):
                cudnn_class.fingerprint(128, kv_dtype=kv, use_token_head_sf=th)
    assert len(tags) == sum(served for *_, served in members), tags
    if cudnn_class.sm100_nvfp4_kv(cc):
        assert cudnn_class.fingerprint(
            128, kv_dtype="nvfp4"
        ) == cudnn_class.fingerprint(128, kv_dtype=torch.uint8)
    with pytest.raises(BatchInvariantUnsupportedError):
        cudnn_class.fingerprint(128, kv_dtype=torch.uint8, use_token_head_sf=True)
    with pytest.raises(BatchInvariantUnsupportedError):
        cudnn_class.fingerprint(256, kv_dtype=torch.uint8)


def test_batch_composition():
    d, dtype = 128, torch.bfloat16
    reqs = _problem(d, dtype, lengths=(1100, 517, 64, 3, 2049, 700))
    full = _full((1100, 517, 64, 3))
    reference = _run("prefill", reqs, full, d, dtype)
    for label, segments in {
        "permuted": full[::-1],
        "isolated": [full[1]],
        "duplicated": [full[0], full[0], full[2]],
        "other neighbours": [(4, 0, 2049), full[1], (5, 0, 700), full[3]],
    }.items():
        _assert_same(reference, _run("prefill", reqs, segments, d, dtype), label)
    dec = [(r, n - 1, n) for r, n in enumerate((1100, 517, 64, 3, 2049, 700))]
    a = _run("decode", reqs, dec, d, dtype)
    b = _run("decode", reqs, dec[2:3], d, dtype)
    c = _run("decode", reqs, dec * 5, d, dtype)
    _assert_same(a, b, "decode isolated")
    _assert_same(a, c, "decode batch 30")


@pytest.mark.parametrize("d", [64, 128])
def test_non_causal_packed_prefill_batch_composition(d):
    """Bidirectional (encoder) prefill on the ragged wrapper: every token sees its whole request. A request's rows are the
    same bits alone, permuted, duplicated and beside other requests, equal the paged wrapper's, and match fp32."""
    dtype = torch.bfloat16
    lengths = (1100, 517, 64, 3, 1, 2049, 700)
    reqs = _problem(d, dtype, lengths=lengths)
    full = _full(lengths[:5])
    reference = _run("ragged", reqs, full, d, dtype, causal=False)
    for label, segments in {
        "permuted": full[::-1],
        "isolated": [full[1]],
        "single token": [full[4]],
        "duplicated": [full[0], full[0], full[2]],
        "other neighbours": [(5, 0, 2049), full[1], (6, 0, 700), full[3]],
    }.items():
        _assert_same(
            reference, _run("ragged", reqs, segments, d, dtype, causal=False), label
        )
    _assert_same(
        reference, _run("prefill", reqs, full, d, dtype, causal=False), "paged"
    )
    for r, t in [(0, 0), (0, 1099), (1, 300), (3, 2), (4, 0)]:
        o_ref, lse_ref = _reference(reqs, d, r, t, causal=False)
        o, lse = reference[(r, t)]
        torch.testing.assert_close(o.float(), o_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            lse.float() * math.log(2), lse_ref, atol=2e-2, rtol=2e-2
        )


@pytest.mark.parametrize("variant", ["window", "sinks", "non_causal", "lse_ln"])
def test_variants(variant):
    d, dtype = 128, torch.bfloat16
    reqs = _problem(d, dtype)
    full = _full(LENGTHS)
    kw, ref_kw = {}, {}
    if variant == "window":
        kw = ref_kw = dict(window=200)
    elif variant == "sinks":
        sinks = torch.linspace(-2, 3, H_Q, device="cuda")
        kw = ref_kw = dict(sinks=sinks)
    elif variant == "non_causal":
        kw = ref_kw = dict(causal=False)
    rows = _run(
        "prefill",
        reqs,
        full,
        d,
        dtype,
        **kw,
        **({"lse_base": "ln"} if variant == "lse_ln" else {}),
    )
    ragged = _run(
        "ragged",
        reqs,
        full,
        d,
        dtype,
        **kw,
        **({"lse_base": "ln"} if variant == "lse_ln" else {}),
    )
    _assert_same(rows, ragged, f"{variant}: ragged vs paged")
    if variant != "non_causal":
        dec = _run(
            "decode",
            reqs,
            [(r, n - 1, n) for r, n in enumerate(LENGTHS)],
            d,
            dtype,
            page=8,
            **kw,
        )
        if variant != "lse_ln":
            _assert_same(rows, dec, f"{variant}: decode vs prefill")
    to_ln = 1.0 if variant == "lse_ln" else math.log(2)
    for r, t in [(0, 0), (0, 700), (0, 1099), (1, 516), (3, 2)]:
        o_ref, lse_ref = _reference(reqs, d, r, t, **ref_kw)
        o, lse = rows[(r, t)]
        torch.testing.assert_close(o.float(), o_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(lse * to_ln, lse_ref, atol=1e-3, rtol=1e-3)


def test_cuda_graph_replay_matches_eager():
    d, dtype = 128, torch.bfloat16
    reqs = _problem(d, dtype)
    segments = [(r, n - 1, n) for r, n in enumerate(LENGTHS)]
    cache, indptr, indices, last = _paged(reqs, segments, 16, "NHD", d, dtype)
    q = torch.cat([reqs[r][0][lo:kv] for r, lo, kv in segments])
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    w.plan(indptr, indices, last, H_Q, H_KV, d, 16, data_type=dtype, q_data_type=dtype)
    out = torch.empty_like(q)
    eager = w.run(q, cache, out=out).clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w.run(q, cache, out=out)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), eager.view(torch.int16))


_GRAPH_PAGE = 16
_GRAPH_POOL = 640


def _graph_pool(d, dtype, rows):
    g = torch.Generator(device="cpu").manual_seed(23)
    cache = (
        torch.randn(_GRAPH_POOL, 2, _GRAPH_PAGE, H_KV, d, generator=g).to(dtype).cuda()
    )
    perm = torch.randperm(_GRAPH_POOL, generator=g).to(torch.int32).cuda()
    q = torch.randn(rows, H_Q, d, generator=g).to(dtype).cuda()
    return cache, perm, q


def _graph_tables(kv_lens, perm):
    i32 = dict(dtype=torch.int32, device="cuda")
    pages = [-(-n // _GRAPH_PAGE) for n in kv_lens]
    indptr = torch.tensor([0] + torch.tensor(pages).cumsum(0).tolist(), **i32)
    last = torch.tensor(
        [
            n - (p - 1) * _GRAPH_PAGE if p else 0
            for n, p in zip(kv_lens, pages, strict=True)
        ],
        **i32,
    )
    return indptr, perm[: int(indptr[-1])], last


def _capture(run):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()  # cuDNN builds its graph at the first run() of a geometry
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            run()
    torch.cuda.synchronize()
    return graph


@pytest.mark.parametrize("q_len", [1, 4])
def test_cuda_graph_decode_wrapper_follows_replans(q_len):
    """use_cuda_graph=True decode in the serving engines' step loop: one capture, then a replan before every replay --
    plan(), fast_decode_plan, and the begin_forward partial of fast_decode_plan with non_blocking=True -- with other KV
    lengths (a padded slot, and a step that restates the previous batch, among them). Each replay has the bits of an eager
    wrapper on that batch; padded rows are zeros with an LSE of -inf."""
    d, dtype, B = 128, torch.bfloat16, 3
    cache, perm, q = _graph_pool(d, dtype, B * q_len)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros(B + 1, **i32),
        paged_kv_indices_buffer=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buffer=torch.zeros(B, **i32),
        backend="auto",
        batch_invariant=True,
    )
    opts = dict(data_type=dtype, q_data_type=dtype, q_len_per_req=q_len)
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[0], H_Q, dtype=torch.float32, device="cuda")
    graph = None
    steps = (
        ([300, 40, 129], "plan"),
        ([3000, 1500, 700], "fast"),
        ([3000, 1500, 700], "partial"),
        ([513, 0, 64], "partial"),
        ([4100, 2049, 8], "fast"),
        ([8, 4, 77], "plan"),
        ([9, 5, 78], "partial"),
    )
    serving_begin_forward = functools.partial(flashinfer.decode.fast_decode_plan, w)
    for kv_lens, how in steps:
        args = (*_graph_tables(kv_lens, perm), H_Q, H_KV, d, _GRAPH_PAGE)
        if how == "plan":
            w.plan(*args, **opts)
        elif how == "partial":
            serving_begin_forward(*args, non_blocking=True, **opts)
        else:
            flashinfer.decode.fast_decode_plan(
                w,
                *args,
                fixed_split_size=-1,
                disable_split_kv=False,
                global_override_indptr_cpu=args[0].cpu(),
                **opts,
            )
        if graph is None:
            graph = _capture(lambda: w.run(q, cache, out=out, lse=lse, return_lse=True))
        out.fill_(3.0)
        lse.fill_(3.0)
        graph.replay()
        torch.cuda.synchronize()
        eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _ws(), "NHD", backend="auto", batch_invariant=True
        )
        eager.plan(*args, **opts)
        ref_out, ref_lse = eager.run(q, cache, return_lse=True)
        assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16)), kv_lens
        assert torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32)), kv_lens
        for r, n in enumerate(kv_lens):
            if n == 0:
                rows = slice(r * q_len, (r + 1) * q_len)
                assert not out[rows].any() and bool(torch.isneginf(lse[rows]).all())


def test_cuda_graph_decode_full_replan_checks_page_indices():
    """A full decode plan() after the capture of a use_cuda_graph=True wrapper range-checks its page indices before it
    writes the captured tables: a negative index, or one past the page pool of the wrapper's runs, is refused and the
    replay keeps the previous plan's bits."""
    d, dtype, B = 128, torch.bfloat16, 2
    cache, perm, q = _graph_pool(d, dtype, B)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros(B + 1, **i32),
        paged_kv_indices_buffer=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buffer=torch.zeros(B, **i32),
        backend="auto",
        batch_invariant=True,
    )
    opts = dict(data_type=dtype, q_data_type=dtype)
    indptr, indices, last = _graph_tables([40, 20], perm)
    w.plan(indptr, indices, last, H_Q, H_KV, d, _GRAPH_PAGE, **opts)
    out = torch.empty_like(q)
    graph = _capture(lambda: w.run(q, cache, out=out))
    graph.replay()
    torch.cuda.synchronize()
    ref = out.clone()
    for bad_page in (-1, _GRAPH_POOL, _GRAPH_POOL + 5):
        bad = indices.clone()
        bad[1] = bad_page
        with pytest.raises(BatchInvariantUnsupportedError, match="page"):
            w.plan(indptr, bad, last, H_Q, H_KV, d, _GRAPH_PAGE, **opts)
        out.fill_(3.0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), bad_page
    # a run over a larger pool does not relax the capture's bound
    w.run(q, torch.cat([cache, cache]))
    bad = indices.clone()
    bad[1] = _GRAPH_POOL
    with pytest.raises(BatchInvariantUnsupportedError, match="page"):
        w.plan(indptr, bad, last, H_Q, H_KV, d, _GRAPH_PAGE, **opts)
    # a run refused after its cache check (a wrong out) does not tighten the bound either
    top = int(indices.max())
    if top + 1 < _GRAPH_POOL:
        with pytest.raises(BatchInvariantUnsupportedError):
            w.run(q, cache[: top + 1], out=torch.empty(1, device="cuda"))
        ok = indices.clone()
        ok[1] = top + 1
        w.plan(indptr, ok, last, H_Q, H_KV, d, _GRAPH_PAGE, **opts)


def test_malformed_csr_with_block_tables_is_refused():
    """With block_tables restating the CSR triple, a malformed kv_indptr is refused with the mode's error before the two
    are compared."""
    d, dtype = 128, torch.bfloat16
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    qo = torch.tensor([0, 4, 8], **i32)
    last = torch.tensor([16, 16], **i32)
    table = torch.tensor([[0, 1], [2, 3]], **i32)
    for indptr, indices in (
        (torch.tensor([0, 2, 4], **i32), torch.arange(3, **i32)),  # past kv_indices
        (torch.tensor([0, 3, 2], **i32), torch.arange(4, **i32)),  # decreasing
    ):
        with pytest.raises(BatchInvariantUnsupportedError, match="kv_indptr"):
            w.plan(
                qo,
                indptr,
                indices,
                last,
                H_Q,
                H_KV,
                d,
                16,
                causal=True,
                q_data_type=dtype,
                block_tables=table,
            )


def test_cuda_graph_prefill_later_plans_trust_the_table():
    """A use_cuda_graph=True paged prefill range-checks its page indices at its first plan only: a later plan reads
    none back to the host, but still refuses a kv_indptr past the kv_indices it is given."""
    d, dtype, B, cap = 128, torch.bfloat16, 2, 256
    cache, perm, q = _graph_pool(d, dtype, cap)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indices_buf=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buf=torch.zeros(B, **i32),
        max_total_num_rows=cap,
        backend="auto",
        batch_invariant=True,
    )
    opts = dict(causal=True, q_data_type=dtype, kv_data_type=dtype)
    qo = torch.tensor([0, 40, 60], **i32)
    indptr, indices, last = _graph_tables([40, 20], perm)
    w.plan(qo, indptr, indices, last, H_Q, H_KV, d, _GRAPH_PAGE, **opts)
    bad = indices.clone()
    bad[1] = -1  # never run: the later plan trusts it
    w.plan(qo, indptr, bad, last, H_Q, H_KV, d, _GRAPH_PAGE, **opts)
    with pytest.raises(BatchInvariantUnsupportedError, match="kv_indptr"):
        w.plan(qo, indptr, indices[:1], last, H_Q, H_KV, d, _GRAPH_PAGE, **opts)


def test_ragged_strided_channels_are_refused():
    """A ragged K / V whose channels are not contiguous (a sliced V) is refused at run() with the mode's error; the
    contiguous control runs."""
    d, dtype, n = 128, torch.bfloat16, 64
    i32 = dict(dtype=torch.int32, device="cuda")
    g = torch.Generator(device="cpu").manual_seed(5)
    q = torch.randn(n, H_Q, d, generator=g).to(dtype).cuda()
    k = torch.randn(n, H_KV, d, generator=g).to(dtype).cuda()
    wide = torch.randn(n, H_KV, 2 * d, generator=g).to(dtype).cuda()
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    indptr = torch.tensor([0, 40, n], **i32)
    w.plan(
        indptr,
        indptr,
        num_qo_heads=H_Q,
        num_kv_heads=H_KV,
        head_dim_qk=d,
        causal=True,
        q_data_type=dtype,
    )
    w.run(q, k, wide[..., :d].contiguous())
    with pytest.raises(BatchInvariantUnsupportedError, match="unit channel stride"):
        w.run(q, k, wide[..., ::2])


def test_ragged_token_counts_share_a_graph(monkeypatch):
    """Ragged steps in one bucket with different token totals run one cuDNN graph, with a fresh wrapper's bits."""
    d, dtype = 128, torch.bfloat16
    builds = []
    build = cudnn_class.CudnnBatchInvariantAttention._build

    def counted(self, *a, **kw):
        builds.append(self)
        return build(self, *a, **kw)

    monkeypatch.setattr(cudnn_class.CudnnBatchInvariantAttention, "_build", counted)

    def step(w, q_lens, kv_lens, seed):
        reqs = _problem(d, dtype, kv_lens, seed=seed)
        q = torch.cat([r[0][:n] for r, n in zip(reqs, q_lens, strict=True)])
        k, v = (torch.cat([r[i] for r in reqs]) for i in (1, 2))
        i32 = dict(dtype=torch.int32, device="cuda")
        qo = torch.tensor([0, *torch.tensor(q_lens).cumsum(0).tolist()], **i32)
        kv = torch.tensor([0, *torch.tensor(kv_lens).cumsum(0).tolist()], **i32)
        w.plan(qo, kv, H_Q, H_KV, d, causal=True, q_data_type=dtype)
        return w.run(q, k, v)

    def ragged():
        return flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            _ws(), "NHD", backend="auto", batch_invariant=True
        )

    w = ragged()
    step(w, [3, 5], [300, 500], seed=1)
    out = step(w, [4, 6], [310, 480], seed=2)
    mine = [b for b in builds if b is w._batch_invariant]
    assert len(mine) == 1
    alone = step(ragged(), [4, 6], [310, 480], seed=2)
    assert torch.equal(out.view(torch.int16), alone.view(torch.int16))


@pytest.mark.parametrize("kind", ["fp8", "nvfp4", "th"])
def test_cuda_graph_low_bit_decode_follows_replans(kind):
    """use_cuda_graph=True decode over a low-bit cache: one capture, then plan(), fast_decode_plan and its begin_forward
    partial before every replay. The fast replans keep the planned format (``v_sf_swizzled`` / ``use_token_head_sf``) and
    each replay has the bits of an eager wrapper on that batch."""
    probe, what = {
        "fp8": (cudnn_class.sm100_fp8_kv, "an fp8 KV cache"),
        "nvfp4": (cudnn_class.sm100_nvfp4_kv, "an NVFP4 KV cache"),
        "th": (cudnn_class.sm100_token_head_kv, "per-(token, KV head) scales"),
    }[kind]
    _skip_unless_low_bit(probe, what)
    d, dtype, B = 128, torch.bfloat16, 3
    g = torch.Generator(device="cpu").manual_seed(29)
    pool = (_GRAPH_POOL, _GRAPH_PAGE, H_KV)
    plan_kw, run_kw = {}, dict(k_scale=0.75, v_scale=1.25)
    if kind == "nvfp4":
        kv_dtype = torch.uint8
        cache = torch.randint(
            0, 256, (_GRAPH_POOL, 2, *pool[1:], d // 2), generator=g, dtype=torch.uint8
        ).cuda()
        sf = tuple(
            (torch.rand(*pool, d // 16, generator=g) * 0.9 + 0.1)
            .to(torch.float8_e4m3fn)
            .cuda()
            for _ in range(2)
        )
        plan_kw, run_kw["kv_cache_sf"] = dict(v_sf_swizzled=True), sf
    else:
        kv_dtype = torch.float8_e4m3fn
        cache = (
            torch.randn(_GRAPH_POOL, 2, *pool[1:], d, generator=g).to(kv_dtype).cuda()
        )
        if kind == "th":
            sf = tuple(
                torch.exp2(torch.rand(*pool, generator=g) * 4 - 2).cuda()
                for _ in range(2)
            )
            plan_kw, run_kw = dict(use_token_head_sf=True), dict(kv_cache_sf=sf)
    perm = torch.randperm(_GRAPH_POOL, generator=g).to(torch.int32).cuda()
    q = torch.randn(B, H_Q, d, generator=g).to(dtype).cuda()
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros(B + 1, **i32),
        paged_kv_indices_buffer=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buffer=torch.zeros(B, **i32),
        backend="auto",
        batch_invariant=True,
    )
    opts = dict(data_type=kv_dtype, q_data_type=dtype)
    out = torch.empty_like(q)
    lse = torch.empty(B, H_Q, dtype=torch.float32, device="cuda")
    graph = None
    serving_begin_forward = functools.partial(flashinfer.decode.fast_decode_plan, w)
    for kv_lens, how in (
        ([300, 40, 129], "plan"),
        ([3000, 1500, 700], "fast"),
        ([513, 0, 64], "partial"),
        ([8, 4, 77], "plan"),
    ):
        args = (*_graph_tables(kv_lens, perm), H_Q, H_KV, d, _GRAPH_PAGE)
        if how == "plan":
            w.plan(*args, **opts, **plan_kw)
        elif how == "partial":
            serving_begin_forward(*args, non_blocking=True, **opts)
        else:
            flashinfer.decode.fast_decode_plan(
                w,
                *args,
                fixed_split_size=-1,
                disable_split_kv=False,
                global_override_indptr_cpu=args[0].cpu(),
                **opts,
            )
        if graph is None:
            graph = _capture(
                lambda: w.run(q, cache, out=out, lse=lse, return_lse=True, **run_kw)
            )
        out.fill_(3.0)
        lse.fill_(3.0)
        graph.replay()
        torch.cuda.synchronize()
        eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _ws(), "NHD", backend="auto", batch_invariant=True
        )
        eager.plan(*args, **opts, **plan_kw)
        ref_out, ref_lse = eager.run(q, cache, return_lse=True, **run_kw)
        assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16)), (
            kv_lens,
            how,
        )
        assert torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32)), (
            kv_lens,
            how,
        )


def test_cuda_graph_prefill_wrapper_follows_replans():
    """use_cuda_graph=True paged prefill: fixed slots, a row capacity; every replan changes the query and KV lengths (a
    slot without rows among them). Each replay has the bits of an eager wrapper on the plan's rows and writes no row
    beyond them."""
    d, dtype, B, cap = 128, torch.bfloat16, 3, 1024
    cache, perm, q = _graph_pool(d, dtype, cap)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indices_buf=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buf=torch.zeros(B, **i32),
        max_total_num_rows=cap,
        backend="auto",
        batch_invariant=True,
    )
    out = torch.empty_like(q)
    lse = torch.empty(cap, H_Q, dtype=torch.float32, device="cuda")
    graph = None
    steps = (
        ([300, 40, 129], [300, 1000, 129]),
        ([512, 0, 300], [3000, 64, 700]),
        ([1, 1, 1], [8, 4, 77]),
        ([100, 600, 7], [4096, 600, 2049]),
    )
    for q_lens, kv_lens in steps:
        qo = torch.tensor([0] + torch.tensor(q_lens).cumsum(0).tolist(), **i32)
        args = (qo, *_graph_tables(kv_lens, perm), H_Q, H_KV, d, _GRAPH_PAGE)
        opts = dict(causal=True, q_data_type=dtype, kv_data_type=dtype)
        w.plan(*args, **opts)
        if graph is None:
            graph = _capture(lambda: w.run(q, cache, out=out, lse=lse, return_lse=True))
        out.fill_(3.0)
        lse.fill_(3.0)
        graph.replay()
        torch.cuda.synchronize()
        n = sum(q_lens)
        eager = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _ws(), "NHD", backend="auto", batch_invariant=True
        )
        eager.plan(*args, **opts)
        ref_out, ref_lse = eager.run(q[:n].contiguous(), cache, return_lse=True)
        assert torch.equal(out[:n].view(torch.int16), ref_out.view(torch.int16)), q_lens
        assert torch.equal(lse[:n].view(torch.int32), ref_lse.view(torch.int32)), q_lens
        assert bool((out[n:] == 3.0).all()) and bool((lse[n:] == 3.0).all()), q_lens


def test_decode_batch_sizes_share_a_graph_per_power_of_two():
    """Decode batch sizes 5..8 run one cuDNN graph (the batch padded to 8); each request keeps the bits it has alone."""
    d, dtype = 128, torch.bfloat16
    cache, perm, q = _graph_pool(d, dtype, 8)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    lens = [700, 33, 4096, 129, 2048, 5, 300, 1500]
    opts = dict(data_type=dtype, q_data_type=dtype)
    alone = []
    for r in range(8):
        one = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _ws(), "NHD", backend="auto", batch_invariant=True
        )
        indptr, idx, last = _graph_tables(lens, perm)
        one.plan(
            indptr[r : r + 2] - indptr[r],
            idx[int(indptr[r]) :],
            last[r : r + 1],
            H_Q,
            H_KV,
            d,
            _GRAPH_PAGE,
            **opts,
        )
        alone.append(one.run(q[r : r + 1], cache, return_lse=True))
    for b in (5, 6, 7, 8):
        w.plan(*_graph_tables(lens[:b], perm), H_Q, H_KV, d, _GRAPH_PAGE, **opts)
        out, lse = w.run(q[:b].contiguous(), cache, return_lse=True)
        for r in range(b):
            assert torch.equal(
                out[r].view(torch.int16), alone[r][0][0].view(torch.int16)
            ), (b, r)
            assert torch.equal(
                lse[r].view(torch.int32), alone[r][1][0].view(torch.int32)
            ), (b, r)
    assert len(w._batch_invariant._graphs) == 1
    # where cuDNN-FE binds a smaller batch, the caller's buffers are bound directly
    binds = (
        torch.cuda.get_device_capability()[0] == 10 and not cudnn_class._SPLIT_REFUSED
    )
    assert (not w._batch_invariant._staging) == binds


def test_decode_bucket_binds_the_callers_buffers(monkeypatch):
    """With a cuDNN-FE that runs a split launch below its declared batch, a padded decode bucket binds the caller's Q / O /
    LSE through shape overrides, with the bits each request has alone and no staging."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM90's and SM12x's members keep a fixed graph geometry")
    monkeypatch.setattr(cudnn_class, "_SPLIT_REFUSED", set())
    d, dtype = 128, torch.bfloat16
    cache, perm, q = _graph_pool(d, dtype, 8)
    lens = [700, 33, 4096, 129, 2048, 5, 300, 1500]
    opts = dict(data_type=dtype, q_data_type=dtype)
    padded = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    padded.plan(*_graph_tables(lens, perm), H_Q, H_KV, d, _GRAPH_PAGE, **opts)
    ref_o, ref_lse = padded.run(q, cache, return_lse=True)
    for b in (5, 7):
        padded.plan(*_graph_tables(lens[:b], perm), H_Q, H_KV, d, _GRAPH_PAGE, **opts)
        out, lse = padded.run(q[:b].contiguous(), cache, return_lse=True)
        assert torch.equal(out.view(torch.int16), ref_o[:b].view(torch.int16)), b
        assert torch.equal(lse.view(torch.int32), ref_lse[:b].view(torch.int32)), b
    if cudnn_class._SPLIT_REFUSED:
        # a cuDNN-FE without the smaller split batch: the refused call reran through staging
        assert padded._batch_invariant._staging
        pytest.skip("cuDNN-FE without a split launch below the declared batch")
    assert len(padded._batch_invariant._graphs) == 1
    assert not padded._batch_invariant._staging


_KEY_MASK_PROBE = cudnn_class.sm100_key_mask


def _tree_masks(q_len, kv_lens, seed):
    """Per request a (q_len, kv_len) speculative-verify mask: the prefix visible to every row, a random tree over the
    trailing q_len keys (each row sees itself and a random subset of earlier draft rows)."""
    g = torch.Generator().manual_seed(seed)
    masks = []
    for kv in kv_lens:
        m = torch.zeros(q_len, kv, dtype=torch.bool)
        m[:, : kv - q_len] = True
        tail = torch.rand(q_len, q_len, generator=g) < 0.5
        m[:, kv - q_len :] = torch.tril(tail, -1) | torch.eye(q_len, dtype=torch.bool)
        masks.append(m)
    return masks


def _causal_masks(q_len, kv_lens):
    return [torch.ones(q_len, kv, dtype=torch.bool).tril(kv - q_len) for kv in kv_lens]


def _pack_little(masks):
    """FlashInfer's segment_packbits(..., bitorder="little") of the flattened masks: each request padded to whole bytes."""
    out = []
    for m in masks:
        x = m.flatten().to(torch.int64)
        x = torch.cat([x, x.new_zeros(-x.numel() % 8)]).view(-1, 8)
        out.append((x << torch.arange(8)).sum(-1).to(torch.uint8))
    return torch.cat(out).cuda()


def _ref_key_words(masks, q_lens, Bc, Sq, Skv):
    """Independent integer packing of per-request (q_len, kv_len) masks into (Bc, 1, Sq, W) int32 words."""
    W = -(-Skv // 128) * 4
    out = torch.zeros(Bc, Sq, W * 32, dtype=torch.bool)
    for b, m in enumerate(masks):
        out[b, : m.shape[0], : m.shape[1]] = m != 0
    w = (out.view(Bc, Sq, W, 32).to(torch.int64) << torch.arange(32)).sum(-1)
    return torch.where(w >= 2**31, w - 2**32, w).to(torch.int32).view(Bc, 1, Sq, W)


@pytest.mark.parametrize(
    "q_lens, kv_lens, Bc, Sq, Skv",
    [
        ([300, 5, 40, 0], [1500, 700, 300, 9], 4, 512, 2048),
        (
            [0, 0],
            [10, 10],
            2,
            1,
            128,
        ),  # no source bit: every word zero, nothing indexed
        ([1, 0, 3], [0, 0, 129], 4, 4, 256),
    ],
)
@pytest.mark.parametrize("form", ["bool", "uint8x3", "packed"])
def test_key_mask_words_match_an_integer_reference(q_lens, kv_lens, Bc, Sq, Skv, form):
    """The key_mask packer against an independent packing: any nonzero unpacked entry is one visible key (a host uint8 3
    is 0b1, never 0b11), the packed form gives the same words, and rows past q_len, keys past kv_len and padded requests
    stay zero."""
    g = torch.Generator().manual_seed(len(q_lens) * 7 + Sq)
    masks = [
        torch.rand(ql, kv, generator=g) < 0.5
        for ql, kv in zip(q_lens, kv_lens, strict=True)
    ]
    ql, kl = torch.tensor(q_lens), torch.tensor(kv_lens)
    flat = (
        torch.cat([m.flatten() for m in masks])
        if masks
        else torch.zeros(0, dtype=torch.bool)
    )
    if form == "packed":
        args = (
            None,
            _pack_little(masks)
            if flat.numel()
            else torch.zeros(0, dtype=torch.uint8, device="cuda"),
        )
    elif form == "uint8x3":
        args = (flat.to(torch.uint8) * 3, None)
    else:
        args = (flat, None)
    got = cudnn_class._key_mask_words(*args, ql, kl, Bc, Sq, Skv, torch.device("cuda"))
    assert torch.equal(got.cpu(), _ref_key_words(masks, q_lens, Bc, Sq, Skv))


def test_key_mask_words_bound_their_temporaries():
    """A skewed batch (one long query over few keys, one short query over many) packs without rectangular
    (Bc * Sq, Skv) temporaries: peak memory stays near the output words."""
    q_lens, kv_lens = [1024] + [1] * 7, [1024, 16384] + [1] * 6
    masks = [
        torch.ones(q, k, dtype=torch.bool) for q, k in zip(q_lens, kv_lens, strict=True)
    ]
    flat = torch.cat([m.flatten() for m in masks]).cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    got = cudnn_class._key_mask_words(
        flat,
        None,
        torch.tensor(q_lens),
        torch.tensor(kv_lens),
        8,
        1024,
        16384,
        torch.device("cuda"),
    )
    torch.cuda.synchronize()
    out_bytes = got.numel() * 4
    assert torch.cuda.max_memory_allocated() - before < out_bytes + (256 << 20)
    assert int(got[1, 0, 0].ne(0).sum()) == 16384 // 32


def _assert_masked_reference(o, q, cache, pages, kv, mask):
    """fp32 attention of a request's rows over its pages under its (q_len, kv_len) mask."""
    d = q.shape[-1]
    k = cache[pages.long(), 0].reshape(-1, H_KV, d)[:kv].float()
    v = cache[pages.long(), 1].reshape(-1, H_KV, d)[:kv].float()
    k, v = (x.repeat_interleave(H_Q // H_KV, dim=1) for x in (k, v))
    s_ = torch.einsum("qhd,khd->hqk", q.float(), k) / math.sqrt(d)
    s_ = s_.masked_fill(~mask.cuda()[None], float("-inf"))
    ref = torch.einsum("hqk,khd->qhd", s_.softmax(-1), v)
    torch.testing.assert_close(o.float(), ref, atol=2e-2, rtol=2e-2)


def _masked_prefill(q, cache, perm, q_len, kv_lens, d, dtype, **mask):
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    indptr, idx, last = _graph_tables(kv_lens, perm)
    qo = torch.arange(len(kv_lens) + 1, dtype=torch.int32, device="cuda") * q_len
    try:
        w.plan(
            qo, indptr, idx, last, H_Q, H_KV, d, _GRAPH_PAGE, q_data_type=dtype, **mask
        )
    except BatchInvariantUnsupportedError as e:
        if cudnn_class.sm100_key_mask is not _KEY_MASK_PROBE:
            raise
        if "key_mask" in str(e) or "architecture" in str(e):
            pytest.skip(f"cuDNN-FE without the batch-invariant key_mask here: {e}")
        raise
    return w.run(q, cache, return_lse=True)


def test_custom_mask_of_the_causal_pattern_keeps_the_causal_bits():
    """A custom mask equal to the causal pattern stores the causal plan's bits (the mask only ANDs with the keys)."""
    d, dtype, q_len, kv_lens = 128, torch.bfloat16, 4, [700, 33, 4096, 129]
    cache, perm, q = _graph_pool(d, dtype, q_len * len(kv_lens))
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    indptr, idx, last = _graph_tables(kv_lens, perm)
    qo = torch.arange(len(kv_lens) + 1, dtype=torch.int32, device="cuda") * q_len
    w.plan(
        qo, indptr, idx, last, H_Q, H_KV, d, _GRAPH_PAGE, q_data_type=dtype, causal=True
    )
    o_c, lse_c = w.run(q, cache, return_lse=True)
    causal = torch.cat([m.flatten() for m in _causal_masks(q_len, kv_lens)]).cuda()
    o_m, lse_m = _masked_prefill(
        q, cache, perm, q_len, kv_lens, d, dtype, custom_mask=causal
    )
    assert torch.equal(o_m.view(torch.int16), o_c.view(torch.int16))
    assert torch.equal(lse_m.view(torch.int32), lse_c.view(torch.int32))
    # the mask mode has its own receipt (the bits equal the causal class's only for the causal pattern)
    receipt = cudnn_class.fingerprint(d, custom_mask=True)
    assert "-mask-" in receipt and receipt != cudnn_class.fingerprint(d)


def test_custom_mask_rows_are_batch_invariant_and_match_reference():
    """Tree masks (speculative verify): a request's rows keep their bits alone, in another batch and from the packed
    mask; they match an fp32 reference."""
    d, dtype, q_len, kv_lens = 128, torch.bfloat16, 6, [700, 33, 4096, 129, 2048]
    cache, perm, q = _graph_pool(d, dtype, q_len * len(kv_lens))
    masks = _tree_masks(q_len, kv_lens, seed=3)
    flat = torch.cat([m.flatten() for m in masks]).cuda()
    o, lse = _masked_prefill(q, cache, perm, q_len, kv_lens, d, dtype, custom_mask=flat)
    o_p, lse_p = _masked_prefill(
        q, cache, perm, q_len, kv_lens, d, dtype, packed_custom_mask=_pack_little(masks)
    )
    assert torch.equal(o_p.view(torch.int16), o.view(torch.int16))
    assert torch.equal(lse_p.view(torch.int32), lse.view(torch.int32))
    # each request alone, through its own slice of the page permutation
    indptr, idx, _ = _graph_tables(kv_lens, perm)
    for r, kv in enumerate(kv_lens):
        rows = slice(r * q_len, (r + 1) * q_len)
        sub = perm[int(indptr[r]) :]
        o1, lse1 = _masked_prefill(
            q[rows].contiguous(),
            cache,
            sub,
            q_len,
            [kv],
            d,
            dtype,
            custom_mask=masks[r].flatten().cuda(),
        )
        assert torch.equal(o1.view(torch.int16), o[rows].view(torch.int16)), r
        assert torch.equal(lse1.view(torch.int32), lse[rows].view(torch.int32)), r
        _assert_masked_reference(
            o[rows],
            q[rows],
            cache,
            idx[int(indptr[r]) : int(indptr[r + 1])],
            kv,
            masks[r],
        )


@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("kind", ["prefill", "ragged"])
def test_custom_mask_over_mixed_query_lengths(kind, d):
    """A custom mask over requests of different query lengths (THD queries, cuDNN-FE #3413): each request's rows keep the
    bits of that request planned alone (dense queries), from the bool and the packed mask, and match an fp32 reference;
    the causal pattern stores the causal plan's bits. Head_dim 256 runs where its row takes key_mask over THD queries
    (SM100 / SM103)."""
    if not cudnn_class.sm100_key_mask_thd(torch.cuda.get_device_capability(), d):
        pytest.skip("cuDNN-FE without key_mask over THD queries at this head dim here")
    dtype = torch.bfloat16
    q_lens, kv_lens = [6, 1, 3, 6, 2], [700, 33, 4096, 129, 2048]
    qo_host = [0] + torch.tensor(q_lens).cumsum(0).tolist()
    cache, perm, q = _graph_pool(d, dtype, qo_host[-1])
    indptr, idx, last = _graph_tables(kv_lens, perm)
    masks = [
        _tree_masks(ql, [kv], seed=5 + r)[0]
        for r, (ql, kv) in enumerate(zip(q_lens, kv_lens, strict=True))
    ]
    qo = torch.tensor(qo_host, dtype=torch.int32, device="cuda")

    def kv_rows(pages, kv):  # a request's K / V tokens, gathered from its pages
        return [
            cache[pages.long(), i].reshape(-1, H_KV, d)[:kv].contiguous()
            for i in (0, 1)
        ]

    def run(qo, indptr, idx, last, q_lens_, kv_lens_, q_, **mask):
        if kind == "ragged":
            w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
                _ws(), "NHD", backend="auto", batch_invariant=True
            )
            k, v = map(
                torch.cat,
                zip(
                    *(
                        kv_rows(idx[int(indptr[r]) : int(indptr[r + 1])], n)
                        for r, n in enumerate(kv_lens_)
                    ),
                    strict=True,
                ),
            )
            kvp = torch.tensor(
                [0] + torch.tensor(kv_lens_).cumsum(0).tolist(),
                dtype=torch.int32,
                device="cuda",
            )
            w.plan(qo, kvp, H_Q, H_KV, d, q_data_type=dtype, **mask)
            return w.run(q_, k, v, return_lse=True)
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _ws(), "NHD", backend="auto", batch_invariant=True
        )
        w.plan(
            qo, indptr, idx, last, H_Q, H_KV, d, _GRAPH_PAGE, q_data_type=dtype, **mask
        )
        return w.run(q_, cache, return_lse=True)

    flat = torch.cat([m.flatten() for m in masks]).cuda()
    o, lse = run(qo, indptr, idx, last, q_lens, kv_lens, q, custom_mask=flat)
    o_p, lse_p = run(
        qo,
        indptr,
        idx,
        last,
        q_lens,
        kv_lens,
        q,
        packed_custom_mask=_pack_little(masks),
    )
    assert torch.equal(o_p.view(torch.int16), o.view(torch.int16))
    assert torch.equal(lse_p.view(torch.int32), lse.view(torch.int32))
    # a host uint8 mask with entries 0 / 3: any nonzero entry is one visible key
    o_u, lse_u = run(
        qo,
        indptr,
        idx,
        last,
        q_lens,
        kv_lens,
        q,
        custom_mask=flat.cpu().to(torch.uint8) * 3,
    )
    assert torch.equal(o_u.view(torch.int16), o.view(torch.int16))
    assert torch.equal(lse_u.view(torch.int32), lse.view(torch.int32))
    i32 = dict(dtype=torch.int32, device="cuda")
    for r, (ql, kv) in enumerate(zip(q_lens, kv_lens, strict=True)):
        rows = slice(qo_host[r], qo_host[r + 1])
        pages = idx[int(indptr[r]) : int(indptr[r + 1])]
        o1, lse1 = run(
            torch.tensor([0, ql], **i32),
            torch.tensor([0, pages.numel()], **i32),
            pages,
            last[r : r + 1],
            [ql],
            [kv],
            q[rows].contiguous(),
            custom_mask=masks[r].flatten().cuda(),
        )
        assert torch.equal(o1.view(torch.int16), o[rows].view(torch.int16)), r
        assert torch.equal(lse1.view(torch.int32), lse[rows].view(torch.int32)), r
        _assert_masked_reference(o[rows], q[rows], cache, pages, kv, masks[r])
    causal = torch.cat(
        [
            torch.ones(ql, kv, dtype=torch.bool).tril(kv - ql).flatten()
            for ql, kv in zip(q_lens, kv_lens, strict=True)
        ]
    )
    o_m, lse_m = run(
        qo, indptr, idx, last, q_lens, kv_lens, q, custom_mask=causal.cuda()
    )
    o_c, lse_c = run(qo, indptr, idx, last, q_lens, kv_lens, q, causal=True)
    assert torch.equal(o_m.view(torch.int16), o_c.view(torch.int16))
    assert torch.equal(lse_m.view(torch.int32), lse_c.view(torch.int32))


@pytest.mark.parametrize("page, width", [(16, 4), (1, 2), (2, 2), (1, 4), (4, 4)])
def test_cuda_graph_verify_with_a_custom_mask_follows_replans(page, width, monkeypatch):
    """Speculative verify under use_cuda_graph=True, as SGLang captures it: fixed request slots, one verify width,
    custom_mask_buf of max_num_tokens * max_kv_len bytes and a mask indptr buffer; every step replans with new KV lengths
    and a new tree mask (the bool form or the packed form). Each replay has the bits of an eager masked wrapper."""
    if (
        torch.cuda.get_device_capability() not in _SM10X
        or not cudnn_class.sm100_key_mask()
    ):
        pytest.skip("cuDNN-FE's key_mask on SM10x")
    monkeypatch.setattr(sys.modules[__name__], "_GRAPH_PAGE", page)
    d, dtype, B, max_kv = 128, torch.bfloat16, 3, 4096
    cache, perm, q = _graph_pool(d, dtype, B * width)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indices_buf=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buf=torch.zeros(B, **i32),
        custom_mask_buf=torch.zeros(
            B * width * max_kv, dtype=torch.uint8, device="cuda"
        ),
        mask_indptr_buf=torch.zeros(B + 1, **i32),
        backend="auto",
        batch_invariant=True,
    )
    out = torch.empty_like(q)
    lse = torch.empty(B * width, H_Q, dtype=torch.float32, device="cuda")
    qo = torch.arange(B + 1, **i32) * width
    graph = None
    for step, kv_lens in enumerate(([300, 100, 129], [200, 64, 300], [8, 500, 77])):
        masks = _tree_masks(width, kv_lens, seed=step)
        mask = (
            dict(custom_mask=torch.cat([m.flatten() for m in masks]).cuda())
            if step % 2 == 0
            else dict(packed_custom_mask=_pack_little(masks))
        )
        args = (qo, *_graph_tables(kv_lens, perm), H_Q, H_KV, d, page)
        try:
            w.plan(*args, q_data_type=dtype, **mask)
        except BatchInvariantUnsupportedError as e:
            if page < 8:
                pytest.skip(f"cuDNN-FE without page {page} under the key_mask: {e}")
            raise
        if graph is None:
            graph = _capture(lambda: w.run(q, cache, out=out, lse=lse, return_lse=True))
        out.fill_(3.0)
        lse.fill_(3.0)
        graph.replay()
        torch.cuda.synchronize()
        ref_out, ref_lse = _masked_prefill(
            q, cache, perm, width, kv_lens, d, dtype, **mask
        )
        assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16)), step
        assert torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32)), step
        indptr, idx, _ = _graph_tables(kv_lens, perm)
        for r, kv in enumerate(kv_lens):
            rows = slice(r * width, (r + 1) * width)
            _assert_masked_reference(
                out[rows],
                q[rows],
                cache,
                idx[int(indptr[r]) : int(indptr[r + 1])],
                kv,
                masks[r],
            )
    # the captured launch reads the mask of every plan: a plan without one is refused, as is another verify width
    with pytest.raises(BatchInvariantUnsupportedError):
        w.plan(*args, q_data_type=dtype)
    with pytest.raises(BatchInvariantUnsupportedError):
        qo2 = torch.tensor([0, 2, 4, 9], **i32)
        w.plan(
            qo2,
            *args[1:],
            q_data_type=dtype,
            custom_mask=torch.ones(
                2 * 8 + 2 * 500 + 5 * 77, dtype=torch.bool, device="cuda"
            ),
        )


def test_custom_mask_on_an_older_frontend_raises(monkeypatch):
    """A cuDNN-FE without the key_mask input ignores the keyword, so the class refuses the mask before building."""
    if torch.cuda.get_device_capability() not in _SM10X:
        pytest.skip("key_mask is served on SM10x")
    monkeypatch.setattr(cudnn_class, "sm100_key_mask", lambda *cc: False)
    d, dtype, q_len, kv_lens = 128, torch.bfloat16, 4, [64, 40]
    cache, perm, q = _graph_pool(d, dtype, q_len * len(kv_lens))
    flat = torch.cat([m.flatten() for m in _causal_masks(q_len, kv_lens)]).cuda()
    with pytest.raises(BatchInvariantUnsupportedError, match="key_mask"):
        _masked_prefill(q, cache, perm, q_len, kv_lens, d, dtype, custom_mask=flat)


def test_fingerprint_names_the_class_the_wrappers_run():
    """fingerprint(device=) follows the wrappers' routing: a device where ``backend="auto"`` runs cuDNN's class names it,
    a stable receipt per head dim, mode, member, dtype and architecture (here every device routes, see ``_cudnn_class``)."""
    from flashinfer.batch_invariant import fingerprint

    op = "BatchDecodeWithPagedKVCacheWrapper"
    fp = fingerprint(op, head_dim=128, device=torch.device("cuda"))
    assert fp.startswith("attn-cudnn-bf16-d128-sm") and fp == fingerprint(
        op, head_dim=128, device=torch.device("cuda")
    )
    for other in (
        dict(head_dim=64),
        dict(head_dim=128, causal=False),
        dict(head_dim=128, sinks=True),
        dict(head_dim=128, lse_base="ln"),
        dict(head_dim=128, dtype=torch.float16),
    ):
        assert fingerprint(op, device=torch.device("cuda"), **other) != fp, other
    # the three wrappers compute one class per mode
    assert (
        fingerprint(
            "BatchPrefillWithPagedKVCacheWrapper",
            head_dim=128,
            causal=True,
            device=torch.device("cuda"),
        )
        == fp
    )
    # an fp8 KV cache names its own member (D64 / D128); the scales are inputs
    if torch.cuda.get_device_capability() in _FP8_KV:
        e4m3 = fingerprint(
            op, head_dim=128, device=torch.device("cuda"), kv_dtype=torch.float8_e4m3fn
        )
        e5m2 = fingerprint(
            op, head_dim=128, device=torch.device("cuda"), kv_dtype="e5m2"
        )
        assert (
            e4m3.startswith("attn-cudnn-bf16-d128-kv-e4m3-sm")
            and len({fp, e4m3, e5m2}) == 3
        )
        assert (
            fingerprint(
                op, head_dim=128, device=torch.device("cuda"), kv_dtype=torch.bfloat16
            )
            == fp
        )
    if not cudnn_class.sm100_fp8_kv_d256(torch.cuda.get_device_capability()):
        with pytest.raises(BatchInvariantUnsupportedError):
            fingerprint(
                op,
                head_dim=256,
                device=torch.device("cuda"),
                kv_dtype=torch.float8_e4m3fn,
            )
    # with the device: the class backend="auto" runs there; without it, FlashInfer's class
    here = fingerprint(op, head_dim=128, device=torch.device("cuda"))
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", batch_invariant=True
    )
    runs_cudnn = isinstance(
        w._batch_invariant, cudnn_class.CudnnBatchInvariantAttention
    )
    assert (here == fp) == runs_cudnn
    assert not fingerprint(op, head_dim=128).startswith("attn-cudnn-")


@pytest.mark.parametrize("cc", _HALF_ONLY)
def test_half_only_members(cc, monkeypatch):
    """SM120 / SM121 (cuDNN-FE #3337) run cuDNN's class at fp16 / bf16 D64 / D128 under their own receipts, and refuse what
    their rows lack (D256, low-bit KV, a custom mask) and an FE without the row;
    checked on any device by naming the architecture. The member's own plans run only with an FE carrying the row."""
    sm = f"SM{cc[0]}{cc[1]}"
    monkeypatch.setattr(cudnn_class, "compute_capability", lambda device: cc)
    fp = cudnn_class.fingerprint(128, device=torch.device("cuda"))
    assert f"-{sm.lower()}-" in fp and fp != cudnn_class.fingerprint(
        64, device=torch.device("cuda")
    )
    fp8 = cc in _FP8_KV
    refused = [
        dict(head_dim=256),
        dict(head_dim=128, kv_dtype=torch.uint8),
        dict(head_dim=128, kv_dtype="e4m3th"),
        dict(head_dim=128, custom_mask=True),
    ]
    if fp8:
        assert "-kv-e4m3-" in cudnn_class.fingerprint(
            128, kv_dtype=torch.float8_e4m3fn, device=torch.device("cuda")
        )
    else:
        refused.append(dict(head_dim=128, kv_dtype=torch.float8_e4m3fn))
    for kw in refused:
        with pytest.raises(BatchInvariantUnsupportedError):
            cudnn_class.fingerprint(device=torch.device("cuda"), **kw)
    row = cudnn_class._bi_capabilities(cc)
    if row is None:
        with pytest.raises(BatchInvariantUnsupportedError, match=sm):
            cudnn_class.CudnnBatchInvariantAttention(
                _ws(), "NHD", "decode", "auto", None
            )
        return
    assert not getattr(row, "nvfp4_kv_d_shapes", None) and not getattr(
        row, "key_mask", False
    )
    assert "token_head" not in getattr(row, "kv_descales", ())
    assert fp8 or not row.mixed_fp8_kv_d_shapes
    w = cudnn_class.CudnnBatchInvariantAttention(_ws(), "NHD", "prefill", "auto", None)
    qo = torch.tensor([0, 4], dtype=torch.int32)
    base = dict(
        qo_indptr=qo,
        kv_indptr=torch.tensor([0, 1], dtype=torch.int32),
        kv_indices=torch.zeros(1, dtype=torch.int32),
        kv_last_page_len=torch.tensor([4], dtype=torch.int32),
        num_qo_heads=H_Q,
        num_kv_heads=H_KV,
        head_dim_vo=None,
        page_size=16,
        causal=True,
        window_left=-1,
        logits_soft_cap=None,
        pos_encoding_mode=None,
        q_data_type=torch.bfloat16,
        o_data_type=None,
        sm_scale=None,
    )
    planned = [
        dict(head_dim_qk=256, kv_data_type=None),
        dict(head_dim_qk=128, kv_data_type=torch.uint8),
        dict(
            head_dim_qk=128,
            kv_data_type=None,
            custom_mask=torch.ones(16, dtype=torch.bool),
        ),
    ]
    if not cudnn_class.sm100_fp8_kv(cc):
        planned.append(dict(head_dim_qk=128, kv_data_type=torch.float8_e4m3fn))
    for kw in planned:
        with pytest.raises(BatchInvariantUnsupportedError):
            w.plan(**base, **kw)
    monkeypatch.setattr(cudnn_class, "_bi_capabilities", lambda cc=(10, 0): None)
    with pytest.raises(BatchInvariantUnsupportedError, match=sm):
        cudnn_class.CudnnBatchInvariantAttention(_ws(), "NHD", "decode", "auto", None)
    assert not cudnn_class.available(torch.device("cuda"))


def test_auto_routes_by_architecture(real_routing):
    """``backend="auto"`` runs cuDNN's class on SM90, SM100, SM103, SM107, SM120 and SM121; the mode takes no other backend,
    so ``backend="cudnn"`` is refused."""
    from flashinfer.batch_invariant import fingerprint

    major, minor = torch.cuda.get_device_capability()
    for make in (
        flashinfer.BatchDecodeWithPagedKVCacheWrapper,
        flashinfer.BatchPrefillWithPagedKVCacheWrapper,
        flashinfer.BatchPrefillWithRaggedKVCacheWrapper,
    ):
        w = make(_ws(), "NHD", batch_invariant=True)
        is_cudnn = isinstance(
            getattr(w._batch_invariant, "delegate", w._batch_invariant),
            cudnn_class.CudnnBatchInvariantAttention,
        )
        assert is_cudnn == _cudnn_routed((major, minor))
        with pytest.raises(BatchInvariantUnsupportedError, match="backend"):
            make(_ws(), "NHD", backend="cudnn", batch_invariant=True)
    here = fingerprint(
        "BatchDecodeWithPagedKVCacheWrapper", head_dim=128, device=torch.device("cuda")
    )
    assert here.startswith("attn-cudnn-") == _cudnn_routed((major, minor))


def _skip_unless_auto_fallback():
    from flashinfer.attention.batch_invariant import wrappers

    if torch.cuda.get_device_capability() not in wrappers.AUTO_CUDNN_ARCHS:
        pytest.skip(
            "backend='auto' selects the class per configuration on SM100 / SM103 / SM107"
        )


@pytest.fixture
def attention_class():
    """``set_attention_class``, restored to the environment's choice afterwards."""
    from flashinfer.batch_invariant import set_attention_class

    yield set_attention_class
    set_attention_class(None)


def test_attention_class_takes_auto_or_flashinfer(attention_class, monkeypatch):
    """``set_attention_class`` and ``FLASHINFER_BI_ATTENTION_CLASS`` take ``"auto"`` or ``"flashinfer"``; the setter
    overrides the variable and ``None`` returns to it."""
    from flashinfer.attention.batch_invariant import wrappers

    with pytest.raises(ValueError, match="attention class"):
        attention_class("cudnn")
    monkeypatch.setenv(wrappers.ATTENTION_CLASS_ENV, "flashinfer")
    assert not wrappers.routes_to_cudnn("auto", "cuda")
    assert attention_class("auto") is None
    assert wrappers.attention_class_mode() == "auto"
    assert attention_class(None) == "auto"
    assert wrappers.attention_class_mode() == "flashinfer"
    monkeypatch.setenv(wrappers.ATTENTION_CLASS_ENV, "auto")
    attention_class("flashinfer")
    assert wrappers.attention_class_mode() == "flashinfer"
    assert not wrappers.routes_to_cudnn("auto", "cuda")
    attention_class(None)
    monkeypatch.setenv(wrappers.ATTENTION_CLASS_ENV, "cudnn")
    with pytest.raises(ValueError, match=wrappers.ATTENTION_CLASS_ENV):
        wrappers.routes_to_cudnn("auto", "cuda")


@pytest.mark.parametrize("klass", ["auto", "flashinfer"])
@pytest.mark.parametrize("graph", [False, True])
def test_auto_mixed_length_masked_prefill(graph, klass, real_routing, attention_class):
    """A custom mask over requests of different query lengths through ``backend="auto"`` as shipped, eager and on a
    ``use_cuda_graph=True`` wrapper: served wherever FlashInfer's class is the delegate (every architecture it serves under
    ``set_attention_class("flashinfer")``) and, eagerly, by cuDNN's class with key_mask over THD queries
    (cuDNN-FE #3413); refused at plan() with the typed error naming the opt-out elsewhere. A served graph wrapper is
    captured once, replanned with other query lengths, KV lengths and mask bits, and its replay has an eager plan's bits."""
    from flashinfer.attention.batch_invariant import wrappers

    attention_class(klass)
    cc = torch.cuda.get_device_capability()
    if klass == "flashinfer" and cc not in wrappers.ATTENTION_ARCHS:
        pytest.skip("FlashInfer's class has no kernel on this architecture")
    d, dtype = 128, torch.bfloat16
    steps = [
        ([300, 5, 130, 40], [1500, 700, 300, 2500], 7),
        ([120, 9, 200, 31], [900, 1300, 256, 2000], 19),
    ]
    rows = max(sum(ql) for ql, _, _ in steps)
    cache, perm, q = _graph_pool(d, dtype, rows)
    i32 = dict(dtype=torch.int32, device="cuda")

    def batch(q_lens, kv_lens, seed):
        qo_host = [0] + torch.tensor(q_lens).cumsum(0).tolist()
        indptr, idx, last = _graph_tables(kv_lens, perm)
        masks = [
            _tree_masks(ql, [kv], seed=seed + r)[0]
            for r, (ql, kv) in enumerate(zip(q_lens, kv_lens, strict=True))
        ]
        flat = torch.cat([m.flatten() for m in masks]).cuda()
        return qo_host, torch.tensor(qo_host, **i32), indptr, idx, last, masks, flat

    batches = [batch(*st) for st in steps]
    B = len(steps[0][0])

    def make(graph_):
        if not graph_:
            return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                _ws(), "NHD", backend="auto", batch_invariant=True
            )
        return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _ws(),
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=torch.zeros(B + 1, **i32),
            paged_kv_indptr_buf=torch.zeros(B + 1, **i32),
            paged_kv_indices_buf=torch.zeros(_GRAPH_POOL, **i32),
            paged_kv_last_page_len_buf=torch.zeros(B, **i32),
            custom_mask_buf=torch.zeros(
                max(b[-1].numel() for b in batches), dtype=torch.uint8, device="cuda"
            ),
            mask_indptr_buf=torch.zeros(B + 1, **i32),
            max_total_num_rows=rows,
            backend="auto",
            batch_invariant=True,
        )

    def plan(w_, b):
        _, qo, indptr, idx, last, _, flat = b
        w_.plan(
            qo,
            indptr,
            idx,
            last,
            H_Q,
            H_KV,
            d,
            _GRAPH_PAGE,
            q_data_type=dtype,
            custom_mask=flat,
        )

    def check_reference(out, b, kv_lens):
        qo_host, _, indptr, idx, _, masks, _ = b
        for r, kv in enumerate(kv_lens):
            rs = slice(qo_host[r], qo_host[r + 1])
            pages = idx[int(indptr[r]) : int(indptr[r + 1])]
            _assert_masked_reference(out[rs], q[rs], cache, pages, kv, masks[r])

    w = make(graph)
    on_fi = cc in wrappers.ATTENTION_ARCHS and (
        klass == "flashinfer" or cc not in wrappers.AUTO_CUDNN_ARCHS
    )
    assert (
        isinstance(
            getattr(w._batch_invariant, "delegate", w._batch_invariant),
            cudnn_class.CudnnBatchInvariantAttention,
        )
        != on_fi
    )
    served = on_fi or (not graph and cudnn_class.sm100_key_mask_thd(cc))
    first = batches[0]
    if not served:
        auto_arch = cc in wrappers.AUTO_CUDNN_ARCHS
        with pytest.raises(
            BatchInvariantUnsupportedError,
            match="set_attention_class" if auto_arch else None,
        ):
            plan(w, first)
            w.run(q[: first[0][-1]], cache)
        return
    if on_fi:
        from flashinfer.batch_invariant import fingerprint

        for name, mode in (
            ("BatchDecodeWithPagedKVCacheWrapper", {}),
            ("BatchPrefillWithPagedKVCacheWrapper", {"custom_mask": True}),
            ("BatchPrefillWithRaggedKVCacheWrapper", {"custom_mask": True}),
        ):
            assert not fingerprint(
                name, head_dim=d, device=torch.device("cuda"), **mode
            ).startswith("attn-cudnn-")
    if not graph:
        plan(w, first)
        check_reference(w.run(q[: first[0][-1]], cache), first, steps[0][1])
        return
    # one capture, a replan with other lengths and mask bits, a replay over a poisoned output: an eager plan's bits
    out = torch.empty(rows, H_Q, d, dtype=dtype, device="cuda")
    plan(w, first)
    graph_ = _capture(lambda: w.run(q, cache, out=out))
    eager = make(False)
    for b, (_, kv_lens, _) in zip(
        batches[::-1] + batches, steps[::-1] + steps, strict=True
    ):
        n = b[0][-1]
        plan(w, b)
        out.fill_(float("nan"))
        graph_.replay()
        torch.cuda.synchronize()
        plan(eager, b)
        ref = eager.run(q[:n], cache)
        assert torch.equal(out[:n].view(torch.int16), ref.view(torch.int16))
        check_reference(out, b, kv_lens)


@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("kind", ["prefill", "ragged"])
def test_auto_windowed_layer_runs_one_class(kind, d, real_routing, monkeypatch):
    """SM10x under ``backend="auto"``: every plan of a windowed layer -- prefill (paged or ragged), chunked
    prefill, decode, multi-token decode and a masked verify plan -- runs one class with one set of bits per token: cuDNN's
    at head_dim 128 (a custom mask with the window is its key_mask ANDed with a bottom-right band), FlashInfer's at 256
    (under its receipt, until cuDNN's class serves a window with a mask there). A layer without a window runs cuDNN's."""
    from flashinfer.attention.batch_invariant import wrappers
    from flashinfer.batch_invariant import fingerprint

    _skip_unless_auto_fallback()
    on_fi = d == 256
    if not on_fi and not cudnn_class.sm100_key_mask(torch.cuda.get_device_capability()):
        pytest.skip("cuDNN-FE's key_mask on SM10x")
    dtype, window = torch.bfloat16, 300
    reqs = _problem(d, dtype)
    tail = lambda k: [(r, n - k, n) for r, n in enumerate(LENGTHS)]  # noqa: E731
    reference = _run(kind, reqs, _full(LENGTHS), d, dtype, window=window)
    phases = {
        "chunked prefill": _run(
            "prefill",
            reqs,
            [(r, n // 2, n) for r, n in enumerate(LENGTHS)],
            d,
            dtype,
            window=window,
        ),
        "decode": _run("decode", reqs, tail(1), d, dtype, window=window),
        "decode reversed page 8": _run(
            "decode", reqs, tail(1)[::-1], d, dtype, page=8, window=window
        ),
        "multi-token decode": _run(
            "decode", reqs, tail(3), d, dtype, page=32, window=window
        ),
    }
    for label, rows in phases.items():
        _assert_same(reference, rows, label)
    for r, t in [(0, 0), (0, 299), (0, 300), (0, 1099), (1, 516), (3, 2)]:
        o_ref, _ = _reference(reqs, d, r, t, window=window)
        torch.testing.assert_close(
            reference[(r, t)][0].float(), o_ref, atol=2e-2, rtol=2e-2
        )
    want = (
        wrappers.BatchInvariantAttention
        if on_fi
        else cudnn_class.CudnnBatchInvariantAttention
    )
    unwindowed = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    _, indptr, indices, last = _paged(reqs, tail(1), 16, "NHD", d, dtype)
    unwindowed.plan(indptr, indices, last, H_Q, H_KV, d, 16, q_data_type=dtype)
    assert isinstance(
        unwindowed._batch_invariant.delegate, cudnn_class.CudnnBatchInvariantAttention
    )
    for op in (
        "BatchDecodeWithPagedKVCacheWrapper",
        "BatchPrefillWithPagedKVCacheWrapper",
    ):
        dims = dict(head_dim=d, causal=True, device=torch.device("cuda"))
        assert (
            fingerprint(op, window_left=window, **dims).startswith("attn-cudnn-")
            != on_fi
        )
        assert fingerprint(op, **dims).startswith("attn-cudnn-")
    # a masked verify plan of the windowed layer: the layer's class, and a causal-pattern mask keeps the decode bits
    q_len, kv_lens = 3, [n for n in LENGTHS if n >= 3]
    segs = [(r, n - q_len, n) for r, n in enumerate(kv_lens)]
    flat = torch.cat([m.flatten() for m in _causal_masks(q_len, kv_lens)]).cuda()
    pools, indptr, indices, last = _paged(reqs, segs, 16, "NHD", d, dtype)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    qo = torch.arange(len(kv_lens) + 1, dtype=torch.int32, device="cuda") * q_len
    w.plan(
        qo,
        indptr,
        indices,
        last,
        H_Q,
        H_KV,
        d,
        16,
        q_data_type=dtype,
        custom_mask=flat,
        window_left=window,
    )
    assert isinstance(w._batch_invariant.delegate, want)
    q = torch.cat([reqs[r][0][lo:kv] for r, lo, kv in segs])
    out, lse = w.run(q, pools, return_lse=True)
    _assert_same(reference, _rows(segs, out, lse), "masked verify")
    if on_fi:
        monkeypatch.setattr(wrappers, "AUTO_CUDNN_ARCHS", ())
        _assert_same(
            reference,
            _run(kind, reqs, _full(LENGTHS), d, dtype, window=window),
            "FlashInfer's class",
        )


def test_custom_mask_with_window_matches_reference():
    """cuDNN's class: tree masks (speculative verify) with a sliding window match an fp32 reference of the mask ANDed with
    the window (a row at KV position i sees keys from i - window_left), and keep their bits alone and from the packed mask."""
    if (
        torch.cuda.get_device_capability() not in _SM10X
        or not cudnn_class.sm100_key_mask()
    ):
        pytest.skip("cuDNN-FE's key_mask on SM10x")
    d, dtype, q_len, kv_lens, window = 128, torch.bfloat16, 6, [700, 33, 4096, 129], 100
    cache, perm, q = _graph_pool(d, dtype, q_len * len(kv_lens))
    masks = _tree_masks(q_len, kv_lens, seed=9)
    flat = torch.cat([m.flatten() for m in masks]).cuda()
    o, lse = _masked_prefill(
        q, cache, perm, q_len, kv_lens, d, dtype, custom_mask=flat, window_left=window
    )
    o_p, lse_p = _masked_prefill(
        q,
        cache,
        perm,
        q_len,
        kv_lens,
        d,
        dtype,
        packed_custom_mask=_pack_little(masks),
        window_left=window,
    )
    assert torch.equal(o_p.view(torch.int16), o.view(torch.int16))
    assert torch.equal(lse_p.view(torch.int32), lse.view(torch.int32))
    indptr, idx, _ = _graph_tables(kv_lens, perm)
    for r, kv in enumerate(kv_lens):
        rows = slice(r * q_len, (r + 1) * q_len)
        pos = torch.arange(kv - q_len, kv)[:, None]
        banded = masks[r] & (torch.arange(kv)[None, :] >= pos - window)
        pages = idx[int(indptr[r]) : int(indptr[r + 1])]
        _assert_masked_reference(o[rows], q[rows], cache, pages, kv, banded)
        o1, lse1 = _masked_prefill(
            q[rows].contiguous(),
            cache,
            perm[int(indptr[r]) :],
            q_len,
            [kv],
            d,
            dtype,
            custom_mask=masks[r].flatten().cuda(),
            window_left=window,
        )
        assert torch.equal(o1.view(torch.int16), o[rows].view(torch.int16)), r
        assert torch.equal(lse1.view(torch.int32), lse[rows].view(torch.int32)), r


@pytest.mark.parametrize("fmt", ["nvfp4", "e4m3th", "e5m2th"])
def test_auto_d256_low_bit_kv_plans_on_flashinfer_class(fmt, real_routing, monkeypatch):
    """SM10x: a layer with an NVFP4 or per-(token, KV head) fp8 KV cache at head_dim 256 runs FlashInfer's class
    in every plan under ``backend="auto"``: prefill, chunked prefill and decode (single, multi-token, reordered and alone)
    give the same bits, those of FlashInfer's class, under its receipt."""
    from flashinfer.attention.batch_invariant import wrappers
    from flashinfer.batch_invariant import fingerprint

    _skip_unless_auto_fallback()
    d, dtype = 256, torch.bfloat16
    if fmt == "nvfp4":
        reqs, _ = _nvfp4_problem(d, dtype)
        sc = dict(k_scale=0.75, v_scale=1.25)
        kv = dict(kv_dtype=torch.uint8)
    else:
        kv_dtype = torch.float8_e4m3fn if fmt == "e4m3th" else torch.float8_e5m2
        reqs, _ = _th_problem(d, dtype, kv_dtype)
        sc = {}
        kv = dict(kv_dtype=kv_dtype, use_token_head_sf=True)
    full = _full(LENGTHS)
    reference = _run("prefill", reqs, full, d, dtype, **sc)
    for label, rows in _low_bit_phases(reqs, d, dtype, **sc).items():
        _assert_same(reference, rows, label)
    for op in (
        "BatchDecodeWithPagedKVCacheWrapper",
        "BatchPrefillWithPagedKVCacheWrapper",
    ):
        receipt = fingerprint(
            op, head_dim=d, causal=True, device=torch.device("cuda"), **kv
        )
        assert not receipt.startswith("attn-cudnn-"), (op, receipt)
    monkeypatch.setattr(wrappers, "AUTO_CUDNN_ARCHS", ())
    _assert_same(
        reference, _run("prefill", reqs, full, d, dtype, **sc), "FlashInfer's class"
    )


@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_auto_d256_per_tensor_fp8_kv_plans_on_cudnn_class(
    kv_dtype, real_routing, monkeypatch
):
    """SM10x with a cuDNN-FE whose D256 row takes fp8 K / V: a layer with a per-tensor fp8 KV cache at head_dim 256
    runs cuDNN's class in every plan under ``backend="auto"``: prefill, chunked prefill and decode (single, multi-token,
    reordered and alone) give the same bits, those of cuDNN's class forced, under its receipt."""
    from flashinfer.attention.batch_invariant import wrappers
    from flashinfer.batch_invariant import fingerprint

    _skip_unless_auto_fallback()
    if not cudnn_class.sm100_fp8_kv_d256(torch.cuda.get_device_capability()):
        pytest.skip("this cuDNN-FE's D256 batch-invariant row takes no fp8 K / V")
    d, dtype = 256, torch.bfloat16
    reqs = _problem(d, dtype, kv_dtype=kv_dtype)
    sc = dict(k_scale=0.75, v_scale=1.25)
    full = _full(LENGTHS)
    reference = _run("prefill", reqs, full, d, dtype, **sc)
    for label, rows in _low_bit_phases(reqs, d, dtype, **sc).items():
        _assert_same(reference, rows, label)
    for op in (
        "BatchDecodeWithPagedKVCacheWrapper",
        "BatchPrefillWithPagedKVCacheWrapper",
    ):
        receipt = fingerprint(
            op,
            head_dim=d,
            causal=True,
            device=torch.device("cuda"),
            kv_dtype=kv_dtype,
            page_size=16,
        )
        assert receipt.startswith("attn-cudnn-"), (op, receipt)
    monkeypatch.setattr(wrappers, "ATTENTION_ARCHS", ())
    _assert_same(
        reference, _run("prefill", reqs, full, d, dtype, **sc), "cuDNN's class"
    )


@pytest.mark.parametrize("page", [1, 2, 4, 8, 16])
def test_auto_d256_per_tensor_fp8_kv_class_follows_page_size(
    page, real_routing, monkeypatch
):
    """SM10x: a per-tensor fp8 layer at head_dim 256 whose paged cache has pages of fewer than 8 tokens, which
    cuDNN's D256 row does not plan, runs FlashInfer's class in every plan under ``backend="auto"``; with 8 or more it runs
    cuDNN's. At one page size, ragged prefill (given the layer's ``kv_page_size``), paged prefill, chunked prefill, decode
    and multi-token decode give one set of output and LSE bits, those of the expected class forced, under its receipt. The
    page size is required: a ragged plan without ``kv_page_size`` and ``fingerprint()`` without ``page_size`` raise."""
    from flashinfer.attention.batch_invariant import wrappers
    from flashinfer.batch_invariant import fingerprint

    _skip_unless_auto_fallback()
    if not cudnn_class.sm100_fp8_kv_d256(torch.cuda.get_device_capability()):
        pytest.skip("this cuDNN-FE's D256 batch-invariant row takes no fp8 K / V")
    d, dtype, kv_dtype = 256, torch.bfloat16, torch.float8_e4m3fn
    on_cudnn = page >= 8
    reqs = _problem(d, dtype, kv_dtype=kv_dtype)
    kw = dict(page=page, k_scale=0.75, v_scale=1.25)
    full = _full(LENGTHS)
    tail = lambda k: [(r, n - k, n) for r, n in enumerate(LENGTHS)]  # noqa: E731
    reference = _run("prefill", reqs, full, d, dtype, **kw)
    sc = dict(k_scale=0.75, v_scale=1.25)
    phases = {
        "ragged prefill": _run("ragged", reqs, full, d, dtype, kv_page_size=page, **sc),
        "chunked prefill": _run(
            "prefill",
            reqs,
            [(r, n // 2, n) for r, n in enumerate(LENGTHS)],
            d,
            dtype,
            **kw,
        ),
        "decode": _run("decode", reqs, tail(1), d, dtype, **kw),
        "decode batch reversed": _run("decode", reqs, tail(1)[::-1], d, dtype, **kw),
        "multi-token decode": _run("decode", reqs, tail(3), d, dtype, **kw),
    }
    for label, rows in phases.items():
        _assert_same(reference, rows, label)
    for op in (
        "BatchDecodeWithPagedKVCacheWrapper",
        "BatchPrefillWithPagedKVCacheWrapper",
        "BatchPrefillWithRaggedKVCacheWrapper",
    ):
        receipt = fingerprint(
            op,
            head_dim=d,
            causal=True,
            device=torch.device("cuda"),
            kv_dtype=kv_dtype,
            page_size=page,
        )
        assert receipt.startswith("attn-cudnn-") == on_cudnn, (op, page, receipt)
    with pytest.raises(ValueError, match="kv_page_size"):
        _run("ragged", reqs, full, d, dtype, **sc)
    for op in (
        "BatchDecodeWithPagedKVCacheWrapper",
        "BatchPrefillWithRaggedKVCacheWrapper",
    ):
        with pytest.raises(ValueError, match="page_size"):
            fingerprint(
                op,
                head_dim=d,
                causal=True,
                device=torch.device("cuda"),
                kv_dtype=kv_dtype,
            )
    if on_cudnn:
        monkeypatch.setattr(wrappers, "ATTENTION_ARCHS", ())
    else:
        monkeypatch.setattr(wrappers, "AUTO_CUDNN_ARCHS", ())
    _assert_same(
        reference,
        _run("prefill", reqs, full, d, dtype, **kw),
        "cuDNN's class" if on_cudnn else "FlashInfer's class",
    )


@pytest.mark.parametrize("page", [256, 512])
def test_auto_d256_per_tensor_fp8_kv_workspace_size_beyond_flashinfer_pages(
    page, real_routing
):
    """SM10x: a per-tensor fp8 layer at head_dim 256 with pages larger than FlashInfer's class plans (cuDNN's class plans
    them) is sized by ``workspace_size()`` of the paged prefill and decode wrappers under ``backend="auto"``, and plans on
    a buffer of that size."""
    _skip_unless_auto_fallback()
    if not cudnn_class.sm100_fp8_kv_d256(torch.cuda.get_device_capability()):
        pytest.skip("this cuDNN-FE's D256 batch-invariant row takes no fp8 K / V")
    d, dtype, kv_dtype = 256, torch.bfloat16, torch.float8_e4m3fn
    i32 = dict(dtype=torch.int32, device="cuda")
    kv_lens = torch.tensor([300, 700], **i32)
    pages = -(-kv_lens // page)
    kv_indptr = torch.cat([torch.zeros(1, **i32), pages.cumsum(0, dtype=torch.int32)])
    indices = torch.arange(int(kv_indptr[-1]), **i32)
    last = kv_lens - (pages - 1) * page
    qo_indptr = torch.tensor([0, 5, 12], **i32)
    heads = (H_Q, H_KV, d, page)
    for kind in ("prefill", "decode"):
        if kind == "prefill":
            w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                _ws(), "NHD", backend="auto", batch_invariant=True
            )
            args = (qo_indptr, kv_indptr, indices, last, *heads)
            kw = dict(causal=True, q_data_type=dtype, kv_data_type=kv_dtype)
        else:
            w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                _ws(), "NHD", backend="auto", batch_invariant=True
            )
            args = (kv_indptr, indices, last, *heads)
            kw = dict(q_data_type=dtype, kv_data_type=kv_dtype)
        float_bytes, _ = w.workspace_size(*args, **kw)
        w.reset_workspace_buffer(
            torch.empty(max(float_bytes, 1), dtype=torch.uint8, device="cuda"),
            torch.empty(8 << 20, dtype=torch.uint8, device="cuda"),
        )
        w.plan(*args, **kw)


def test_ragged_hnd_matches_nhd():
    """The ragged wrapper with head-major K / V (``kv_layout="HND"``) stores the bits of the token-major layout."""
    d, dtype = 128, torch.bfloat16
    reqs = _problem(d, dtype)
    full = _full(LENGTHS)
    _assert_same(
        _run("ragged", reqs, full, d, dtype),
        _run("ragged", reqs, full, d, dtype, layout="HND"),
        "ragged HND",
    )


def test_all_empty_decode_batch():
    """A decode batch whose requests have no keys (``indptr=[0, 0]``, no page indices) runs: zero output, LSE -inf."""
    d, dtype = 128, torch.bfloat16
    cache, perm, q = _graph_pool(d, dtype, 2)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    i32 = dict(dtype=torch.int32, device="cuda")
    w.plan(
        torch.zeros(3, **i32),
        torch.zeros(0, **i32),
        torch.zeros(2, **i32),
        H_Q,
        H_KV,
        d,
        _GRAPH_PAGE,
        q_data_type=dtype,
    )
    out, lse = w.run(q, cache, return_lse=True)
    torch.cuda.synchronize()
    assert bool((out == 0).all()) and bool(torch.isneginf(lse).all())


@pytest.mark.parametrize("kv_dtype", [torch.uint8, "float8_e4m3fn"])
def test_low_bit_workspace_sizing_names_a_half_query(kv_dtype):
    """The wrappers' workspace query over a low-bit cache (an NVFP4 uint8 cache, an fp8 dtype string) sizes with a half
    query: it accepts what plan() accepts."""
    cc = torch.cuda.get_device_capability()
    if cc not in _LOW_BIT or not cudnn_class.sm100_nvfp4_kv(cc):
        pytest.skip("cuDNN's class takes NVFP4 and fp8 KV caches here")
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    size, _ = w.workspace_size(
        torch.tensor([0, 4], **i32),
        torch.tensor([0, 1], **i32),
        torch.tensor([0], **i32),
        torch.tensor([4], **i32),
        H_Q,
        H_KV,
        128,
        16,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=kv_dtype,
    )
    assert size == 0


def _graph_masked_prefill(B, width, d, dtype):
    i32 = dict(dtype=torch.int32, device="cuda")
    return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indices_buf=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buf=torch.zeros(B, **i32),
        custom_mask_buf=torch.zeros(B * width * 4096, dtype=torch.uint8, device="cuda"),
        mask_indptr_buf=torch.zeros(B + 1, **i32),
        backend="auto",
        batch_invariant=True,
    )


def test_auto_refused_graph_masked_replan_keeps_the_captured_plan(real_routing):
    """Under the shipped ``auto`` routing, a masked replan of a captured prefill that is refused (a short mask) over a new
    page table leaves the captured page table and mask as the last plan left them: the next replay has that plan's
    bits, and a correct replan then takes effect."""
    if (
        torch.cuda.get_device_capability() not in _SM10X
        or not cudnn_class.sm100_key_mask()
    ):
        pytest.skip("cuDNN-FE's key_mask on SM10x")
    d, dtype, width, kv_lens = 128, torch.bfloat16, 4, [300]
    cache, perm, q = _graph_pool(d, dtype, width)
    w = _graph_masked_prefill(1, width, d, dtype)
    qo = torch.tensor([0, width], dtype=torch.int32, device="cuda")
    masks = _tree_masks(width, kv_lens, seed=1)
    flat = torch.cat([m.flatten() for m in masks]).cuda()
    w.plan(
        qo,
        *_graph_tables(kv_lens, perm),
        H_Q,
        H_KV,
        d,
        _GRAPH_PAGE,
        q_data_type=dtype,
        custom_mask=flat,
    )
    out = torch.empty_like(q)
    graph = _capture(lambda: w.run(q, cache, out=out))
    graph.replay()
    torch.cuda.synchronize()
    good = out.clone()
    moved = perm.roll(7)
    with pytest.raises(BatchInvariantUnsupportedError):
        w.plan(
            qo,
            *_graph_tables(kv_lens, moved),
            H_Q,
            H_KV,
            d,
            _GRAPH_PAGE,
            q_data_type=dtype,
            custom_mask=flat[:-1],
        )
    out.fill_(3.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), good.view(torch.int16))
    w.plan(
        qo,
        *_graph_tables(kv_lens, moved),
        H_Q,
        H_KV,
        d,
        _GRAPH_PAGE,
        q_data_type=dtype,
        custom_mask=flat,
    )
    graph.replay()
    torch.cuda.synchronize()
    ref, _ = _masked_prefill(
        q, cache, moved, width, kv_lens, d, dtype, custom_mask=flat
    )
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def test_auto_refused_plan_keeps_the_last_good_plan(real_routing, monkeypatch):
    """SM10x under ``auto``: a plan refused on FlashInfer's class after a plan on cuDNN's leaves cuDNN's plan
    active; the next run has that plan's bits."""
    from flashinfer.attention.batch_invariant import wrappers

    _skip_unless_auto_fallback()
    d, dtype = 128, torch.bfloat16
    reqs = _problem(d, dtype)
    segments = _full(LENGTHS)
    ref = _run("prefill", reqs, segments, d, dtype)
    pools, indptr, indices, last = _paged(reqs, segments, 16, "NHD", d, dtype)
    q = torch.cat([reqs[r][0][lo:kv] for r, lo, kv in segments])
    qo = torch.tensor(
        [0] + list(torch.tensor([kv - lo for _, lo, kv in segments]).cumsum(0)),
        dtype=torch.int32,
        device="cuda",
    )
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    w.plan(qo, indptr, indices, last, H_Q, H_KV, d, 16, causal=True, q_data_type=dtype)

    def refused(self, **kw):
        raise BatchInvariantUnsupportedError("refused (injected)")

    monkeypatch.setattr(wrappers.BatchInvariantAttention, "plan", refused)
    with pytest.raises(BatchInvariantUnsupportedError, match="injected"):
        w.plan(
            qo,
            indptr,
            indices,
            last,
            H_Q,
            H_KV,
            256,
            16,
            causal=True,
            q_data_type=dtype,
            kv_data_type=torch.uint8,
        )
    assert isinstance(
        w._batch_invariant.delegate, cudnn_class.CudnnBatchInvariantAttention
    )
    out, lse = w.run(q, pools, return_lse=True)
    _assert_same(ref, _rows(segments, out, lse), "after a refused plan")


def test_auto_fast_decode_replan_keeps_the_d256_token_head_class(real_routing):
    """SM10x under ``auto``: fast_decode_plan after a D256 per-(token, KV head) fp8 plan keeps the planned scale
    mode and FlashInfer's class (it names no scale mode); its bits are an eager plan's with ``use_token_head_sf=True``."""
    from flashinfer.attention.batch_invariant import wrappers

    _skip_unless_auto_fallback()
    d, dtype, kv_dtype = 256, torch.bfloat16, torch.float8_e4m3fn
    reqs, _ = _th_problem(d, dtype, kv_dtype)
    tail = [(r, n - 1, n) for r, n in enumerate(LENGTHS)]
    ref = _run("decode", reqs, tail, d, dtype)
    pools, indptr, indices, last = _paged(reqs, tail, 16, "NHD", d, dtype, (1, 2, 3, 4))
    q = torch.cat([reqs[r][0][lo:kv] for r, lo, kv in tail])
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    opts = dict(data_type=kv_dtype, q_data_type=dtype)
    args = (indptr, indices, last, H_Q, H_KV, d, 16)
    w.plan(*args, **opts, use_token_head_sf=True)
    flashinfer.decode.fast_decode_plan(
        w,
        *args,
        fixed_split_size=-1,
        disable_split_kv=False,
        global_override_indptr_cpu=indptr.cpu(),
        **opts,
    )
    assert isinstance(w._batch_invariant.delegate, wrappers.BatchInvariantAttention)
    out, lse = w.run(q, pools[:2], return_lse=True, kv_cache_sf=pools[2:])
    _assert_same(ref, _rows(tail, out, lse), "fast replan")


@pytest.mark.parametrize("bad", ["rank2_indices", "rank2_host_indptr"])
def test_malformed_page_table_replan_keeps_the_captured_plan(bad, real_routing):
    """A replan of a captured decode wrapper with malformed page-table metadata (rank-2 kv_indices, a rank-2 host
    kv_indptr override) over a new batch is refused before anything the captured launch reads is written: the next
    replay has the last good plan's bits."""
    d, dtype, B = 128, torch.bfloat16, 3
    cache, perm, q = _graph_pool(d, dtype, B)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros(B + 1, **i32),
        paged_kv_indices_buffer=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buffer=torch.zeros(B, **i32),
        backend="auto",
        batch_invariant=True,
    )
    w.plan(
        *_graph_tables([300, 40, 129], perm),
        H_Q,
        H_KV,
        d,
        _GRAPH_PAGE,
        q_data_type=dtype,
    )
    out = torch.empty_like(q)
    graph = _capture(lambda: w.run(q, cache, out=out))
    graph.replay()
    torch.cuda.synchronize()
    good = out.clone()
    indptr, idx, last = _graph_tables([3000, 1500, 700], perm.roll(5))
    with pytest.raises((BatchInvariantUnsupportedError, ValueError, RuntimeError)):
        if bad == "rank2_indices":
            w.plan(
                indptr,
                idx.view(-1, 1),
                last,
                H_Q,
                H_KV,
                d,
                _GRAPH_PAGE,
                q_data_type=dtype,
            )
        else:
            flashinfer.decode.fast_decode_plan(
                w,
                indptr,
                idx,
                last,
                H_Q,
                H_KV,
                d,
                _GRAPH_PAGE,
                q_data_type=dtype,
                global_override_indptr_cpu=indptr.cpu().view(-1, 1),
            )
    out.fill_(3.0)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), good.view(torch.int16))


def test_negative_ragged_kv_offset_is_refused():
    """A ragged kv_indptr with a negative offset (whose spans are non-negative) is refused at plan()."""
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    with pytest.raises(BatchInvariantUnsupportedError, match="negative"):
        w.plan(
            torch.tensor([0, 2], **i32),
            torch.tensor([-1, 1], **i32),
            num_qo_heads=H_Q,
            num_kv_heads=H_KV,
            head_dim_qk=128,
            causal=True,
            q_data_type=torch.bfloat16,
        )


def test_auto_fast_replan_refuses_a_class_switch(real_routing):
    """SM10x under ``auto``: a fast replan (fast_decode_plan) that would move a D256 layer to the other class (a
    window where the last plan had none) is refused instead of running the last plan's class."""
    _skip_unless_auto_fallback()
    d, dtype = 256, torch.bfloat16
    cache, perm, q = _graph_pool(d, dtype, 3)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    args = (*_graph_tables([300, 40, 129], perm), H_Q, H_KV, d, _GRAPH_PAGE)
    w.plan(*args, q_data_type=dtype)
    assert isinstance(
        w._batch_invariant.delegate, cudnn_class.CudnnBatchInvariantAttention
    )
    with pytest.raises(BatchInvariantUnsupportedError, match="fast replan"):
        flashinfer.decode.fast_decode_plan(w, *args, window_left=300, q_data_type=dtype)
    assert isinstance(
        w._batch_invariant.delegate, cudnn_class.CudnnBatchInvariantAttention
    )


@pytest.mark.parametrize("where", ["host", "device"])
def test_auto_fast_graph_replan_page_one_key_counts(where, real_routing, monkeypatch):
    """A fast replan (fast_decode_plan) of a captured page-size-1 decode wrapper under the shipped ``auto`` routing counts
    keys as FlashInfer's class does: last-page lengths on the device are not read at page size 1 and a request's key count
    is its page count (one page with last-page length 0 is one key); on the host they are read (that page is no key).
    Each replay has the bits of an eager wrapper on those key counts."""
    monkeypatch.setattr(sys.modules[__name__], "_GRAPH_PAGE", 1)
    d, dtype, B = 128, torch.bfloat16, 4
    cache, perm, q = _graph_pool(d, dtype, B)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros(B + 1, **i32),
        paged_kv_indices_buffer=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buffer=torch.zeros(B, **i32),
        backend="auto",
        batch_invariant=True,
    )
    opts = dict(q_data_type=dtype, kv_data_type=dtype)
    try:
        w.plan(*_graph_tables([300, 40, 129, 64], perm), H_Q, H_KV, d, 1, **opts)
    except BatchInvariantUnsupportedError as e:
        pytest.skip(f"cuDNN's class does not serve decode at page 1 here: {e}")
    out = torch.empty_like(q)
    lse = torch.empty(B, H_Q, dtype=torch.float32, device="cuda")
    graph = _capture(lambda: w.run(q, cache, out=out, lse=lse, return_lse=True))
    indptr, idx, last = _graph_tables([300, 1, 129, 40], perm)
    last = last.clone()
    last[1] = 0  # one page whose last-page length says no key
    if where == "host":
        last = last.cpu()
    flashinfer.decode.fast_decode_plan(
        w,
        indptr,
        idx,
        last,
        H_Q,
        H_KV,
        d,
        1,
        global_override_indptr_cpu=indptr.cpu(),
        **opts,
    )
    out.fill_(3.0)
    graph.replay()
    torch.cuda.synchronize()
    # the reference keeps the replay's indptr / indices (repacking would shift later requests' pages); a device length
    # is ignored at page 1, so its control counts request 1's page
    ref_last = last.clone()
    if where == "device":
        ref_last[1] = 1
    eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    eager.plan(indptr, idx, ref_last, H_Q, H_KV, d, 1, **opts)
    ref_out, ref_lse = eager.run(q, cache, return_lse=True)
    assert torch.equal(out.view(torch.int16), ref_out.view(torch.int16))
    assert torch.equal(lse.view(torch.int32), ref_lse.view(torch.int32))


def test_cuda_graph_prefill_refuses_rows_past_its_runs():
    """use_cuda_graph=True paged prefill: after a run() over 32 rows (the capture's q / out), a plan of 64 rows within the
    wrapper's row capacity is refused before the captured tables change; a plan within the run's rows is accepted."""
    d, dtype, B, cap = 128, torch.bfloat16, 2, 64
    cache, perm, q = _graph_pool(d, dtype, cap)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indices_buf=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buf=torch.zeros(B, **i32),
        max_total_num_rows=cap,
        backend="auto",
        batch_invariant=True,
    )
    opts = dict(causal=True, q_data_type=dtype, kv_data_type=dtype)
    kv_tables = _graph_tables([300, 129], perm)
    w.plan(
        torch.tensor([0, 16, 32], **i32), *kv_tables, H_Q, H_KV, d, _GRAPH_PAGE, **opts
    )
    w.run(q[:32].contiguous(), cache)
    with pytest.raises(BatchInvariantUnsupportedError, match="rows"):
        w.plan(
            torch.tensor([0, 32, 64], **i32),
            *kv_tables,
            H_Q,
            H_KV,
            d,
            _GRAPH_PAGE,
            **opts,
        )
    w.plan(
        torch.tensor([0, 8, 24], **i32), *kv_tables, H_Q, H_KV, d, _GRAPH_PAGE, **opts
    )


def test_cuda_graph_prefill_rejected_run_keeps_its_row_limit():
    """use_cuda_graph=True paged prefill: a run() refused for its Q dtype does not lower the rows later plans may use; after
    a full-capacity run, a plan over the whole capacity is accepted."""
    d, dtype, B, cap = 128, torch.bfloat16, 2, 64
    cache, perm, q = _graph_pool(d, dtype, cap)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indptr_buf=torch.zeros(B + 1, **i32),
        paged_kv_indices_buf=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buf=torch.zeros(B, **i32),
        max_total_num_rows=cap,
        backend="auto",
        batch_invariant=True,
    )
    opts = dict(causal=True, q_data_type=dtype, kv_data_type=dtype)
    kv_tables = _graph_tables([300, 129], perm)
    w.plan(
        torch.tensor([0, 16, 32], **i32), *kv_tables, H_Q, H_KV, d, _GRAPH_PAGE, **opts
    )
    with pytest.raises(BatchInvariantUnsupportedError):
        w.run(q[:32].to(torch.float16), cache)
    w.run(q[:cap].contiguous(), cache)
    w.plan(
        torch.tensor([0, 32, 64], **i32), *kv_tables, H_Q, H_KV, d, _GRAPH_PAGE, **opts
    )


def test_token_head_scales_aliasing_the_workspace_raise():
    """Split-KV decode stores its partials in the workspace while CTAs read the scales: a ``kv_cache_sf`` that shares
    bytes with the workspace is refused before the launch, and the scales are left as they were."""
    _skip_unless_low_bit(cudnn_class.sm100_token_head_kv, "per-(token, KV head) scales")
    d, dtype, kv_dtype, page, pages = 128, torch.bfloat16, torch.float8_e4m3fn, 64, 128
    i32 = dict(dtype=torch.int32, device="cuda")
    k = torch.randn(pages, page, H_KV, d, device="cuda").to(kv_dtype)
    v = torch.randn(pages, page, H_KV, d, device="cuda").to(kv_dtype)
    ws = _ws()
    k_sf = ws[: pages * page * H_KV * 4].view(torch.float32).view(pages, page, H_KV)
    k_sf.fill_(1.0)
    v_sf = torch.ones(pages, page, H_KV, device="cuda")
    q = torch.randn(1, H_Q, d, dtype=dtype, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws, "NHD", backend="auto", batch_invariant=True
    )
    w.plan(
        torch.tensor([0, pages], **i32),
        torch.arange(pages, **i32),
        torch.tensor([page], **i32),
        H_Q,
        H_KV,
        d,
        page,
        data_type=kv_dtype,
        q_data_type=dtype,
        use_token_head_sf=True,
    )
    with pytest.raises(BatchInvariantUnsupportedError, match="workspace"):
        w.run(q, (k, v), kv_cache_sf=(k_sf, v_sf))
    torch.cuda.synchronize()
    assert bool((k_sf == 1.0).all())


def test_cuda_graph_decode_replans_outside_inference_mode():
    """A use_cuda_graph=True decode wrapper built, planned and captured under ``torch.inference_mode()`` replans outside
    it (an empty slot included): the captured tables are written in full, and each replay has the bits of an eager call."""
    d, dtype, B = 128, torch.bfloat16, 4
    cache, perm, q = _graph_pool(d, dtype, B)
    i32 = dict(dtype=torch.int32, device="cuda")
    opts = dict(q_data_type=dtype, kv_data_type=dtype)
    out = torch.empty_like(q)
    with torch.inference_mode():
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _ws(),
            "NHD",
            use_cuda_graph=True,
            paged_kv_indptr_buffer=torch.zeros(B + 1, **i32),
            paged_kv_indices_buffer=torch.zeros(_GRAPH_POOL, **i32),
            paged_kv_last_page_len_buffer=torch.zeros(B, **i32),
            backend="auto",
            batch_invariant=True,
        )
        w.plan(
            *_graph_tables([300, 40, 129, 64], perm), H_Q, H_KV, d, _GRAPH_PAGE, **opts
        )
        w.run(q, cache, out=out)
        graph = _capture(lambda: w.run(q, cache, out=out))
    for lens in ([129, 0, 300, 40], [300, 40, 129, 64]):
        w.plan(*_graph_tables(lens, perm), H_Q, H_KV, d, _GRAPH_PAGE, **opts)
        out.fill_(3.0)
        graph.replay()
        torch.cuda.synchronize()
        eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _ws(), "NHD", backend="auto", batch_invariant=True
        )
        eager.plan(*_graph_tables(lens, perm), H_Q, H_KV, d, _GRAPH_PAGE, **opts)
        assert torch.equal(
            out.clone().view(torch.int16), eager.run(q, cache).view(torch.int16)
        ), lens


def test_cuda_graph_decode_writes_inference_outputs_outside_inference_mode():
    """A use_cuda_graph=True decode run outside ``torch.inference_mode()`` into ``out`` / ``lse`` allocated inside it: the
    padded-slot fill and the LSE copy succeed, and the run equals an eager wrapper bit for bit."""
    d, dtype, B = 128, torch.bfloat16, 4
    cache, perm, q = _graph_pool(d, dtype, B)
    i32 = dict(dtype=torch.int32, device="cuda")
    opts = dict(q_data_type=dtype, kv_data_type=dtype)
    with torch.inference_mode():
        out = torch.empty_like(q)
        lse = torch.empty(B, H_Q, dtype=torch.float32, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros(B + 1, **i32),
        paged_kv_indices_buffer=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buffer=torch.zeros(B, **i32),
        backend="auto",
        batch_invariant=True,
    )
    lens = [300, 0, 129, 64]
    w.plan(*_graph_tables(lens, perm), H_Q, H_KV, d, _GRAPH_PAGE, **opts)
    w.run(q, cache, out=out, lse=lse, return_lse=True)
    eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    eager.plan(*_graph_tables(lens, perm), H_Q, H_KV, d, _GRAPH_PAGE, **opts)
    o_e, lse_e = eager.run(q, cache, return_lse=True)
    assert torch.equal(out.view(torch.int16), o_e.view(torch.int16))
    assert torch.equal(lse.view(torch.int32), lse_e.view(torch.int32))


def test_d256_masked_verify_has_a_receipt():
    """A custom mask at head_dim 256 over requests of one query length (speculative verify) runs on cuDNN's class and has
    its receipt. One over different query lengths, and one on the ragged wrapper, plan where the D256 row takes key_mask
    over THD queries (SM100 / SM103) and are refused at plan() elsewhere (SM107)."""
    cc = torch.cuda.get_device_capability()
    if (
        cc not in _SM10X
        or not cudnn_class.sm100_key_mask(cc)
        or not cudnn_class.serves_d256(cc)
    ):
        pytest.skip("cuDNN-FE's key_mask at head_dim 256 on SM10x")
    d, dtype, q_len, kv_lens = 256, torch.bfloat16, 4, [700, 33, 129]
    cache, perm, q = _graph_pool(d, dtype, q_len * len(kv_lens))
    masks = _tree_masks(q_len, kv_lens, seed=4)
    flat = torch.cat([m.flatten() for m in masks]).cuda()
    o, _ = _masked_prefill(q, cache, perm, q_len, kv_lens, d, dtype, custom_mask=flat)
    indptr, idx, last = _graph_tables(kv_lens, perm)
    for r, kv in enumerate(kv_lens):
        rows = slice(r * q_len, (r + 1) * q_len)
        pages = idx[int(indptr[r]) : int(indptr[r + 1])]
        _assert_masked_reference(o[rows], q[rows], cache, pages, kv, masks[r])
    receipt = cudnn_class.fingerprint(d, custom_mask=True, device=torch.device("cuda"))
    assert "-d256-mask-" in receipt and receipt != cudnn_class.fingerprint(
        d, device=torch.device("cuda")
    )
    thd = cudnn_class.sm100_key_mask_thd(cc, d)

    def refused(match):
        if thd:
            return contextlib.nullcontext()
        return pytest.raises(BatchInvariantUnsupportedError, match=match)

    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    i32 = dict(dtype=torch.int32, device="cuda")
    with refused("query lengths"):
        w.plan(
            torch.tensor([0, 4, 5, 8], **i32),
            indptr,
            idx,
            last,
            H_Q,
            H_KV,
            d,
            _GRAPH_PAGE,
            q_data_type=dtype,
            custom_mask=torch.ones(
                4 * 700 + 33 + 3 * 129, dtype=torch.bool, device="cuda"
            ),
        )
    from flashinfer.batch_invariant import fingerprint

    with refused("ragged"):
        cudnn_class.fingerprint(
            d, custom_mask=True, ragged=True, device=torch.device("cuda")
        )
    with refused("ragged"):
        fingerprint(
            "BatchPrefillWithRaggedKVCacheWrapper",
            head_dim=d,
            custom_mask=True,
            device=torch.device("cuda"),
        )
    assert cudnn_class.fingerprint(
        d, ragged=True, device=torch.device("cuda")
    ) == cudnn_class.fingerprint(d, device=torch.device("cuda"))
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    with refused("ragged"):
        w.plan(
            torch.tensor([0, 4, 8, 12], **i32),
            torch.tensor([0, 700, 733, 862], **i32),
            H_Q,
            H_KV,
            d,
            q_data_type=dtype,
            custom_mask=flat,
        )


def test_cuda_graph_decode_freezes_scales_lse_and_sinks():
    """A use_cuda_graph=True fp8 decode wrapper fixes the per-tensor scales, the LSE mode and the presence of sinks at its
    first run(): a replay holds the captured values, so a later run() with other values raises before any launch."""
    _skip_unless_low_bit(cudnn_class.sm100_fp8_kv, "an fp8 KV cache")
    d, dtype, B = 128, torch.bfloat16, 4
    cache, perm, q = _graph_pool(d, dtype, B)
    cache = cache.to(torch.float8_e4m3fn)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(),
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros(B + 1, **i32),
        paged_kv_indices_buffer=torch.zeros(_GRAPH_POOL, **i32),
        paged_kv_last_page_len_buffer=torch.zeros(B, **i32),
        backend="auto",
        batch_invariant=True,
    )
    w.plan(
        *_graph_tables([300, 40, 129, 64], perm),
        H_Q,
        H_KV,
        d,
        _GRAPH_PAGE,
        q_data_type=dtype,
        kv_data_type=torch.float8_e4m3fn,
    )
    out = torch.empty_like(q)
    w.run(q, cache, out=out, k_scale=1.0, v_scale=1.0)
    first = out.clone()
    for change in (
        dict(k_scale=1.0, v_scale=2.0),
        dict(k_scale=0.5, v_scale=1.0),
        dict(k_scale=1.0, v_scale=1.0, return_lse=True),
        dict(
            k_scale=1.0,
            v_scale=1.0,
            sinks=torch.zeros(H_Q, dtype=torch.float32, device="cuda"),
        ),
    ):
        with pytest.raises(BatchInvariantUnsupportedError, match="first run"):
            w.run(q, cache, out=out, **change)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), first.view(torch.int16))
    w.run(q, cache, out=out, k_scale=1.0, v_scale=1.0)
    assert torch.equal(out.view(torch.int16), first.view(torch.int16))


def test_ragged_hnd_output_aliasing_the_cache_raises():
    """The ragged wrapper with head-major K / V refuses an output that shares bytes with the caller's K / V (not only with
    the token-major copy it runs on)."""
    d, dtype = 128, torch.bfloat16
    i32 = dict(dtype=torch.int32, device="cuda")
    k = torch.randn(H_KV, 16, d, dtype=dtype, device="cuda")
    v = torch.randn(H_KV, 16, d, dtype=dtype, device="cuda")
    q = torch.randn(1, H_Q, d, dtype=dtype, device="cuda")
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        _ws(), "HND", backend="auto", batch_invariant=True
    )
    w.plan(
        torch.tensor([0, 1], **i32),
        torch.tensor([0, 16], **i32),
        num_qo_heads=H_Q,
        num_kv_heads=H_KV,
        head_dim_qk=d,
        causal=True,
        q_data_type=dtype,
    )
    with pytest.raises(BatchInvariantUnsupportedError, match="K / V"):
        w.run(q, k, v, out=k.view(-1)[: q.numel()].view_as(q))


def _fe_forward(req, d, dtype):
    """cuDNN-FE's dense forward graph under the BATCH_INVARIANT note for one request (causal, bottom-right): O [1, H, S, D]
    and natural-log Stats [1, H, S, 1] -- the training forward of the class."""
    import cudnn

    q, k, v = (x.transpose(0, 1).unsqueeze(0).contiguous() for x in req)
    n = q.shape[2]
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16
        if dtype == torch.bfloat16
        else cudnn.data_type.HALF,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    qi, ki, vi = (g.tensor_like(x) for x in (q, k, v))
    o, st = g.sdpa(
        q=qi,
        k=ki,
        v=vi,
        generate_stats=True,
        attn_scale=d**-0.5,
        use_causal_mask_bottom_right=True,
    )
    out = torch.empty_like(q)
    stats = torch.empty(1, H_Q, n, 1, dtype=torch.float32, device="cuda")
    o.set_output(True).set_dim(list(out.shape)).set_stride(list(out.stride()))
    st.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim(
        list(stats.shape)
    ).set_stride(list(stats.stride()))
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    g.execute({qi: q, ki: k, vi: v, o: out, st: stats}, ws)
    torch.cuda.synchronize()
    return out, stats


@pytest.mark.parametrize("routing", ["shipped", "forced"])
@pytest.mark.parametrize("kind", ["prefill", "decode", "ragged"])
def test_auto_bits_equal_the_cudnn_fe_graph(kind, routing, real_routing, monkeypatch):
    """Where ``backend="auto", batch_invariant=True`` runs cuDNN's class, every row's O and LSE are the bytes of cuDNN-FE's
    batch-invariant forward graph called directly (LSE: its natural-log Stats times log2(e), the wrappers' base). "shipped"
    routes as released: on an architecture where ``auto`` runs FlashInfer's class the wrapper must hold FlashInfer's
    delegate, so moving ``auto`` fails here until this test is updated with it. "forced" routes every architecture to
    cuDNN's class."""
    from flashinfer.attention.batch_invariant import wrappers

    if routing == "forced":
        monkeypatch.setattr(wrappers, "ATTENTION_ARCHS", ())
    elif not wrappers.routes_to_cudnn("auto", torch.device("cuda")):
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _ws(), "NHD", batch_invariant=True
        )
        assert isinstance(w._batch_invariant, wrappers.BatchInvariantAttention)
        pytest.skip("backend='auto' runs FlashInfer's class on this architecture")
    d, dtype = 128, torch.bfloat16
    lengths = (1100, 517, 64)
    reqs = _problem(d, dtype, lengths=lengths)
    segments = (
        [(r, n - 1, n) for r, n in enumerate(lengths)]
        if kind == "decode"
        else _full(lengths)
    )
    rows = _run(kind, reqs, segments, d, dtype)
    for r in range(len(lengths)):
        out, stats = _fe_forward(reqs[r], d, dtype)
        lse2 = stats.clone().mul_(cudnn_class._LOG2E)
        direct = {
            (rr, t): (out[0, :, t].contiguous(), lse2[0, :, t, 0].contiguous())
            for rr, lo, kv in segments
            if rr == r
            for t in range(lo, kv)
        }
        _assert_same(rows, direct, f"{kind} request {r} vs cuDNN-FE's graph")


@pytest.mark.parametrize(
    "case",
    [
        "custom_mask",
        "nvfp4_kv_d256",
        "fp8_kv_d256",
        "fp8_q",
        "soft_cap",
        "cuda_graph_ragged",
    ],
)
def test_outside_the_class_raises(case, monkeypatch):
    d, dtype = 128, torch.bfloat16
    # an FE whose D256 row takes fp8 K / V serves this case; refusing it is the older FE's contract
    monkeypatch.setattr(cudnn_class, "sm100_fp8_kv_d256", lambda *cc: False)
    # likewise an FE with key_mask over THD queries serves the mixed-length mask
    monkeypatch.setattr(cudnn_class, "sm100_key_mask_thd", lambda *cc: False)
    i32 = dict(dtype=torch.int32, device="cuda")
    qo, kv = torch.tensor([0, 4], **i32), torch.tensor([0, 1], **i32)
    with pytest.raises(BatchInvariantUnsupportedError):
        if case == "cuda_graph_ragged":
            flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
                _ws(),
                "NHD",
                use_cuda_graph=True,
                qo_indptr_buf=qo[:2],
                kv_indptr_buf=kv,
                backend="auto",
                batch_invariant=True,
            )
            return
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _ws(), "NHD", backend="auto", batch_invariant=True
        )
        kw = dict(
            head_dim_qk=256 if case.endswith("d256") else d,
            page_size=16,
            num_qo_heads=H_Q,
            num_kv_heads=H_KV,
            q_data_type=dtype,
        )
        if (
            case == "custom_mask"
        ):  # over requests of different query lengths (THD queries)
            kw["custom_mask"] = torch.ones(
                4 * 4 + 2 * 20, dtype=torch.bool, device="cuda"
            )
            qo, kv = torch.tensor([0, 4, 6], **i32), torch.tensor([0, 1, 3], **i32)
            w.plan(qo, kv, torch.arange(3, **i32), torch.tensor([4, 4], **i32), **kw)
            return
        elif case == "nvfp4_kv_d256":
            kw["kv_data_type"] = torch.uint8
        elif case == "fp8_kv_d256":
            kw["kv_data_type"] = torch.float8_e4m3fn
        elif case == "fp8_q":
            kw["q_data_type"] = kw["kv_data_type"] = torch.float8_e4m3fn
        else:
            kw["logits_soft_cap"] = 30.0
        w.plan(qo, kv, torch.tensor([0], **i32), torch.tensor([4], **i32), **kw)


def test_fp8_kv_on_an_older_frontend_raises(monkeypatch):
    """A cuDNN-FE without the fp8-KV member refuses an fp8 cache at plan time, naming what to install."""
    if torch.cuda.get_device_capability() not in _FP8_KV:
        pytest.skip("the fp8-KV member is SM90 / SM10x only")
    monkeypatch.setattr(cudnn_class, "sm100_fp8_kv", lambda *cc: False)
    i32 = dict(dtype=torch.int32, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    with pytest.raises(BatchInvariantUnsupportedError, match="fp8"):
        w.plan(
            torch.tensor([0, 4], **i32),
            torch.tensor([0, 1], **i32),
            torch.tensor([0], **i32),
            torch.tensor([4], **i32),
            head_dim_qk=128,
            page_size=16,
            num_qo_heads=H_Q,
            num_kv_heads=H_KV,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.float8_e4m3fn,
        )


@pytest.mark.parametrize("alias", ["q", "cache", "lse_on_out"])
def test_aliased_outputs_raise(alias):
    """An output or LSE buffer that shares bytes with an operand is refused; an sm_scale equal in fp32 is accepted."""
    d, dtype = 128, torch.bfloat16
    i32 = dict(dtype=torch.int32, device="cuda")
    cache = torch.randn(2, 2, 16, H_KV, d, dtype=dtype, device="cuda")
    q = torch.randn(1, H_Q, d, dtype=dtype, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    w.plan(
        torch.tensor([0, 2], **i32),
        torch.tensor([0, 1], **i32),
        torch.tensor([7], **i32),
        H_Q,
        H_KV,
        d,
        16,
        data_type=dtype,
        q_data_type=dtype,
        sm_scale=d**-0.5,
    )
    w.forward(q, cache, sm_scale=float(torch.tensor(d**-0.5, dtype=torch.float32)))
    with pytest.raises(BatchInvariantUnsupportedError):
        if alias == "q":
            w.run(q, cache, out=q)
        elif alias == "cache":
            w.run(q, cache, out=cache.view(-1)[: q.numel()].view_as(q))
        else:
            out = torch.empty_like(q)
            w.run(
                q,
                cache,
                out=out,
                lse=out.view(torch.float32).view(-1)[:H_Q].view(1, H_Q),
                return_lse=True,
            )


def test_decode_request_without_pages():
    """A padded decode slot (no pages) outputs zeros and an LSE of -inf; its neighbours keep their bits."""
    d, dtype = 128, torch.bfloat16
    reqs = _problem(d, dtype)
    segments = [(r, n - 1, n) for r, n in enumerate(LENGTHS)]
    reference = _run("decode", reqs, segments, d, dtype)
    cache, indptr, indices, last = _paged(reqs, segments, 16, "NHD", d, dtype)
    # insert an empty request after the first one
    indptr = torch.cat([indptr[:2], indptr[1:]])
    last = torch.cat([last[:1], torch.zeros_like(last[:1]), last[1:]])
    q = torch.cat(
        [reqs[0][0][-1:], torch.randn_like(reqs[0][0][:1])]
        + [reqs[r][0][lo:kv] for r, lo, kv in segments[1:]]
    )
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="auto", batch_invariant=True
    )
    w.plan(indptr, indices, last, H_Q, H_KV, d, 16, data_type=dtype, q_data_type=dtype)
    out, lse = w.run(q, cache, return_lse=True)
    assert torch.equal(out[1], torch.zeros_like(out[1])) and bool(
        torch.isneginf(lse[1]).all()
    )
    rows = _rows(segments, torch.cat([out[:1], out[2:]]), torch.cat([lse[:1], lse[2:]]))
    _assert_same(reference, rows, "neighbours of an empty request")


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_head_dim_256(phase):
    d, dtype = 256, torch.bfloat16
    if torch.cuda.get_device_capability() in _HALF_ONLY:
        pytest.skip("SM12x's rows serve head dims 64 and 128")
    reqs = _problem(d, dtype, lengths=(1100, 64))
    if phase == "decode":
        rows = _run("decode", reqs, [(0, 1099, 1100), (1, 63, 64)], d, dtype)
        alone = _run("decode", reqs, [(1, 63, 64)], d, dtype)
        _assert_same(rows, alone, "d256 decode isolated")
    else:
        rows = _run("prefill", reqs, _full((1100, 64)), d, dtype)
        last = _run("decode", reqs, [(0, 1099, 1100), (1, 63, 64)], d, dtype)
        _assert_same(last, rows, "d256 prefill vs decode")
    o_ref, _ = _reference(reqs, d, 0, 1099)
    torch.testing.assert_close(rows[(0, 1099)][0].float(), o_ref, atol=2e-2, rtol=2e-2)
