# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""cuDNN's batch-invariant attention class behind ``batch_invariant=True`` (``backend="cudnn"``; ``"auto"`` on SM90).

A segment ``(request, q_lo, kv_len)`` runs request tokens ``[q_lo, kv_len)`` over keys ``[0, kv_len)``, so a full prefill,
a chunked prefill, a decode step and a multi-token decode step of one token are all segments. Every (request, token) row
must carry the same output and LSE bytes in every wrapper and batch composition, and stay close to an fp32 reference. The
bits are cuDNN's class, not FlashInfer's ``attention.bf16``; they are compared only with themselves."""

import math

import pytest
import torch

import flashinfer
from flashinfer.attention.batch_invariant import cudnn as cudnn_class
from flashinfer.batch_invariant import BatchInvariantUnsupportedError

H_Q, H_KV = 8, 2
LENGTHS = (1100, 517, 64, 3)


def _skip_unless_available():
    if not torch.cuda.is_available() or not cudnn_class.available(torch.device("cuda")):
        pytest.skip(
            "needs cuDNN-FE with the batch-invariant SDPA class on SM90 / SM100 / SM103"
        )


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


def _paged(reqs, segments, page, layout, d, dtype):
    """A shared pool with every segment's pages in a random order; spare pages and rows past a length hold NaN."""
    gen = torch.Generator().manual_seed(7)
    counts = [-(-kv // page) for _, _, kv in segments]
    total = sum(counts) + 3
    order = torch.randperm(total, generator=gen).tolist()
    shape = (total, page, H_KV, d) if layout == "NHD" else (total, H_KV, page, d)
    k_pool, v_pool = (
        torch.full(shape, float("nan"), dtype=reqs[0][1].dtype, device="cuda")
        for _ in range(2)
    )
    indptr, indices, last = [0], [], []
    used = 0
    for (r, _, kv), n in zip(segments, counts, strict=False):
        for p in range(n):
            phys = order[used]
            used += 1
            indices.append(phys)
            lo, hi = p * page, min(kv, (p + 1) * page)
            for pool, src in ((k_pool, reqs[r][1]), (v_pool, reqs[r][2])):
                if layout == "NHD":
                    pool[phys, : hi - lo] = src[lo:hi]
                else:
                    pool[phys, :, : hi - lo] = src[lo:hi].transpose(0, 1)
        indptr.append(indptr[-1] + n)
        last.append(kv - (n - 1) * page if n else 0)
    i32 = dict(dtype=torch.int32, device="cuda")
    return (
        (k_pool, v_pool),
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
):
    """One wrapper over ``segments``; returns ``{(request, token): (out [H_q, d], lse [H_q])}``. The KV dtype is the
    stored K's (``_problem(kv_dtype=)``); ``k_scale`` / ``v_scale`` are the per-tensor scales of an fp8 cache."""
    kv_dtype = reqs[0][1].dtype
    scales = dict(k_scale=k_scale, v_scale=v_scale)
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
            _ws(), "NHD", backend="cudnn", batch_invariant=True
        )
        k = torch.cat([reqs[r][1][:kv] for r, _, kv in segments])
        v = torch.cat([reqs[r][2][:kv] for r, _, kv in segments])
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
        )
        if sinks is not None:
            w._sinks = sinks
        out, lse = w.run(q, k, v, return_lse=True, lse_base=lse_base, **scales)
        return _rows(segments, out, lse)
    cache, indptr, indices, last = _paged(reqs, segments, page, layout, d, dtype)
    if kind == "decode":
        q_len = q_lens[0]
        assert all(n == q_len for n in q_lens)
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _ws(), layout, backend="cudnn", batch_invariant=True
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
        )
        out, lse = w.run(q, cache, return_lse=True, sinks=sinks, **scales)
    else:
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _ws(), layout, backend="cudnn", batch_invariant=True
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


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp8_kv_phases_agree_and_match_reference(d, kv_dtype, dtype):
    """An fp8 cache with per-tensor scales: one class over every wrapper, page size and batch, close to the reference on
    the dequantized cache. ``k_scale`` enters the score scale; ``v_scale`` multiplies the output and not the LSE."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("cuDNN's class takes an fp8 KV cache on SM100 / SM103")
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
        _ws(), "NHD", backend="cudnn", batch_invariant=True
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


def test_auto_routes_by_architecture():
    major, minor = torch.cuda.get_device_capability()
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", batch_invariant=True
    )
    is_cudnn = isinstance(w._batch_invariant, cudnn_class.CudnnBatchInvariantAttention)
    assert is_cudnn == ((major, minor) == (9, 0))


@pytest.mark.parametrize(
    "case",
    [
        "custom_mask",
        "nvfp4_kv",
        "fp8_kv_d256",
        "fp8_q",
        "soft_cap",
        "cuda_graph_wrapper",
    ],
)
def test_outside_the_class_raises(case):
    d, dtype = 128, torch.bfloat16
    i32 = dict(dtype=torch.int32, device="cuda")
    qo, kv = torch.tensor([0, 4], **i32), torch.tensor([0, 1], **i32)
    with pytest.raises(BatchInvariantUnsupportedError):
        if case == "cuda_graph_wrapper":
            flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                _ws(),
                "NHD",
                use_cuda_graph=True,
                paged_kv_indptr_buffer=kv,
                paged_kv_indices_buffer=kv[:1],
                paged_kv_last_page_len_buffer=kv[1:],
                backend="cudnn",
                batch_invariant=True,
            )
            return
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _ws(), "NHD", backend="cudnn", batch_invariant=True
        )
        kw = dict(
            head_dim_qk=256 if case == "fp8_kv_d256" else d,
            page_size=16,
            num_qo_heads=H_Q,
            num_kv_heads=H_KV,
            q_data_type=dtype,
        )
        if case == "custom_mask":
            kw["custom_mask"] = torch.ones(16, dtype=torch.bool, device="cuda")
        elif case == "nvfp4_kv":
            kw["kv_data_type"] = torch.uint8
        elif case == "fp8_kv_d256":
            kw["kv_data_type"] = torch.float8_e4m3fn
        elif case == "fp8_q":
            kw["q_data_type"] = kw["kv_data_type"] = torch.float8_e4m3fn
        else:
            kw["logits_soft_cap"] = 30.0
        w.plan(qo, kv, torch.tensor([0], **i32), torch.tensor([4], **i32), **kw)


@pytest.mark.parametrize("alias", ["q", "cache", "lse_on_out"])
def test_aliased_outputs_raise(alias):
    """An output or LSE buffer that shares bytes with an operand is refused; an sm_scale equal in fp32 is accepted."""
    d, dtype = 128, torch.bfloat16
    i32 = dict(dtype=torch.int32, device="cuda")
    cache = torch.randn(2, 2, 16, H_KV, d, dtype=dtype, device="cuda")
    q = torch.randn(1, H_Q, d, dtype=dtype, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _ws(), "NHD", backend="cudnn", batch_invariant=True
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
        _ws(), "NHD", backend="cudnn", batch_invariant=True
    )
    w.plan(indptr, indices, last, H_Q, H_KV, d, 16, data_type=dtype, q_data_type=dtype)
    out, lse = w.run(q, cache, return_lse=True)
    assert torch.equal(out[1], torch.zeros_like(out[1])) and bool(
        torch.isneginf(lse[1]).all()
    )
    rows = _rows(segments, torch.cat([out[:1], out[2:]]), torch.cat([lse[:1], lse[2:]]))
    _assert_same(reference, rows, "neighbours of an empty request")


def test_rollout_matches_cudnn_training_forward():
    """The wrappers' bits are those of a cuDNN-FE dense forward graph with the same note (the training side of RL)."""
    import cudnn

    d, dtype, n = 128, torch.bfloat16, 1100
    reqs = _problem(d, dtype, lengths=(n,))
    rows = _run("ragged", reqs, _full((n,)), d, dtype, lse_base="ln")
    q, k, v = (
        x.transpose(0, 1).unsqueeze(0).contiguous() for x in reqs[0]
    )  # [1, H, S, D]
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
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
    train = {
        (0, t): (out[0, :, t].clone(), stats[0, :, t, 0].clone()) for t in range(n)
    }
    _assert_same(rows, train, "rollout vs training forward")


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_head_dim_256(phase):
    d, dtype = 256, torch.bfloat16
    reqs = _problem(d, dtype, lengths=(1100, 64))
    if phase == "decode":
        rows = _run("decode", reqs, [(0, 1099, 1100), (1, 63, 64)], d, dtype)
        alone = _run("decode", reqs, [(1, 63, 64)], d, dtype)
        _assert_same(rows, alone, "d256 decode isolated")
    else:
        if torch.cuda.get_device_capability()[0] != 9:
            pytest.skip("SM100 D256 prefill lands with cuDNN-FE #3034")
        rows = _run("prefill", reqs, _full((1100, 64)), d, dtype)
    o_ref, _ = _reference(reqs, d, 0, 1099)
    torch.testing.assert_close(rows[(0, 1099)][0].float(), o_ref, atol=2e-2, rtol=2e-2)
