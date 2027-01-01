# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The batch-invariant attention class behind ``batch_invariant=True`` on the three wrappers: bitwise tests only (the mode's
acceptance criterion), the device-free checks of the fingerprint and the cache key, and the "unsupported raises, nothing falls
back" rule."""

import copy
import math

import pytest
import torch

import flashinfer
from flashinfer import batch_invariant as bi
from flashinfer.attention.batch_invariant.wrappers import ATTENTION_ARCHS

needs_device = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not bi.is_supported_device(torch.device("cuda"), ATTENTION_ARCHS),
    reason="needs a CUDA device of SM100 / SM103 / SM107 with the CuTe DSL",
)

WRAPPERS = (
    "BatchDecodeWithPagedKVCacheWrapper",
    "BatchPrefillWithPagedKVCacheWrapper",
    "BatchPrefillWithRaggedKVCacheWrapper",
)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


# ------------------------------------------------------------------------------------------------------ problems
class Problem:
    """A batch of requests with per-request query and KV lengths, as a paged KV cache (NHD / HND, random page table) and as
    the same keys packed along the token dimension (ragged). Every token's key at a given KV position is the same tensor in
    both layouts, so the paged and the ragged wrappers must give the same bits for the same token."""

    def __init__(
        self, q_lens, kv_lens, Hq, Hkv, D, page, seed=0, device="cuda", run_len=0
    ):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.q_lens, self.kv_lens, self.Hq, self.Hkv, self.D, self.page = (
            list(q_lens),
            list(kv_lens),
            Hq,
            Hkv,
            D,
            page,
        )
        self.device = torch.device(device)
        total_q = sum(q_lens)
        self.q = (
            (torch.randn(total_q, Hq, D, generator=g) * 1.5)
            .to(torch.bfloat16)
            .to(device)
        )
        self.k_rag = (
            (torch.randn(sum(kv_lens), Hkv, D, generator=g) * 1.5)
            .to(torch.bfloat16)
            .to(device)
        )
        self.v_rag = (
            (torch.randn(sum(kv_lens), Hkv, D, generator=g) * 1.5)
            .to(torch.bfloat16)
            .to(device)
        )
        self.qo_indptr = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(q_lens), 0)),
            dtype=torch.int32,
            device=device,
        )
        self.kv_indptr_rag = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(kv_lens), 0)),
            dtype=torch.int32,
            device=device,
        )
        # the paged cache: each request's pages in a random order of a pool with junk pages in between
        n_pages = [(L + page - 1) // page for L in kv_lens]
        pool_pages = sum(n_pages) + 7
        perm = torch.randperm(pool_pages, generator=g).tolist()
        if run_len >= pool_pages:
            perm = list(range(pool_pages))  # one run: the pool in order
        elif run_len:
            # a pool filled in runs: consecutive pages in chunks of 1 .. run_len pages, the chunks in a random order
            cuts = [0]
            while cuts[-1] < pool_pages:
                cuts.append(
                    min(
                        pool_pages,
                        cuts[-1]
                        + int(torch.randint(1, run_len + 1, (1,), generator=g)),
                    )
                )
            order = torch.randperm(len(cuts) - 1, generator=g).tolist()
            perm = [pg for c in order for pg in range(cuts[c], cuts[c + 1])]
        self.kv_indices = torch.tensor(
            perm[: sum(n_pages)], dtype=torch.int32, device=device
        )
        self.kv_indptr = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(n_pages), 0)),
            dtype=torch.int32,
            device=device,
        )
        self.kv_last = torch.tensor(
            [
                L - (n - 1) * page if n else 0
                for L, n in zip(kv_lens, n_pages, strict=True)
            ],
            dtype=torch.int32,
            device=device,
        )
        k_pool = (torch.randn(pool_pages, page, Hkv, D, generator=g) * 1.5).to(
            torch.bfloat16
        )  # junk everywhere, then the live keys
        v_pool = (torch.randn(pool_pages, page, Hkv, D, generator=g) * 1.5).to(
            torch.bfloat16
        )
        k_rag, v_rag = self.k_rag.cpu(), self.v_rag.cpu()
        tok = 0
        off = 0
        for r, L in enumerate(kv_lens):
            for j in range(n_pages[r]):
                pg = perm[off + j]
                n = min(page, L - j * page)
                k_pool[pg, :n] = k_rag[tok + j * page : tok + j * page + n]
                v_pool[pg, :n] = v_rag[tok + j * page : tok + j * page + n]
            off += n_pages[r]
            tok += L
        self.k_nhd, self.v_nhd = k_pool.to(device), v_pool.to(device)

    def cache(self, layout):
        if layout == "NHD":
            return self.k_nhd, self.v_nhd
        return self.k_nhd.transpose(1, 2).contiguous(), self.v_nhd.transpose(
            1, 2
        ).contiguous()

    def ragged(self, layout):
        if layout == "NHD":
            return self.k_rag, self.v_rag
        return self.k_rag.transpose(0, 1).contiguous(), self.v_rag.transpose(
            0, 1
        ).contiguous()


def workspace(device, mb=128):
    return torch.empty(mb << 20, dtype=torch.uint8, device=device)


def run_paged_prefill(
    pr: Problem,
    layout="NHD",
    window_left=-1,
    ws=None,
    run_kw=None,
    causal=True,
    **plan_kw,
):
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        ws if ws is not None else workspace(pr.device), layout, batch_invariant=True
    )
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        causal=causal,
        window_left=window_left,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        **plan_kw,
    )
    return w.run(pr.q, pr.cache(layout), **(run_kw or {}))


def run_ragged_prefill(
    pr: Problem,
    layout="NHD",
    window_left=-1,
    ws=None,
    run_kw=None,
    sinks=None,
    causal=True,
    **plan_kw,
):
    """``sinks``: set on the wrapper as ``_sinks``, where the ragged ``run()`` reads them."""
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws if ws is not None else workspace(pr.device), layout, batch_invariant=True
    )
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr_rag,
        pr.Hq,
        pr.Hkv,
        pr.D,
        causal=causal,
        window_left=window_left,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        **plan_kw,
    )
    k, v = pr.ragged(layout)
    if sinks is not None:
        w._sinks = sinks
    return w.run(pr.q, k, v, **(run_kw or {}))


def run_decode(
    pr: Problem, layout="NHD", window_left=-1, ws=None, run_kw=None, **plan_kw
):
    """Decode of the LAST token of every request of ``pr`` (q rows picked from the prefill problem)."""
    assert all(ql >= 1 for ql in pr.q_lens)
    last = torch.tensor(
        [int(pr.qo_indptr[i + 1]) - 1 for i in range(len(pr.q_lens))], device=pr.device
    )
    q = pr.q[last].contiguous()
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws if ws is not None else workspace(pr.device), layout, batch_invariant=True
    )
    w.plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        window_left=window_left,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        **plan_kw,
    )
    return w.run(q, pr.cache(layout), **(run_kw or {})), last


LSE = {"return_lse": True}


def reference(pr: Problem, window_left=-1, return_lse=False):
    """fp32 causal (bottom-right aligned) attention per request, the yardstick for accuracy (never for bits); with
    ``return_lse`` also the natural-log LSE of the scaled scores, ``(total_q, Hq)``."""
    outs = []
    lses = []
    tok_q = tok_kv = 0
    g = pr.Hq // pr.Hkv
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        q = pr.q[tok_q : tok_q + ql].float()  # (ql, Hq, D)
        k = (
            pr.k_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        )  # (kl, Hq, D)
        v = pr.v_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(pr.D)
        pos = torch.arange(kl - ql, kl, device=pr.device)[:, None]
        key = torch.arange(kl, device=pr.device)[None, :]
        mask = key <= pos
        if window_left >= 0:
            mask &= key >= pos - window_left
        s = s.masked_fill(~mask[None], float("-inf"))
        p = torch.softmax(s, dim=-1)
        outs.append(torch.einsum("hqk,khd->qhd", p, v))
        if return_lse:
            lses.append(torch.logsumexp(s, dim=-1).t())
        tok_q += ql
        tok_kv += kl
    return (torch.cat(outs), torch.cat(lses)) if return_lse else torch.cat(outs)


def _wrapper_case(kind, pr, metadata_device="cuda", ws=None, **plan_options):
    """Public plan/run arguments for the same one-query-per-request problem."""
    w = getattr(flashinfer, WRAPPERS[kind])(
        ws if ws is not None else workspace(pr.device, mb=8),
        "NHD",
        batch_invariant=True,
    )

    def metadata(t):
        return t.to(metadata_device).clone()

    kwargs = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    if kind == 0:
        plan_args = (
            metadata(pr.kv_indptr),
            metadata(pr.kv_indices),
            metadata(pr.kv_last),
            pr.Hq,
            pr.Hkv,
            pr.D,
            pr.page,
        )
        run_args = (pr.q, pr.cache("NHD"))
    elif kind == 1:
        plan_args = (
            metadata(pr.qo_indptr),
            metadata(pr.kv_indptr),
            metadata(pr.kv_indices),
            metadata(pr.kv_last),
            pr.Hq,
            pr.Hkv,
            pr.D,
            pr.page,
        )
        kwargs["causal"] = True
        run_args = (pr.q, pr.cache("NHD"))
    else:
        plan_args = (
            metadata(pr.qo_indptr),
            metadata(pr.kv_indptr_rag),
            pr.Hq,
            pr.Hkv,
            pr.D,
        )
        kwargs["causal"] = True
        run_args = (pr.q, *pr.ragged("NHD"))
    kwargs.update(plan_options)
    w.plan(*plan_args, **kwargs)
    return w, run_args, plan_args, kwargs


def _saved_forward_options(wrapper):
    names = (
        "_sm_scale",
        "_window_left",
        "_pos_encoding_mode",
        "_logits_soft_cap",
        "_rope_scale",
        "_rope_theta",
        "_causal",
        "_use_fp16_qk_reduction",
    )
    return {name: getattr(wrapper, name) for name in names if hasattr(wrapper, name)}


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_forward_equivalent_scale(kind):
    pr = Problem([1], [17], 8, 2, 128, 16, seed=32)
    w, args, _, _ = _wrapper_case(kind, pr)
    expected = bits(w.run(*args)).clone()
    # These distinct Python floats round to the same binary32 kernel scale.
    equivalent = 128**-0.5
    assert equivalent != 1.0 / math.sqrt(128)
    options = {} if kind == 0 else {"causal": True}
    got = w.forward(*args, sm_scale=equivalent, **options)
    assert torch.equal(bits(got), expected)
    assert torch.equal(bits(w.run(*args)), expected)


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
@pytest.mark.parametrize(
    "bad",
    [
        {"sm_scale": 0.5},
        {"pos_encoding_mode": "ROPE_LLAMA"},
        {"window_left": 123},
        {"rope_scale": 2.0},
    ],
    ids=["scale", "rope", "window", "rope-scale"],
)
def test_forward_rejection_preserves_plan(kind, bad):
    pr = Problem([1], [17], 8, 2, 128, 16, seed=33)
    w, args, _, _ = _wrapper_case(kind, pr)
    expected = bits(w.run(*args)).clone()
    saved = _saved_forward_options(w)
    options = {} if kind == 0 else {"causal": True}
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.forward(*args, **(options | bad))
    assert _saved_forward_options(w) == saved
    assert torch.equal(bits(w.run(*args)), expected)


@needs_device
@pytest.mark.parametrize("kind", [1, 2], ids=["paged", "ragged"])
def test_prefill_replan_after_rejected_forward(kind):
    pr = Problem([1], [17], 8, 2, 128, 16, seed=34)
    w, args, plan_args, plan_kw = _wrapper_case(kind, pr)
    expected = bits(w.run(*args)).clone()
    saved = _saved_forward_options(w)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.forward(*args, causal=True, use_fp16_qk_reduction=True)
    assert _saved_forward_options(w) == saved
    assert torch.equal(bits(w.run(*args)), expected)
    w.plan(*plan_args, **plan_kw)
    assert torch.equal(bits(w.run(*args)), expected)


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_forward_custom_scale(kind):
    pr = Problem([1], [17], 8, 2, 128, 16, seed=36)
    scale = 0.25
    w, args, _, _ = _wrapper_case(kind, pr, sm_scale=scale)
    expected = bits(w.run(*args)).clone()
    options = {} if kind == 0 else {"causal": True}
    equivalent = math.nextafter(scale, math.inf)
    assert equivalent != scale
    assert torch.equal(bits(w.forward(*args, sm_scale=equivalent, **options)), expected)
    for changed in (None, 0.5):
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            w.forward(*args, sm_scale=changed, **options)
        assert torch.equal(bits(w.run(*args)), expected)


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
@pytest.mark.parametrize("metadata_device", ["cpu", "cuda"])
def test_metadata_snapshot(kind, metadata_device):
    pr = Problem([1, 1], [17, 33], 8, 2, 128, 16, seed=37)
    w, args, plan_args, _ = _wrapper_case(kind, pr, metadata_device)
    expected = bits(w.run(*args)).clone()
    # Mutating the caller's buffers after plan must not mutate its snapshot.
    for value in plan_args:
        if isinstance(value, torch.Tensor):
            value.zero_()
    assert torch.equal(bits(w.run(*args)), expected)


@needs_device
@pytest.mark.parametrize("kind", [0, 1], ids=["decode", "paged"])
@pytest.mark.parametrize("metadata_device", ["cpu", "cuda"])
def test_metadata_page_index_bounds(kind, metadata_device):
    pr = Problem([1], [17], 8, 2, 128, 16, seed=38)
    w, args, plan_args, plan_kw = _wrapper_case(kind, pr, metadata_device)
    index_arg = 1 if kind == 0 else 2
    bad = list(plan_args)
    bad[index_arg] = plan_args[index_arg].clone()
    bad[index_arg][0] = -1
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.plan(*bad, **plan_kw)
    # The page-pool size is a run-time input; its upper bound is checked then.
    bad[index_arg][0] = pr.k_nhd.shape[0]
    w.plan(*bad, **plan_kw)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.run(*args)


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
@pytest.mark.parametrize("metadata_device", ["cpu", "cuda"])
def test_metadata_empty_batch(kind, metadata_device):
    pr = Problem([], [], 8, 2, 128, 16, seed=38)
    w, args, _, _ = _wrapper_case(kind, pr, metadata_device)
    assert w.run(*args).shape == (0, 8, 128)


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_output_overlap_and_disjoint_arena(kind):
    pr = Problem([1], [17], 8, 2, 128, 16, seed=39)
    w, args, _, _ = _wrapper_case(kind, pr)
    expected = bits(w.run(*args)).clone()
    q = args[0]
    k, v = args[1] if kind < 2 else args[1:]
    # All inputs and output can occupy distinct aligned ranges in one arena.
    arena = torch.empty(
        q.numel() * 2 + k.numel() + v.numel(), dtype=q.dtype, device=q.device
    )
    offset = 0
    views = []
    for source in (q, k, v):
        view = arena[offset : offset + source.numel()].view(source.shape)
        view.copy_(source)
        views.append(view)
        offset += source.numel()
    out = arena[offset:].view(q.shape)
    q_shared, k_shared, v_shared = views
    shared_args = (q_shared, (k_shared, v_shared)) if kind < 2 else tuple(views)
    assert w.run(*shared_args, out=out) is out
    assert torch.equal(bits(out), expected)
    # A shifted pointer still overlaps K; pointer equality is insufficient.
    start = q.numel() + 8
    overlapping = arena[start : start + q.numel()].view(q.shape)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.run(*shared_args, out=overlapping)
    assert torch.equal(bits(w.run(*shared_args)), expected)
    from flashinfer.attention.batch_invariant import engine

    delegate = w._batch_invariant
    engine_args = (
        delegate._planned,
        q_shared,
        k_shared,
        v_shared,
        delegate._kv_indptr,
        delegate._kv_indices,
        1.0 / math.sqrt(pr.D),
    )
    engine_kw = {"ragged": kind == 2}
    assert engine.run_attention(*engine_args, out=out, **engine_kw) is out
    assert torch.equal(bits(out), expected)
    with pytest.raises(ValueError):
        engine.run_attention(*engine_args, out=overlapping, **engine_kw)


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_forward_return_lse_rejection_preserves_plan(kind):
    pr = Problem([1], [17], 8, 2, 128, 16, seed=35)
    w, args, _, _ = _wrapper_case(kind, pr)
    expected = bits(w.run(*args)).clone()
    saved = _saved_forward_options(w)
    options = {} if kind == 0 else {"causal": True}
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.forward_return_lse(*args, window_left=123, **options)
    assert _saved_forward_options(w) == saved
    assert torch.equal(bits(w.run(*args)), expected)


# ------------------------------------------------------------------------------------------------------ device-free
@pytest.mark.parametrize("op", WRAPPERS)
def test_fingerprint_is_a_function_of_the_head_dim(op):
    fps = {D: bi.fingerprint(op, head_dim=D, causal=True) for D in (64, 128, 256)}
    assert len(set(fps.values())) == 3
    for D, fp in fps.items():
        assert fp.startswith("attn-bf16-d") and fp == bi.fingerprint(
            WRAPPERS[0], head_dim=D
        )  # one class for the three wrappers
    assert bi.class_name(op) == "attention.bf16"
    # the page size is not a dimension of a class's term: it can only select the class (cuDNN's, with a device)
    assert bi.fingerprint(op, head_dim=128, causal=True, page_size=16) == fps[128]
    with pytest.raises(TypeError):
        bi.fingerprint(op, head_dim=128, causal=True, kv_layout="HND")


@pytest.mark.parametrize("op", WRAPPERS)
def test_lse_fingerprints_are_pinned(op):
    """The LSE member's receipts, per head dim and base; the class receipts are the output's and do not move with them."""
    from flashinfer.attention.batch_invariant import spec

    assert spec.FINGERPRINTS == {
        64: "attn-bf16-d64-9a05233ec9351b0d",
        128: "attn-bf16-d128-027b0379515b82e2",
        256: "attn-bf16-d256-b8cb59dab4eb6c0f",
    }
    pins = {
        (64, "log2"): "attn-bf16-d64-lse-log2-a8c548ec287e23bd",
        (64, "ln"): "attn-bf16-d64-lse-ln-d94f46b73185b273",
        (128, "log2"): "attn-bf16-d128-lse-log2-c9084818e797cacf",
        (128, "ln"): "attn-bf16-d128-lse-ln-8e4f2608bce73f6c",
        (256, "log2"): "attn-bf16-d256-lse-log2-ad95fa9071f86c5c",
        (256, "ln"): "attn-bf16-d256-lse-ln-54b51dc083581fce",
    }
    assert pins == spec.LSE_FINGERPRINTS
    for (D, base), fp in pins.items():
        assert bi.fingerprint(op, head_dim=D, causal=True, lse_base=base) == fp
        assert bi.fingerprint(op, head_dim=D, causal=True) == spec.FINGERPRINTS[D]
    with pytest.raises(ValueError):
        bi.fingerprint(op, head_dim=128, causal=True, lse_base="log10")
    with pytest.raises(TypeError):
        bi.fingerprint(op, head_dim=128, causal=True, lse_layout="HN")


def test_lse_term_is_declared():
    """``lse2 = add(mul(m, c), lg2(l))`` of the state that normalises the output, ``lse_e = mul(lse2, fp32(ln 2))``; the output
    term contains no ``lg2``."""
    import struct

    from flashinfer.attention.batch_invariant import spec
    from flashinfer.batch_invariant.fp_interface.term import sexpr

    assert struct.pack("<f", spec.LN2) == struct.pack("<f", math.log(2.0))
    assert struct.unpack("<I", struct.pack("<f", spec.LN2))[0] == 0x3F317218
    for D, p, win in ((64, 7, -1), (128, 40, -1), (256, 33, 5)):
        s = spec.AttentionSpec(D, T=16, C=32)
        row = spec.RowSpec(p=p, window_left=win, row=1)
        st = s.state(row, 0)
        m, l = sexpr(st.m), sexpr(st.l)
        lse2 = "(add " + " ".join(sorted([f"(mul {m} (sym c))", f"(op:lg2 {l})"])) + ")"
        assert sexpr(s.lse(row, "log2")) == lse2
        ln = "(mul " + " ".join(sorted([lse2, f"(const {spec.LN2!r})"])) + ")"
        assert sexpr(s.lse(row, "ln")) == ln
        # every output column is normalised by the (m, l) the LSE reads
        other = s.state(row, 3)
        assert other.m is st.m and other.l is st.l
        assert "op:lg2" not in sexpr(s.output(row, 0))
    init = spec.init_state(s.alg)
    assert (
        sexpr(spec.lse_term(s.alg, init, s.c))
        == "(add (mul (const -inf) (sym c)) (op:lg2 (const 0.0)))"
    )


def test_planner_unit_kind_rules():
    """The ``auto`` unit-kind rules of the planner (placements: every kind computes the same bits): a multi-chunk tile of at most
    ``INKERNEL_MAX_ROWS`` rows splits when the fused units would fill under 2 x SM, a wider (prefill) tile only when they would fill
    under 1 / ``WIDE_SPLIT_SM_FRACTION`` of the SMs."""
    from flashinfer.attention.batch_invariant import plan as P

    # 4 requests x 4096 tokens of prefill at g = 4: 32 tokens per tile -> 128 wide tiles per request and kv head, 8 heads = 4096 tiles
    qo = [0, 4096, 8192, 12288, 16384]
    kv = [0, 256, 512, 768, 1024]
    last = [16] * 4
    wide = lambda sm: P.build_plan(qo, kv, last, 32, 8, 128, 16, sm_count=sm)  # noqa: E731
    n_tiles = 4 * 128 * 8
    assert wide(148).num_units == n_tiles
    assert all(
        d[P.F_MODE] == 0 for d in wide(n_tiles).desc
    )  # the tiles fill the SMs once: fused
    assert all(
        d[P.F_MODE] == 0 for d in wide(4 * n_tiles).desc
    )  # exactly 1 / 4 of the SMs: still fused
    assert any(
        d[P.F_MODE] == 1 for d in wide(4 * n_tiles + 1).desc
    )  # under 1 / 4: split
    # decode-sized tiles (one token per request, g = 4 -> 4 rows): split under 2 x SM
    qo_d = list(range(0, 5))
    narrow = lambda sm: P.build_plan(qo_d, kv, last, 32, 8, 128, 16, sm_count=sm)  # noqa: E731
    assert any(d[P.F_MODE] == 1 for d in narrow(32).desc)  # 32 tiles < 64
    assert all(d[P.F_MODE] == 0 for d in narrow(16).desc)  # 32 tiles >= 32


def test_planner_snake_order():
    """``snake_order``: a permutation of the longest-first list whose waves of ``grid`` units alternate direction, and the order
    ``build_plan`` emits follows the launch grid (``grid``: the persistent CTAs, else the SM count)."""
    from flashinfer.attention.batch_invariant import plan as P

    units = [[i, 100 - i] for i in range(23)]  # descending "lengths"
    out = P.snake_order(units, 5)
    assert sorted(map(tuple, out)) == sorted(map(tuple, units))
    for w, start in enumerate(range(0, 23, 5)):
        wave = units[start : start + 5]
        assert out[start : start + 5] == (wave[::-1] if w % 2 else wave), w
    assert P.snake_order(units, 0) == units and P.snake_order([], 4) == []
    qo = [0, 4096, 8192]
    kv = [0, 256, 512]
    last = [16, 16]
    for sm, grid in ((148, 0), (148, 64), (1000, 0)):
        plan = P.build_plan(qo, kv, last, 32, 8, 128, 16, sm_count=sm, grid=grid)
        lengths = [d[P.F_TILE_HI] - d[P.F_TILE_LO] for d in plan.desc]
        g = min(len(plan.desc), grid if grid else sm)
        ref = P.snake_order(sorted(lengths, reverse=True), g)
        assert lengths == ref, (sm, grid)


def test_planner_swaps_unit_kinds():
    """The Swaps-body unit-kind model (``plan.swaps_unit_kinds``; placements: every choice computes the same bits): every unit fused
    on the grid of integral waves when the fused walk reaches the HBM rate, every multi-chunk unit split when there are too few units;
    the per-CTA stream rate differs per head dim; non-Swaps batches keep the 2 x SM rule."""
    from flashinfer.attention.batch_invariant import plan as P

    SM = 212

    def decode(B, L, D, sm=SM, swap=True, page=32, grid_search=True):
        per = -(-L // page)
        qo = list(range(B + 1))
        kv = [b * per for b in range(B + 1)]
        last = [L - (per - 1) * page] * B
        return P.build_plan(
            qo,
            kv,
            last,
            32,
            8,
            D,
            page,
            sm_count=sm,
            small_swap=swap,
            swap_max_rows=8,
            grid_search=grid_search,
        )

    def kinds(plan):
        fused = sum(1 for d in plan.desc if d[P.F_MODE] == 0)
        return fused, plan.num_units - fused, len(plan.groups), plan.grid

    # D = 128, 16-chunk units: 128 units (B = 16) stream at the HBM rate fused on the default grid; 64 (B = 8) do not and split;
    # 256 (B = 32) take two integral waves of 128 CTAs instead of 1.2 waves of 212; 512 (B = 64) five waves of 103
    assert kinds(decode(16, 8192, 128)) == (128, 0, 0, 0)
    assert kinds(decode(8, 8192, 128)) == (0, 1024, 64, 0)
    assert kinds(decode(32, 8192, 128)) == (256, 0, 0, 128)
    assert kinds(decode(64, 8192, 128)) == (512, 0, 0, 103)
    assert kinds(decode(24, 8192, 128)) == (192, 0, 0, 96)
    assert kinds(decode(1, 8192, 128)) == (0, 128, 8, 0)
    # short fused units (two chunks) keep the default grid unless its last wave is nearly empty
    assert kinds(decode(32, 1024, 128)) == (256, 0, 0, 128)
    assert kinds(decode(64, 1024, 128)) == (512, 0, 0, 0)
    assert kinds(decode(256, 1024, 128)) == (2048, 0, 0, 0)
    # two-chunk units: fused from a few units up (the in-kernel fold and the first wave's burst), split at B = 1
    assert kinds(decode(8, 1024, 128)) == (64, 0, 0, 0)
    assert kinds(decode(1, 1024, 128)) == (0, 16, 8, 0)
    # D = 64: a lone CTA streams at about half the D = 128 rate, so 128 units of 16 chunks split, and 512 units take three
    # integral waves of 171 CTAs (above the D = 64 saturating count) rather than a split
    assert kinds(decode(16, 8192, 64)) == (0, 2048, 128, 0)
    assert kinds(decode(8, 1024, 64)) == (64, 0, 0, 0)
    assert kinds(decode(64, 32768, 64)) == (512, 0, 0, 171)
    # off the parts the grid model was fitted on (grid_search False: the engine's rule for every other part) the fused walk takes
    # the full grid or the even-waves grid (no fitted constant) and a part-filled last wave never turns the batch into a split one:
    # on 148 SMs 512 long units take four waves of 128 (74 with the fitted search), 320 units three waves of 107 (a thin third wave
    # on the full grid), 192 units two waves of 96 at every head dim, 64 units their own 64 CTAs; one unit of 16 chunks still splits
    assert kinds(decode(64, 8192, 128, sm=148, grid_search=False)) == (512, 0, 0, 128)
    assert kinds(decode(64, 8192, 128, sm=148)) == (512, 0, 0, 74)
    assert kinds(decode(40, 8192, 128, sm=148, grid_search=False)) == (320, 0, 0, 107)
    assert kinds(decode(40, 2048, 128, sm=148, grid_search=False)) == (320, 0, 0, 107)
    assert kinds(decode(24, 8192, 64, sm=148, grid_search=False)) == (192, 0, 0, 96)
    assert kinds(decode(20, 8192, 128, sm=148, grid_search=False)) == (160, 0, 0, 80)
    assert kinds(decode(8, 8192, 128, sm=148, grid_search=False)) == (64, 0, 0, 0)
    assert kinds(decode(1, 8192, 128, sm=148, grid_search=False)) == (0, 128, 8, 0)
    assert kinds(decode(256, 8192, 256, sm=148, grid_search=False)) == (2048, 0, 0, 147)
    # the grid search terminates on parts of one or two SMs (the integral-wave grid is one CTA there) and never names a grid
    # below one CTA or above the part
    for sm in (1, 2, 3):
        for D in (64, 128, 256):
            for n in (1, 5, 64, 1000):
                grids = P.swaps_fused_grids(n, sm, D)
                assert grids and all(1 <= g <= sm for g in grids), (sm, D, n, grids)
            assert decode(4, 32768, D, sm=sm).num_units > 0
            assert decode(1, 8192, D, sm=sm).num_units > 0
    assert kinds(decode(32, 8192, 64)) == (0, 4096, 256, 0)
    # D = 256: a lone CTA streams faster, so 64 units fuse
    assert kinds(decode(8, 8192, 256)) == (64, 0, 0, 0)
    assert kinds(decode(32, 8192, 256)) == (256, 0, 0, 128)
    # the decision follows the SM count (a launch parameter, never the bits): 128 units on a 1000-SM part split, 512 units on a
    # 148-SM part take seven waves of 74
    assert kinds(decode(16, 8192, 128, sm=1000))[0] == 0
    assert kinds(decode(64, 8192, 128, sm=148)) == (512, 0, 0, 74)
    # the fused grids: the default and every integral-wave grid above the floor, longest-first waves; the chosen one is the cheapest
    assert P.swaps_fused_grids(512, SM, 128) == [212, 171, 128, 103]
    assert P.swaps_fused_grids(128, SM, 128) == [128]
    units = [(64, (16, 4, 4), 4)] * 512
    costs = {
        g: P.swaps_kind_cost(units, [False] * 512, g, SM, 128, 2)
        for g in P.swaps_fused_grids(512, SM, 128)
    }
    assert min(costs, key=costs.get) == 103 and costs[103] < costs[212]
    assert P.swaps_unit_kinds([], SM, 128, 2) == ([], 0)
    # a non-Swaps batch (the row body's replicated placement) keeps the 2 x SM rule: 128 units split
    assert kinds(decode(16, 8192, 128, swap=False)) == (0, 2048, 128, 0)


def test_cache_key_covers_every_kernel_source():
    from flashinfer.batch_invariant.jit import relative_sources

    srcs = relative_sources("batch_invariant_attention")
    for f in (
        "attention/batch_invariant/blocks/compile.py",
        "attention/batch_invariant/blocks/kernel.py",
        "attention/batch_invariant/swaps/kernel.py",
        "attention/batch_invariant/fixup.py",
        "attention/batch_invariant/lse.py",
        "attention/batch_invariant/spec.py",
        "attention/batch_invariant/plan.py",
        "batch_invariant/canon.py",
        "batch_invariant/fp_interface/cute.py",
    ):
        assert f in srcs, f
    assert (
        "attention/batch_invariant/wrappers.py" not in srcs
    )  # the API module stays outside the closure
    # no source of another kernel family: an edit there must not recompile the attention kernels
    other = ("batch_invariant/sampling/", "batch_invariant/quantization/", "fused_moe/")
    assert not [f for f in srcs if f.startswith(other)]


def test_swaps_kernel_identity_carries_its_capacity():
    """The Swaps kernel's name (its cache key, in-process and on disk) differs between the shared-memory capacities its ring is sized
    for, so a kernel compiled for one part is never loaded for another."""
    from flashinfer.attention.batch_invariant.swaps.compile import kernel_name

    a = kernel_name(128, 8, 16, 8, False, cap=228 << 10)
    b = kernel_name(128, 8, 16, 8, False, cap=328 << 10)
    assert a != b and a.endswith("_c228") and b.endswith("_c328")


def test_row_body_kernel_identity_carries_its_capacity():
    """The row body's name carries the shared-memory capacity its smem plan is checked against (the paired placement at D = 128 fits
    the 328 KB parts only), so a kernel compiled for one part is never loaded for another."""
    from flashinfer.attention.batch_invariant.blocks.compile import kernel_name

    a = kernel_name(128, 4, 16, 3, 2, True, False, cap=228 << 10)
    b = kernel_name(128, 4, 16, 3, 2, True, False, cap=328 << 10)
    assert a != b and a.endswith("_q2_c228") and b.endswith("_q2_c328")
    assert kernel_name(128, 4, 16, 4) == "attn_d128_g4_p16_s4_w1"


def test_unsupported_device_raises_before_any_kernel():
    ws = torch.empty(1 << 20, dtype=torch.uint8)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", batch_invariant=True)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws, "NHD", backend="fa2", batch_invariant=True
        )


# ------------------------------------------------------------------------------------------------------ on the device
@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("Hq,Hkv", [(32, 8), (8, 8)])
def test_matches_reference(D, Hq, Hkv):
    pr = Problem([300, 1000, 64], [700, 2500, 3000], Hq, Hkv, D, 16, seed=1)
    out = run_paged_prefill(pr)
    ref = reference(pr)
    err = (out.float() - ref).abs().max().item()
    assert err < 2e-2 + 1e-2 * ref.abs().max().item(), err


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_prefill_equals_decode(D, layout):
    """R4: the last token of every request gives the same bits as a prefill row and as a decode step."""
    pr = Problem([256, 1, 1024, 33], [1500, 2500, 1024, 4096], 32, 8, D, 16, seed=2)
    pre = run_paged_prefill(pr, layout)
    dec, last = run_decode(pr, layout)
    assert torch.equal(bits(pre[last]), bits(dec))


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("page", [1, 16, 128])
def test_paged_equals_ragged(D, page):
    """R4: the paged and the ragged KV layouts hand the kernel the same keys at the same positions: the same bits."""
    pr = Problem([300, 1000, 64, 2048], [700, 2500, 3000, 2048], 32, 8, D, page, seed=3)
    assert torch.equal(bits(run_paged_prefill(pr)), bits(run_ragged_prefill(pr)))
    assert torch.equal(
        bits(run_paged_prefill(pr, "HND")), bits(run_ragged_prefill(pr, "HND"))
    )


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_determinism_and_graph_replay(D):
    pr = Problem([512, 7, 1000], [4096, 1025, 1000], 32, 8, D, 16, seed=4)
    ref = bits(run_paged_prefill(pr)).clone()
    for _ in range(3):
        assert torch.equal(bits(run_paged_prefill(pr)), ref)
    ws = workspace(pr.device)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", batch_invariant=True)
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    out = torch.empty_like(pr.q)
    s = torch.cuda.Stream()
    s.wait_stream(
        torch.cuda.current_stream()
    )  # the plan's device copies precede the side stream's warm-up
    with torch.cuda.stream(s):
        w.run(pr.q, pr.cache("NHD"), out=out)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            w.run(pr.q, pr.cache("NHD"), out=out)
    torch.cuda.synchronize()
    for _ in range(3):
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(out), ref)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_dependent_launch_chain_reads_the_predecessor(D):
    """R1 under programmatic dependent launch: four decode steps whose query is the previous step's output, enqueued back to back
    on one stream and captured as one CUDA graph, give the bits of the same steps run one at a time with a device synchronisation
    between them. The attention kernel issues its loads only after the preceding grid has completed, so a dependent that is
    scheduled early never reads a predecessor's unfinished output."""
    from flashinfer.utils import device_support_pdl

    pr = Problem([1, 1, 1, 1], [1500, 2500, 1024, 4096], 32, 8, D, 16, seed=21)
    if not device_support_pdl(pr.device):
        pytest.skip("this part has no programmatic dependent launch")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    cache = pr.cache("NHD")
    steps = 4
    # one step at a time, no dependent launch, a synchronisation after each: the yardstick
    q, ref = pr.q.clone(), []
    for _ in range(steps):
        q = w.run(q, cache, enable_pdl=False)
        torch.cuda.synchronize()
        ref.append(bits(q).clone())
    # the same chain back to back as programmatic dependents
    q, got = pr.q.clone(), []
    for _ in range(steps):
        q = w.run(q, cache, enable_pdl=True)
        got.append(q)
    torch.cuda.synchronize()
    for t in range(steps):
        assert torch.equal(bits(got[t]), ref[t]), t
    # and captured as one CUDA graph over fixed buffers (the dependent-launch edges are captured with the kernels)
    bufs = [torch.empty_like(pr.q) for _ in range(steps)]

    def chain():
        for t in range(steps):
            w.run(pr.q if t == 0 else bufs[t - 1], cache, out=bufs[t], enable_pdl=True)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        chain()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            chain()
    torch.cuda.synchronize()
    for _ in range(3):
        for b in bufs:
            b.zero_()
        g.replay()
        torch.cuda.synchronize()
        for t in range(steps):
            assert torch.equal(bits(bufs[t]), ref[t]), t


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_batch_permutation_and_subbatch_invariance(D):
    """R2: a request's bits do not depend on its neighbours, its position in the batch or the batch size."""
    q_lens, kv_lens = [300, 1000, 64, 2048, 1], [700, 2500, 3000, 2048, 5000]
    pr = Problem(q_lens, kv_lens, 32, 8, D, 16, seed=5)
    full = bits(run_paged_prefill(pr))
    rows = [
        slice(int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1]))
        for i in range(len(q_lens))
    ]
    # one request alone
    for i in (0, 2, 4):
        single = Problem([q_lens[i]], [kv_lens[i]], 32, 8, D, 16, seed=5)
        single.q = pr.q[rows[i]].clone()
        single.k_rag = pr.k_rag[
            int(pr.kv_indptr_rag[i]) : int(pr.kv_indptr_rag[i + 1])
        ].clone()
        single.v_rag = pr.v_rag[
            int(pr.kv_indptr_rag[i]) : int(pr.kv_indptr_rag[i + 1])
        ].clone()
        assert torch.equal(
            bits(run_ragged_prefill(single)), bits(run_ragged_prefill(pr))[rows[i]]
        ), i
    # a permutation of the requests
    perm = [3, 0, 4, 1, 2]
    pp = Problem(
        [q_lens[i] for i in perm], [kv_lens[i] for i in perm], 32, 8, D, 16, seed=5
    )
    pp.q = torch.cat([pr.q[rows[i]] for i in perm]).contiguous()
    pp.k_rag = torch.cat(
        [
            pr.k_rag[int(pr.kv_indptr_rag[i]) : int(pr.kv_indptr_rag[i + 1])]
            for i in perm
        ]
    ).contiguous()
    pp.v_rag = torch.cat(
        [
            pr.v_rag[int(pr.kv_indptr_rag[i]) : int(pr.kv_indptr_rag[i + 1])]
            for i in perm
        ]
    ).contiguous()
    permuted = bits(run_ragged_prefill(pp))
    ref_rag = bits(run_ragged_prefill(pr))
    assert torch.equal(ref_rag, full)  # paged == ragged on the full batch
    off = 0
    for i in perm:
        n = q_lens[i]
        assert torch.equal(permuted[off : off + n], full[rows[i]]), i
        off += n


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_decode_batch_invariance_and_page_table_junk(D):
    """R2 for decode: the same request's step gives the same bits in a batch of one and in a batch of eight with other requests,
    whatever pages the pool assigns (the page table and the junk beyond each request's keys never reach the bits)."""
    kv = [1024, 4096, 33, 700, 2500, 8192, 1, 1500]
    pr = Problem([1] * 8, kv, 32, 8, D, 16, seed=6)
    out8, _ = run_decode(pr)
    for i in (0, 1, 5, 6):
        one = Problem(
            [1], [kv[i]], 32, 8, D, 16, seed=100 + i
        )  # a different pool and page order
        one.q = pr.q[i : i + 1].clone()
        one.k_rag = pr.k_rag[
            int(pr.kv_indptr_rag[i]) : int(pr.kv_indptr_rag[i + 1])
        ].clone()
        one.v_rag = pr.v_rag[
            int(pr.kv_indptr_rag[i]) : int(pr.kv_indptr_rag[i + 1])
        ].clone()
        one = _repack(one)  # the request's keys in a fresh random page table
        out1, _ = run_decode(one)
        assert torch.equal(bits(out1), bits(out8[i : i + 1])), i


def _repack(p: Problem, run_len=0, seed=None) -> Problem:
    """Rebuild the paged pool of ``p`` from its ragged keys (after the ragged keys were replaced), with a page table in
    chunks of 1 .. ``run_len`` consecutive pool pages in a random order (0: scattered; the pool's size or more: one run).
    ``seed``: of the new page table (default: drawn from the global generator)."""
    fresh = Problem(
        p.q_lens,
        p.kv_lens,
        p.Hq,
        p.Hkv,
        p.D,
        p.page,
        seed=int(torch.randint(0, 1 << 30, (1,)).item()) if seed is None else seed,
        run_len=run_len,
    )
    fresh.q, fresh.k_rag, fresh.v_rag = p.q, p.k_rag, p.v_rag
    # rewrite the pool's live pages from the new ragged keys
    k_pool, v_pool = fresh.k_nhd.clone(), fresh.v_nhd.clone()
    tok = 0
    for r, L in enumerate(p.kv_lens):
        n_pages = int(fresh.kv_indptr[r + 1] - fresh.kv_indptr[r])
        for j in range(n_pages):
            pg = int(fresh.kv_indices[int(fresh.kv_indptr[r]) + j])
            n = min(p.page, L - j * p.page)
            k_pool[pg, :n] = p.k_rag[tok + j * p.page : tok + j * p.page + n]
            v_pool[pg, :n] = p.v_rag[tok + j * p.page : tok + j * p.page + n]
        tok += L
    fresh.k_nhd, fresh.v_nhd = k_pool, v_pool
    return fresh


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_chunked_prefill_equals_full(D):
    """R4 for incremental prefill: a request prefilled in two chunks (the second over the first's cached keys) gives, token for
    token, the bits of the one-shot prefill -- a token's output depends on its position and the keys below it alone, not on how the
    prefill was cut. Two requests cut at different points (one cut inside a 512-key chunk, one at a tile boundary), paged and ragged."""
    kv = [1700, 1000]
    cut = [700, 512]
    full = Problem(kv, kv, 32, 8, D, 16, seed=12)
    out_full = bits(run_paged_prefill(full))
    assert torch.equal(out_full, bits(run_ragged_prefill(full)))
    rows = [slice(int(full.qo_indptr[i]), int(full.qo_indptr[i + 1])) for i in range(2)]
    kv_off = [int(full.kv_indptr_rag[i]) for i in range(2)]
    # chunk 1: the first `cut` tokens of each request, over their own keys only
    c1 = Problem(cut, cut, 32, 8, D, 16, seed=13)
    c1.q = torch.cat([full.q[rows[i]][: cut[i]] for i in range(2)]).contiguous()
    c1.k_rag = torch.cat(
        [full.k_rag[kv_off[i] : kv_off[i] + cut[i]] for i in range(2)]
    ).contiguous()
    c1.v_rag = torch.cat(
        [full.v_rag[kv_off[i] : kv_off[i] + cut[i]] for i in range(2)]
    ).contiguous()
    c1 = _repack(c1)
    # chunk 2: the remaining tokens of each request, over ALL its keys (the first `cut` are the cache)
    c2 = Problem([kv[i] - cut[i] for i in range(2)], kv, 32, 8, D, 16, seed=14)
    c2.q = torch.cat([full.q[rows[i]][cut[i] :] for i in range(2)]).contiguous()
    c2.k_rag, c2.v_rag = full.k_rag.clone(), full.v_rag.clone()
    c2 = _repack(c2)
    for prob, part in ((c1, 0), (c2, 1)):
        out_p = bits(run_paged_prefill(prob))
        out_r = bits(run_ragged_prefill(prob))
        off = 0
        for i in range(2):
            n = cut[i] if part == 0 else kv[i] - cut[i]
            ref = (
                out_full[rows[i]][: cut[i]]
                if part == 0
                else out_full[rows[i]][cut[i] :]
            )
            assert torch.equal(out_p[off : off + n], ref), (D, part, i, "paged")
            assert torch.equal(out_r[off : off + n], ref), (D, part, i, "ragged")
            off += n


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_multi_token_decode_equals_prefill(D):
    """R4 for speculative / multi-token decode: the decode wrapper with ``q_len_per_req = 4`` gives, for the last four tokens of every
    request, the bits of the prefill rows."""
    q_len = 4
    pr = Problem([256, 33, 1024, 7], [1500, 2500, 1024, 4096], 32, 8, D, 16, seed=15)
    pre = bits(run_paged_prefill(pr))
    last4 = torch.cat(
        [
            torch.arange(
                int(pr.qo_indptr[i + 1]) - q_len,
                int(pr.qo_indptr[i + 1]),
                device=pr.device,
            )
            for i in range(4)
        ]
    )
    q = pr.q[last4].contiguous()
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=q_len,
    )
    dec = bits(w.run(q, pr.cache("NHD")))
    assert torch.equal(dec, pre[last4])


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_head_subset_invariance(D):
    """R2 across heads: running a subset of the KV heads (whole GQA groups, with their query heads) gives, head for head, the bits of
    the run over all heads -- a head's output depends on its own q / K / V alone, never on how many heads share the launch. Prefill
    (paged and ragged) and decode; a four-group subset and a single group."""
    Hq, Hkv = 32, 8
    g = Hq // Hkv
    pr = Problem([300, 1, 1000, 64], [700, 2500, 2500, 3000], Hq, Hkv, D, 16, seed=16)
    full_pre = bits(run_paged_prefill(pr))
    full_dec, last = run_decode(pr)
    full_dec = bits(full_dec)
    for kv_sel in ([1, 3, 4, 6], [5]):
        q_sel = [j * g + r for j in kv_sel for r in range(g)]
        sub = Problem(
            pr.q_lens, pr.kv_lens, len(q_sel), len(kv_sel), D, 16, seed=17
        )  # another pool and page table
        sub.q = pr.q[:, q_sel].contiguous()
        sub.k_rag = pr.k_rag[:, kv_sel].contiguous()
        sub.v_rag = pr.v_rag[:, kv_sel].contiguous()
        sub = _repack(sub)
        assert torch.equal(bits(run_paged_prefill(sub)), full_pre[:, q_sel]), (
            D,
            kv_sel,
            "paged prefill",
        )
        assert torch.equal(bits(run_ragged_prefill(sub)), full_pre[:, q_sel]), (
            D,
            kv_sel,
            "ragged prefill",
        )
        dec, _ = run_decode(sub)
        assert torch.equal(bits(dec), full_dec[:, q_sel]), (D, kv_sel, "decode")


@needs_device
def test_sm_count_and_grid_do_not_change_bits():
    """R3: the planner's unit kind depends on the SM count and the launch's persistent grid; neither reaches the bits."""
    from flashinfer.attention.batch_invariant import engine

    pr = Problem([256, 1000, 1], [3000, 2500, 8192], 32, 8, 128, 16, seed=7)
    ref = bits(run_paged_prefill(pr))
    cfg = engine.default_config(D=128)
    for sm in (1, 8, 148, 1000):
        planned = engine.plan_attention(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_last,
            32,
            8,
            128,
            16,
            -1,
            cfg,
            None,
            pr.device,
            sm_count=sm,
        )
        out = engine.run_attention(
            planned,
            pr.q,
            pr.k_nhd,
            pr.v_nhd,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(128),
            -1,
            "NHD",
            None,
            cfg,
        )
        assert torch.equal(bits(out), ref), sm
    from dataclasses import replace

    for grid in (1, 3, 64):
        c = replace(cfg, grid=grid)
        planned = engine.plan_attention(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_last,
            32,
            8,
            128,
            16,
            -1,
            c,
            None,
            pr.device,
        )
        out = engine.run_attention(
            planned,
            pr.q,
            pr.k_nhd,
            pr.v_nhd,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(128),
            -1,
            "NHD",
            None,
            c,
        )
        assert torch.equal(bits(out), ref), grid


@needs_device
@pytest.mark.parametrize("decode", [True, False])
def test_run_attention_runs_the_plan_s_kv_indptr(decode):
    """The plan owns the page-table offsets: the descriptor table carries every request's first page-table entry and page count
    next to its query offset and KV length, the kernels run with the plan's own kv_indptr, and run_attention accepts the array the
    plan was built from or an equal copy (host or device) and rejects one that differs or has another length. The bits do not
    depend on which equal tensor the caller passes."""
    from flashinfer.attention.batch_invariant import engine

    D = 128
    pr = (
        Problem([1] * 6, [900, 1500, 2100, 300, 4096, 777], 32, 8, D, 16, seed=23)
        if decode
        else Problem([200, 33, 1000], [2000, 500, 1000], 32, 8, D, 16, seed=24)
    )
    cfg = engine.default_config(D=D)
    planned = engine.plan_attention(
        pr.qo_indptr, pr.kv_indptr, pr.kv_last, 32, 8, D, 16, -1, cfg, None, pr.device
    )
    assert planned.kv_indptr is not None
    assert torch.equal(planned.kv_indptr, pr.kv_indptr)
    assert planned.kv_indptr.data_ptr() != pr.kv_indptr.data_ptr()  # a snapshot

    def run(plan, kv_indptr):
        return bits(
            engine.run_attention(
                plan,
                pr.q,
                pr.k_nhd,
                pr.v_nhd,
                kv_indptr,
                pr.kv_indices,
                1.0 / math.sqrt(D),
                -1,
                "NHD",
                None,
                cfg,
            )
        )

    ref = run(planned, pr.kv_indptr)
    wrapper = run_decode(pr)[0] if decode else run_paged_prefill(pr)
    assert torch.equal(ref, bits(wrapper))
    assert torch.equal(run(planned, planned.kv_indptr), ref)  # the snapshot itself
    assert torch.equal(run(planned, pr.kv_indptr.clone()), ref)  # an equal copy
    assert torch.equal(run(planned, pr.kv_indptr.cpu()), ref)  # the host array
    from_host = engine.plan_attention(
        pr.qo_indptr.cpu(),
        pr.kv_indptr.cpu(),
        pr.kv_last.cpu(),
        32,
        8,
        D,
        16,
        -1,
        cfg,
        None,
        pr.device,
    )  # a plan built from host arrays (the wrappers' way) runs with the device array
    assert torch.equal(run(from_host, pr.kv_indptr), ref)
    with pytest.raises(ValueError, match="differs from the plan"):
        run(
            planned, pr.kv_indptr + 1
        )  # the same page counts at moved offsets: another page table
    with pytest.raises(ValueError, match="entries at run_attention"):
        run(planned, pr.kv_indptr[:-1])


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_config_agreement(D):
    """R3: every member of the configuration space (ring depth, unit kind, softmax warpgroups, fold placement, small-unit body)
    gives the same bits as the wrapper's pick; at D = 64 the paired placement too (two Q tiles per CTA), on a batch large enough
    to be paired, and at D = 128 on 328 KB parts (pairing forced with an SM count of one: the problem's units would not fill four
    per SM; its rings, the split kind with both fold placements). The whole space at D = 128 / 256 (108 / 36 points); every 7th
    point of the 252 at D = 64 (each distinct kernel is a compile)."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.swaps.operands import arch_smem_cap

    if D == 64:
        pr = Problem([2048, 2048, 1], [4096, 3000, 1000], 32, 8, D, 16, seed=8)
    else:
        pr = Problem([256, 1, 1000, 1], [3000, 2500, 1000, 5000], 32, 8, D, 16, seed=8)
    ref = bits(run_paged_prefill(pr))
    space = engine.all_valid_configs(D)
    cfgs = list(space[::7] if D == 64 else space)
    q2_sm = (
        None  # the SM count the paired configurations plan with (None: the device's)
    )
    if D == 64:
        two = replace(engine.default_config(D=D), softmax_wgs=2, q2=True)
        rings = (2, 3) + ((4,) if arch_smem_cap(pr.device) >= (300 << 10) else ())
        cfgs += [replace(two, kv_slots=s) for s in rings]
    elif D == 128 and arch_smem_cap(pr.device) >= (300 << 10):
        two = replace(engine.default_config(D=D), softmax_wgs=2, q2=True)
        q2_sm = 1
        cfgs += [
            replace(two, kv_slots=s, split_policy=p, merge=m)
            for s in (2, 3)
            for p, m in (("auto", "auto"), ("split", "auto"), ("split", "inkernel"))
        ]
    for cfg in cfgs:
        planned = engine.plan_attention(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_last,
            32,
            8,
            D,
            16,
            -1,
            cfg,
            None,
            pr.device,
            sm_count=q2_sm if cfg.q2 else None,
        )
        if cfg.q2:
            assert planned.plan.num_launch is not None, (cfg, planned.plan.num_units)
        out = engine.run_attention(
            planned,
            pr.q,
            pr.k_nhd,
            pr.v_nhd,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(D),
            -1,
            "NHD",
            None,
            cfg,
        )
        assert torch.equal(bits(out), ref), cfg


@needs_device
def test_sliding_window_prefill_equals_decode():
    pr = Problem([256, 1, 2000], [1500, 2500, 5000], 32, 8, 128, 16, seed=9)
    pre = run_paged_prefill(pr, window_left=600)
    dec, last = run_decode(pr, window_left=600)
    assert torch.equal(bits(pre[last]), bits(dec))
    assert torch.equal(bits(pre), bits(run_ragged_prefill(pr, window_left=600)))


def _nan_before(pr: Problem, lo: list) -> Problem:
    """``pr`` with NaN K and V in every page of request ``r`` that lies wholly before key ``lo[r]`` (what a serving engine's null
    block may hold once it replaces the pages before the window)."""
    k, v = pr.k_nhd.clone(), pr.v_nhd.clone()
    idx, ptr = pr.kv_indices.tolist(), pr.kv_indptr.tolist()
    for r, lo_r in enumerate(lo):
        pages = idx[ptr[r] : ptr[r] + lo_r // pr.page]
        k[pages] = float("nan")
        v[pages] = float("nan")
    out = copy.copy(pr)
    out.k_nhd, out.v_nhd = k, v
    return out


# requests whose window-start tile (128 keys) holds pages wholly before the window, for the first query token and the last
_WIN_Q, _WIN_KV = [8, 1, 300], [1000, 1201, 2000]


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("Hq,Hkv", [(8, 1), (32, 8), (32, 2)])
def test_sliding_window_ignores_nan_pages_before_the_window(D, Hq, Hkv):
    """A unit's first tile starts at the 128-key tile holding its window's first key, so it reads keys before the window; their
    weight is +0 and their V rows are zeroed, so a NaN page there (flashinfer#10195) leaves the bits of the clean cache. Paged prefill
    (one-warpgroup body) and decode (the Swaps body at g <= 8, the row body at g = 16), windows of 127 and 600 keys."""
    pr = Problem(_WIN_Q, _WIN_KV, Hq, Hkv, D, 16, seed=31)
    for win in (127, 600):
        lo = [kv - q - win for q, kv in zip(_WIN_Q, _WIN_KV, strict=True)]
        lo_dec = [kv - 1 - win for kv in _WIN_KV]
        if win == 127:  # a whole page between the tile start and the window start
            assert all(x // 16 * 16 > x // 128 * 128 for x in lo + lo_dec)
        pre = run_paged_prefill(_nan_before(pr, lo), window_left=win)
        assert torch.equal(bits(pre), bits(run_paged_prefill(pr, window_left=win)))
        dec, _ = run_decode(_nan_before(pr, lo_dec), window_left=win)
        assert torch.equal(bits(dec), bits(run_decode(pr, window_left=win)[0]))


@needs_device
@pytest.mark.parametrize("D,page", [(64, 1), (128, 2), (256, 4)])
def test_small_pages_sliding_window_ignores_nan_pages_before_the_window(D, page):
    """The same at pages of 1 to 4 keys (the split placement of the K / V boxes, and the gather decode body at g <= 8):
    paged prefill and decode on the row body (g = 16) and the Swaps path (g = 2)."""
    for Hq, Hkv in ((32, 2), (16, 8)):
        pr = Problem(_WIN_Q, _WIN_KV, Hq, Hkv, D, page, seed=33)
        for win in (127, 600):
            lo = [kv - q - win for q, kv in zip(_WIN_Q, _WIN_KV, strict=True)]
            lo_dec = [kv - 1 - win for kv in _WIN_KV]
            pre = run_paged_prefill(_nan_before(pr, lo), window_left=win)
            assert torch.equal(bits(pre), bits(run_paged_prefill(pr, window_left=win)))
            dec, _ = run_decode(_nan_before(pr, lo_dec), window_left=win)
            assert torch.equal(bits(dec), bits(run_decode(pr, window_left=win)[0]))


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_paired_sliding_window_ignores_nan_pages_before_the_window(D):
    """The paired placement streams one K / V tile range for two Q tiles of a request: the V rows before the earlier tile's window
    are zeroed (flashinfer#10195), and the bits are the one-warpgroup body's on the clean cache."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.swaps.operands import arch_smem_cap

    big = arch_smem_cap(torch.device("cuda")) >= (300 << 10)
    if not engine.Q2_RING[D][big]:
        pytest.skip(f"the paired placement at D = {D} needs a 328 KB part")
    cfg = replace(
        engine.default_config(D=D),
        softmax_wgs=2,
        q2=True,
        kv_slots=engine.Q2_RING[D][big],
    )
    pr = Problem(_WIN_Q, _WIN_KV, 32, 8, D, 16, seed=32)
    for win in (127, 600):
        lo = [kv - q - win for q, kv in zip(_WIN_Q, _WIN_KV, strict=True)]
        bad = _nan_before(pr, lo)
        planned = engine.plan_attention(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_last,
            32,
            8,
            D,
            16,
            win,
            cfg,
            None,
            pr.device,
            sm_count=1,
        )
        assert planned.plan.num_launch is not None  # paired
        out = engine.run_attention(
            planned,
            bad.q,
            bad.k_nhd,
            bad.v_nhd,
            bad.kv_indptr,
            bad.kv_indices,
            1.0 / math.sqrt(D),
            win,
            "NHD",
            None,
            cfg,
        )
        assert torch.equal(bits(out), bits(run_paged_prefill(pr, window_left=win)))


def _paired_d128(engine):
    """The paired placement's configuration at D = 128 (the wrapper's pick on 328 KB parts)."""
    from dataclasses import replace

    return replace(
        engine.default_config(D=128),
        softmax_wgs=2,
        q2=True,
        kv_slots=engine.Q2_RING[128][True],
    )


@needs_device
def test_paired_d128_sm_count_and_grid_do_not_change_bits():
    """R3 for the paired placement at D = 128: the SM count decides whether the batch pairs at all (below four units per SM the
    one-warpgroup body runs) and the unit kind, the grid how many CTAs walk the pairs; none of it reaches the bits."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.swaps.operands import arch_smem_cap

    pr = Problem([256, 1000, 1], [3000, 2500, 8192], 32, 8, 128, 16, seed=7)
    if arch_smem_cap(pr.device) < (300 << 10):
        pytest.skip("the paired placement at D = 128 needs a 328 KB part")
    ref = bits(run_paged_prefill(pr))
    cfg = _paired_d128(engine)
    paired = set()
    for sm in (1, 8, 148, 1000):
        planned = engine.plan_attention(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_last,
            32,
            8,
            128,
            16,
            -1,
            cfg,
            None,
            pr.device,
            sm_count=sm,
        )
        paired.add(planned.plan.num_launch is not None)
        out = engine.run_attention(
            planned,
            pr.q,
            pr.k_nhd,
            pr.v_nhd,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(128),
            -1,
            "NHD",
            None,
            cfg,
        )
        assert torch.equal(bits(out), ref), sm
    assert paired == {True, False}  # both the paired kernel and the fallback body ran
    for grid in (1, 3, 64):
        c = replace(cfg, grid=grid)
        planned = engine.plan_attention(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_last,
            32,
            8,
            128,
            16,
            -1,
            c,
            None,
            pr.device,
            sm_count=1,
        )
        assert planned.plan.num_launch is not None
        out = engine.run_attention(
            planned,
            pr.q,
            pr.k_nhd,
            pr.v_nhd,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(128),
            -1,
            "NHD",
            None,
            c,
        )
        assert torch.equal(bits(out), ref), grid


@needs_device
def test_paired_d128_ragged_window_and_pages():
    """The paired placement at D = 128 over the ragged layout, a sliding window (the union of the two tiles' key ranges) and page
    sizes 1 and 128 gives the one-warpgroup body's bits; tail tiles of at most 32 live rows take the full-row path there."""
    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.swaps.operands import arch_smem_cap

    if arch_smem_cap(torch.device("cuda")) < (300 << 10):
        pytest.skip("the paired placement at D = 128 needs a 328 KB part")
    cfg = _paired_d128(engine)

    def paired(pr, ragged=False, window_left=-1):
        planned = engine.plan_attention(
            pr.qo_indptr,
            pr.kv_indptr_rag if ragged else pr.kv_indptr,
            pr.kv_last,
            pr.Hq,
            pr.Hkv,
            128,
            pr.page,
            window_left,
            cfg,
            None,
            pr.device,
            sm_count=1,
            ragged=ragged,
        )
        assert planned.plan.num_launch is not None
        if ragged:
            k, v = pr.ragged("NHD")
            return engine.run_attention(
                planned,
                pr.q,
                k,
                v,
                pr.kv_indptr_rag,
                torch.zeros(1, dtype=torch.int32, device=pr.device),
                1.0 / math.sqrt(128),
                window_left,
                "NHD",
                None,
                cfg,
                ragged=True,
            )
        return engine.run_attention(
            planned,
            pr.q,
            pr.k_nhd,
            pr.v_nhd,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(128),
            window_left,
            "NHD",
            None,
            cfg,
        )

    pr = Problem([264, 33, 1, 129], [3000, 2500, 1000, 5000], 32, 8, 128, 16, seed=15)
    ref = bits(run_paged_prefill(pr))
    assert torch.equal(bits(paired(pr)), ref)
    assert torch.equal(bits(paired(pr, ragged=True)), ref)
    pr = Problem([256, 1, 2000], [1500, 2500, 5000], 32, 8, 128, 16, seed=9)
    ref = bits(run_paged_prefill(pr, window_left=600))
    assert torch.equal(bits(paired(pr, window_left=600)), ref)
    for page in (1, 128):
        pr = Problem([256, 1, 700], [3000, 2500, 1000], 32, 8, 128, page, seed=14)
        assert torch.equal(bits(paired(pr)), bits(run_paged_prefill(pr)))


@needs_device
def test_wrapper_default_pairs_by_group_at_d64():
    """The wrappers' default: the paired placement for prefill and ragged batches at D = 64 whose GQA group reaches
    ``engine.Q2_DEFAULT_MIN_GROUP``; the one-warpgroup body for smaller groups, decode, and every batch at D = 128 (where the placement is
    an explicit configuration). The table is the measured-faster body per (layout, group) on SM107."""
    from flashinfer.attention.batch_invariant import engine

    assert engine.Q2_DEFAULT_DIMS == (64,)
    assert engine.Q2_DEFAULT_MIN_GROUP == {64: 4}
    ws = workspace(torch.device("cuda"))
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    for D, Hq, expect in (
        (64, 32, True),
        (64, 16, False),
        (64, 8, False),
        (128, 32, False),
    ):
        pr = Problem([300, 1], [1000, 600], Hq, 8, D, 16, seed=22)
        paged = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            ws, "NHD", batch_invariant=True
        )
        paged.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            Hq,
            8,
            D,
            16,
            causal=True,
            **kw,
        )
        ragged = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            ws, "NHD", batch_invariant=True
        )
        ragged.plan(pr.qo_indptr, pr.kv_indptr_rag, Hq, 8, D, causal=True, **kw)
        dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws, "NHD", batch_invariant=True
        )
        dec.plan(pr.kv_indptr, pr.kv_indices, pr.kv_last, Hq, 8, D, 16, **kw)
        assert paged._batch_invariant._config.q2 == expect, (D, Hq)
        assert ragged._batch_invariant._config.q2 == expect, (D, Hq)
        assert not dec._batch_invariant._config.q2, (D, Hq)


# ------------------------------------------------------------------------------------------------------ the LSE member
def _both(res):
    out, lse = res
    assert lse.dtype == torch.float32
    return bits(out), bits(lse)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("Hq,Hkv", [(32, 8), (8, 8)])
def test_lse_matches_reference(D, Hq, Hkv):
    pr = Problem([300, 1000, 64], [700, 2500, 3000], Hq, Hkv, D, 16, seed=1)
    _, ref = reference(pr, return_lse=True)
    tol = 1e-3 * max(1.0, ref.abs().max().item())
    _, ln = run_paged_prefill(pr, run_kw=dict(LSE, lse_base="ln"))
    _, log2 = run_paged_prefill(pr, run_kw=LSE)
    assert ln.shape == log2.shape == (sum(pr.q_lens), Hq)
    assert not torch.isnan(ln).any() and not torch.isnan(log2).any()
    assert (ln - ref).abs().max().item() < tol
    assert (log2 - ref / math.log(2.0)).abs().max().item() < tol / math.log(2.0)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_lse_request_leaves_output_bits(D, kind):
    """The LSE reads the ``(m, l)`` that normalise the output: the output bits are the same without it, with it in base 2
    and (prefill) in base e."""
    pr = Problem([1] * 6, [1024, 4096, 33, 700, 2500, 1], 32, 8, D, 16, seed=40)
    w, args, _, _ = _wrapper_case(kind, pr)
    plain = bits(w.run(*args)).clone()
    out, lse = w.run(*args, return_lse=True)
    assert torch.equal(bits(out), plain)
    out_r, lse_r = w.run_return_lse(*args)
    assert torch.equal(bits(out_r), plain) and torch.equal(bits(lse_r), bits(lse))
    if kind:
        out_e, _ = w.run(*args, return_lse=True, lse_base="ln")
        assert torch.equal(bits(out_e), plain)
    # prefill-shaped units (fused multi-chunk, the paired placement at D = 64)
    big = Problem([2048, 300, 1], [4096, 700, 3000], 32, 8, D, 16, seed=41)
    plain = bits(run_paged_prefill(big))
    for base in ("log2", "ln"):
        out, _ = run_paged_prefill(big, run_kw=dict(LSE, lse_base=base))
        assert torch.equal(bits(out), plain), base


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_lse_prefill_equals_decode_equals_ragged(D, layout):
    """R4 for the LSE: a token's LSE is the same bits as a paged prefill row, a ragged prefill row, a decode step and a row of
    a multi-token decode."""
    pr = Problem([256, 4, 1024, 33], [1500, 2500, 1024, 4096], 32, 8, D, 16, seed=2)
    out, lse = _both(run_paged_prefill(pr, layout, run_kw=LSE))
    out_r, lse_r = _both(run_ragged_prefill(pr, layout, run_kw=LSE))
    assert torch.equal(out, out_r) and torch.equal(lse, lse_r)
    (dec, dec_lse), last = run_decode(pr, layout, run_kw=LSE)
    assert torch.equal(bits(dec), out[last]) and torch.equal(bits(dec_lse), lse[last])
    q_len = 4
    last4 = torch.cat(
        [
            torch.arange(
                int(pr.qo_indptr[i + 1]) - q_len,
                int(pr.qo_indptr[i + 1]),
                device=pr.device,
            )
            for i in range(4)
        ]
    )
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), layout, batch_invariant=True
    )
    w.plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=q_len,
    )
    mtd, mtd_lse = _both(w.run(pr.q[last4].contiguous(), pr.cache(layout), **LSE))
    assert mtd_lse.shape == (4 * q_len, pr.Hq)
    assert torch.equal(mtd, out[last4]) and torch.equal(mtd_lse, lse[last4])


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_lse_batch_permutation_and_subbatch_invariance(D):
    """R2 for the LSE: a request's LSE bits do not depend on its neighbours, its position in the batch or the batch size."""
    q_lens, kv_lens = [300, 1000, 64, 2048, 1], [700, 2500, 3000, 2048, 5000]
    pr = Problem(q_lens, kv_lens, 32, 8, D, 16, seed=5)
    out, full = _both(run_paged_prefill(pr, run_kw=LSE))
    rows = [
        slice(int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1]))
        for i in range(len(q_lens))
    ]
    kv = [
        slice(int(pr.kv_indptr_rag[i]), int(pr.kv_indptr_rag[i + 1]))
        for i in range(len(q_lens))
    ]
    for i in (0, 2, 4):
        single = Problem([q_lens[i]], [kv_lens[i]], 32, 8, D, 16, seed=5)
        single.q = pr.q[rows[i]].clone()
        single.k_rag = pr.k_rag[kv[i]].clone()
        single.v_rag = pr.v_rag[kv[i]].clone()
        o1, l1 = _both(run_ragged_prefill(single, run_kw=LSE))
        assert torch.equal(l1, full[rows[i]]) and torch.equal(o1, out[rows[i]]), i
    perm = [3, 0, 4, 1, 2]
    pp = Problem(
        [q_lens[i] for i in perm], [kv_lens[i] for i in perm], 32, 8, D, 16, seed=5
    )
    pp.q = torch.cat([pr.q[rows[i]] for i in perm]).contiguous()
    pp.k_rag = torch.cat([pr.k_rag[kv[i]] for i in perm]).contiguous()
    pp.v_rag = torch.cat([pr.v_rag[kv[i]] for i in perm]).contiguous()
    _, permuted = _both(run_ragged_prefill(pp, run_kw=LSE))
    off = 0
    for i in perm:
        n = q_lens[i]
        assert torch.equal(permuted[off : off + n], full[rows[i]]), i
        off += n


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_lse_decode_batch_invariance(D):
    """R2 for decode: a request's LSE in a batch of one (a fresh page table) and in a batch of eight is the same bits."""
    kv = [1024, 4096, 33, 700, 2500, 8192, 1, 1500]
    pr = Problem([1] * 8, kv, 32, 8, D, 16, seed=6)
    (_, lse8), _ = run_decode(pr, run_kw=LSE)
    for i in (0, 1, 5, 6):
        one = Problem([1], [kv[i]], 32, 8, D, 16, seed=100 + i)
        one.q = pr.q[i : i + 1].clone()
        one.k_rag = pr.k_rag[
            int(pr.kv_indptr_rag[i]) : int(pr.kv_indptr_rag[i + 1])
        ].clone()
        one.v_rag = pr.v_rag[
            int(pr.kv_indptr_rag[i]) : int(pr.kv_indptr_rag[i + 1])
        ].clone()
        one = _repack(one)
        (_, lse1), _ = run_decode(one, run_kw=LSE)
        assert torch.equal(bits(lse1), bits(lse8[i : i + 1])), i


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_lse_chunked_prefill_equals_full(D):
    """R4 for incremental prefill: the LSE of a token is the same bits whether its request is prefilled in one shot or in two
    chunks (the second over the first's cached keys)."""
    kv = [1700, 1000]
    cut = [700, 512]
    full = Problem(kv, kv, 32, 8, D, 16, seed=12)
    _, lse_full = _both(run_paged_prefill(full, run_kw=LSE))
    rows = [slice(int(full.qo_indptr[i]), int(full.qo_indptr[i + 1])) for i in range(2)]
    kv_off = [int(full.kv_indptr_rag[i]) for i in range(2)]
    c1 = Problem(cut, cut, 32, 8, D, 16, seed=13)
    c1.q = torch.cat([full.q[rows[i]][: cut[i]] for i in range(2)]).contiguous()
    c1.k_rag = torch.cat(
        [full.k_rag[kv_off[i] : kv_off[i] + cut[i]] for i in range(2)]
    ).contiguous()
    c1.v_rag = torch.cat(
        [full.v_rag[kv_off[i] : kv_off[i] + cut[i]] for i in range(2)]
    ).contiguous()
    c1 = _repack(c1)
    c2 = Problem([kv[i] - cut[i] for i in range(2)], kv, 32, 8, D, 16, seed=14)
    c2.q = torch.cat([full.q[rows[i]][cut[i] :] for i in range(2)]).contiguous()
    c2.k_rag, c2.v_rag = full.k_rag.clone(), full.v_rag.clone()
    c2 = _repack(c2)
    for prob, part in ((c1, 0), (c2, 1)):
        _, lse_p = _both(run_paged_prefill(prob, run_kw=LSE))
        _, lse_r = _both(run_ragged_prefill(prob, run_kw=LSE))
        off = 0
        for i in range(2):
            n = cut[i] if part == 0 else kv[i] - cut[i]
            ref = (
                lse_full[rows[i]][: cut[i]]
                if part == 0
                else lse_full[rows[i]][cut[i] :]
            )
            assert torch.equal(lse_p[off : off + n], ref), (D, part, i, "paged")
            assert torch.equal(lse_r[off : off + n], ref), (D, part, i, "ragged")
            off += n


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_lse_config_agreement(D):
    """R3 for the LSE: every kernel site that holds a row's final ``(m, l)`` stores the same bits -- the fused unit's epilogue,
    the fixup kernel, the in-kernel fold, the Swaps body and (D = 64) the paired placement -- over the configuration space on a
    prefill-shaped and a decode-shaped batch, in both bases; the output bits stay the wrapper's."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.swaps.operands import arch_smem_cap

    if D == 64:
        prefill = Problem([2048, 2048, 1], [4096, 3000, 1000], 32, 8, D, 16, seed=8)
    else:
        prefill = Problem(
            [256, 1, 1000, 1], [3000, 2500, 1000, 5000], 32, 8, D, 16, seed=8
        )
    decode = Problem([1] * 6, [1024, 4096, 33, 700, 2500, 1], 32, 8, D, 16, seed=42)
    space = engine.all_valid_configs(D)
    cfgs = list(space[::7] if D == 64 else space)
    if D == 64:
        two = replace(engine.default_config(D=D), softmax_wgs=2, q2=True)
        rings = (2, 3) + ((4,) if arch_smem_cap(prefill.device) >= (300 << 10) else ())
        cfgs += [replace(two, kv_slots=s) for s in rings]
    sites = set()
    for pr in (prefill, decode):
        ref = {
            base: _both(run_paged_prefill(pr, run_kw=dict(LSE, lse_base=base)))
            for base in ("log2", "ln")
        }
        for n, cfg in enumerate(cfgs):
            planned = engine.plan_attention(
                pr.qo_indptr,
                pr.kv_indptr,
                pr.kv_last,
                32,
                8,
                D,
                16,
                -1,
                cfg,
                None,
                pr.device,
            )
            plan = planned.plan
            swaps = cfg.small == "swap" and engine.swaps_n_pad(plan) > 0
            body = "swaps" if swaps else "row"
            if any(d[6] == 0 for d in plan.desc):
                sites.add(f"{body}-fused")
            if plan.fixup_groups:
                sites.add(f"{body}-fixup")
            if any(plan.group_inkernel):
                sites.add(f"{body}-inkernel")
            if cfg.q2 and plan.num_launch is not None:
                sites.add("paired")
            for base in ("log2", "ln") if n % 4 == 0 else ("log2",):
                got = engine.run_attention(
                    planned,
                    pr.q,
                    pr.k_nhd,
                    pr.v_nhd,
                    pr.kv_indptr,
                    pr.kv_indices,
                    1.0 / math.sqrt(D),
                    -1,
                    "NHD",
                    None,
                    cfg,
                    return_lse=True,
                    lse_base=base,
                )
                out, lse = _both(got)
                assert torch.equal(out, ref[base][0]), (cfg, base)
                assert torch.equal(lse, ref[base][1]), (cfg, base)
    want = {
        f"{b}-{k}" for b in ("row", "swaps") for k in ("fused", "fixup", "inkernel")
    }
    if D == 64:
        want.add("paired")
    assert sites >= want, want - sites


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_lse_natural_log_is_the_declared_multiply(D):
    """``lse_base="ln"`` is ``mul.rn(lse2, fp32(ln 2))`` of the base-2 bits, formed in the kernel: IEEE ``mul`` on the host
    reproduces it bit for bit."""
    from flashinfer.attention.batch_invariant.spec import LN2

    pr = Problem([300, 1, 1000, 64], [700, 2500, 2500, 3000], 32, 8, D, 16, seed=43)
    ln2 = torch.tensor(LN2, dtype=torch.float32)
    for run in (run_paged_prefill, run_ragged_prefill):
        _, log2 = run(pr, run_kw=LSE)
        _, ln = run(pr, run_kw=dict(LSE, lse_base="ln"))
        assert torch.equal(bits(log2.cpu() * ln2), bits(ln.cpu()))


@needs_device
@pytest.mark.parametrize("kind", [1, 2], ids=["paged", "ragged"])
def test_lse_layouts_and_buffers(kind):
    """``lse_layout="HN"`` is the ``(total_q, Hq)`` bits transposed; a caller's ``lse`` buffer is written in place and returned."""
    pr = Problem([300, 1, 64], [700, 2500, 3000], 32, 8, 128, 16, seed=44)
    w, args, _, _ = _wrapper_case(kind, pr)
    total_q = sum(pr.q_lens)
    for base in ("log2", "ln"):
        out, nh = w.run(*args, return_lse=True, lse_base=base)
        assert nh.shape == (total_q, pr.Hq)
        _, hn = w.run(*args, return_lse=True, lse_base=base, lse_layout="HN")
        assert hn.shape == (pr.Hq, total_q) and hn.is_contiguous()
        assert torch.equal(bits(hn), bits(nh.t().contiguous()))
        buf = torch.full((total_q, pr.Hq), float("nan"), device=pr.device)
        out_b = torch.empty_like(pr.q)
        res = w.run(*args, out=out_b, lse=buf, return_lse=True, lse_base=base)
        assert res[0] is out_b and res[1] is buf
        assert torch.equal(bits(buf), bits(nh)) and torch.equal(bits(out_b), bits(out))
        buf_hn = torch.full((pr.Hq, total_q), float("nan"), device=pr.device)
        res = w.run(*args, lse=buf_hn, return_lse=True, lse_base=base, lse_layout="HN")
        assert res[1] is buf_hn and torch.equal(bits(buf_hn), bits(hn))
    # an lse buffer without return_lse is not used, as on the other backends
    untouched = torch.full((total_q, pr.Hq), float("nan"), device=pr.device)
    res = w.run(*args, lse=untouched)
    assert isinstance(res, torch.Tensor) and bool(torch.isnan(untouched).all())


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_lse_deprecated_forward_and_decode_buffer(kind):
    pr = Problem([1] * 4, [17, 700, 2500, 1], 8, 2, 128, 16, seed=45)
    w, args, _, _ = _wrapper_case(kind, pr)
    out, lse = w.run_return_lse(*args)
    assert lse.shape == (4, 8)
    buf = torch.full((4, 8), float("nan"), device=pr.device)
    res = w.run(*args, lse=buf, return_lse=True)
    assert res[1] is buf and torch.equal(bits(buf), bits(lse))
    options = {} if kind == 0 else {"causal": True}
    out_f, lse_f = w.forward_return_lse(*args, **options)
    assert torch.equal(bits(out_f), bits(out)) and torch.equal(bits(lse_f), bits(lse))


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_lse_graph_replay(D):
    """A CUDA graph captured after ``plan()`` replays the output and the LSE (kernel and fixup nodes)."""
    pr = Problem([512, 7, 1000, 1], [4096, 1025, 1000, 6000], 32, 8, D, 16, seed=4)
    ref_out, ref_lse = _both(run_paged_prefill(pr, run_kw=dict(LSE, lse_base="ln")))
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    out = torch.empty_like(pr.q)
    lse = torch.empty(pr.q.shape[0], pr.Hq, dtype=torch.float32, device=pr.device)
    kw = dict(out=out, lse=lse, return_lse=True, lse_base="ln")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        w.run(pr.q, pr.cache("NHD"), **kw)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            w.run(pr.q, pr.cache("NHD"), **kw)
    torch.cuda.synchronize()
    for _ in range(3):
        out.zero_()
        lse.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(out), ref_out) and torch.equal(bits(lse), ref_lse)


@needs_device
def test_lse_sliding_window():
    pr = Problem([256, 1, 2000], [1500, 2500, 5000], 32, 8, 128, 16, seed=9)
    out, lse = _both(run_paged_prefill(pr, window_left=600, run_kw=LSE))
    (dec, dec_lse), last = run_decode(pr, window_left=600, run_kw=LSE)
    assert torch.equal(bits(dec), out[last]) and torch.equal(bits(dec_lse), lse[last])
    _, lse_r = _both(run_ragged_prefill(pr, window_left=600, run_kw=LSE))
    assert torch.equal(lse_r, lse)
    assert not torch.equal(lse, _both(run_paged_prefill(pr, run_kw=LSE))[1])
    _, ref = reference(pr, window_left=600, return_lse=True)
    _, ln = run_paged_prefill(pr, window_left=600, run_kw=dict(LSE, lse_base="ln"))
    assert (ln - ref).abs().max().item() < 1e-3 * max(1.0, ref.abs().max().item())


@needs_device
def test_lse_rows_are_never_empty():
    """Every row of the class sees at least its own key: a request with more query tokens than keys is refused at ``plan()``
    and a request without query tokens has no LSE row. The term's value at the fold's init state ``(-inf, +0)`` is ``-inf``
    (``lg2.approx.ftz(+0) = -inf``, ``mul.rn(-inf, c) = -inf``), the value a row without keys would take."""
    from flashinfer.batch_invariant.sampling.mufu_device import lg2_device

    probe = lg2_device(torch.tensor([0.0, 1.0]))
    assert torch.equal(bits(probe), bits(torch.tensor([float("-inf"), 0.0])))
    c = torch.tensor(128**-0.5 / math.log(2.0), dtype=torch.float32)
    assert (torch.tensor(float("-inf")) * c + probe[0]).item() == float("-inf")
    pr = Problem([4], [3], 8, 2, 128, 16, seed=46)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        _wrapper_case(1, pr)
    # a request without query tokens between two others: its neighbours' rows are the rows of the batch without it
    with_empty = Problem([5, 0, 1], [40, 9, 700], 8, 2, 128, 16, seed=47)
    out, lse = run_ragged_prefill(with_empty, run_kw=LSE)
    assert lse.shape == (6, 8) and bool(torch.isfinite(lse).all())
    without = Problem([5, 1], [40, 700], 8, 2, 128, 16, seed=47)
    without.q = with_empty.q
    without.k_rag = torch.cat([with_empty.k_rag[:40], with_empty.k_rag[49:]])
    without.v_rag = torch.cat([with_empty.v_rag[:40], with_empty.v_rag[49:]])
    out2, lse2 = run_ragged_prefill(without, run_kw=LSE)
    assert torch.equal(bits(out2), bits(out)) and torch.equal(bits(lse2), bits(lse))
    empty = Problem([], [], 8, 2, 128, 16, seed=38)
    for kind in range(3):
        w, args, _, _ = _wrapper_case(kind, empty)
        out, lse = w.run(*args, return_lse=True)
        assert out.shape == (0, 8, 128) and lse.shape == (0, 8)


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_lse_buffer_refusals(kind):
    """A caller's ``lse`` buffer must be a contiguous fp32 tensor of the layout's shape on the wrapper's device whose bytes are
    disjoint from the output, the queries and the KV cache; anything else raises and the plan stays usable."""
    pr = Problem([1] * 4, [17, 700, 2500, 1], 8, 2, 128, 16, seed=48)
    w, args, _, _ = _wrapper_case(kind, pr)
    out, lse = w.run(*args, return_lse=True)
    expected = (bits(out).clone(), bits(lse).clone())
    dev = pr.device
    k = args[1][0] if kind < 2 else args[1]
    out_buf = torch.empty_like(pr.q)
    bad = [
        torch.empty(4, 8, dtype=torch.float64, device=dev),
        torch.empty(4, 8, dtype=torch.bfloat16, device=dev),
        torch.empty(8, 4, dtype=torch.float32, device=dev),
        torch.empty(32, dtype=torch.float32, device=dev),
        torch.empty(4, 16, dtype=torch.float32, device=dev)[:, ::2],
        torch.empty(4, 8, dtype=torch.float32),
        pr.q.view(torch.float32).reshape(-1)[:32].view(4, 8),
        k.view(torch.float32).reshape(-1)[:32].view(4, 8),
    ]
    for buf in bad:
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            w.run(*args, lse=buf, return_lse=True)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.run(
            *args,
            out=out_buf,
            lse=out_buf.view(torch.float32).reshape(-1)[:32].view(4, 8),
            return_lse=True,
        )
    if kind:
        with pytest.raises(ValueError):
            w.run(*args, return_lse=True, lse_base="log10")
        with pytest.raises(ValueError):
            w.run(*args, return_lse=True, lse_layout="NHD")
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            w.run(
                *args,
                lse=torch.empty(4, 8, dtype=torch.float32, device=dev),
                return_lse=True,
                lse_layout="HN",
            )
    # a strided q is packed into a copy for the kernels: a buffer over the caller's own q storage is refused all the same
    # (the store would change the caller's queries), a disjoint one is written
    wide = torch.zeros(4, 8, 256, dtype=torch.bfloat16, device=dev)
    q_strided = wide[:, :, ::2]
    q_strided.copy_(args[0])
    assert not q_strided.is_contiguous()
    strided_args = (q_strided,) + tuple(args[1:])
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.run(
            *strided_args,
            lse=wide.view(torch.float32).reshape(-1)[:32].view(4, 8),
            return_lse=True,
        )
    assert torch.equal(bits(q_strided), bits(args[0]))
    lse_buf = torch.empty(4, 8, dtype=torch.float32, device=dev)
    got = w.run(*strided_args, lse=lse_buf, return_lse=True)
    assert got[1] is lse_buf
    assert torch.equal(bits(got[0]), expected[0])
    assert torch.equal(bits(got[1]), expected[1])
    # the page table a run reads is the wrapper's own copy of the planned one
    own = w._batch_invariant._kv_indices
    if own.numel() >= 32:
        saved = own.clone()
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            w.run(*args, lse=own.view(torch.float32)[:32].view(4, 8), return_lse=True)
        assert torch.equal(own, saved)
    # a 4-D q that no view flattens is reshaped into a copy: the same rule for the caller's storage
    base = torch.zeros(2, 2, 8, 128, dtype=torch.bfloat16, device=dev)
    q_4d = base.transpose(0, 1)
    q_4d.copy_(args[0].view(2, 2, 8, 128))
    assert q_4d.reshape(-1, 8, 128).data_ptr() != base.data_ptr()
    args_4d = (q_4d,) + tuple(args[1:])
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.run(
            *args_4d,
            lse=base.view(torch.float32).reshape(-1)[:32].view(4, 8),
            return_lse=True,
        )
    assert torch.equal(bits(q_4d.reshape(-1, 8, 128)), bits(args[0]))
    got = w.run(*args_4d, lse=lse_buf, return_lse=True)
    assert got[1] is lse_buf
    assert torch.equal(bits(got[0]), expected[0])
    assert torch.equal(bits(got[1]), expected[1])
    got = w.run(*args, return_lse=True)
    assert torch.equal(bits(got[0]), expected[0])
    assert torch.equal(bits(got[1]), expected[1])
    from flashinfer.attention.batch_invariant import engine

    planned = engine.plan_attention(
        pr.qo_indptr, pr.kv_indptr, pr.kv_last, 8, 2, 128, 16, -1, None, None, dev
    )
    eargs = (planned, pr.q, pr.k_nhd, pr.v_nhd, pr.kv_indptr, pr.kv_indices)
    eargs += (128**-0.5,)
    for buf in bad[:3]:
        with pytest.raises(ValueError):
            engine.run_attention(*eargs, lse=buf, return_lse=True)
    with pytest.raises(ValueError):
        engine.run_attention(*eargs, return_lse=True, lse_base="e")
    # the engine reads the caller's kv_indices at the launch and compares the caller's kv_indptr with the plan's: an LSE
    # buffer over either is refused and the page table keeps its values; so is one over a table of the plan
    ptr_store = torch.zeros(64, dtype=torch.int32, device=dev)
    idx_store = torch.zeros(pr.kv_indices.numel() + 32, dtype=torch.int32, device=dev)
    indptr = ptr_store[: pr.kv_indptr.numel()].copy_(pr.kv_indptr)
    indices = idx_store[: pr.kv_indices.numel()].copy_(pr.kv_indices)
    targs = (planned, pr.q, pr.k_nhd, pr.v_nhd, indptr, indices, 128**-0.5)
    for store in (ptr_store, idx_store, planned.desc.view(-1)):
        saved = store.clone()
        over = store.view(torch.float32)[:32].view(4, 8)
        with pytest.raises(ValueError, match="page table"):
            engine.run_attention(*targs, lse=over, return_lse=True)
        assert torch.equal(store, saved)
    got = engine.run_attention(*targs, return_lse=True)
    assert torch.equal(bits(got[0]), expected[0])
    assert torch.equal(bits(got[1]), expected[1])


# ------------------------------------------------------------------------------------------------------ attention sinks
def sink_logits(pr: Problem, seed=0, spread=2.0):
    """Per-head sink logits around the LSE of the problems' rows, so a sink holds a visible share of its rows' mass."""
    g = torch.Generator(device="cpu").manual_seed(1000 + seed)
    return (8.0 + torch.randn(pr.Hq, generator=g) * spread).to(pr.device)


def sink_reference(pr: Problem, sinks, window_left=-1):
    """The repository's fp32 sink attention (``sink_attention_unified``) for the output and, next to it, the natural-log LSE
    of the scaled scores with the head's sink logit appended, ``(total_q, Hq)``."""
    from tests.attention.test_helpers.sink_attention_reference import (
        sink_attention_unified,
    )

    # the helper returns the query's dtype: fp32 queries (the bf16 values, exactly) keep the reference unrounded
    out = sink_attention_unified(
        pr.q.float(),
        pr.k_rag,
        pr.v_rag,
        sinks,
        window_left,
        True,
        1.0 / math.sqrt(pr.D),
        mode="varlen",
        qo_indptr=pr.qo_indptr,
        kv_indptr=pr.kv_indptr_rag,
    )
    lses = []
    tok_q = tok_kv = 0
    g = pr.Hq // pr.Hkv
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        q = pr.q[tok_q : tok_q + ql].float()
        k = pr.k_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(pr.D)
        pos = torch.arange(kl - ql, kl, device=pr.device)[:, None]
        key = torch.arange(kl, device=pr.device)[None, :]
        mask = key <= pos
        if window_left >= 0:
            mask &= key >= pos - window_left
        s = s.masked_fill(~mask[None], float("-inf"))
        s = torch.cat([s, sinks.float()[:, None, None].expand(-1, ql, 1)], dim=-1)
        lses.append(torch.logsumexp(s, dim=-1).t())
        tok_q += ql
        tok_kv += kl
    assert out.dtype == torch.float32
    return out, torch.cat(lses)


def _multi_token_decode(pr, q_len, layout="NHD", window_left=-1, **run_kw):
    """The decode wrapper over the last ``q_len`` tokens of every request; returns the result and the rows."""
    rows = torch.cat(
        [
            torch.arange(
                int(pr.qo_indptr[i + 1]) - q_len,
                int(pr.qo_indptr[i + 1]),
                device=pr.device,
            )
            for i in range(len(pr.q_lens))
        ]
    )
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), layout, batch_invariant=True
    )
    w.plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        window_left=window_left,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=q_len,
    )
    return w.run(pr.q[rows].contiguous(), pr.cache(layout), **run_kw), rows


@pytest.mark.parametrize("op", WRAPPERS)
def test_sink_fingerprints_are_pinned(op):
    """The sink member's receipts (output and LSE, per head dim and base) next to the receipts of the class without sinks,
    which do not move."""
    from flashinfer.attention.batch_invariant import spec

    pins = {
        64: "attn-bf16-d64-sink-a239bf124352c39c",
        128: "attn-bf16-d128-sink-08ebe33f73cbe897",
        256: "attn-bf16-d256-sink-97a726a039ac102d",
    }
    lse_pins = {
        (64, "log2"): "attn-bf16-d64-sink-lse-log2-ce5540cea8c9060a",
        (64, "ln"): "attn-bf16-d64-sink-lse-ln-411e595f84dacdf6",
        (128, "log2"): "attn-bf16-d128-sink-lse-log2-d06a4faff7897362",
        (128, "ln"): "attn-bf16-d128-sink-lse-ln-911ada9a2df50aef",
        (256, "log2"): "attn-bf16-d256-sink-lse-log2-fcdaa847d25ab16a",
        (256, "ln"): "attn-bf16-d256-sink-lse-ln-8bd8ede7bafb8ca0",
    }
    assert pins == spec.SINK_FINGERPRINTS and lse_pins == spec.SINK_LSE_FINGERPRINTS
    c = dict(causal=True)
    for D, fp in pins.items():
        assert bi.fingerprint(op, head_dim=D, sinks=True, **c) == fp
        assert bi.fingerprint(op, head_dim=D, sinks=False, **c) == spec.FINGERPRINTS[D]
        assert bi.fingerprint(op, head_dim=D, **c) == spec.FINGERPRINTS[D]
    for (D, base), fp in lse_pins.items():
        assert bi.fingerprint(op, head_dim=D, lse_base=base, sinks=True, **c) == fp
        assert (
            bi.fingerprint(op, head_dim=D, lse_base=base, **c)
            == spec.LSE_FINGERPRINTS[(D, base)]
        )
    with pytest.raises(ValueError):
        bi.fingerprint(op, head_dim=128, sinks="yes", **c)


def test_sink_kernels_have_their_own_names():
    """The sink step is compiled into kernels of their own: a call without sinks loads the kernels it always did."""
    from flashinfer.attention.batch_invariant.blocks import compile as row
    from flashinfer.attention.batch_invariant.swaps import compile as swaps

    assert row.kernel_name(128, 4, 16, 4) == "attn_d128_g4_p16_s4_w1"
    assert row.kernel_name(128, 4, 16, 4, sinks=True) == "attn_d128_g4_p16_s4_w1_sink"
    plain = swaps.kernel_name(128, 8, 16, 8, False, 228 << 10, True)
    assert swaps.kernel_name(128, 8, 16, 8, False, 228 << 10, True, sinks=True) == (
        plain + "_sink"
    )


def test_sink_term_is_declared():
    """The sink step on the row's final ``(m, l)``: ``m' = fmax(mul(m, c), mul(sink, LOG2E))``, the exponentials of the exact
    differences to ``m'``, ``l' = fma(l, a, b)``; the epilogue's normaliser is ``mul(a, div(1, l'))`` and the LSE
    ``add(m', lg2(l'))``. The terms without sinks contain no sink."""
    import struct

    from flashinfer.attention.batch_invariant import spec
    from flashinfer.batch_invariant.fp_interface.term import sexpr

    assert struct.unpack("<I", struct.pack("<f", spec.LOG2E))[0] == 0x3FB8AA3B

    def comm(op, *xs):
        return f"({op} " + " ".join(sorted(xs)) + ")"

    for D, p, win in ((64, 7, -1), (128, 40, -1), (256, 33, 5)):
        s = spec.AttentionSpec(D, T=16, C=32)
        row = spec.RowSpec(p=p, window_left=win, row=1)
        st = s.state(row, 2)
        m, l, o = sexpr(st.m), sexpr(st.l), sexpr(st.o)
        ms = comm("mul", m, "(sym c)")
        s2 = comm("mul", "(sym sink)", f"(const {spec.LOG2E!r})")
        mx = comm("fmax", ms, s2)
        nm = comm("mul", mx, "(const -1.0)")
        a = f"(ex2 {comm('add', ms, nm)})"
        b = f"(ex2 {comm('add', s2, nm)})"
        ls = "(fma " + " ".join(sorted([l, a])) + f" {b})"
        inv = comm("mul", a, f"(div (const 1.0) {ls})")
        out = f"(cvt bf16 {comm('add', comm('mul', o, inv), '(const 0.0)')})"
        assert sexpr(s.output(row, 2, sinks=True)) == out
        lse2 = comm("add", mx, f"(op:lg2 {ls})")
        assert sexpr(s.lse(row, "log2", sinks=True)) == lse2
        assert sexpr(s.lse(row, "ln", sinks=True)) == comm(
            "mul", lse2, f"(const {spec.LN2!r})"
        )
        for plain in (s.output(row, 2), s.lse(row, "log2"), s.lse(row, "ln")):
            assert "sink" not in sexpr(plain)
        assert s.output(row, 2) is not s.output(row, 2, sinks=True)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("Hq,Hkv", [(32, 8), (8, 8)])
def test_sinks_match_reference(D, Hq, Hkv):
    pr = Problem([300, 1000, 64], [700, 2500, 3000], Hq, Hkv, D, 16, seed=1)
    sinks = sink_logits(pr, seed=D)
    ref, ref_lse = sink_reference(pr, sinks)
    out, ln = run_paged_prefill(pr, run_kw=dict(LSE, lse_base="ln", sinks=sinks))
    _, log2 = run_paged_prefill(pr, run_kw=dict(LSE, sinks=sinks))
    err = (out.float() - ref).abs().max().item()
    assert err < 2e-2 + 1e-2 * ref.abs().max().item(), err
    tol = 1e-3 * max(1.0, ref_lse.abs().max().item())
    assert (ln - ref_lse).abs().max().item() < tol
    assert (log2 - ref_lse / math.log(2.0)).abs().max().item() < tol / math.log(2.0)
    # the sinks are in the result: the same batch without them differs, and by more than the tolerance
    plain = run_paged_prefill(pr)
    assert (plain.float() - ref).abs().max().item() > 4 * err


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_sinks_prefill_equals_decode_equals_ragged(D, layout):
    """R4 with sinks: a token's output and LSE are the same bits as a paged prefill row, a ragged prefill row (the wrapper's
    ``_sinks``), a decode step and a row of a multi-token decode."""
    pr = Problem([256, 4, 1024, 33], [1500, 2500, 1024, 4096], 32, 8, D, 16, seed=2)
    sinks = sink_logits(pr, seed=D)
    kw = dict(LSE, sinks=sinks)
    out, lse = _both(run_paged_prefill(pr, layout, run_kw=kw))
    out_r, lse_r = _both(run_ragged_prefill(pr, layout, run_kw=LSE, sinks=sinks))
    assert torch.equal(out, out_r) and torch.equal(lse, lse_r)
    (dec, dec_lse), last = run_decode(pr, layout, run_kw=kw)
    assert torch.equal(bits(dec), out[last]) and torch.equal(bits(dec_lse), lse[last])
    res, last4 = _multi_token_decode(pr, 4, layout, **kw)
    mtd, mtd_lse = _both(res)
    assert torch.equal(mtd, out[last4]) and torch.equal(mtd_lse, lse[last4])
    assert not torch.equal(out, bits(run_paged_prefill(pr, layout)))


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_no_sinks_is_the_class_without_the_sink_step(D, kind):
    """``sinks=None`` runs the class without sinks: the bits of the wrapper before and after a call with sinks. A sink of
    ``-inf`` adds ``+0`` to the sum and rescales by ``1.0``: the same bits again, output and LSE."""
    pr = Problem([1] * 6, [1024, 4096, 33, 700, 2500, 1], 32, 8, D, 16, seed=40)
    w, args, _, _ = _wrapper_case(kind, pr)
    plain, plain_lse = _both(w.run(*args, return_lse=True))
    plain, plain_lse = plain.clone(), plain_lse.clone()

    def run(sinks):
        if kind == 2:
            w._sinks = sinks
            return _both(w.run(*args, return_lse=True))
        return _both(w.run(*args, return_lse=True, sinks=sinks))

    out, lse = run(sink_logits(pr))
    assert not torch.equal(out, plain) and not torch.equal(lse, plain_lse)
    out, lse = run(None)
    assert torch.equal(out, plain) and torch.equal(lse, plain_lse)
    out, lse = run(torch.full((pr.Hq,), float("-inf"), device=pr.device))
    assert torch.equal(out, plain) and torch.equal(lse, plain_lse)
    if kind == 2:
        w._sinks = None
    assert torch.equal(bits(w.run(*args)), plain)
    # prefill-shaped units (fused multi-chunk, split groups, the paired placement at D = 64)
    big = Problem([2048, 300, 1], [4096, 700, 3000], 32, 8, D, 16, seed=41)
    plain = _both(run_paged_prefill(big, run_kw=LSE))
    off = torch.full((big.Hq,), float("-inf"), device=big.device)
    got = _both(run_paged_prefill(big, run_kw=dict(LSE, sinks=off)))
    assert torch.equal(got[0], plain[0]) and torch.equal(got[1], plain[1])


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_sinks_batch_permutation_and_subbatch_invariance(D):
    """R2 with sinks: a request's output and LSE bits do not depend on its neighbours, its position in the batch or the
    batch size, in prefill and in decode."""
    q_lens, kv_lens = [300, 1000, 64, 2048, 1], [700, 2500, 3000, 2048, 5000]
    pr = Problem(q_lens, kv_lens, 32, 8, D, 16, seed=5)
    sinks = sink_logits(pr, seed=D)
    kw = dict(LSE, sinks=sinks)
    out, full = _both(run_paged_prefill(pr, run_kw=kw))
    rows = [
        slice(int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1]))
        for i in range(len(q_lens))
    ]
    kv = [
        slice(int(pr.kv_indptr_rag[i]), int(pr.kv_indptr_rag[i + 1]))
        for i in range(len(q_lens))
    ]
    for i in (0, 2, 4):
        single = Problem([q_lens[i]], [kv_lens[i]], 32, 8, D, 16, seed=5)
        single.q = pr.q[rows[i]].clone()
        single.k_rag = pr.k_rag[kv[i]].clone()
        single.v_rag = pr.v_rag[kv[i]].clone()
        o1, l1 = _both(run_ragged_prefill(single, run_kw=LSE, sinks=sinks))
        assert torch.equal(l1, full[rows[i]]) and torch.equal(o1, out[rows[i]]), i
    perm = [3, 0, 4, 1, 2]
    pp = Problem(
        [q_lens[i] for i in perm], [kv_lens[i] for i in perm], 32, 8, D, 16, seed=5
    )
    pp.q = torch.cat([pr.q[rows[i]] for i in perm]).contiguous()
    pp.k_rag = torch.cat([pr.k_rag[kv[i]] for i in perm]).contiguous()
    pp.v_rag = torch.cat([pr.v_rag[kv[i]] for i in perm]).contiguous()
    p_out, p_lse = _both(run_ragged_prefill(pp, run_kw=LSE, sinks=sinks))
    off = 0
    for i in perm:
        n = q_lens[i]
        assert torch.equal(p_lse[off : off + n], full[rows[i]]), i
        assert torch.equal(p_out[off : off + n], out[rows[i]]), i
        off += n
    # decode: a request in a batch of eight and alone (a fresh page table)
    kvd = [1024, 4096, 33, 700, 2500, 8192, 1, 1500]
    dp = Problem([1] * 8, kvd, 32, 8, D, 16, seed=6)
    (out8, lse8), _ = run_decode(dp, run_kw=kw)
    for i in (0, 1, 5, 6):
        one = Problem([1], [kvd[i]], 32, 8, D, 16, seed=100 + i)
        one.q = dp.q[i : i + 1].clone()
        span = slice(int(dp.kv_indptr_rag[i]), int(dp.kv_indptr_rag[i + 1]))
        one.k_rag = dp.k_rag[span].clone()
        one.v_rag = dp.v_rag[span].clone()
        one = _repack(one)
        (out1, lse1), _ = run_decode(one, run_kw=kw)
        assert torch.equal(bits(out1), bits(out8[i : i + 1])), i
        assert torch.equal(bits(lse1), bits(lse8[i : i + 1])), i


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_sinks_chunked_prefill_equals_full(D):
    """R4 for incremental prefill with sinks: the step is taken once per row after its last chunk, however the prefill was
    cut."""
    kv = [1700, 1000]
    cut = [700, 512]
    full = Problem(kv, kv, 32, 8, D, 16, seed=12)
    sinks = sink_logits(full, seed=D)
    kw = dict(LSE, sinks=sinks)
    out_full, lse_full = _both(run_paged_prefill(full, run_kw=kw))
    rows = [slice(int(full.qo_indptr[i]), int(full.qo_indptr[i + 1])) for i in range(2)]
    kv_off = [int(full.kv_indptr_rag[i]) for i in range(2)]
    c1 = Problem(cut, cut, 32, 8, D, 16, seed=13)
    c1.q = torch.cat([full.q[rows[i]][: cut[i]] for i in range(2)]).contiguous()
    c1.k_rag = torch.cat(
        [full.k_rag[kv_off[i] : kv_off[i] + cut[i]] for i in range(2)]
    ).contiguous()
    c1.v_rag = torch.cat(
        [full.v_rag[kv_off[i] : kv_off[i] + cut[i]] for i in range(2)]
    ).contiguous()
    c1 = _repack(c1)
    c2 = Problem([kv[i] - cut[i] for i in range(2)], kv, 32, 8, D, 16, seed=14)
    c2.q = torch.cat([full.q[rows[i]][cut[i] :] for i in range(2)]).contiguous()
    c2.k_rag, c2.v_rag = full.k_rag.clone(), full.v_rag.clone()
    c2 = _repack(c2)
    for prob, part in ((c1, 0), (c2, 1)):
        got_p = _both(run_paged_prefill(prob, run_kw=kw))
        got_r = _both(run_ragged_prefill(prob, run_kw=LSE, sinks=sinks))
        off = 0
        for i in range(2):
            n = cut[i] if part == 0 else kv[i] - cut[i]
            sel = slice(0, cut[i]) if part == 0 else slice(cut[i], None)
            for got in (got_p, got_r):
                assert torch.equal(got[0][off : off + n], out_full[rows[i]][sel])
                assert torch.equal(got[1][off : off + n], lse_full[rows[i]][sel])
            off += n


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_sinks_config_agreement(D):
    """R3 with sinks: every kernel site that completes a row takes the same sink step -- the fused unit's epilogue, the fixup
    kernel, the in-kernel fold, the Swaps body and (D = 64) the paired placement -- over the configuration space on a
    prefill-shaped and a decode-shaped batch; the partials of split units carry no sink."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.swaps.operands import arch_smem_cap

    if D == 64:
        prefill = Problem([2048, 2048, 1], [4096, 3000, 1000], 32, 8, D, 16, seed=8)
    else:
        prefill = Problem(
            [256, 1, 1000, 1], [3000, 2500, 1000, 5000], 32, 8, D, 16, seed=8
        )
    decode = Problem([1] * 6, [1024, 4096, 33, 700, 2500, 1], 32, 8, D, 16, seed=42)
    sinks = sink_logits(prefill, seed=D)
    space = engine.all_valid_configs(D)
    cfgs = list(space[::7] if D == 64 else space)
    if D == 64:
        two = replace(engine.default_config(D=D), softmax_wgs=2, q2=True)
        rings = (2, 3) + ((4,) if arch_smem_cap(prefill.device) >= (300 << 10) else ())
        cfgs += [replace(two, kv_slots=s) for s in rings]
    sites = set()
    for pr in (prefill, decode):
        ref = {
            base: _both(
                run_paged_prefill(pr, run_kw=dict(LSE, lse_base=base, sinks=sinks))
            )
            for base in ("log2", "ln")
        }
        plain = bits(run_paged_prefill(pr))
        assert not torch.equal(ref["log2"][0], plain)
        for n, cfg in enumerate(cfgs):
            planned = engine.plan_attention(
                pr.qo_indptr,
                pr.kv_indptr,
                pr.kv_last,
                32,
                8,
                D,
                16,
                -1,
                cfg,
                None,
                pr.device,
            )
            plan = planned.plan
            swaps = cfg.small == "swap" and engine.swaps_n_pad(plan) > 0
            body = "swaps" if swaps else "row"
            if any(d[6] == 0 for d in plan.desc):
                sites.add(f"{body}-fused")
            if plan.fixup_groups:
                sites.add(f"{body}-fixup")
            if any(plan.group_inkernel):
                sites.add(f"{body}-inkernel")
            if cfg.q2 and plan.num_launch is not None:
                sites.add("paired")
            eargs = (planned, pr.q, pr.k_nhd, pr.v_nhd, pr.kv_indptr, pr.kv_indices)
            eargs += (1.0 / math.sqrt(D), -1, "NHD", None, cfg)
            base = "ln" if n % 4 == 0 else "log2"
            got = engine.run_attention(
                *eargs, return_lse=True, lse_base=base, sinks=sinks
            )
            out, lse = _both(got)
            assert torch.equal(out, ref[base][0]), (cfg, base)
            assert torch.equal(lse, ref[base][1]), (cfg, base)
            if n % 4 == 0:
                # the same plan without sinks, after a launch with them
                assert torch.equal(bits(engine.run_attention(*eargs)), plain), cfg
    want = {
        f"{b}-{k}" for b in ("row", "swaps") for k in ("fused", "fixup", "inkernel")
    }
    if D == 64:
        want.add("paired")
    assert sites >= want, want - sites


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_sinks_head_subset_invariance(D):
    """R2 across heads with per-head sinks: a subset of the KV heads (whole GQA groups) with the slice of the sinks gives,
    head for head, the bits of the run over all heads -- the sink is read by the row's query head."""
    Hq, Hkv = 32, 8
    g = Hq // Hkv
    pr = Problem([300, 1, 1000, 64], [700, 2500, 2500, 3000], Hq, Hkv, D, 16, seed=16)
    sinks = sink_logits(pr, seed=D, spread=3.0)
    kw = dict(LSE, sinks=sinks)
    full_pre = _both(run_paged_prefill(pr, run_kw=kw))
    res, _ = run_decode(pr, run_kw=kw)
    full_dec = _both(res)
    for kv_sel in ([1, 3, 4, 6], [5]):
        q_sel = [j * g + r for j in kv_sel for r in range(g)]
        sub = Problem(pr.q_lens, pr.kv_lens, len(q_sel), len(kv_sel), D, 16, seed=17)
        sub.q = pr.q[:, q_sel].contiguous()
        sub.k_rag = pr.k_rag[:, kv_sel].contiguous()
        sub.v_rag = pr.v_rag[:, kv_sel].contiguous()
        sub = _repack(sub)
        sub_sinks = sinks[q_sel].contiguous()
        sub_kw = dict(LSE, sinks=sub_sinks)
        got = [
            _both(run_paged_prefill(sub, run_kw=sub_kw)),
            _both(run_ragged_prefill(sub, run_kw=LSE, sinks=sub_sinks)),
        ]
        for out, lse in got:
            assert torch.equal(out, full_pre[0][:, q_sel]), (D, kv_sel)
            assert torch.equal(lse, full_pre[1][:, q_sel]), (D, kv_sel)
        res, _ = run_decode(sub, run_kw=sub_kw)
        out, lse = _both(res)
        assert torch.equal(out, full_dec[0][:, q_sel]), (D, kv_sel, "decode")
        assert torch.equal(lse, full_dec[1][:, q_sel]), (D, kv_sel, "decode")
    # the sink belongs to the head: permuting the sinks changes the heads whose sink changed, and only those
    swapped = sinks.clone()
    swapped[[0, 1]] = sinks[[1, 0]]
    out, _ = _both(run_paged_prefill(pr, run_kw=dict(LSE, sinks=swapped)))
    assert torch.equal(out[:, 2:], full_pre[0][:, 2:])
    assert not torch.equal(out[:, 0], full_pre[0][:, 0])


@needs_device
def test_sinks_sliding_window_gpt_oss_shape():
    """Head dim 64, 64 query heads over 8 KV heads, a 128-token window and per-head sinks: the sink joins the window's keys
    after its last chunk; prefill (paged and ragged), decode and multi-token decode agree bit for bit and match the fp32
    reference."""
    pr = Problem([700, 4, 300, 128], [700, 2500, 1500, 129], 64, 8, 64, 16, seed=50)
    sinks = sink_logits(pr, seed=50)
    win = 128
    kw = dict(LSE, lse_base="ln", sinks=sinks)
    res = run_paged_prefill(pr, window_left=win, run_kw=kw)
    out, lse = _both(res)
    got_r = _both(
        run_ragged_prefill(
            pr, window_left=win, run_kw=dict(LSE, lse_base="ln"), sinks=sinks
        )
    )
    assert torch.equal(got_r[0], out) and torch.equal(got_r[1], lse)
    _, log2 = _both(
        run_paged_prefill(pr, window_left=win, run_kw=dict(LSE, sinks=sinks))
    )
    (dec, dec_lse), last = run_decode(
        pr, window_left=win, run_kw=dict(LSE, sinks=sinks)
    )
    assert torch.equal(bits(dec), out[last]) and torch.equal(bits(dec_lse), log2[last])
    res4, last4 = _multi_token_decode(pr, 4, window_left=win, **dict(LSE, sinks=sinks))
    mtd, mtd_lse = _both(res4)
    assert torch.equal(mtd, out[last4]) and torch.equal(mtd_lse, log2[last4])
    ref, ref_lse = sink_reference(pr, sinks, window_left=win)
    err = (res[0].float() - ref).abs().max().item()
    assert err < 2e-2 + 1e-2 * ref.abs().max().item(), err
    assert (res[1] - ref_lse).abs().max().item() < 1e-3 * max(
        1.0, ref_lse.abs().max().item()
    )
    assert not torch.equal(out, bits(run_paged_prefill(pr, run_kw=dict(sinks=sinks))))
    assert not torch.equal(out, bits(run_paged_prefill(pr, window_left=win)))


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_sinks_lse_natural_log_is_the_declared_multiply(D):
    from flashinfer.attention.batch_invariant.spec import LN2

    pr = Problem([300, 1, 1000, 64], [700, 2500, 2500, 3000], 32, 8, D, 16, seed=43)
    sinks = sink_logits(pr, seed=D)
    ln2 = torch.tensor(LN2, dtype=torch.float32)
    out2, log2 = run_paged_prefill(pr, run_kw=dict(LSE, sinks=sinks))
    oute, ln = run_paged_prefill(pr, run_kw=dict(LSE, lse_base="ln", sinks=sinks))
    assert torch.equal(bits(log2.cpu() * ln2), bits(ln.cpu()))
    assert torch.equal(bits(out2), bits(oute))
    plain = bits(run_paged_prefill(pr, run_kw=dict(sinks=sinks)))
    assert torch.equal(plain, bits(out2))
    _, hn = run_paged_prefill(pr, run_kw=dict(LSE, sinks=sinks, lse_layout="HN"))
    assert torch.equal(bits(hn), bits(log2.t().contiguous()))


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_sinks_edge_values(D):
    """The step's corner values. A sink far above every score: ``a`` underflows to ``+0``, the outputs are ``+0`` and the
    base-2 LSE is ``mul(sink, LOG2E)`` (``l' = 1``). A sink far below (or ``-inf``): ``b = +0``, the bits of the row without
    sinks. A sink whose scaled logit equals the row's scaled maximum: ``a = b = 1``. ``+inf`` and NaN sinks give NaN on
    their heads only. The step sees the sink's base-2 value ``mul(sink, LOG2E)``: a finite sink whose base-2 value
    overflows binary32 is the sink of that infinity (NaN on its head above, the row without sinks below)."""
    from flashinfer.attention.batch_invariant.spec import LOG2E
    from flashinfer.batch_invariant.sampling.mufu_device import lg2_device

    pr = Problem([300, 1, 700, 1], [700, 2500, 700, 1], 32, 8, D, 16, seed=51)
    plain, plain_lse = _both(run_paged_prefill(pr, run_kw=LSE))
    mixed = sink_logits(pr, seed=D)
    ref, ref_lse = _both(run_paged_prefill(pr, run_kw=dict(LSE, sinks=mixed)))
    sinks = mixed.clone()
    sinks[0] = 1.0e4
    sinks[1] = -1.0e4
    sinks[2] = float("-inf")
    sinks[3] = float("inf")
    sinks[4] = float("nan")
    sinks[5] = 3.0e38
    sinks[6] = -3.0e38
    log2e = torch.tensor(LOG2E, dtype=torch.float32)
    assert bool(torch.isfinite(sinks[5:7]).all())
    assert (sinks[5:7].cpu() * log2e).tolist() == [float("inf"), float("-inf")]
    res = run_paged_prefill(pr, run_kw=dict(LSE, sinks=sinks))
    out, lse = _both(res)
    assert torch.equal(out[:, 7:], ref[:, 7:]) and torch.equal(
        lse[:, 7:], ref_lse[:, 7:]
    )
    assert bool((out[:, 0] == 0).all())  # +0, bit for bit
    big = torch.tensor(1.0e4, dtype=torch.float32) * torch.tensor(
        LOG2E, dtype=torch.float32
    )
    assert bool((res[1][:, 0].cpu() == big).all())
    for h in (1, 2, 6):
        assert torch.equal(out[:, h], plain[:, h])
        assert torch.equal(lse[:, h], plain_lse[:, h])
    for h in (3, 4, 5):
        assert bool(torch.isnan(res[0][:, h].float()).all())
        assert bool(torch.isnan(res[1][:, h]).all())
    (dec, dec_lse), last = run_decode(pr, run_kw=dict(LSE, sinks=sinks))
    assert bool(torch.isnan(dec[:, 5].float()).all())
    assert bool(torch.isnan(dec_lse[:, 5]).all())
    keep = [h for h in range(pr.Hq) if h not in (3, 4, 5)]
    assert torch.equal(bits(dec)[:, keep], out[last][:, keep])
    assert torch.equal(bits(dec_lse)[:, keep], lse[last][:, keep])
    # a row with one key has l = 1 and its base-2 LSE without sinks is its scaled maximum mul(m, c), bit for bit; where a
    # binary32 sink has exactly that scaled logit, the sink step is the merge of two equal maxima
    one = Problem([1], [1], 32, 8, D, 16, seed=52)
    (o1, l1), _ = run_decode(one, run_kw=LSE)
    ms = l1[0].cpu()
    log2e = torch.tensor(LOG2E, dtype=torch.float32)
    guess = ms / log2e
    eq = torch.full((one.Hq,), float("-inf"))
    for step in (0, 1, -1, 2, -2):
        cand = guess
        for _ in range(abs(step)):
            cand = torch.nextafter(cand, torch.tensor(math.copysign(math.inf, step)))
        hit = (cand * log2e == ms) & torch.isinf(eq)
        eq = torch.where(hit, cand, eq)
    hits = torch.isfinite(eq)
    assert int(hits.sum()) >= 4, int(hits.sum())
    (o2, l2), _ = run_decode(one, run_kw=dict(LSE, sinks=eq.to(one.device)))
    lg2_two = lg2_device(torch.tensor([2.0]))[0].cpu()
    half = (o1[0].float() * 0.5).to(torch.bfloat16)
    assert torch.equal(bits(o2[0][hits]), bits(half[hits]))
    assert torch.equal(bits(l2[0].cpu()[hits]), bits((ms + lg2_two)[hits]))
    assert torch.equal(bits(o2[0][~hits]), bits(o1[0][~hits]))


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_sinks_graph_replay_reads_the_current_sinks(D):
    """A CUDA graph captured after ``plan()`` holds the sinks tensor, not its values: a replay after an in-place update of
    the sinks is the launch with the new values (kernel and fixup nodes)."""
    pr = Problem([512, 7, 1000, 1], [4096, 1025, 1000, 6000], 32, 8, D, 16, seed=4)
    first, second = sink_logits(pr, seed=1), sink_logits(pr, seed=2)
    refs = [
        _both(run_paged_prefill(pr, run_kw=dict(LSE, lse_base="ln", sinks=s)))
        for s in (first, second)
    ]
    assert not torch.equal(refs[0][0], refs[1][0])
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        causal=True,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    out = torch.empty_like(pr.q)
    lse = torch.empty(pr.q.shape[0], pr.Hq, dtype=torch.float32, device=pr.device)
    sinks = first.clone()
    kw = dict(out=out, lse=lse, return_lse=True, lse_base="ln", sinks=sinks)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        w.run(pr.q, pr.cache("NHD"), **kw)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            w.run(pr.q, pr.cache("NHD"), **kw)
    torch.cuda.synchronize()
    for values, ref in ((first, refs[0]), (second, refs[1]), (first, refs[0])):
        sinks.copy_(values)
        out.zero_()
        lse.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(bits(out), ref[0]) and torch.equal(bits(lse), ref[1])


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_sinks_refusals(kind):
    """``sinks`` must be a contiguous fp32 ``(num_qo_heads,)`` tensor on the wrapper's device; anything else raises and the
    plan stays usable."""
    pr = Problem([1] * 4, [17, 700, 2500, 1], 8, 2, 128, 16, seed=48)
    w, args, _, _ = _wrapper_case(kind, pr)
    dev = pr.device
    good = sink_logits(pr)

    def run(sinks):
        if kind == 2:
            w._sinks = sinks
            return w.run(*args)
        return w.run(*args, sinks=sinks)

    expected = bits(run(good)).clone()
    bad = [
        good.double(),
        good.to(torch.bfloat16),
        good.to(torch.float16),
        good.to(torch.int32),
        torch.zeros(9, device=dev),
        torch.zeros(2, device=dev),
        torch.zeros(1, 8, device=dev),
        torch.zeros((), device=dev),
        torch.zeros(16, device=dev)[::2],
        good.cpu(),
        good.tolist(),
        1.0,
    ]
    for sinks in bad:
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            run(sinks)
    out_buf = torch.empty_like(pr.q)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        if kind == 2:
            w._sinks = out_buf.view(torch.float32).reshape(-1)[:8]
            w.run(*args, out=out_buf)
        else:
            w.run(*args, out=out_buf, sinks=out_buf.view(torch.float32).reshape(-1)[:8])
    # sinks inside the caller's LSE buffer: refused in both layouts (under "HN" the kernels write a (total_q, Hq) buffer
    # of their own and the transposed copy lands in the caller's), accepted where the buffer is not written (no return_lse)
    for layout in ("NH", "HN") if kind else ("NH",):
        lse_buf = torch.zeros(
            (4, 8) if layout == "NH" else (8, 4), dtype=torch.float32, device=dev
        )
        inside = lse_buf.view(-1)[8:16]
        inside.copy_(good)
        lse_kw = dict(lse=lse_buf, lse_layout=layout) if kind else dict(lse=lse_buf)
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            if kind == 2:
                w._sinks = inside
                w.run(*args, return_lse=True, **lse_kw)
            else:
                w.run(*args, return_lse=True, sinks=inside, **lse_kw)
        assert torch.equal(inside, good)
        if kind == 2:
            w._sinks = inside
            unused = w.run(*args, **lse_kw)
        else:
            unused = w.run(*args, sinks=inside, **lse_kw)
        assert torch.equal(bits(unused), expected)
        assert torch.equal(inside, good)
    assert torch.equal(bits(run(good)), expected)
    from flashinfer.attention.batch_invariant import engine

    planned = engine.plan_attention(
        pr.qo_indptr, pr.kv_indptr, pr.kv_last, 8, 2, 128, 16, -1, None, None, dev
    )
    eargs = (planned, pr.q, pr.k_nhd, pr.v_nhd, pr.kv_indptr, pr.kv_indices)
    eargs += (128**-0.5,)
    for sinks in bad[:10]:
        with pytest.raises(ValueError):
            engine.run_attention(*eargs, sinks=sinks)
    assert torch.equal(bits(engine.run_attention(*eargs, sinks=good)), expected)
    # the LSE buffer counts as written only when the LSE is requested
    lse_buf = torch.zeros(4, 8, dtype=torch.float32, device=dev)
    inside = lse_buf.view(-1)[8:16]
    inside.copy_(good)
    with pytest.raises(ValueError):
        engine.run_attention(*eargs, sinks=inside, lse=lse_buf, return_lse=True)
    unused = engine.run_attention(*eargs, sinks=inside, lse=lse_buf)
    assert torch.equal(bits(unused), expected)
    assert torch.equal(inside, good)


def _run_sinks(kind, w, args, sinks, **kw):
    """``run()`` with ``sinks`` the way each wrapper takes them (``None``: without)."""
    if kind == 2:
        w._sinks = sinks
        return w.run(*args, **kw)
    return w.run(*args, **kw) if sinks is None else w.run(*args, sinks=sinks, **kw)


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_buffers_inside_the_workspace_are_refused(kind):
    """A launch stores its split-KV partials in the float workspace buffer: an ``lse`` buffer (either layout), ``sinks``
    or an output whose bytes lie anywhere in that buffer raise, and the plan stays usable."""
    pr = Problem([1] * 4, [17, 700, 2500, 1], 8, 2, 128, 16, seed=48)
    dev = pr.device
    ws = workspace(dev, mb=8)
    w, args, _, _ = _wrapper_case(kind, pr, ws=ws)
    good = sink_logits(pr)
    expected = _both(_run_sinks(kind, w, args, good, return_lse=True))
    expected = (expected[0].clone(), expected[1].clone())
    f32 = ws.view(torch.float32)
    sinks_in = f32[-8:]
    sinks_in.copy_(good)
    lse_bufs = [(f32[:32].view(4, 8), {}), (f32[-64:-32].view(4, 8), {})]
    if kind:
        lse_bufs.append((f32[:32].view(8, 4), dict(lse_layout="HN")))
        lse_bufs.append((f32[-64:-32].view(8, 4), dict(lse_layout="HN")))
    out_in = ws.view(torch.bfloat16)[-4 * 8 * 128 :].view(4, 8, 128)
    for buf, kw in lse_bufs:
        for sinks in (None, good):
            with pytest.raises(bi.BatchInvariantUnsupportedError):
                _run_sinks(kind, w, args, sinks, lse=buf, return_lse=True, **kw)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        _run_sinks(kind, w, args, sinks_in, return_lse=True)
    for sinks in (None, good):
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            _run_sinks(kind, w, args, sinks, out=out_in)
    assert torch.equal(sinks_in, good)
    got = _both(_run_sinks(kind, w, args, good, return_lse=True))
    assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])
    from flashinfer.attention.batch_invariant import engine

    planned = engine.plan_attention(
        pr.qo_indptr, pr.kv_indptr, pr.kv_last, 8, 2, 128, 16, -1, None, ws, dev
    )
    storage = engine.plan_storage(planned)
    assert all(any(t is x for x in storage) for t in (ws, planned.ws, planned.scratch))
    eargs = (planned, pr.q, pr.k_nhd, pr.v_nhd, pr.kv_indptr, pr.kv_indices)
    eargs += (128**-0.5,)
    for buf, _ in lse_bufs[:2]:
        with pytest.raises(ValueError, match="workspace"):
            engine.run_attention(*eargs, sinks=good, lse=buf, return_lse=True)
    with pytest.raises(ValueError, match="workspace"):
        engine.run_attention(*eargs, sinks=sinks_in)
    with pytest.raises(ValueError, match="workspace"):
        engine.run_attention(*eargs, sinks=good, out=out_in)
    got = _both(engine.run_attention(*eargs, sinks=good, return_lse=True))
    assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
def test_has_sinks_declaration(kind):
    """``plan(has_sinks=True | False)`` declares which member every ``run()`` of the plan is: a run that departs from it
    raises, ``None`` leaves the choice to each run, and a new ``plan()`` replaces the declaration."""
    pr = Problem([1] * 4, [17, 700, 2500, 1], 8, 2, 128, 16, seed=49)
    good = sink_logits(pr)
    options = {} if kind == 0 else {"causal": True}
    w, args, plan_args, kwargs = _wrapper_case(kind, pr)
    plain = bits(_run_sinks(kind, w, args, None)).clone()
    sunk = bits(_run_sinks(kind, w, args, good)).clone()
    assert not torch.equal(plain, sunk)

    # declared with sinks: a wrapper that was never given any (the ragged ``_sinks`` unset) raises on every entry point
    w, args, plan_args, kwargs = _wrapper_case(kind, pr, has_sinks=True)
    for call in (w.run, w.run_return_lse):
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="has_sinks=True"):
            call(*args)
    for call in (w.forward, w.forward_return_lse):
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="has_sinks=True"):
            call(*args, **options)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="has_sinks=True"):
        _run_sinks(kind, w, args, None)
    assert torch.equal(bits(_run_sinks(kind, w, args, good)), sunk)
    if kind == 2:  # the deprecated entry points read the same attribute
        assert torch.equal(bits(w.forward(*args, **options)), sunk)

    w.plan(*plan_args, **{**kwargs, "has_sinks": False})
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="has_sinks=False"):
        _run_sinks(kind, w, args, good)
    if kind == 2:
        for call in (w.forward, w.forward_return_lse):
            with pytest.raises(
                bi.BatchInvariantUnsupportedError, match="has_sinks=False"
            ):
                call(*args, **options)
    assert torch.equal(bits(_run_sinks(kind, w, args, None)), plain)
    assert torch.equal(bits(w.forward(*args, **options)), plain)

    kwargs.pop("has_sinks")
    w.plan(*plan_args, **kwargs)
    assert torch.equal(bits(_run_sinks(kind, w, args, good)), sunk)
    assert torch.equal(bits(_run_sinks(kind, w, args, None)), plain)


@needs_device
def test_has_sinks_declaration_under_graph_capture():
    """The declaration is checked in Python at ``run()``: a captured ``run()`` replays as without it."""
    pr = Problem([1] * 4, [17, 700, 2500, 1], 8, 2, 128, 16, seed=50)
    good = sink_logits(pr)
    w, args, _, _ = _wrapper_case(1, pr, has_sinks=True)
    expected = bits(w.run(*args, sinks=good)).clone()
    out = torch.empty_like(pr.q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w.run(*args, sinks=good, out=out)
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(bits(out), expected)


@needs_device
@pytest.mark.parametrize("kind", range(3), ids=["decode", "paged", "ragged"])
@pytest.mark.parametrize("declared", [True, False])
def test_has_sinks_is_refused_without_batch_invariant(kind, declared):
    """The declaration belongs to the batch-invariant plan: the regular wrappers refuse a value instead of ignoring it."""
    pr = Problem([1] * 4, [17, 700, 2500, 1], 8, 2, 128, 16, seed=51)
    w = getattr(flashinfer, WRAPPERS[kind])(workspace(pr.device, mb=64), "NHD")
    kwargs = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    paged = (pr.kv_indptr, pr.kv_indices, pr.kv_last, pr.Hq, pr.Hkv, pr.D, pr.page)
    if kind == 0:
        plan_args = paged
    elif kind == 1:
        plan_args = (pr.qo_indptr, *paged)
    else:
        plan_args = (pr.qo_indptr, pr.kv_indptr_rag, pr.Hq, pr.Hkv, pr.D)
    if kind:
        kwargs["causal"] = True
    with pytest.raises(ValueError, match="has_sinks") as e:
        w.plan(*plan_args, **kwargs, has_sinks=declared)
    assert not isinstance(e.value, bi.BatchInvariantUnsupportedError)
    w.plan(*plan_args, **kwargs, has_sinks=None)


def _cpu_plan(engine, device="cpu", **kw):
    qo = torch.tensor([0, 1, 2], dtype=torch.int32)
    kv = torch.tensor([0, 2, 5], dtype=torch.int32)
    last = torch.tensor([3, 16], dtype=torch.int32)
    planned = engine.plan_attention(
        qo, kv, last, 8, 2, 128, 16, -1, None, None, torch.device(device), **kw
    )
    return planned, kv


def test_engine_has_sinks_declaration():
    """``engine.plan_attention(has_sinks=)`` carries the declaration on the planned record and ``run_attention`` raises
    ``ValueError`` before any launch (device-free: the check precedes every kernel)."""
    from flashinfer.attention.batch_invariant import engine

    q = torch.zeros(2, 8, 128, dtype=torch.bfloat16)
    cache = torch.zeros(5, 16, 2, 128, dtype=torch.bfloat16)
    indices = torch.arange(5, dtype=torch.int32)
    sinks = torch.zeros(8)
    assert _cpu_plan(engine)[0].has_sinks is None
    for declared, given, text in (
        (True, None, "has_sinks=True"),
        (False, sinks, "has_sinks=False"),
    ):
        planned, kv = _cpu_plan(engine, has_sinks=declared)
        assert planned.has_sinks is declared
        with pytest.raises(ValueError, match=text):
            engine.run_attention(
                planned, q, cache, cache, kv, indices, 128**-0.5, sinks=given
            )


@pytest.mark.parametrize("op", WRAPPERS)
def test_has_sinks_is_a_trailing_keyword_of_plan(op):
    import inspect

    cls = getattr(flashinfer, op)
    plan = cls._plan_impl if hasattr(cls, "_plan_impl") else cls.plan
    last = list(inspect.signature(plan).parameters.values())[-1]
    assert last.name == "has_sinks" and last.default is None
    assert last.kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_device)])
def test_unused_operand_placeholder_is_one_per_device(device, monkeypatch):
    """The operand a launch without LSE / sinks passes for them is one tensor per device: two plans share it and a
    ``plan()`` allocates none."""
    from flashinfer.attention.batch_invariant import engine

    first, _ = _cpu_plan(engine, device)
    shared = engine.unused_operand(device)
    assert first.lse_unused is shared
    assert shared.shape == (1,) and shared.dtype == torch.float32
    assert shared.device == first.desc.device
    cached = dict(engine._UNUSED_OPERAND)
    made = []
    real_empty = torch.empty

    def empty(*args, **kwargs):
        made.append(real_empty(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(torch, "empty", empty)
    second, _ = _cpu_plan(engine, device)
    monkeypatch.undo()
    assert second.lse_unused is shared
    assert all(t is not shared for t in made)
    # the plan's own one-element operands aside, no tensor like the placeholder was allocated and dropped
    kept = (second.ws, second.scratch)
    assert not any(
        (t.shape, t.dtype, t.device) == (shared.shape, shared.dtype, shared.device)
        for t in made
        if not any(t is k for k in kept)
    )
    assert set(engine._UNUSED_OPERAND) == set(cached)
    assert engine._UNUSED_OPERAND[engine._resolve_device(device)] is shared


@needs_device
def test_unsupported_inputs_raise_and_nothing_falls_back():
    pr = Problem([64], [700], 32, 8, 128, 16, seed=10)
    ws = workspace(pr.device)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", batch_invariant=True)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a window belongs to the causal class: refused with the non-causal one
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            32,
            8,
            128,
            16,
            causal=False,
            window_left=8,
            **kw,
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            32,
            8,
            128,
            16,
            causal=True,
            logits_soft_cap=30.0,
            **kw,
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            32,
            8,
            192,
            16,
            causal=True,
            **kw,
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            32,
            8,
            128,
            16,
            causal=True,
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            32,
            8,
            128,
            16,
            causal=True,
            pos_encoding_mode="ROPE_LLAMA",
            **kw,
        )
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        32,
        8,
        128,
        16,
        causal=True,
        **kw,
    )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.run(pr.q, pr.cache("NHD"), k_scale=2.0)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.run(pr.q, pr.cache("NHD"), use_fp16_softmax=True)
    k, v = pr.cache("NHD")
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a cache of another page size than the planned 16
        w.run(pr.q, (k[:, :8], v[:, :8]))
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            ws, "NHD", backend="cute-dsl", batch_invariant=True
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            ws, "NHD", use_cuda_graph=True, batch_invariant=True
        )
    # plan() arguments outside the class: typed errors before any plan
    for bad in (
        dict(num_qo_heads=0, num_kv_heads=8),
        dict(sm_scale=float("inf")),
        dict(sm_scale=3e38),
        # seq_lens that contradict the page table (the request has 700 keys)
        dict(seq_lens=torch.tensor([699], dtype=torch.int32, device=pr.device)),
        dict(prefix_len_ptr=torch.zeros(1, dtype=torch.int32, device=pr.device)),
    ):
        args = dict(num_qo_heads=32, num_kv_heads=8, causal=True, **kw)
        args.update(bad)
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            w.plan(
                pr.qo_indptr,
                pr.kv_indptr,
                pr.kv_indices,
                pr.kv_last,
                head_dim_qk=128,
                page_size=16,
                **args,
            )
    rag = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws, "NHD", batch_invariant=True
    )
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a request with a query token and no keys
        rag.plan(
            torch.tensor([0, 1], dtype=torch.int32, device=pr.device),
            torch.tensor([0, 0], dtype=torch.int32, device=pr.device),
            32,
            8,
            128,
            causal=True,
            **kw,
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        rag.plan(
            pr.qo_indptr,
            pr.kv_indptr_rag,
            32,
            8,
            128,
            causal=True,
            v_indptr=pr.kv_indptr_rag,
            **kw,
        )
    dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", batch_invariant=True)
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a window belongs to the causal class: refused with the non-causal one
        dec.plan(
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            32,
            8,
            128,
            16,
            q_len_per_req=2,
            is_causal=False,
            window_left=16,
            **kw,
        )
    # inputs the kernels would read out of bounds or mis-address: typed refusals at plan() / run()
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # qo_indptr not starting at 0
        w.plan(
            pr.qo_indptr + 8,
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            32,
            8,
            128,
            16,
            causal=True,
            **kw,
        )
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # kv_indices shorter than kv_indptr[-1]
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices[:-1],
            pr.kv_last,
            32,
            8,
            128,
            16,
            causal=True,
            **kw,
        )
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a scale that rounds to zero in binary32
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            32,
            8,
            128,
            16,
            causal=True,
            sm_scale=1e-46,
            **kw,
        )
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        32,
        8,
        128,
        16,
        causal=True,
        **kw,
    )
    k, v = pr.cache("NHD")
    top = int(pr.kv_indices.max())
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a cache without the largest planned page
        w.run(pr.q, (k[:top], v[:top]))
    wide = torch.empty(k.shape[:-1] + (2 * 128,), dtype=k.dtype, device=k.device)[
        ..., ::2
    ]
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a non-unit stride along the head dim
        w.run(pr.q, (wide, v))
    with pytest.raises(bi.BatchInvariantUnsupportedError):  # out on another device
        w.run(pr.q, (k, v), out=torch.empty(pr.q.shape, dtype=torch.bfloat16))
    rag.plan(pr.qo_indptr, pr.kv_indptr_rag, 32, 8, 128, causal=True, **kw)
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # fewer packed tokens than planned
        rag.run(pr.q, pr.k_rag[:-1], pr.v_rag[:-1])
    with pytest.raises(
        ValueError
    ):  # the functional API: fewer query rows than the plan
        from flashinfer.attention.batch_invariant import engine

        engine.run_attention(
            w._batch_invariant._planned,
            pr.q[:-1].contiguous(),
            k,
            v,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(128),
        )
    assert dec.resolved_backend == "batch_invariant"
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # the deprecated forward()'s sm_scale cannot differ from the plan's
        w.forward(pr.q, (k, v), causal=True, sm_scale=0.5)
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # the deprecated forward()'s causal=False
        w.forward(pr.q, (k, v), causal=False)
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a positional argument after the cache
        w.run(pr.q, (k, v), 0.5)
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # an output aliasing the cache
        w.run(pr.q, (k, v), out=k.flatten()[: pr.q.numel()].view(pr.q.shape))
    off = torch.empty(k.numel() + 1, dtype=k.dtype, device=k.device)[1:].view(k.shape)
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a K view that is not 16-byte aligned
        w.run(pr.q, (off, v))
    qoff = torch.empty(pr.q.numel() + 1, dtype=pr.q.dtype, device=pr.q.device)[1:].view(
        pr.q.shape
    )
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a q whose base is not 16-byte aligned
        w.run(qoff, (k, v))
    # the functional API refuses the same misuse with ValueError: misaligned operands, an output aliasing the cache
    from flashinfer.attention.batch_invariant import engine as eng

    planned = w._batch_invariant._planned
    padded = torch.empty(
        k.shape[:-1] + (k.shape[-1] + 4,), dtype=k.dtype, device=k.device
    )[..., : k.shape[-1]]
    for bad in (
        dict(q=qoff),
        dict(k_cache=off),
        dict(
            k_cache=padded
        ),  # unit head-dim stride, outer strides not multiples of 8 elements
        dict(out=k.flatten()[: pr.q.numel()].view(pr.q.shape)),
        dict(out=v.flatten()[: pr.q.numel()].view(pr.q.shape)),
    ):
        args = dict(q=pr.q, k_cache=k, v_cache=v, out=None)
        args.update(bad)
        with pytest.raises(ValueError):
            eng.run_attention(
                planned,
                args["q"],
                args["k_cache"],
                args["v_cache"],
                pr.kv_indptr,
                pr.kv_indices,
                1.0 / math.sqrt(128),
                out=args["out"],
            )
    # a plan with no query rows: nothing is launched, the (empty) output comes back
    w.plan(
        torch.tensor([0, 0], dtype=torch.int32, device=pr.device),
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        32,
        8,
        128,
        16,
        causal=True,
        **kw,
    )
    assert w.run(pr.q[:0], (k, v)).shape == (0, 32, 128)
    with pytest.raises(bi.BatchInvariantUnsupportedError):  # a negative kv_indptr entry
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr - 1,
            pr.kv_indices,
            pr.kv_last,
            32,
            8,
            128,
            16,
            causal=True,
            **kw,
        )
    # page-table metadata on the CPU is staged to the device (as the other wrappers accept)
    ref = bits(run_paged_prefill(pr))
    w.plan(
        pr.qo_indptr.cpu(),
        pr.kv_indptr.cpu(),
        pr.kv_indices.cpu(),
        pr.kv_last.cpu(),
        32,
        8,
        128,
        16,
        causal=True,
        **kw,
    )
    assert torch.equal(bits(w.run(pr.q, pr.cache("NHD"))), ref)
    # a workspace too small for the split-KV partials plans fused units instead (every chunk of a request in one CTA): the same bits
    # as the split plan of a large workspace (R3), and no partials at all; reset_workspace_buffer reaches the delegate, so the next
    # plan() in a large buffer splits again
    tiny = torch.empty(4096, dtype=torch.uint8, device=pr.device)
    big = Problem([1] * 4, [32768] * 4, 32, 8, 128, 16, seed=11)
    out_big, _ = run_decode(big)
    out_tiny, _ = run_decode(big, ws=tiny)
    assert torch.equal(bits(out_big), bits(out_tiny))
    dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        tiny, "NHD", batch_invariant=True
    )
    plan_kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    dec.plan(big.kv_indptr, big.kv_indices, big.kv_last, 32, 8, 128, 16, **plan_kw)
    assert dec._batch_invariant._config.split_policy == "fused"
    # workspace_size() reports the split plan's need: a buffer of exactly that size plans split units
    need, _ = dec.workspace_size(
        big.kv_indptr, big.kv_indices, big.kv_last, 32, 8, 128, 16, **plan_kw
    )
    assert need > tiny.numel()
    exact = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(need, dtype=torch.uint8, device=pr.device),
        "NHD",
        batch_invariant=True,
    )
    exact.plan(big.kv_indptr, big.kv_indices, big.kv_last, 32, 8, 128, 16, **plan_kw)
    assert exact._batch_invariant._config.split_policy == "auto"
    dec.reset_workspace_buffer(
        ws, torch.empty(8 << 20, dtype=torch.uint8, device=pr.device)
    )
    dec.plan(big.kv_indptr, big.kv_indices, big.kv_last, 32, 8, 128, 16, **plan_kw)
    assert dec._batch_invariant._config.split_policy == "auto"
    q_last = big.q[[int(big.qo_indptr[i + 1]) - 1 for i in range(4)]].contiguous()
    assert torch.equal(bits(dec.run(q_last, big.cache("NHD"))), bits(out_big))
    # Both prefill forward() APIs refuse fp16 QK reduction after a supported plan.
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        32,
        8,
        128,
        16,
        causal=True,
        **kw,
    )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.forward(pr.q, (k, v), causal=True, use_fp16_qk_reduction=True)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        rag.forward(pr.q, pr.k_rag, pr.v_rag, causal=True, use_fp16_qk_reduction=True)


@needs_device
@pytest.mark.skipif(
    torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).total_memory < (60 << 30),
    reason="needs tens of GB of device memory (the large problems and their pools)",
)
def test_output_beyond_2_31_elements():
    """An output of more than 2^31 elements: the kernels' output and workspace offsets are 64-bit. R2 gives the check: the
    last requests of the large batch, run alone, give the same bits (prefill: the row body; decode: the Swaps body)."""
    n, ql, Hq, Hkv, D = (
        4160,
        64,
        64,
        8,
        128,
    )  # 266,240 rows x 64 heads x 128 > 2^31 output elements
    pr = Problem([ql] * n, [ql] * n, Hq, Hkv, D, 16, seed=12)
    out = run_paged_prefill(pr)
    assert out.numel() > 2**31
    tail = 3
    sub = Problem([ql] * tail, [ql] * tail, Hq, Hkv, D, 16, seed=13)
    sub.q = pr.q[-tail * ql :].contiguous()
    sub.k_rag, sub.v_rag = pr.k_rag[-tail * ql :], pr.v_rag[-tail * ql :]
    rows = (-tail * ql, None)
    # the sub-batch's paged cache: the tail requests' pages of the large pool, in the large pool (same page indices)
    sub.k_nhd, sub.v_nhd = pr.k_nhd, pr.v_nhd
    sub.kv_indices = pr.kv_indices[int(pr.kv_indptr[-tail - 1]) :].contiguous()
    sub.kv_indptr = (pr.kv_indptr[-tail - 1 :] - pr.kv_indptr[-tail - 1]).contiguous()
    sub.kv_last = pr.kv_last[-tail:].contiguous()
    assert torch.equal(bits(run_paged_prefill(sub)), bits(out[rows[0] :]))
    del out
    n_dec = 262_200  # 262,200 rows x 64 heads x 128 > 2^31
    dec = Problem([1] * n_dec, [1] * n_dec, Hq, Hkv, D, 1, seed=14)
    out, _ = run_decode(dec)
    assert out.numel() > 2**31
    sub = Problem([1] * tail, [1] * tail, Hq, Hkv, D, 1, seed=15)
    sub.q = dec.q[-tail:].contiguous()
    sub.k_nhd, sub.v_nhd = dec.k_nhd, dec.v_nhd
    sub.kv_indices = dec.kv_indices[int(dec.kv_indptr[-tail - 1]) :].contiguous()
    sub.kv_indptr = (dec.kv_indptr[-tail - 1 :] - dec.kv_indptr[-tail - 1]).contiguous()
    sub.kv_last = dec.kv_last[-tail:].contiguous()
    small, _ = run_decode(sub)
    assert torch.equal(bits(small), bits(out[-tail:]))
    del out, dec
    # the split path past 2^31: many short requests and one long-KV request whose split units write partials to the workspace and
    # fold them in the fixup kernel or in-kernel; the long request alone gives the same bits (R2)
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine

    D = 256
    n_short, long_kv = 2100, 65536
    pr = Problem(
        [ql] * n_short + [ql], [ql] * n_short + [long_kv], Hq, Hkv, D, 16, seed=16
    )
    ws = workspace(pr.device, mb=768)
    alone = Problem([ql], [long_kv], Hq, Hkv, D, 16, seed=17)
    alone.q = pr.q[-ql:].contiguous()
    alone.k_nhd, alone.v_nhd = pr.k_nhd, pr.v_nhd
    alone.kv_indices = pr.kv_indices[int(pr.kv_indptr[-2]) :].contiguous()
    alone.kv_indptr = (pr.kv_indptr[-2:] - pr.kv_indptr[-2]).contiguous()
    alone.kv_last = pr.kv_last[-1:].contiguous()
    for merge in ("fixup", "inkernel"):
        cfg = replace(engine.default_config(D=D), split_policy="split", merge=merge)
        outs, plans = [], []
        for problem in (pr, alone):
            planned = engine.plan_attention(
                problem.qo_indptr,
                problem.kv_indptr,
                problem.kv_last,
                Hq,
                Hkv,
                D,
                16,
                -1,
                cfg,
                ws,
                pr.device,
            )
            plans.append(planned)
            outs.append(
                engine.run_attention(
                    planned,
                    problem.q,
                    problem.k_nhd,
                    problem.v_nhd,
                    problem.kv_indptr,
                    problem.kv_indices,
                    1.0 / math.sqrt(D),
                    -1,
                    "NHD",
                    None,
                    cfg,
                )
            )
        big_out, alone_out = outs
        assert big_out.numel() > 2**31
        assert plans[0].plan.ws_rows > 0, merge  # the large batch's plan splits
        assert torch.equal(bits(big_out[-ql:]), bits(alone_out)), merge
        del outs, big_out, alone_out


@needs_device
@pytest.mark.skipif(
    torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).total_memory < (60 << 30),
    reason="needs tens of GB of device memory (the large problems and their pools)",
)
def test_fixup_beyond_grid_y_limit():
    """More split groups than the hardware's grid.y extent (65,535): the fixup kernel strides over them; the same bits as the wrapper's
    own plan of the batch (R3)."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine

    n, D = (
        8200,
        64,
    )  # 8,200 requests x 8 KV heads = 65,600 two-chunk decode units, every one a split group folded by the fixup
    pr = Problem([1] * n, [520] * n, 32, 8, D, 16, seed=18)
    ref, _ = run_decode(pr)
    cfg = replace(engine.default_config(D=D), split_policy="split", merge="fixup")
    planned = engine.plan_attention(
        pr.qo_indptr, pr.kv_indptr, pr.kv_last, 32, 8, D, 16, -1, cfg, None, pr.device
    )
    assert len(planned.plan.fixup_groups) > 65535
    out = engine.run_attention(
        planned,
        pr.q,
        pr.k_nhd,
        pr.v_nhd,
        pr.kv_indptr,
        pr.kv_indices,
        1.0 / math.sqrt(D),
        -1,
        "NHD",
        None,
        cfg,
    )
    assert torch.equal(bits(out), bits(ref))


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_hardware_row_max_equals_the_register_tree(D, monkeypatch):
    """The tile row maximum taken from the TMEM load (the parts that have the instruction) gives the bits of the register
    tree, on finite rows and on rows whose scores hold NaN, +-inf and signed zeros: the maximum is exact and order-free, so
    the placement reaches no value. Patching the gate selects the tree kernel for the comparison."""
    from flashinfer.attention.batch_invariant import engine

    dev = torch.device("cuda")
    if not engine.hw_row_max_enabled(dev):
        pytest.skip("this part has no hardware row maximum")
    pr = Problem([300, 1000, 64], [700, 2500, 3000], 32, 8, D, 16, seed=3)
    pr.q[5, 3, 7] = float("nan")
    pr.q[310, 1, 0] = float("inf")
    pr.q[311, 2, 1] = float("-inf")
    pr.q[1300] = 0.0
    hw = bits(run_paged_prefill(pr))
    monkeypatch.setattr(engine, "hw_row_max_enabled", lambda device=None, D=128: False)
    assert not engine.hw_row_max_enabled(dev)
    tree = bits(run_paged_prefill(pr))
    assert torch.equal(hw, tree)
    assert torch.isnan(tree.view(torch.bfloat16).float()).any()


@needs_device
def test_hardware_row_max_is_a_head_dim_placement():
    """The hardware row maximum is taken at D <= 128 only (the two-stage TMEM plan at D = 256 keeps the register tree), on the
    parts that have the instruction; the D = 256 kernels are the tree kernels on every part, and a non-CUDA device never takes it."""
    from flashinfer.attention.batch_invariant import engine

    dev = torch.device("cuda")
    assert not engine.hw_row_max_enabled(dev, 256)
    assert (
        engine.hw_row_max_enabled(dev, 128)
        == engine.hw_row_max_enabled(dev, 64)
        == engine.hw_row_max_enabled(dev)
    )
    assert engine.hw_row_max_enabled(torch.device("cpu"), 64) is False


# ------------------------------------------------------------------------------------------------------ the non-causal class
def reference_noncausal(pr: Problem):
    """fp32 non-causal attention per request (every token sees every key of its request), the yardstick for accuracy."""
    outs = []
    tok_q = tok_kv = 0
    g = pr.Hq // pr.Hkv
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        q = pr.q[tok_q : tok_q + ql].float()
        k = pr.k_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        v = pr.v_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(pr.D)
        p = torch.softmax(s, dim=-1)
        outs.append(torch.einsum("hqk,khd->qhd", p, v))
        tok_q += ql
        tok_kv += kl
    return torch.cat(outs)


def run_decode_noncausal(pr: Problem, q_len: int, layout="NHD", ws=None, **run_kw):
    """The decode wrapper with ``q_len_per_req = q_len`` and ``is_causal=False`` on the LAST ``q_len`` tokens of every request."""
    assert all(ql >= q_len for ql in pr.q_lens)
    rows = torch.cat(
        [
            torch.arange(
                int(pr.qo_indptr[i + 1]) - q_len,
                int(pr.qo_indptr[i + 1]),
                device=pr.device,
            )
            for i in range(len(pr.q_lens))
        ]
    )
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws if ws is not None else workspace(pr.device), layout, batch_invariant=True
    )
    w.plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=q_len,
        is_causal=False,
    )
    return w.run(pr.q[rows].contiguous(), pr.cache(layout), **run_kw), rows


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", WRAPPERS)
def test_noncausal_fingerprint_is_a_function_of_head_dim_and_mode(op):
    """The mask mode is a class dimension: the non-causal fingerprint differs from the causal one at every head dim and each is
    shared by the three wrappers."""
    for D in (64, 128, 256):
        nc = bi.fingerprint(op, head_dim=D, causal=False)
        c = bi.fingerprint(op, head_dim=D, causal=True)
        assert nc != c and nc.startswith(f"attn-bf16-d{D}-nc-")
        assert c == bi.fingerprint(WRAPPERS[0], head_dim=D, causal=True)
        assert nc == bi.fingerprint(WRAPPERS[0], head_dim=D, causal=False)
    assert (
        len({bi.fingerprint(op, head_dim=D, causal=False) for D in (64, 128, 256)}) == 3
    )
    assert {
        D: bi.fingerprint(op, head_dim=D, causal=False) for D in (64, 128, 256)
    } == {
        64: "attn-bf16-d64-nc-5c64fc377eb66759",
        128: "attn-bf16-d128-nc-421e018610a7f93c",
        256: "attn-bf16-d256-nc-603c24eeb8691c0a",
    }
    # the pinned causal fingerprints are unchanged by the new class
    from flashinfer.attention.batch_invariant.spec import FINGERPRINTS

    for D, fp in FINGERPRINTS.items():
        assert bi.fingerprint(op, head_dim=D, causal=True) == fp


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", WRAPPERS[1:])
def test_prefill_fingerprint_needs_the_mask_mode(op):
    """The prefill wrappers' ``plan()`` defaults to ``causal=False``, the non-causal class: their receipt takes the mode as a
    fixed dimension, so a receipt asked without it (or with ``None``) raises instead of naming the causal class."""
    from flashinfer.attention.batch_invariant.spec import FINGERPRINTS

    for dims in (dict(head_dim=128), dict(head_dim=128, causal=None)):
        with pytest.raises(TypeError, match="causal") as e:
            bi.fingerprint(op, **dims)
        assert "causal=True" in str(e.value) and "causal=False" in str(e.value)
    with pytest.raises(TypeError, match="head_dim"):
        bi.fingerprint(op, causal=True)
    for D, fp in FINGERPRINTS.items():
        assert bi.fingerprint(op, head_dim=D, causal=True) == fp
        assert bi.fingerprint(op, head_dim=D, causal=False) != fp


@pytest.mark.cpu_only
def test_decode_fingerprint_defaults_to_the_causal_class():
    """The decode wrapper's mode is optional: omitted or ``None`` is the causal class (its ``is_causal=None``), never the
    truth value of ``None``."""
    from flashinfer.attention.batch_invariant.spec import FINGERPRINTS

    op = WRAPPERS[0]
    for D, fp in FINGERPRINTS.items():
        assert bi.fingerprint(op, head_dim=D) == fp
        assert bi.fingerprint(op, head_dim=D, causal=None) == fp
        assert bi.fingerprint(op, head_dim=D, causal=True) == fp
        nc = bi.fingerprint(op, head_dim=D, causal=False)
        assert nc != fp and nc == bi.fingerprint(WRAPPERS[1], head_dim=D, causal=False)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("Hq,Hkv", [(32, 8), (8, 8)])
def test_noncausal_matches_reference(D, Hq, Hkv):
    """The non-causal class against fp32 non-causal attention (every token sees every key of its request), paged and ragged; a
    request with more query tokens than keys is a member of the class."""
    pr = Problem([300, 1000, 64, 40], [700, 2500, 3000, 17], Hq, Hkv, D, 16, seed=21)
    ref = reference_noncausal(pr)
    tol = 2e-2 + 1e-2 * ref.abs().max().item()
    out = run_paged_prefill(pr, causal=False)
    assert (out.float() - ref).abs().max().item() < tol
    out = run_ragged_prefill(pr, causal=False)
    assert (out.float() - ref).abs().max().item() < tol


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("page", [1, 16, 128])
def test_noncausal_paged_equals_ragged(D, page):
    """R4: the paged and the ragged KV layouts hand the kernel the same keys: the same bits under the non-causal class."""
    pr = Problem(
        [300, 1000, 64, 2048], [700, 2500, 3000, 2048], 32, 8, D, page, seed=22
    )
    assert torch.equal(
        bits(run_paged_prefill(pr, causal=False)),
        bits(run_ragged_prefill(pr, causal=False)),
    )
    assert torch.equal(
        bits(run_paged_prefill(pr, "HND", causal=False)),
        bits(run_ragged_prefill(pr, "HND", causal=False)),
    )


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_noncausal_query_chunks_equal_full(D):
    """Chunked prefill under the non-causal class: a request's query rows run in chunks, each chunk planned over the request's
    FULL key set, give the bits of the one-shot run row for row (a row's visible set is ``[0, kv_len)`` whatever the cut), paged and
    ragged. Two requests cut at different points (inside a 512-key chunk and at a tile boundary); incremental KV growth is not
    this test -- a chunk run over a shorter key set is that chunk's view of those keys, not a prefix of the full run."""
    kv = [1700, 1000]
    cut = [700, 512]
    full = Problem(kv, kv, 32, 8, D, 16, seed=15)
    out_full = bits(run_paged_prefill(full, causal=False))
    assert torch.equal(out_full, bits(run_ragged_prefill(full, causal=False)))
    rows = [slice(int(full.qo_indptr[i]), int(full.qo_indptr[i + 1])) for i in range(2)]
    for part, q_lens in enumerate(([cut[0], cut[1]], [kv[0] - cut[0], kv[1] - cut[1]])):
        prob = Problem(q_lens, kv, 32, 8, D, 16, seed=16 + part)
        prob.q = torch.cat(
            [
                full.q[rows[i]][: cut[i]] if part == 0 else full.q[rows[i]][cut[i] :]
                for i in range(2)
            ]
        ).contiguous()
        prob.k_rag, prob.v_rag = full.k_rag.clone(), full.v_rag.clone()
        prob = _repack(prob)
        out_p = bits(run_paged_prefill(prob, causal=False))
        out_r = bits(run_ragged_prefill(prob, causal=False))
        off = 0
        for i in range(2):
            ref = (
                out_full[rows[i]][: cut[i]]
                if part == 0
                else out_full[rows[i]][cut[i] :]
            )
            n = ref.shape[0]
            assert torch.equal(out_p[off : off + n], ref), (D, part, i, "paged")
            assert torch.equal(out_r[off : off + n], ref), (D, part, i, "ragged")
            off += n


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_noncausal_prefill_equals_multi_token_decode(D, layout):
    """R4: the decode wrapper with ``q_len_per_req = 4`` and ``is_causal=False`` gives, for the last four tokens of every request,
    the bits of the non-causal prefill rows; and every token of a request has the bits of its position-independent class term
    (the first four tokens' rows equal the last four's when their queries are the same)."""
    q_len = 4
    pr = Problem([256, 33, 1024, 7], [1500, 2500, 1024, 4096], 32, 8, D, 16, seed=23)
    pre = bits(run_paged_prefill(pr, layout, causal=False))
    dec, rows = run_decode_noncausal(pr, q_len, layout)
    assert torch.equal(bits(dec), pre[rows])
    # the position does not enter the non-causal term: the same query at another position of the same request gives the same bits
    pr2 = Problem(pr.q_lens, pr.kv_lens, 32, 8, D, 16, seed=23)
    for i in range(len(pr.q_lens)):
        a, b = int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1])
        pr2.q[a:b] = pr.q[a:b].flip(0)
    pre2 = bits(run_paged_prefill(pr2, layout, causal=False))
    for i in range(len(pr.q_lens)):
        a, b = int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1])
        assert torch.equal(pre2[a:b], pre[a:b].flip(0)), i


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_noncausal_batch_permutation_and_subbatch_invariance(D):
    """R2 under the non-causal class: a request's rows are the same bits in a batch of one, in a permuted batch and in a sub-batch;
    paged prefill, ragged prefill and multi-token decode."""
    q_lens, kv_lens = [300, 1, 1000, 64, 4], [700, 2500, 2500, 3000, 4]
    pr = Problem(q_lens, kv_lens, 32, 8, D, 16, seed=24)
    full_p = bits(run_paged_prefill(pr, causal=False))
    full_r = bits(run_ragged_prefill(pr, causal=False))
    assert torch.equal(full_p, full_r)
    for sel in ([2], [4, 0], [3, 1, 2], [1, 0, 4, 3, 2]):
        sub = Problem(
            [q_lens[i] for i in sel], [kv_lens[i] for i in sel], 32, 8, D, 16, seed=25
        )
        for j, i in enumerate(sel):
            qa, qb = int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1])
            sa, sb = int(sub.qo_indptr[j]), int(sub.qo_indptr[j + 1])
            sub.q[sa:sb] = pr.q[qa:qb]
            ka, kb = int(pr.kv_indptr_rag[i]), int(pr.kv_indptr_rag[i + 1])
            ta, tb = int(sub.kv_indptr_rag[j]), int(sub.kv_indptr_rag[j + 1])
            sub.k_rag[ta:tb] = pr.k_rag[ka:kb]
            sub.v_rag[ta:tb] = pr.v_rag[ka:kb]
        sub = _repack(sub)
        got_p = bits(run_paged_prefill(sub, causal=False))
        got_r = bits(run_ragged_prefill(sub, causal=False))
        for j, i in enumerate(sel):
            qa, qb = int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1])
            sa, sb = int(sub.qo_indptr[j]), int(sub.qo_indptr[j + 1])
            assert torch.equal(got_p[sa:sb], full_p[qa:qb]), (D, sel, i, "paged")
            assert torch.equal(got_r[sa:sb], full_r[qa:qb]), (D, sel, i, "ragged")
    # multi-token decode of the whole batch against decode of a sub-batch (every request has at least 4 tokens)
    pr4 = Problem(
        [300, 8, 1000, 64, 4], [700, 2500, 2500, 3000, 4], 32, 8, D, 16, seed=26
    )
    dec, rows = run_decode_noncausal(pr4, 4)
    dec = bits(dec)
    sub = Problem([8, 4], [2500, 4], 32, 8, D, 16, seed=27)
    for j, i in enumerate((1, 4)):
        qa, qb = int(pr4.qo_indptr[i]), int(pr4.qo_indptr[i + 1])
        sa, sb = int(sub.qo_indptr[j]), int(sub.qo_indptr[j + 1])
        sub.q[sa:sb] = pr4.q[qa:qb]
        ka, kb = int(pr4.kv_indptr_rag[i]), int(pr4.kv_indptr_rag[i + 1])
        ta, tb = int(sub.kv_indptr_rag[j]), int(sub.kv_indptr_rag[j + 1])
        sub.k_rag[ta:tb] = pr4.k_rag[ka:kb]
        sub.v_rag[ta:tb] = pr4.v_rag[ka:kb]
    sub = _repack(sub)
    dsub, _ = run_decode_noncausal(sub, 4)
    assert torch.equal(bits(dsub), torch.cat([dec[4:8], dec[16:20]]))


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_noncausal_config_agreement(D):
    """R3 under the non-causal class: every member of the configuration space gives the bits of the wrapper's pick (the whole space
    at D = 128 / 256, every 7th point at D = 64), and so does the paired placement: at D = 64, and at D = 128 on 328 KB parts
    (pairing forced with an SM count of one; its rings, the split kind with both fold placements). Under this class the Q tiles
    of a request share one chunk and tile range, so every pair's two tiles walk the same keys."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.swaps.operands import arch_smem_cap

    if D == 64:
        pr = Problem([2048, 2048, 1], [4096, 3000, 1000], 32, 8, D, 16, seed=28)
    else:
        pr = Problem([256, 1, 1000, 1], [3000, 2500, 1000, 5000], 32, 8, D, 16, seed=28)
    ref = bits(run_paged_prefill(pr, causal=False))
    space = engine.all_valid_configs(D)
    cfgs = list(space[::7] if D == 64 else space)
    q2_sm = (
        None  # the SM count the paired configurations plan with (None: the device's)
    )
    if D == 64:
        two = replace(engine.default_config(D=D), softmax_wgs=2, q2=True)
        rings = (2, 3) + ((4,) if arch_smem_cap(pr.device) >= (300 << 10) else ())
        cfgs += [replace(two, kv_slots=s) for s in rings]
    elif D == 128 and arch_smem_cap(pr.device) >= (300 << 10):
        two = replace(engine.default_config(D=D), softmax_wgs=2, q2=True)
        q2_sm = 1
        cfgs += [
            replace(two, kv_slots=s, split_policy=p, merge=m)
            for s in (2, 3)
            for p, m in (("auto", "auto"), ("split", "auto"), ("split", "inkernel"))
        ]
    for cfg in cfgs:
        planned = engine.plan_attention(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_last,
            32,
            8,
            D,
            16,
            -1,
            cfg,
            None,
            pr.device,
            sm_count=q2_sm if cfg.q2 else None,
            causal=False,
        )
        if cfg.q2:
            assert planned.plan.num_launch is not None, (cfg, planned.plan.num_units)
        out = engine.run_attention(
            planned,
            pr.q,
            pr.k_nhd,
            pr.v_nhd,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(D),
            -1,
            "NHD",
            None,
            cfg,
        )
        assert torch.equal(bits(out), ref), cfg


@needs_device
def test_noncausal_refusals_and_single_token_decode():
    """A window is not a parameter of the non-causal class (prefill and decode); a request with query tokens and no key has no
    visible key and is refused; forward() must agree with the planned mask mode and a rejection preserves the plan; a single-token
    decode step is the causal class whatever ``is_causal`` says (the same bits)."""
    pr = Problem([64, 3], [700, 90], 32, 8, 128, 16, seed=29)
    ws = workspace(pr.device)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", batch_invariant=True)
    args = (pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, 32, 8, 128, 16)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.plan(*args, causal=False, window_left=32, **kw)
    rag = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws, "NHD", batch_invariant=True
    )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        rag.plan(
            pr.qo_indptr,
            pr.kv_indptr_rag,
            32,
            8,
            128,
            causal=False,
            window_left=0,
            **kw,
        )
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a request with query tokens and no key: a row without a visible key
        rag.plan(
            pr.qo_indptr,
            torch.tensor([0, 700, 700], dtype=torch.int32, device=pr.device),
            32,
            8,
            128,
            causal=False,
            **kw,
        )
    # forward() must agree with the planned class; a rejection leaves the plan in place
    w.plan(*args, causal=False, **kw)
    expected = bits(w.run(pr.q, pr.cache("NHD"))).clone()
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.forward(pr.q, pr.cache("NHD"), causal=True)
    assert torch.equal(bits(w.run(pr.q, pr.cache("NHD"))), expected)
    assert torch.equal(bits(w.forward(pr.q, pr.cache("NHD"), causal=False)), expected)
    assert torch.equal(bits(w.forward(pr.q, pr.cache("NHD"))), expected)
    assert not torch.equal(bits(run_paged_prefill(pr)), expected)
    # the single-token decode step: is_causal=False and True (and the default) are one class
    last = torch.tensor(
        [int(pr.qo_indptr[i + 1]) - 1 for i in range(2)], device=pr.device
    )
    q1 = pr.q[last].contiguous()
    outs = []
    for is_causal in (None, True, False):
        dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws, "NHD", batch_invariant=True
        )
        dec.plan(
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            32,
            8,
            128,
            16,
            is_causal=is_causal,
            **kw,
        )
        outs.append(bits(dec.run(q1, pr.cache("NHD"))).clone())
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
    assert torch.equal(outs[0], bits(run_paged_prefill(pr))[last])
    # which is also the non-causal class's last row (the last token sees every key in both classes)
    assert torch.equal(outs[0], expected[last])


# ------------------------------------------------------------------------------------------------------ workspace sizing
def _host_delegate(kind):
    """The wrappers' delegate without a device: only its host-side sizing (``workspace_bytes``) is used, which reads the kind and
    the device (the host planner's default SM count on the CPU)."""
    from flashinfer.attention.batch_invariant.wrappers import BatchInvariantAttention

    d = object.__new__(BatchInvariantAttention)
    d.kind = kind
    d.device = torch.device("cpu")
    return d


def _i32(values):
    return torch.tensor(values, dtype=torch.int32)


@pytest.mark.cpu_only
def test_workspace_sizing_raises_what_plan_refuses():
    """The sizing call runs the request and mask-mode checks of ``plan()``: every input the plan refuses is the class's typed error
    here too, never an assertion of the host planner."""
    paged = _host_delegate("prefill")
    one = (
        _i32([0, 100]),
        _i32([0, 2]),
        _i32([16]),
        8,
        8,
        128,
        16,
    )  # 100 tokens, 32 keys
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="window_left 5"):
        paged.workspace_bytes(*one, window_left=5, causal=False)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="100 query tokens"):
        paged.workspace_bytes(*one, causal=True)
    assert (
        paged.workspace_bytes(*one, causal=False) >= 0
    )  # q_len > kv_len is a member of the non-causal class
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="over no key"):
        paged.workspace_bytes(
            _i32([0, 5]), _i32([0, 0]), _i32([0]), 8, 8, 128, 16, causal=False
        )
    ok = (_i32([0, 5]), _i32([0, 1]), _i32([8]))
    for heads_dim_page in ((7, 3, 128, 16), (8, 8, 128, 3), (8, 8, 96, 16)):
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            paged.workspace_bytes(*ok, *heads_dim_page)
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # one last-page length per request
        paged.workspace_bytes(_i32([0, 5]), _i32([0, 1]), _i32([8, 8]), 8, 8, 128, 16)
    with pytest.raises(bi.BatchInvariantUnsupportedError):  # one KV range per request
        paged.workspace_bytes(_i32([0, 5, 9]), _i32([0, 1]), _i32([8]), 8, 8, 128, 16)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        paged.workspace_bytes(None, _i32([0, 1]), _i32([8]), 8, 8, 128, 16)
    ragged = _host_delegate("ragged")
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="window_left 0"):
        ragged.workspace_bytes(
            _i32([0, 4]), _i32([0, 9]), None, 8, 8, 128, 1, window_left=0, causal=False
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="over no key"):
        ragged.workspace_bytes(
            _i32([0, 4]), _i32([0, 0]), None, 8, 8, 128, 1, causal=False
        )
    # multi-token decode over a request with one key: a member of the non-causal class, outside the causal one
    decode = _host_delegate("decode")
    one_key = (None, _i32([0, 1]), _i32([1]), 16, 8, 128, 16)
    assert decode.workspace_bytes(*one_key, q_len_per_req=4, causal=False) == 0
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="4 query tokens"):
        decode.workspace_bytes(*one_key, q_len_per_req=4, causal=True)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        decode.workspace_bytes(*one_key, q_len_per_req=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("D", [64, 128, 256])
def test_workspace_size_is_a_function_of_the_mask_mode(D):
    """The two classes plan different units for the same batch: under the causal class the tokens of the first chunk see one chunk
    (fused units, no partials), under the non-causal class every token sees every chunk of its request, so the split plan of the
    same request holds more partial rows. The sizing follows the mode it is given."""
    from flashinfer.attention.batch_invariant.plan import ws_row
    from flashinfer.attention.batch_invariant.spec import chunk_len

    L = 2 * chunk_len(D)
    # two heads: few enough wide units that the planner's rule splits them at every supported SM count
    request = (_i32([0, L]), _i32([0, L // 16]), _i32([16]), 2, 2, D, 16)
    paged = _host_delegate("prefill")
    causal = paged.workspace_bytes(*request, causal=True)
    noncausal = paged.workspace_bytes(*request, causal=False)
    assert 0 < causal < noncausal
    assert causal % (ws_row(D) * 4) == 0 and noncausal % (ws_row(D) * 4) == 0
    ragged = _host_delegate("ragged")
    packed = (_i32([0, L]), _i32([0, L]), None, 2, 2, D, 1)
    assert ragged.workspace_bytes(*packed, causal=True) == causal
    assert ragged.workspace_bytes(*packed, causal=False) == noncausal


def _exact_workspace(need, device):
    return torch.empty(need, dtype=torch.uint8, device=device)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_prefill_workspace_size_plans_both_classes_without_fallback(D):
    """``workspace_size`` with the mask mode of the plan, then a buffer of exactly that many bytes: the plan of either class keeps its
    split units (no fused fallback) and gives the bits of a large workspace; one byte row less falls back to fused units, the same
    bits. The two classes need different sizes for this request."""
    from flashinfer.attention.batch_invariant.spec import chunk_len

    L = 2 * chunk_len(D)
    # two heads: few enough wide units that the planner's rule splits them at every supported SM count
    pr = Problem([L], [L], 2, 2, D, 16, seed=41)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    args = (pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, 2, 2, D, 16)
    sizer = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device, mb=8), "NHD", batch_invariant=True
    )
    needs = {}
    for causal in (True, False):
        need, int_need = sizer.workspace_size(*args, causal=causal, **kw)
        assert need > 0 and int_need == 0
        needs[causal] = need
        ref = bits(run_paged_prefill(pr, causal=causal))
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _exact_workspace(need, pr.device), "NHD", batch_invariant=True
        )
        w.plan(*args, causal=causal, **kw)
        delegate = w._batch_invariant
        assert delegate._config.split_policy == "auto"
        assert delegate._planned.plan.ws_rows > 0 and delegate._planned.causal == causal
        assert torch.equal(bits(w.run(pr.q, pr.cache("NHD"))), ref)
        small = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            _exact_workspace(need - 16, pr.device), "NHD", batch_invariant=True
        )
        small.plan(*args, causal=causal, **kw)
        assert small._batch_invariant._config.split_policy == "fused"
        assert torch.equal(bits(small.run(pr.q, pr.cache("NHD"))), ref)
    assert needs[True] < needs[False]
    # the causal size does not hold the non-causal plan of the same request: sized with the wrong mode, the plan falls back
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        _exact_workspace(needs[True], pr.device), "NHD", batch_invariant=True
    )
    w.plan(*args, causal=False, **kw)
    assert w._batch_invariant._config.split_policy == "fused"


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_decode_workspace_size_plans_both_classes_without_fallback(D):
    """The decode wrapper's ``workspace_size`` takes ``q_len_per_req`` and ``is_causal`` as ``plan()`` does: a buffer of exactly the
    reported size plans the split units of the causal (``is_causal=None`` / ``True``) and of the non-causal (``is_causal=False``)
    multi-token decode, with the bits of a large workspace."""
    q_len = 4
    pr = Problem([q_len] * 4, [8192] * 4, 32, 8, D, 16, seed=42)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    args = (pr.kv_indptr, pr.kv_indices, pr.kv_last, 32, 8, D, 16)
    sizer = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device, mb=8), "NHD", batch_invariant=True
    )
    for is_causal in (None, True, False):
        causal = is_causal is not False
        mode = dict(q_len_per_req=q_len, is_causal=is_causal)
        need, int_need = sizer.workspace_size(*args, **mode, **kw)
        assert need > 0 and int_need == 0
        big = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace(pr.device), "NHD", batch_invariant=True
        )
        big.plan(*args, **mode, **kw)
        ref = bits(big.run(pr.q, pr.cache("NHD"))).clone()
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _exact_workspace(need, pr.device), "NHD", batch_invariant=True
        )
        w.plan(*args, **mode, **kw)
        delegate = w._batch_invariant
        assert delegate._config.split_policy == "auto"
        assert delegate._planned.plan.ws_rows > 0 and delegate._planned.causal == causal
        assert torch.equal(bits(w.run(pr.q, pr.cache("NHD"))), ref)
        prefill = bits(run_paged_prefill(pr, causal=causal))
        assert torch.equal(
            ref, prefill
        )  # every request's four tokens are its whole query block


@needs_device
def test_workspace_size_raises_the_typed_errors_of_plan():
    """Through the wrappers: the sizing call refuses what ``plan()`` refuses with the class's typed error. The paged prefill
    wrapper's ``causal`` defaults to ``False`` in both calls, so a windowed (causal) batch sized without ``causal=True`` is refused
    like the plan it would size; the decode wrapper sizes a non-causal multi-token decode over a one-key request and refuses the
    causal one."""
    pr = Problem([64, 3], [700, 90], 32, 8, 128, 16, seed=43)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    args = (pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, 32, 8, 128, 16)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device, mb=8), "NHD", batch_invariant=True
    )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.workspace_size(*args, window_left=32, **kw)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.plan(*args, window_left=32, **kw)
    float_bytes, int_bytes = w.workspace_size(*args, causal=True, window_left=32, **kw)
    assert float_bytes >= 0 and int_bytes == 0
    more_queries = Problem([40], [17], 32, 8, 128, 16, seed=44)
    margs = (
        more_queries.qo_indptr,
        more_queries.kv_indptr,
        more_queries.kv_indices,
        more_queries.kv_last,
        32,
        8,
        128,
        16,
    )
    assert w.workspace_size(*margs, causal=False, **kw) == (0, 0)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.workspace_size(*margs, causal=True, **kw)
    with pytest.raises(bi.BatchInvariantUnsupportedError):  # query tokens over no key
        w.workspace_size(
            more_queries.qo_indptr,
            torch.zeros(2, dtype=torch.int32, device=pr.device),
            more_queries.kv_indices,
            torch.zeros(1, dtype=torch.int32, device=pr.device),
            32,
            8,
            128,
            16,
            causal=False,
            **kw,
        )
    one_key = Problem([4], [1], 16, 8, 128, 16, seed=45)
    dargs = (one_key.kv_indptr, one_key.kv_indices, one_key.kv_last, 16, 8, 128, 16)
    dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device, mb=8), "NHD", batch_invariant=True
    )
    assert dec.workspace_size(*dargs, q_len_per_req=4, is_causal=False, **kw) == (0, 0)
    for is_causal in (None, True):
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            dec.workspace_size(*dargs, q_len_per_req=4, is_causal=is_causal, **kw)
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            dec.plan(*dargs, q_len_per_req=4, is_causal=is_causal, **kw)
    dec.plan(*dargs, q_len_per_req=4, is_causal=False, **kw)
    out = dec.run(one_key.q, one_key.cache("NHD"))
    ref = reference_noncausal(one_key)
    assert (out.float() - ref).abs().max().item() < 2e-2 + 1e-2 * ref.abs().max().item()
    with pytest.raises(
        bi.BatchInvariantUnsupportedError
    ):  # a window is not a parameter of the non-causal class
        dec.workspace_size(
            *dargs, q_len_per_req=4, is_causal=False, window_left=8, **kw
        )


# ------------------------------------------------------------------------------------------------------ non-causal placements
@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_noncausal_multi_token_decode_on_the_swaps_body(D):
    """Non-causal multi-token decode whose units all have at most ``SWAPS_MAX_ROWS`` live rows (``g x q_len = 2 x 4``) runs the
    Swaps-AB kernel of the non-causal class: the bits of the non-causal prefill rows (the row body) for the same tokens, of the
    row body's replicated placement of the same decode batch, and the fp32 reference within the class's tolerance. Requests of
    one and of several chunks, and one with fewer keys than query tokens."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine

    assert D in engine.SWAPS_DIMS
    q_len, Hq, Hkv = 4, 16, 8
    assert (Hq // Hkv) * q_len <= engine.SWAPS_MAX_ROWS
    pr = Problem(
        [256, 33, 1024, 7, 4], [1500, 2500, 1024, 4096, 3], Hq, Hkv, D, 16, seed=51
    )
    rows = torch.cat(
        [
            torch.arange(
                int(pr.qo_indptr[i + 1]) - q_len,
                int(pr.qo_indptr[i + 1]),
                device=pr.device,
            )
            for i in range(len(pr.q_lens))
        ]
    )
    q = pr.q[rows].contiguous()
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        Hq,
        Hkv,
        D,
        16,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=q_len,
        is_causal=False,
    )
    delegate = w._batch_invariant
    plan = delegate._planned.plan
    assert delegate._planned.causal is False
    assert delegate._config.small == "swap"
    assert max(d[2] for d in plan.desc) <= engine.SWAPS_MAX_ROWS
    assert engine.swaps_n_pad(plan) > 0  # the plan runs the Swaps-AB kernel
    assert plan.groups  # the multi-chunk requests are split
    dec = w.run(q, pr.cache("NHD"))
    pre = run_paged_prefill(pr, causal=False)
    assert torch.equal(bits(dec), bits(pre)[rows])
    ref = reference_noncausal(pr)[rows]
    err = (dec.float() - ref).abs().max().item()
    assert err < 2e-2 + 1e-2 * ref.abs().max().item(), err
    # the same decode batch through the engine on the row body (small = "rep": the replicated-row placement of small units)
    # and on the Swaps body again: the same bits
    qo = torch.arange(len(pr.q_lens) + 1, dtype=torch.int32, device=pr.device) * q_len
    for small in ("rep", "swap"):
        cfg = replace(engine.default_config(D=D), small=small)
        planned = engine.plan_attention(
            qo,
            pr.kv_indptr,
            pr.kv_last,
            Hq,
            Hkv,
            D,
            16,
            -1,
            cfg,
            None,
            pr.device,
            causal=False,
        )
        out = engine.run_attention(
            planned,
            q,
            pr.k_nhd,
            pr.v_nhd,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(D),
            -1,
            "NHD",
            None,
            cfg,
        )
        assert torch.equal(bits(out), bits(dec)), small


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_noncausal_more_queries_than_keys_split_under_both_merges(D):
    """Non-causal requests of several chunks with more query tokens than keys (and one short query block over more chunks), with
    every multi-chunk unit split and the chunk fold placed in the fixup kernel, in-kernel, or by the planner's rule, and with
    fused units: the bits of the wrapper's own plan, and the fp32 reference within the class's tolerance."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.spec import chunk_len

    C = chunk_len(D)
    q_lens = [1500, 700, 20]
    kv_lens = [2 * C + 37, C + 150, 3 * C + 5]
    assert q_lens[0] > kv_lens[0] > 2 * C and q_lens[1] > kv_lens[1] > C
    Hq = Hkv = 8
    pr = Problem(q_lens, kv_lens, Hq, Hkv, D, 16, seed=52)
    out = run_paged_prefill(pr, causal=False)
    ref = reference_noncausal(pr)
    err = (out.float() - ref).abs().max().item()
    assert err < 2e-2 + 1e-2 * ref.abs().max().item(), err
    assert torch.equal(bits(out), bits(run_ragged_prefill(pr, causal=False)))
    for policy, merge in (
        ("split", "fixup"),
        ("split", "inkernel"),
        ("split", "auto"),
        ("fused", "auto"),
    ):
        cfg = replace(engine.default_config(D=D), split_policy=policy, merge=merge)
        assert cfg.well_formed(D)
        planned = engine.plan_attention(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_last,
            Hq,
            Hkv,
            D,
            16,
            -1,
            cfg,
            None,
            pr.device,
            causal=False,
        )
        plan = planned.plan
        if policy == "fused":
            assert not plan.groups and plan.ws_rows == 0
        else:
            # every (Q tile, KV head) of the three requests is a multi-chunk unit: one split group each
            tiles = sum(-(-ql // plan.tokens_per_tile) for ql in q_lens) * Hkv
            assert len(plan.groups) == tiles and plan.ws_rows > 0
            assert (
                max(gr[3] for gr in plan.groups) == 4
            )  # the short block's four chunks
            assert (
                min(gr[1] for gr in plan.groups)
                <= 32
                < max(gr[1] for gr in plan.groups)
            )
            if merge == "fixup":
                assert len(plan.fixup_groups) == len(plan.groups)
            elif merge == "inkernel":
                assert all(plan.group_inkernel) and not plan.fixup_groups
        got = engine.run_attention(
            planned,
            pr.q,
            pr.k_nhd,
            pr.v_nhd,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(D),
            -1,
            "NHD",
            None,
            cfg,
        )
        assert torch.equal(bits(got), bits(out)), (policy, merge)


# ------------------------------------------------------------------------------------------------------ the non-causal members
NC_SINKS = pytest.mark.parametrize("with_sinks", [False, True], ids=["plain", "sinks"])


def reference_noncausal_members(pr: Problem, sinks=None):
    """fp32 non-causal attention per request with the natural-log LSE of the scaled scores, ``(total_q, Hq)``; with ``sinks``
    every row's softmax has the head's sink logit as one more key of zero value."""
    outs, lses = [], []
    tok_q = tok_kv = 0
    g = pr.Hq // pr.Hkv
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        q = pr.q[tok_q : tok_q + ql].float()
        k = pr.k_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        v = pr.v_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(pr.D)
        if sinks is not None:
            s = torch.cat([s, sinks.float()[:, None, None].expand(-1, ql, 1)], dim=-1)
        p = torch.softmax(s, dim=-1)[..., :kl]
        outs.append(torch.einsum("hqk,khd->qhd", p, v))
        lses.append(torch.logsumexp(s, dim=-1).t())
        tok_q += ql
        tok_kv += kl
    return torch.cat(outs), torch.cat(lses)


def _nc_run_kw(pr, with_sinks, seed=0, **kw):
    """Run-time arguments of a non-causal call with the LSE and, when asked, sinks; the sinks next to them."""
    sinks = sink_logits(pr, seed=seed) if with_sinks else None
    kw = dict(LSE, **kw)
    if with_sinks:
        kw["sinks"] = sinks
    return kw, sinks


def _nc_ragged(pr, kw, layout="NHD"):
    """The ragged wrapper under the non-causal class with the run-time arguments ``kw`` (its sinks go to ``_sinks``)."""
    kw = dict(kw)
    sinks = kw.pop("sinks", None)
    return run_ragged_prefill(pr, layout, causal=False, run_kw=kw, sinks=sinks)


@pytest.mark.cpu_only
@pytest.mark.parametrize("op", WRAPPERS)
def test_noncausal_member_fingerprints_are_pinned(op):
    """The LSE and sink members of the non-causal class have receipts of their own, the mode before the member in the
    name; the receipts of the causal class and of its members do not move."""
    from flashinfer.attention.batch_invariant import spec

    nc = {
        64: "attn-bf16-d64-nc-5c64fc377eb66759",
        128: "attn-bf16-d128-nc-421e018610a7f93c",
        256: "attn-bf16-d256-nc-603c24eeb8691c0a",
    }
    nc_lse = {
        (64, "log2"): "attn-bf16-d64-nc-lse-log2-f287f9e1fd18384f",
        (64, "ln"): "attn-bf16-d64-nc-lse-ln-f1552997d639d2ce",
        (128, "log2"): "attn-bf16-d128-nc-lse-log2-66ad5536ca59cb76",
        (128, "ln"): "attn-bf16-d128-nc-lse-ln-8953d00478ded858",
        (256, "log2"): "attn-bf16-d256-nc-lse-log2-9bfafd1d8cbeb36d",
        (256, "ln"): "attn-bf16-d256-nc-lse-ln-67f2e98028fae0ef",
    }
    nc_sink = {
        64: "attn-bf16-d64-nc-sink-e2b883b827085097",
        128: "attn-bf16-d128-nc-sink-f380a0e936c103f3",
        256: "attn-bf16-d256-nc-sink-f0a0bf2c7f86e1b7",
    }
    nc_sink_lse = {
        (64, "log2"): "attn-bf16-d64-nc-sink-lse-log2-e973b28b732c6827",
        (64, "ln"): "attn-bf16-d64-nc-sink-lse-ln-2a3b2f4f2e221fe6",
        (128, "log2"): "attn-bf16-d128-nc-sink-lse-log2-760246bf1153b0c1",
        (128, "ln"): "attn-bf16-d128-nc-sink-lse-ln-43249ae085aa93a0",
        (256, "log2"): "attn-bf16-d256-nc-sink-lse-log2-edc47c7137f23613",
        (256, "ln"): "attn-bf16-d256-nc-sink-lse-ln-5e999137d1b8c7e3",
    }
    assert nc == spec.NC_FINGERPRINTS and nc_lse == spec.NC_LSE_FINGERPRINTS
    assert nc_sink == spec.NC_SINK_FINGERPRINTS
    assert nc_sink_lse == spec.NC_SINK_LSE_FINGERPRINTS
    for D in (64, 128, 256):
        assert bi.fingerprint(op, head_dim=D, causal=False) == nc[D]
        assert bi.fingerprint(op, head_dim=D, causal=False, sinks=True) == nc_sink[D]
        assert bi.fingerprint(op, head_dim=D, causal=True) == spec.FINGERPRINTS[D]
        assert (
            bi.fingerprint(op, head_dim=D, causal=True, sinks=True)
            == spec.SINK_FINGERPRINTS[D]
        )
        for base in ("log2", "ln"):
            got = bi.fingerprint(op, head_dim=D, causal=False, lse_base=base)
            assert got == nc_lse[(D, base)]
            got = bi.fingerprint(
                op, head_dim=D, causal=False, lse_base=base, sinks=True
            )
            assert got == nc_sink_lse[(D, base)]
            got = bi.fingerprint(op, head_dim=D, causal=True, lse_base=base)
            assert got == spec.LSE_FINGERPRINTS[(D, base)]
            got = bi.fingerprint(op, head_dim=D, causal=True, lse_base=base, sinks=True)
            assert got == spec.SINK_LSE_FINGERPRINTS[(D, base)]
    every = (
        list(nc.values())
        + list(nc_lse.values())
        + list(nc_sink.values())
        + list(nc_sink_lse.values())
        + list(spec.FINGERPRINTS.values())
        + list(spec.LSE_FINGERPRINTS.values())
        + list(spec.SINK_FINGERPRINTS.values())
        + list(spec.SINK_LSE_FINGERPRINTS.values())
    )
    assert len(set(every)) == 36
    if op != WRAPPERS[0]:  # the prefill wrappers' member receipts need the mode too
        for dims in (dict(lse_base="ln"), dict(sinks=True)):
            with pytest.raises(TypeError, match="causal"):
                bi.fingerprint(op, head_dim=128, **dims)


@pytest.mark.cpu_only
def test_noncausal_member_kernels_have_their_own_names():
    """A non-causal kernel with sinks is an object of its own: the mode, then the member, in the row body, the Swaps body
    and the fixup."""
    from flashinfer.attention.batch_invariant import fixup
    from flashinfer.attention.batch_invariant.blocks import compile as row
    from flashinfer.attention.batch_invariant.swaps import compile as swaps

    base = row.kernel_name(128, 4, 16, 4)
    assert row.kernel_name(128, 4, 16, 4, mask_mode="non_causal") == base + "_nc"
    assert row.kernel_name(128, 4, 16, 4, sinks=True) == base + "_sink"
    assert (
        row.kernel_name(128, 4, 16, 4, mask_mode="non_causal", sinks=True)
        == base + "_nc_sink"
    )
    args = (128, 8, 16, 8, False, 228 << 10, True)
    base = swaps.kernel_name(*args)
    assert swaps.kernel_name(*args, mask_mode="non_causal") == base + "_nc"
    assert (
        swaps.kernel_name(*args, mask_mode="non_causal", sinks=True)
        == base + "_nc_sink"
    )
    base = fixup.kernel_name(128, 4)
    assert fixup.kernel_name(128, 4, mask_mode="non_causal") == base + "_nc"
    assert fixup.kernel_name(128, 4, sinks=True) == base + "_sink"
    assert (
        fixup.kernel_name(128, 4, mask_mode="non_causal", sinks=True)
        == base + "_nc_sink"
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("kind", ["prefill", "ragged", "decode"])
@pytest.mark.parametrize("causal", [True, False])
def test_mask_mode_reaches_the_plan_and_every_kernel_lookup(monkeypatch, kind, causal):
    """Device-free: a plan through the wrappers' delegate records its mask mode, and a run with the LSE, with sinks and
    with both asks for the kernels of that mode and member -- ``_nc`` under ``causal=False``, ``_nc_sink`` with sinks, in
    the row body or the Swaps body and in the fixup -- whatever else the call carries. The kernels are stubbed."""
    from flashinfer import utils
    from flashinfer.attention.batch_invariant import engine, fixup
    from flashinfer.attention.batch_invariant.blocks import compile as row
    from flashinfer.attention.batch_invariant.blocks import operands as row_operands
    from flashinfer.attention.batch_invariant.swaps import compile as swaps
    from flashinfer.attention.batch_invariant.swaps import operands as swaps_operands
    from flashinfer.attention.batch_invariant.wrappers import BatchInvariantAttention

    names = []

    def stub(module):
        def get(*args, **kw):
            names.append(module.kernel_name(*args, **kw))
            return lambda *operands: None

        return get

    monkeypatch.setattr(row, "get_compiled_attention", stub(row))
    monkeypatch.setattr(swaps, "get_compiled_swaps", stub(swaps))
    monkeypatch.setattr(fixup, "get_fixup", stub(fixup))
    monkeypatch.setattr(engine, "device_sm_count", lambda device: 204)
    monkeypatch.setattr(engine, "hw_row_max_enabled", lambda device=None, D=128: False)
    monkeypatch.setattr(row_operands, "arch_smem_cap", lambda device=None: 228 << 10)
    monkeypatch.setattr(swaps_operands, "arch_smem_cap", lambda device=None: 228 << 10)
    monkeypatch.setattr(utils, "device_support_pdl", lambda device: False)

    D, Hq, Hkv, page, q_len = 256, 4, 2, 16, 3
    kv_lens = [5000, 40, 2100]
    q_lens = [q_len] * 3 if kind == "decode" else [700, 3, 2100]
    d = object.__new__(BatchInvariantAttention)
    d.kind, d.kv_layout, d.device = kind, "NHD", torch.device("cpu")
    d.workspace = torch.empty(64 << 20, dtype=torch.uint8)
    d._planned = None
    n_pages = [-(-L // page) for L in kv_lens]
    paged = kind != "ragged"
    kv_indptr = _i32(
        [0] + list(torch.cumsum(torch.tensor(n_pages if paged else kv_lens), 0))
    )
    d.plan(
        qo_indptr=None
        if kind == "decode"
        else _i32([0] + list(torch.cumsum(torch.tensor(q_lens), 0))),
        kv_indptr=kv_indptr,
        kv_indices=torch.arange(sum(n_pages), dtype=torch.int32) if paged else None,
        kv_last_page_len=_i32(
            [L - (n - 1) * page for L, n in zip(kv_lens, n_pages, strict=True)]
        )
        if paged
        else None,
        num_qo_heads=Hq,
        num_kv_heads=Hkv,
        head_dim_qk=D,
        head_dim_vo=D,
        page_size=page,
        causal=causal,
        window_left=-1,
        logits_soft_cap=None,
        pos_encoding_mode="NONE",
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
        sm_scale=None,
        q_len_per_req=q_len,
    )
    assert d._causal is causal and d._planned.causal is causal
    plan = d._planned.plan
    if (
        kind == "decode"
    ):  # split units: the fold that completes their rows is a kernel lookup too
        assert plan.groups and engine.swaps_n_pad(plan) > 0
    else:
        assert engine.swaps_n_pad(plan) == 0  # the row body
    q = torch.zeros(sum(q_lens), Hq, D, dtype=torch.bfloat16)
    if paged:
        k = torch.zeros(sum(n_pages), page, Hkv, D, dtype=torch.bfloat16)
    else:
        k = torch.zeros(sum(kv_lens), Hkv, D, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    sinks = torch.zeros(Hq)
    mode = "" if causal else "_nc"
    for given, return_lse in ((None, True), (sinks, False), (sinks, True)):
        names.clear()
        d.run(
            q,
            k,
            v,
            out=None,
            return_lse=return_lse,
            lse=None,
            window_left=None,
            sinks=given,
        )
        want = mode + ("" if given is None else "_sink")
        assert names and all(n.endswith(want) for n in names), (names, want)
        assert all(("_nc" in n) is (not causal) for n in names), names
        assert all(("_sink" in n) is (given is not None) for n in names), names
        assert any(n.startswith("attn_fixup_") for n in names) is bool(
            plan.fixup_groups
        )
    # the engine's own entry points carry the mode the same way
    planned = engine.plan_attention(
        _i32([0, 3, 6]),
        _i32([0, 300, 900]),
        None,
        Hq,
        Hkv,
        D,
        1,
        -1,
        None,
        None,
        "cpu",
        ragged=True,
        causal=causal,
    )
    assert planned.causal is causal
    assert engine.plan_storage(planned) and engine.plan_tables(planned)


@pytest.mark.cpu_only
def test_noncausal_member_terms_are_the_members_of_the_final_state():
    """Under the non-causal class the LSE and the sink step read the final ``(m, l)`` of the fold over ``[0, kv_len)``: the
    terms do not depend on the row's position, and they are those of the causal row at the last position."""
    from flashinfer.attention.batch_invariant import spec
    from flashinfer.batch_invariant.fp_interface.term import sexpr

    for D in (64, 128, 256):
        s = spec.AttentionSpec(D, T=16, C=32)
        rows = [spec.RowSpec(p=p, row=1, causal=False, kv_len=45) for p in (0, 20, 44)]
        last = spec.RowSpec(p=44, row=1)
        for base in ("log2", "ln"):
            for sinks in (False, True):
                want = sexpr(s.lse(last, base, sinks=sinks))
                assert {sexpr(s.lse(r, base, sinks=sinks)) for r in rows} == {want}
        want = sexpr(s.output(last, 2, sinks=True))
        assert {sexpr(s.output(r, 2, sinks=True)) for r in rows} == {want}
        short = spec.RowSpec(p=20, row=1, causal=False, kv_len=21)
        assert sexpr(s.lse(short, "log2")) != sexpr(s.lse(rows[1], "log2"))


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@NC_SINKS
def test_noncausal_members_match_reference(D, with_sinks):
    """The LSE (both bases) and, with sinks, the output of the non-causal class against fp32 non-causal attention; with sinks
    also against the repository's sink reference under a full mask. Requesting the LSE leaves the output bits; a request with
    more query tokens than keys is a member."""
    pr = Problem([300, 1000, 64, 40], [700, 2500, 3000, 17], 32, 8, D, 16, seed=61)
    kw, sinks = _nc_run_kw(pr, with_sinks, seed=D)
    ref, ref_lse = reference_noncausal_members(pr, sinks)
    out, log2 = run_paged_prefill(pr, causal=False, run_kw=kw)
    out_ln, ln = run_paged_prefill(pr, causal=False, run_kw=dict(kw, lse_base="ln"))
    assert log2.shape == ln.shape == (sum(pr.q_lens), pr.Hq)
    assert not torch.isnan(ln).any() and not torch.isinf(ln).any()
    err = (out.float() - ref).abs().max().item()
    assert err < 2e-2 + 1e-2 * ref.abs().max().item(), err
    tol = 1e-3 * max(1.0, ref_lse.abs().max().item())
    assert (ln - ref_lse).abs().max().item() < tol
    assert (log2 - ref_lse / math.log(2.0)).abs().max().item() < tol / math.log(2.0)
    no_lse = {k: v for k, v in kw.items() if k != "return_lse"}
    plain = bits(run_paged_prefill(pr, causal=False, run_kw=no_lse))
    assert torch.equal(bits(out), plain) and torch.equal(bits(out_ln), plain)
    got_r = _nc_ragged(pr, kw)
    assert torch.equal(bits(got_r[0]), plain) and torch.equal(
        bits(got_r[1]), bits(log2)
    )
    if with_sinks:
        from tests.attention.test_helpers.sink_attention_reference import (
            sink_attention_unified,
        )

        repo = sink_attention_unified(
            pr.q.float(),
            pr.k_rag,
            pr.v_rag,
            sinks,
            -1,
            False,
            1.0 / math.sqrt(pr.D),
            mode="varlen",
            qo_indptr=pr.qo_indptr,
            kv_indptr=pr.kv_indptr_rag,
        )
        err = (out.float() - repo.float()).abs().max().item()
        assert err < 2e-2 + 1e-2 * repo.abs().max().item(), err
        without = run_paged_prefill(pr, causal=False)
        assert (without.float() - ref).abs().max().item() > 4 * err
    # the members of the causal class are other terms: the same tokens, other bits (the last row of a request aside)
    causal = Problem([300, 1000, 64], [700, 2500, 3000], 32, 8, D, 16, seed=61)
    ckw, _ = _nc_run_kw(causal, with_sinks, seed=D)
    a = _both(run_paged_prefill(causal, causal=True, run_kw=ckw))
    b = _both(run_paged_prefill(causal, causal=False, run_kw=ckw))
    assert not torch.equal(a[0], b[0]) and not torch.equal(a[1], b[1])
    last = [int(x) - 1 for x in causal.qo_indptr[1:]]
    assert torch.equal(a[0][last], b[0][last]) and torch.equal(a[1][last], b[1][last])


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("layout", ["NHD", "HND"])
@NC_SINKS
def test_noncausal_members_prefill_equals_multi_token_decode(D, layout, with_sinks):
    """R4 for the members of the non-causal class: paged prefill, ragged prefill and multi-token decode (``is_causal=False``)
    give a token the same output and LSE bits; the position does not enter (the same query elsewhere in its request has the
    same LSE); a sink of ``-inf`` gives the bits of the call without sinks."""
    q_len = 4
    pr = Problem([256, 33, 1024, 7], [1500, 2500, 1024, 4096], 32, 8, D, 16, seed=62)
    kw, sinks = _nc_run_kw(pr, with_sinks, seed=D)
    out, lse = _both(run_paged_prefill(pr, layout, causal=False, run_kw=kw))
    out_r, lse_r = _both(_nc_ragged(pr, kw, layout))
    assert torch.equal(out, out_r) and torch.equal(lse, lse_r)
    res, rows = run_decode_noncausal(pr, q_len, layout, **kw)
    dec, dec_lse = _both(res)
    assert torch.equal(dec, out[rows]) and torch.equal(dec_lse, lse[rows])
    _, ln = _both(
        run_paged_prefill(pr, layout, causal=False, run_kw=dict(kw, lse_base="ln"))
    )
    _, ln_r = _both(_nc_ragged(pr, dict(kw, lse_base="ln"), layout))
    assert torch.equal(ln, ln_r) and not torch.equal(ln, lse)
    pr2 = Problem(pr.q_lens, pr.kv_lens, 32, 8, D, 16, seed=62)
    for i in range(len(pr.q_lens)):
        a, b = int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1])
        pr2.q[a:b] = pr.q[a:b].flip(0)
    out2, lse2 = _both(run_paged_prefill(pr2, layout, causal=False, run_kw=kw))
    for i in range(len(pr.q_lens)):
        a, b = int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1])
        assert torch.equal(out2[a:b], out[a:b].flip(0)), i
        assert torch.equal(lse2[a:b], lse[a:b].flip(0)), i
    if with_sinks:
        plain = _both(run_paged_prefill(pr, layout, causal=False, run_kw=LSE))
        assert not torch.equal(out, plain[0]) and not torch.equal(lse, plain[1])
        off = torch.full((pr.Hq,), float("-inf"), device=pr.device)
        got = _both(
            run_paged_prefill(pr, layout, causal=False, run_kw=dict(LSE, sinks=off))
        )
        assert torch.equal(got[0], plain[0]) and torch.equal(got[1], plain[1])
        res, rows = run_decode_noncausal(pr, q_len, layout, **dict(LSE, sinks=off))
        got = _both(res)
        assert torch.equal(got[0], plain[0][rows]) and torch.equal(
            got[1], plain[1][rows]
        )


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@NC_SINKS
def test_noncausal_members_batch_permutation_and_subbatch_invariance(D, with_sinks):
    """R2 for the members of the non-causal class: a request's output and LSE rows are the same bits in a batch of one, in a
    permuted batch and in a sub-batch; paged prefill, ragged prefill and multi-token decode."""
    q_lens, kv_lens = [300, 1, 1000, 64, 4], [700, 2500, 2500, 3000, 4]
    pr = Problem(q_lens, kv_lens, 32, 8, D, 16, seed=63)
    kw, sinks = _nc_run_kw(pr, with_sinks, seed=D)
    full_p = _both(run_paged_prefill(pr, causal=False, run_kw=kw))
    full_r = _both(_nc_ragged(pr, kw))
    assert torch.equal(full_p[0], full_r[0]) and torch.equal(full_p[1], full_r[1])

    def sub_batch(src, sel, seed):
        sub = Problem(
            [src.q_lens[i] for i in sel],
            [src.kv_lens[i] for i in sel],
            32,
            8,
            D,
            16,
            seed=seed,
        )
        for j, i in enumerate(sel):
            qa, qb = int(src.qo_indptr[i]), int(src.qo_indptr[i + 1])
            sa, sb = int(sub.qo_indptr[j]), int(sub.qo_indptr[j + 1])
            sub.q[sa:sb] = src.q[qa:qb]
            ka, kb = int(src.kv_indptr_rag[i]), int(src.kv_indptr_rag[i + 1])
            ta, tb = int(sub.kv_indptr_rag[j]), int(sub.kv_indptr_rag[j + 1])
            sub.k_rag[ta:tb] = src.k_rag[ka:kb]
            sub.v_rag[ta:tb] = src.v_rag[ka:kb]
        return _repack(sub)

    for sel in ([2], [4, 0], [3, 1, 2], [1, 0, 4, 3, 2]):
        sub = sub_batch(pr, sel, 64)
        got_p = _both(run_paged_prefill(sub, causal=False, run_kw=kw))
        got_r = _both(_nc_ragged(sub, kw))
        for j, i in enumerate(sel):
            qa, qb = int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1])
            sa, sb = int(sub.qo_indptr[j]), int(sub.qo_indptr[j + 1])
            for m in (0, 1):
                assert torch.equal(got_p[m][sa:sb], full_p[m][qa:qb]), (sel, i, m)
                assert torch.equal(got_r[m][sa:sb], full_r[m][qa:qb]), (sel, i, m)
    pr4 = Problem(
        [300, 8, 1000, 64, 4], [700, 2500, 2500, 3000, 4], 32, 8, D, 16, seed=65
    )
    res, _ = run_decode_noncausal(pr4, 4, **kw)
    dec = _both(res)
    sub = sub_batch(pr4, (1, 4), 66)
    res, _ = run_decode_noncausal(sub, 4, **kw)
    dsub = _both(res)
    for m in (0, 1):
        assert torch.equal(dsub[m], torch.cat([dec[m][4:8], dec[m][16:20]])), m


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_noncausal_members_config_agreement(D):
    """R3 for the members of the non-causal class: every kernel site that holds a row's final ``(m, l)`` -- the fused unit's
    epilogue, the fixup kernel, the in-kernel fold, the Swaps body and (D = 64) the paired placement -- stores the same LSE
    bits and takes the same sink step, over the configuration space on a prefill-shaped and a small-unit batch. Every
    configuration runs the LSE alone, sinks alone and sinks with the LSE."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.swaps.operands import arch_smem_cap

    if D == 64:
        prefill = Problem([2048, 2048, 1], [4096, 3000, 1000], 32, 8, D, 16, seed=67)
    else:
        prefill = Problem(
            [256, 1, 1000, 1], [3000, 2500, 1000, 5000], 32, 8, D, 16, seed=67
        )
    small = Problem([1] * 6, [1024, 4096, 33, 700, 2500, 1], 32, 8, D, 16, seed=68)
    space = engine.all_valid_configs(D)
    cfgs = list(space[::7] if D == 64 else space)
    if D == 64:
        two = replace(engine.default_config(D=D), softmax_wgs=2, q2=True)
        rings = (2, 3) + ((4,) if arch_smem_cap(prefill.device) >= (300 << 10) else ())
        cfgs += [replace(two, kv_slots=s) for s in rings]
    sites = set()
    for pr in (prefill, small):
        sinks = sink_logits(pr, seed=D)
        ref = {
            (base, s is not None): _both(
                run_paged_prefill(
                    pr,
                    causal=False,
                    run_kw=dict(
                        LSE, lse_base=base, **({} if s is None else {"sinks": s})
                    ),
                )
            )
            for base in ("log2", "ln")
            for s in (None, sinks)
        }
        assert not torch.equal(ref[("log2", True)][1], ref[("log2", False)][1])
        sink_out = bits(run_paged_prefill(pr, causal=False, run_kw=dict(sinks=sinks)))
        for n, cfg in enumerate(cfgs):
            planned = engine.plan_attention(
                pr.qo_indptr,
                pr.kv_indptr,
                pr.kv_last,
                32,
                8,
                D,
                16,
                -1,
                cfg,
                None,
                pr.device,
                causal=False,
            )
            plan = planned.plan
            swaps = cfg.small == "swap" and engine.swaps_n_pad(plan) > 0
            body = "swaps" if swaps else "row"
            if any(d[6] == 0 for d in plan.desc):
                sites.add(f"{body}-fused")
            if plan.fixup_groups:
                sites.add(f"{body}-fixup")
            if any(plan.group_inkernel):
                sites.add(f"{body}-inkernel")
            if cfg.q2 and plan.num_launch is not None:
                sites.add("paired")
            base = ("log2", "ln")[n % 2]
            for s, with_lse in ((None, True), (sinks, False), (sinks, True)):
                got = engine.run_attention(
                    planned,
                    pr.q,
                    pr.k_nhd,
                    pr.v_nhd,
                    pr.kv_indptr,
                    pr.kv_indices,
                    1.0 / math.sqrt(D),
                    -1,
                    "NHD",
                    None,
                    cfg,
                    return_lse=with_lse,
                    lse_base=base,
                    sinks=s,
                )
                want = ref[(base, s is not None)]
                what = (cfg, base, s is not None, with_lse)
                if with_lse:
                    out, lse = _both(got)
                    assert torch.equal(lse, want[1]), what
                else:
                    out = bits(got)
                    assert torch.equal(out, sink_out), what
                assert torch.equal(out, want[0]), what
    want_sites = {
        f"{b}-{k}" for b in ("row", "swaps") for k in ("fused", "fixup", "inkernel")
    }
    if D == 64:
        want_sites.add("paired")
    assert sites >= want_sites, want_sites - sites


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_noncausal_members_large_batch_equals_single_requests(D):
    """A large non-causal batch of many requests of several chunks gives every request the output and LSE bits of its
    single-request run, with sinks, under the wrapper's plan and with every request split and its rows completed by the
    fixup kernel and by the in-kernel fold; the plans carry the non-causal mode and every row sees its request's whole key
    range (the last row's bits are the causal last row's)."""
    import random

    rng = random.Random(72 + D)
    n = 40
    kv_lens = [rng.choice([40, 513, 1100, 2100, 3300, 5000]) for _ in range(n)]
    q_lens = [rng.choice([1, 3, 130, 600]) for _ in range(n)]
    pr = Problem(q_lens, kv_lens, 8, 2, D, 16, seed=72)
    sinks = sink_logits(pr, seed=D)
    kw = dict(LSE, sinks=sinks)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device, mb=512), "NHD", batch_invariant=True
    )
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        D,
        16,
        causal=False,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        has_sinks=True,
    )
    assert w._batch_invariant._planned.causal is False
    full = _both(w.run(pr.q, pr.cache("NHD"), **kw))
    # the same batch with every multi-chunk request split, its rows completed by the fixup kernel and by the in-kernel fold
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine

    for merge in ("fixup", "inkernel"):
        cfg = replace(engine.default_config(D=D), split_policy="split", merge=merge)
        planned = engine.plan_attention(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_last,
            pr.Hq,
            pr.Hkv,
            D,
            16,
            -1,
            cfg,
            None,
            pr.device,
            causal=False,
            has_sinks=True,
        )
        plan = planned.plan
        assert planned.causal is False and len(plan.groups) >= n
        if merge == "fixup":
            assert len(plan.fixup_groups) == len(plan.groups)
        else:
            assert any(plan.group_inkernel)
        got = engine.run_attention(
            planned,
            pr.q,
            pr.k_nhd,
            pr.v_nhd,
            pr.kv_indptr,
            pr.kv_indices,
            1.0 / math.sqrt(D),
            -1,
            "NHD",
            None,
            cfg,
            return_lse=True,
            sinks=sinks,
        )
        got = _both(got)
        assert torch.equal(got[0], full[0]) and torch.equal(got[1], full[1]), merge
    got_r = _both(_nc_ragged(pr, kw))
    assert torch.equal(got_r[0], full[0]) and torch.equal(got_r[1], full[1])
    for i in range(0, n, 3):
        one = Problem([q_lens[i]], [kv_lens[i]], 8, 2, D, 16, seed=73)
        qa, qb = int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1])
        ka, kb = int(pr.kv_indptr_rag[i]), int(pr.kv_indptr_rag[i + 1])
        one.q[:] = pr.q[qa:qb]
        one.k_rag[:] = pr.k_rag[ka:kb]
        one.v_rag[:] = pr.v_rag[ka:kb]
        one = _repack(one)
        got = _both(run_paged_prefill(one, causal=False, run_kw=kw))
        assert torch.equal(got[0], full[0][qa:qb]), i
        assert torch.equal(got[1], full[1][qa:qb]), i
        if q_lens[i] <= kv_lens[i]:
            last = _both(run_paged_prefill(one, causal=True, run_kw=kw))
            assert torch.equal(last[0][-1], got[0][-1]), i
            assert torch.equal(last[1][-1], got[1][-1]), i
            if q_lens[i] > 1:
                assert not torch.equal(last[1][0], got[1][0]), i


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_noncausal_members_on_the_swaps_body(D):
    """Non-causal multi-token decode on the Swaps-AB kernel with the LSE and sinks: the bits of the non-causal prefill rows
    (the row body), including a request with fewer keys than query tokens."""
    from flashinfer.attention.batch_invariant import engine

    q_len, Hq, Hkv = 4, 16, 8
    pr = Problem(
        [256, 33, 1024, 7, 4], [1500, 2500, 1024, 4096, 3], Hq, Hkv, D, 16, seed=69
    )
    sinks = sink_logits(pr, seed=D)
    for kw in (LSE, dict(LSE, sinks=sinks)):
        rows = torch.cat(
            [
                torch.arange(int(e) - q_len, int(e), device=pr.device)
                for e in pr.qo_indptr[1:]
            ]
        )
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace(pr.device), "NHD", batch_invariant=True
        )
        w.plan(
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            Hq,
            Hkv,
            D,
            16,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            q_len_per_req=q_len,
            is_causal=False,
            has_sinks="sinks" in kw,
        )
        planned = w._batch_invariant._planned
        assert planned.causal is False and engine.swaps_n_pad(planned.plan) > 0
        dec = _both(w.run(pr.q[rows].contiguous(), pr.cache("NHD"), **kw))
        pre = _both(run_paged_prefill(pr, causal=False, run_kw=kw))
        assert torch.equal(dec[0], pre[0][rows]) and torch.equal(dec[1], pre[1][rows])
        assert not torch.isinf(pre[1].view(torch.float32)).any()


@needs_device
def test_noncausal_member_refusals():
    """Under the non-causal class: a window stays refused whatever the members asked for; a request with query tokens and no
    key is refused, so no stored LSE is that of an empty row; ``has_sinks`` and the aliasing checks of the LSE buffer and of
    the sinks behave as under the causal class; a refusal leaves the plan usable."""
    pr = Problem([64, 3], [700, 90], 8, 2, 128, 16, seed=70)
    dev = pr.device
    good = sink_logits(pr)
    U = bi.BatchInvariantUnsupportedError
    with pytest.raises(U, match="window_left"):
        run_paged_prefill(pr, causal=False, window_left=64, has_sinks=True)
    with pytest.raises(U, match="window_left"):
        run_ragged_prefill(pr, causal=False, window_left=64, run_kw=LSE)
    empty = Problem([4, 3], [0, 90], 8, 2, 128, 16, seed=71)
    with pytest.raises(U, match="no key"):
        run_paged_prefill(empty, causal=False, run_kw=LSE)
    with pytest.raises(U, match="no key"):
        run_ragged_prefill(empty, causal=False, run_kw=LSE, sinks=sink_logits(empty))

    def paged(**plan_kw):
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(dev), "NHD", batch_invariant=True
        )
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            pr.Hq,
            pr.Hkv,
            pr.D,
            pr.page,
            causal=False,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            **plan_kw,
        )
        return w

    args = (pr.q, pr.cache("NHD"))
    w = paged()
    plain = _both(w.run(*args, return_lse=True))
    sunk = _both(w.run(*args, return_lse=True, sinks=good))
    assert not torch.equal(plain[0], sunk[0]) and not torch.equal(plain[1], sunk[1])
    w = paged(has_sinks=True)
    with pytest.raises(U, match="has_sinks=True"):
        w.run(*args)
    with pytest.raises(U, match="has_sinks=True"):
        w.run(*args, return_lse=True)
    assert torch.equal(bits(w.run(*args, sinks=good)), sunk[0])
    w = paged(has_sinks=False)
    with pytest.raises(U, match="has_sinks=False"):
        w.run(*args, sinks=good)
    assert torch.equal(bits(w.run(*args)), plain[0])
    res, rows = run_decode_noncausal(pr, 3, **LSE)
    assert torch.equal(bits(res[1]), plain[1][rows])
    d = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(dev), "NHD", batch_invariant=True
    )
    d.plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=3,
        is_causal=False,
        has_sinks=True,
    )
    with pytest.raises(U, match="has_sinks=True"):
        d.run(pr.q[rows].contiguous(), pr.cache("NHD"))
    got = d.run(pr.q[rows].contiguous(), pr.cache("NHD"), sinks=good)
    assert torch.equal(bits(got), sunk[0][rows])

    w = paged()
    n = sum(pr.q_lens)
    k = args[1][0]
    out_buf = torch.empty_like(pr.q)
    for buf in (
        torch.empty(n, pr.Hq, dtype=torch.float64, device=dev),
        torch.empty(pr.Hq, n, dtype=torch.float32, device=dev),
        pr.q.view(torch.float32).reshape(-1)[: n * pr.Hq].view(n, pr.Hq),
        k.view(torch.float32).reshape(-1)[: n * pr.Hq].view(n, pr.Hq),
        w._batch_invariant.workspace.view(torch.float32)[: n * pr.Hq].view(n, pr.Hq),
    ):
        with pytest.raises(U):
            w.run(*args, lse=buf, return_lse=True)
    with pytest.raises(U):
        alias = out_buf.view(torch.float32).reshape(-1)[: n * pr.Hq].view(n, pr.Hq)
        w.run(*args, out=out_buf, lse=alias, return_lse=True)
    with pytest.raises(U):
        w.run(*args, out=out_buf, sinks=out_buf.view(torch.float32).reshape(-1)[:8])
    lse_buf = torch.zeros(n, pr.Hq, dtype=torch.float32, device=dev)
    inside = lse_buf.view(-1)[8:16]
    inside.copy_(good)
    with pytest.raises(U):
        w.run(*args, return_lse=True, lse=lse_buf, sinks=inside)
    assert torch.equal(inside, good)
    for bad in (good.double(), torch.zeros(9, device=dev), good.cpu()):
        with pytest.raises(U):
            w.run(*args, sinks=bad)
    got = _both(w.run(*args, return_lse=True, lse=lse_buf, sinks=good))
    assert torch.equal(got[0], sunk[0]) and torch.equal(got[1], sunk[1])
    assert torch.equal(bits(lse_buf), sunk[1])


# ------------------------------------------------------------------------------------------------------ CUDA graphs
def test_fixed_launch_kernels_have_their_own_names():
    """The kernels of a fixed launch (``use_cuda_graph=True``) read their unit and group counts from the plan's table and are
    compiled under their own names: every other call loads the kernels it always did."""
    from flashinfer.attention.batch_invariant.blocks import compile as row
    from flashinfer.attention.batch_invariant.swaps import compile as swaps

    assert row.kernel_name(128, 4, 16, 4, fixed=True) == "attn_d128_g4_p16_s4_w1_cg"
    assert row.kernel_name(128, 4, 16, 4, sinks=True, fixed=True) == (
        "attn_d128_g4_p16_s4_w1_sink_cg"
    )
    plain = swaps.kernel_name(128, 8, 16, 8, False, 228 << 10, True)
    assert swaps.kernel_name(128, 8, 16, 8, False, 228 << 10, True, fixed=True) == (
        plain + "_cg"
    )
    assert swaps.kernel_name(
        128, 8, 16, 8, False, 228 << 10, True, sinks=True, fixed=True
    ) == (plain + "_sink_cg")
    # the mask mode, then the member, then the fixed launch: the order of the suffixes for the three kernel families
    from flashinfer.attention.batch_invariant import fixup

    assert row.kernel_name(
        128, 4, 16, 4, mask_mode="non_causal", sinks=True, fixed=True
    ) == ("attn_d128_g4_p16_s4_w1_nc_sink_cg")
    assert swaps.kernel_name(
        128, 8, 16, 8, False, 228 << 10, True, mask_mode="non_causal", fixed=True
    ) == (plain + "_nc_cg")
    base = fixup.kernel_name(128, 4)
    assert fixup.kernel_name(128, 4, fixed=True) == base + "_cg"
    assert fixup.kernel_name(
        128, 4, mask_mode="non_causal", sinks=True, fixed=True
    ) == (base + "_nc_sink_cg")


def test_planner_fixed_capacity_budget():
    """The planner held to a fixed capacity (``build_plan(unit_budget=, row_budget=)``, a launch captured in a CUDA graph):
    within the budgets the plan is the unbudgeted plan; beyond them the split tiles are fused longest class first until the
    rest fits (placements: the row work -- which rows over which chunks -- is the same multiset either way); a request
    without keys gets no unit under ``null_requests``."""
    from flashinfer.attention.batch_invariant import plan as P

    def row_work(plan):
        # (request, kv head, first token, rows, chunk) of every unit, a split or fused unit alike
        return sorted(
            (d[P.F_REQ], d[P.F_KVHEAD], d[P.F_QTOK0], d[P.F_ROWS], c)
            for d in plan.desc
            for c in range(d[P.F_CHUNK_LO], d[P.F_CHUNK_HI])
        )

    kv = [0, 256, 320, 330]  # 4096, 1024 and 160 keys at page 16
    last = [16, 16, 16]
    qo = [0, 1, 2, 3]
    for D, heads, swap in (
        (128, (32, 8), True),
        (256, (32, 8), False),
        (64, (8, 8), True),
    ):
        kw = dict(sm_count=148, small_swap=swap, swap_max_rows=8)
        free = P.build_plan(qo, kv, last, *heads, D, 16, split_policy="split", **kw)
        fused = P.build_plan(qo, kv, last, *heads, D, 16, split_policy="fused", **kw)
        assert free.num_units > fused.num_units == 24 and not fused.groups
        roomy = P.build_plan(
            qo,
            kv,
            last,
            *heads,
            D,
            16,
            split_policy="split",
            unit_budget=free.num_units,
            row_budget=free.ws_rows,
            **kw,
        )
        assert roomy.desc == free.desc and roomy.groups == free.groups
        assert roomy.group_inkernel == free.group_inkernel
        # one unit or one partial row short of the whole plan: the shortest split class stays fused, the longer ones split
        for budget in (
            dict(unit_budget=free.num_units - 1),
            dict(row_budget=free.ws_rows - 1),
        ):
            part = P.build_plan(
                qo, kv, last, *heads, D, 16, split_policy="split", **budget, **kw
            )
            assert fused.num_units < part.num_units < free.num_units
            assert part.ws_rows < free.ws_rows and row_work(part) == row_work(free)
            longest = max(d[P.F_KVLEN] for d in part.desc)
            assert all(
                (d[P.F_MODE] == 1) == (d[P.F_KVLEN] == longest) for d in part.desc
            )
        # no room for the longest class: everything fused, whatever shorter class would still fit
        for budget in (dict(unit_budget=fused.num_units + 8), dict(row_budget=0)):
            none = P.build_plan(
                qo, kv, last, *heads, D, 16, split_policy="split", **budget, **kw
            )
            assert none.desc == fused.desc and not none.groups and none.ws_rows == 0
    assert P.budget_unit_kinds([True, False], [3, 9], [1, 3], [4, 4]) == [True, False]
    assert P.budget_unit_kinds([False, False], [9, 9], [3, 3], [4, 4], 5) == [True] * 2
    # a request without keys: refused by the planner, no unit under null_requests
    with pytest.raises(AssertionError):
        P.build_plan(qo, [0, 256, 256, 266], last, 32, 8, 128, 16)
    null = P.build_plan(
        qo, [0, 256, 256, 266], last, 32, 8, 128, 16, null_requests=True
    )
    assert sorted({d[P.F_REQ] for d in null.desc}) == [0, 2]


def test_planner_decode_arrays_equal_the_reference():
    """``plan.build_array_plan`` / ``build_decode_plan`` (the array planner a ``use_cuda_graph=True`` replan runs) give the
    tables of ``plan.build_plan`` entry for entry: random decode and prefill batches over head dims, GQA groups, tokens per
    request, windows, unit kinds, fold placements, SM counts, grids, the grid search, budgets, null requests and requests
    without query tokens; ``plan.pair_units_array`` gives ``engine.pair_units``'s table."""
    import random

    import numpy as np

    from flashinfer.attention.batch_invariant import plan as P

    rng = random.Random(7)
    kinds = set()
    rewritten = 0
    modes = {True: 0, False: 0}
    mode_matters = 0
    for case in range(600):
        # both mask modes: a third of the cases are the non-causal class (no window; any q_len over at least one key)
        causal = case % 3 != 2
        modes[causal] += 1
        D = rng.choice([64, 128, 256])
        Hq, Hkv = rng.choice([(32, 8), (8, 8), (64, 8), (24, 2), (128, 1), (4, 4)])
        q_len = rng.choice([1, 1, 1, 2, 4, 9, 40, 200])
        batch = rng.choice([1, 2, 3, 7, 30, 300])
        top = rng.choice([q_len, 300, 1100, 5000, 20000])
        kv_lens = [
            0 if rng.random() < 0.15 else rng.randint(q_len, max(q_len, top))
            for _ in range(batch)
        ]
        if rng.random() < 0.3:
            kv_lens = [kv_lens[0]] * batch
        # a decode batch (one query length, requests without keys null) or a prefill batch (a query length per request,
        # zero included)
        q_lens = [q_len] * batch
        null = True
        if case % 2:
            null = False
            q_lens = [
                0
                if L == 0 or rng.random() < 0.2
                else rng.randint(1, min(L, 3 * q_len) if causal else 3 * q_len)
                for L in kv_lens
            ]
        sm = rng.choice([1, 8, 148, 224])
        opts = dict(
            window_left=rng.choice([-1, -1, 0, 100, 3000]) if causal else -1,
            split_policy=rng.choice(["auto", "auto", "split", "fused"]),
            sm_count=sm,
            merge=rng.choice(["auto", "auto", "fixup", "inkernel"]),
            small_swap=rng.random() < 0.8,
            swap_max_rows=8,
            grid=rng.choice([0, 0, 1, 5, sm]),
            grid_search=rng.random() < 0.5,
            unit_budget=rng.choice([0, 1, 64, 4 * sm, 10**9]),
            row_budget=rng.choice([-1, 0, 100, 5000]),
            mask_mode="causal" if causal else "non_causal",
        )
        page = 16
        pages = [-(-L // page) for L in kv_lens]
        indptr = [0]
        for n in pages:
            indptr.append(indptr[-1] + n)
        last = [
            L - (n - 1) * page if n else 0 for L, n in zip(kv_lens, pages, strict=True)
        ]
        qo = [0]
        for n in q_lens:
            qo.append(qo[-1] + n)
        ref = P.build_plan(
            qo, indptr, last, Hq, Hkv, D, page, null_requests=null, **opts
        )
        if null:
            got = P.build_decode_plan(
                np.array(kv_lens), q_len, Hq, Hkv, D, kv_indptr=np.array(indptr), **opts
            )
        else:
            got = P.build_array_plan(
                np.array(q_lens),
                np.array(kv_lens),
                Hq,
                Hkv,
                D,
                kv_indptr=np.array(indptr),
                **opts,
            )
        # the next step of a decode loop, planned from this plan: the reference's tables again, whether or not the batch
        # kept its shape (every Q tile on the same key tiles) and only its KV lengths were rewritten
        grown = [L + 1 if L else 0 for L in kv_lens]
        pages = [-(-L // page) for L in grown]
        grown_indptr = [0]
        for n in pages:
            grown_indptr.append(grown_indptr[-1] + n)
        grown_last = [
            L - (n - 1) * page if n else 0 for L, n in zip(grown, pages, strict=True)
        ]
        ref_next = P.build_plan(
            qo, grown_indptr, grown_last, Hq, Hkv, D, page, null_requests=null, **opts
        )
        got_next = P.build_array_plan(
            np.array(q_lens),
            np.array(grown),
            Hq,
            Hkv,
            D,
            null_requests=null,
            previous=got,
            kv_indptr=np.array(grown_indptr),
            **opts,
        )
        assert got_next.desc == ref_next.desc and got_next.groups == ref_next.groups
        assert got_next.group_inkernel == ref_next.group_inkernel
        assert (got_next.ws_rows, got_next.grid) == (ref_next.ws_rows, ref_next.grid)
        rewritten += got_next.shape is got.shape
        # the paired placement's table over arrays, and the table of units alone in their pairs
        from flashinfer.attention.batch_invariant import engine

        for grid in (0, 3, sm):
            assert P.pair_units_array(got.desc_array, grid).tolist() == (
                engine.pair_units(ref.desc, grid)
            ), (case, grid)
        lone = P.lone_units_array(got.desc_array).tolist()
        assert lone[0::2] == ref.desc
        assert all(
            b[P.F_ROWS] == 0 and b[P.F_TILE_LO] == b[P.F_TILE_HI] and b[P.F_GROUP] == -1
            for b in lone[1::2]
        )
        assert got.desc == ref.desc, (case, kv_lens, opts)
        # the other mask mode on the same batch, where it is a member of both classes: other key ranges wherever a row block
        # does not already end at its request's last key (a planner that dropped the mode would return the same tables)
        no_window = opts["window_left"] < 0
        if no_window and all(n <= L for n, L in zip(q_lens, kv_lens, strict=True)):
            other = P.build_array_plan(
                np.array(q_lens),
                np.array(kv_lens),
                Hq,
                Hkv,
                D,
                null_requests=null,
                kv_indptr=np.array(indptr),
                **dict(opts, mask_mode="non_causal" if causal else "causal"),
            )
            tpt = 128 // (Hq // Hkv)
            tile_ends = [
                (-(-L // 128), -(-(L - n + min(tpt, n)) // 128))
                for n, L in zip(q_lens, kv_lens, strict=True)
                if n and L
            ]
            differs = any(whole != first for whole, first in tile_ends)
            assert (other.desc != got.desc) == differs, (case, q_lens, kv_lens)
            mode_matters += differs
        assert got.groups == ref.groups and got.group_inkernel == ref.group_inkernel
        assert got.fixup_groups == ref.fixup_groups and got.ws_rows == ref.ws_rows
        assert (got.num_units, got.num_groups, got.num_fixup_groups) == (
            ref.num_units,
            ref.num_groups,
            ref.num_fixup_groups,
        )
        assert (got.tokens_per_tile, got.g, got.ws_row, got.grid) == (
            ref.tokens_per_tile,
            ref.g,
            ref.ws_row,
            ref.grid,
        )
        kinds.add((bool(ref.groups), bool(ref.fixup_groups), any(ref.group_inkernel)))
    # fused plans and split plans of both fold placements
    assert (False, False, False) in kinds
    assert any(k[1] for k in kinds) and any(k[2] for k in kinds)
    assert 100 < rewritten < 600  # both ways of planning the next step were taken
    assert modes[False] > 100 and mode_matters > 10, (modes, mode_matters)


def _prefix_tables(pr: Problem, kv_lens, reqs=None):
    """The page table of the first ``kv_lens[b]`` keys of every request of ``pr`` (0: a request without pages); ``reqs``:
    slot ``b`` holds request ``reqs[b]`` of ``pr`` instead of request ``b``."""
    indices = pr.kv_indices.cpu().tolist()
    starts = pr.kv_indptr.cpu().tolist()
    indptr, idx, last = [0], [], []
    for slot, L in enumerate(kv_lens):
        b = reqs[slot] if reqs is not None else slot
        assert pr.kv_lens[b] >= L
        n = -(-L // pr.page)
        idx += indices[starts[b] : starts[b] + n]
        indptr.append(indptr[-1] + n)
        last.append(L - (n - 1) * pr.page if n else 0)
    mk = lambda x: torch.tensor(x, dtype=torch.int32, device=pr.device)  # noqa: E731
    return mk(indptr), mk(idx), mk(last)


def _sink_only_lse(sinks, base="log2"):
    """The LSE of a row without keys under sinks, per head: the sink step on the init state, ``add(mul(sink, LOG2E), +0)``
    in base 2 and that times ``LN2`` in base e, in binary32 on the host (finite sinks)."""
    import numpy as np

    from flashinfer.attention.batch_invariant import spec

    s2 = sinks.detach().cpu().numpy().astype(np.float32) * np.float32(spec.LOG2E)
    lse = s2 + np.float32(0.0)
    if base == "ln":
        lse = lse * np.float32(spec.LN2)
    return torch.from_numpy(lse.astype(np.float32)).to(sinks.device)


def _eager_decode(
    pr: Problem,
    q,
    kv_lens,
    q_len,
    window_left=-1,
    run_kw=None,
    reqs=None,
    is_causal=None,
):
    """An eager batch-invariant decode of the requests with keys (``kv_lens[b] > 0``): ``(live rows, result)``, the result
    ``None`` when no request has keys."""
    live = [b for b, L in enumerate(kv_lens) if L]
    rows = torch.tensor(
        [b * q_len + t for b in live for t in range(q_len)],
        dtype=torch.long,
        device=pr.device,
    )
    indptr, idx, last = _prefix_tables(pr, kv_lens, reqs)
    if not live:
        return rows, None
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    keep = torch.tensor(live, dtype=torch.long, device=pr.device)
    spans = (indptr[1:] - indptr[:-1])[keep]
    w.plan(
        torch.cat([spans.new_zeros(1), torch.cumsum(spans, 0)]).to(torch.int32),
        idx,
        last[keep],
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        window_left=window_left,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=q_len,
        is_causal=is_causal,
    )
    return rows, w.run(q[rows].contiguous(), pr.cache("NHD"), **(run_kw or {}))


class _GraphDecode:
    """A ``use_cuda_graph=True`` batch-invariant decode wrapper over persistent buffers: ``run()`` is captured once, after
    the first plan, and every later step is a replan (``plan`` / ``fast_decode_plan`` / the ``begin_forward`` partial of
    serving engines) followed by a replay of that one graph."""

    is_causal = None  # set to False for the non-causal class (multi-token decode); a full plan() states it

    def __init__(
        self,
        pr: Problem,
        q_len,
        window_left=-1,
        lse=False,
        sinks=None,
        batch=None,
        ws=None,
    ):
        dev = pr.device
        self.pr, self.q_len, self.window_left = pr, q_len, window_left
        batch = batch or len(pr.kv_lens)
        self.indptr_buf = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
        self.indices_buf = torch.zeros(
            pr.kv_indices.numel() + 5, dtype=torch.int32, device=dev
        )
        self.last_buf = torch.zeros(batch, dtype=torch.int32, device=dev)
        self.w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            ws if ws is not None else workspace(dev),
            "NHD",
            use_cuda_graph=True,
            paged_kv_indptr_buffer=self.indptr_buf,
            paged_kv_indices_buffer=self.indices_buf,
            paged_kv_last_page_len_buffer=self.last_buf,
            batch_invariant=True,
        )
        g = torch.Generator(device="cpu").manual_seed(77)
        self.q = (
            (torch.randn(batch * q_len, pr.Hq, pr.D, generator=g) * 1.5)
            .to(torch.bfloat16)
            .to(dev)
        )
        self.out = torch.empty_like(self.q)
        self.run_kw = dict(out=self.out)
        self.lse = None
        if lse:
            self.lse = torch.empty(
                self.q.shape[0], pr.Hq, dtype=torch.float32, device=dev
            )
            self.run_kw.update(lse=self.lse, return_lse=True)
        if sinks is not None:
            self.run_kw.update(sinks=sinks)
        self.graph = None

    def plan(self, kv_lens, how="plan", reqs=None, **kw):
        pr = self.pr
        indptr, idx, last = _prefix_tables(pr, kv_lens, reqs)
        args = (indptr, idx, last, pr.Hq, pr.Hkv, pr.D, pr.page)
        opts = dict(
            window_left=self.window_left,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            q_len_per_req=self.q_len,
        )
        opts.update(kw)
        if how == "plan":
            if self.is_causal is not None:
                opts = dict(opts, is_causal=self.is_causal)
            self.w.plan(*args, **opts)
        elif how == "fast":
            flashinfer.decode.fast_decode_plan(
                self.w,
                *args,
                **dict(
                    dict(
                        fixed_split_size=-1,
                        disable_split_kv=False,
                        global_override_indptr_cpu=indptr.cpu(),
                    ),
                    **opts,
                ),
            )
        else:  # the serving engines' replacement of the wrapper's planner
            import functools

            self.w.begin_forward = functools.partial(
                flashinfer.decode.fast_decode_plan, self.w
            )
            self.w.begin_forward(*args, **dict(dict(non_blocking=True), **opts))

    def replay(self):
        cache = self.pr.cache("NHD")
        if self.graph is None:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self.w.run(self.q, cache, **self.run_kw)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=s):
                    self.w.run(self.q, cache, **self.run_kw)
            torch.cuda.synchronize()
        self.out.fill_(3.0)  # every row is rewritten by the replay
        if self.lse is not None:
            self.lse.fill_(3.0)
        self.graph.replay()
        torch.cuda.synchronize()
        return bits(self.out).clone(), (
            bits(self.lse).clone() if self.lse is not None else None
        )

    def check(self, kv_lens, how="plan", run_kw=None, reqs=None, **kw):
        """Replan to ``kv_lens``, replay, and compare with an eager wrapper: the requests with keys bit for bit, the others
        zeros (LSE ``-inf``, or with sinks the LSE of the sink alone)."""
        self.plan(kv_lens, how, reqs, **kw)
        out, lse = self.replay()
        rows, ref = _eager_decode(
            self.pr,
            self.q,
            kv_lens,
            self.q_len,
            self.window_left,
            run_kw,
            reqs,
            self.is_causal,
        )
        ref_out, ref_lse = ref if isinstance(ref, tuple) else (ref, None)
        null = torch.ones(out.shape[0], dtype=torch.bool, device=out.device)
        null[rows] = False
        assert ref is None or torch.equal(out[rows], bits(ref_out)), kv_lens
        assert not out[null].any(), kv_lens
        if lse is not None:
            assert ref is None or torch.equal(lse[rows], bits(ref_lse)), kv_lens
            sinks = self.run_kw.get("sinks")
            if sinks is None:
                assert bool((self.lse[null] == float("-inf")).all()), kv_lens
            else:
                want = _sink_only_lse(sinks).expand_as(self.lse)[null]
                assert torch.equal(bits(self.lse[null]), bits(want)), kv_lens
        return self.w._batch_invariant._planned.plan


GRAPH_STEPS = (
    # (KV lengths, replan entry point): short, long over several 512-key chunks, lengths around the chunk and tile
    # boundaries, short again
    ([300, 40, 129], "plan"),
    ([3000, 1500, 700], "fast"),
    ([513, 2049, 64], "partial"),
    ([5120, 5120, 5120], "fast"),
    ([1024, 512, 4097], "partial"),
    ([8, 4, 77], "plan"),
    ([3000, 1500, 700], "fast"),
)


@needs_device
@pytest.mark.parametrize(
    "D,Hq,Hkv,q_len,page",
    [
        (64, 32, 8, 1, 16),
        (128, 32, 8, 1, 16),
        (256, 32, 8, 1, 16),
        (128, 8, 8, 1, 1),
        (128, 64, 8, 1, 16),
        (64, 8, 8, 2, 16),
        (128, 32, 8, 4, 16),
        (256, 32, 8, 3, 1),
        (128, 16, 8, 1, 1),
        (64, 16, 8, 1, 2),
        (256, 16, 8, 1, 4),
        (128, 32, 8, 4, 1),
    ],
)
def test_cuda_graph_decode_replan_equals_eager(D, Hq, Hkv, q_len, page):
    """``use_cuda_graph=True`` on the decode wrapper: one capture of ``run()``, then replans with changing KV lengths (through
    ``plan``, ``fast_decode_plan`` and the ``begin_forward`` partial) each followed by a replay, give the bits of an eager
    wrapper on the same batch -- the Swaps body (at most 8 live rows per unit) and the row body, pages of 1 to 16 (the pool's
    page table is a random permutation with junk pages in between: token-pool indices; pages of at most 4 keys take the split
    placement of the K / V boxes in both bodies)."""
    pr = Problem([1, 1, 1], [5120, 5120, 5120], Hq, Hkv, D, page, seed=11)
    gd = _GraphDecode(pr, q_len)
    fixed = None
    for kv_lens, how in GRAPH_STEPS:
        plan = gd.check(kv_lens, how)
        launch = gd.w._batch_invariant._fixed
        assert fixed is None or launch is fixed  # one launch for the wrapper's lifetime
        fixed = launch
        assert plan.num_units <= fixed.unit_cap and len(plan.groups) <= fixed.group_cap
        assert len(plan.fixup_groups) <= fixed.fixup_cap
    assert gd.w.is_cuda_graph_enabled


@needs_device
@pytest.mark.parametrize("D,q_len", [(64, 1), (128, 1), (256, 1), (128, 4), (256, 4)])
def test_cuda_graph_fixed_launch_unit_kinds_and_budget(D, q_len):
    """The fixed launch under every unit kind and fold placement, plan after plan on one captured graph: all fused, all split
    (in-kernel folds, the fixup kernel, both), the planner's choice, a capacity that the split plan exhausts (it fuses), and
    a plan walked by fewer CTAs than the launch grid; the fixup node replays with and without groups to fold. Every replay
    equals the eager engine."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant import plan as P

    pr = Problem([1, 1, 1], [3000, 3000, 3000], 32, 8, D, 16, seed=12)
    dev = pr.device
    k, v = pr.cache("NHD")
    q = pr.q[:1].repeat(3 * q_len, 1, 1).contiguous()
    q[1::2] = pr.q[1]
    sm_scale = 1.0 / math.sqrt(D)
    qo = torch.arange(4, dtype=torch.int32) * q_len
    cfg = engine.default_config(D=D)
    steps = (
        ([3000, 1500, 700], "split", "auto"),
        ([300, 40, 129], "split", "fixup"),
        ([3000, 3000, 3000], "fused", "auto"),
        ([513, 2049, 64], "split", "inkernel"),
        ([1024, 512, 2000], "auto", "auto"),
        ([3000, 1500, 700], "split", "fixup"),
        ([8, 4, 77], "auto", "auto"),
    )
    for unit_cap, walkers in ((None, None), (64, None), (None, 7)):
        fixed = engine.FixedLaunch(
            3,
            q_len,
            32,
            8,
            D,
            16,
            cfg,
            workspace(dev),
            dev,
            unit_cap=unit_cap,
            mask_mode="causal",
        )
        if walkers and not fixed.n_pad:
            continue  # the row body walks its units on the launch grid
        if walkers:
            # plans for a 7-SM part on this part's launch grid: 7 CTAs walk the units in waves, the others idle
            assert fixed.grid > walkers
            fixed.sm_count = walkers
        indptr_buf = torch.zeros(4, dtype=torch.int32, device=dev)
        indices_buf = torch.zeros(pr.kv_indices.numel(), dtype=torch.int32, device=dev)
        out = torch.empty_like(q)
        graph = None
        kinds = set()
        for kv_lens, policy, merge in steps:
            step_cfg = replace(cfg, split_policy=policy, merge=merge)
            indptr, idx, last = _prefix_tables(pr, kv_lens)
            planned = engine.plan_attention(
                qo, indptr, last, 32, 8, D, 16, config=step_cfg, fixed=fixed
            )
            indptr_buf.copy_(indptr)
            indices_buf[: idx.numel()].copy_(idx)
            plan = planned.plan
            assert plan.num_units <= fixed.unit_cap
            if unit_cap and (kv_lens, policy) == ([3000, 1500, 700], "split"):
                # room for the six chunks of the longest request's units only: the others stay fused
                assert plan.num_units == 64 and len(plan.groups) == 8
            kinds.add(
                (
                    any(d[P.F_MODE] == 1 for d in plan.desc),
                    bool(plan.fixup_groups),
                    any(plan.group_inkernel),
                )
            )
            run = lambda: engine.run_attention(  # noqa: E731
                planned, q, k, v, indptr_buf, indices_buf, sm_scale, out=out
            )
            if graph is None:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    run()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=s):
                        run()
                torch.cuda.synchronize()
            out.fill_(3.0)
            graph.replay()
            torch.cuda.synchronize()
            ref = engine.attention_paged(
                q, k, v, qo.to(dev), indptr, idx, last, config=step_cfg
            )
            assert torch.equal(bits(out), bits(ref)), (unit_cap, kv_lens, policy, merge)
            if walkers:
                assert 1 <= int(fixed.counts[P.N_WALK]) <= walkers < plan.num_units
        if unit_cap is None:
            # split and fused plans, fixup and in-kernel folds, all through the one graph
            assert {kd[0] for kd in kinds} == {True, False}
            assert any(kd[1] for kd in kinds) and any(kd[2] for kd in kinds)
        else:
            assert fixed.unit_cap == 64 and any(kd[0] for kd in kinds)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_cuda_graph_split_budget_exhausted(D, monkeypatch):
    """A batch whose split plan exceeds the wrapper's unit capacity is planned fused (the same bits), and the next, shorter
    batch splits again -- on the same captured graph. The capacity is lowered to one unit per SM so that a small batch
    exhausts it."""
    from flashinfer.attention.batch_invariant import engine

    monkeypatch.setattr(engine, "GRAPH_UNIT_WAVES", 1)
    pr = Problem([1, 1], [16000, 16000], 32, 8, D, 16, seed=13)
    gd = _GraphDecode(pr, 1)
    gd.check([700, 300], "plan")
    fixed = gd.w._batch_invariant._fixed
    assert fixed.unit_cap == engine.device_sm_count(pr.device)
    long = gd.check([16000, 15000], "fast")
    # the eager planner is free to split these 16 units into their 32 and 30 chunks; the fixed launch has no room for the
    # longer class, so every unit stays fused
    free = engine.plan_attention(
        torch.arange(3, dtype=torch.int32),
        *_prefix_tables(pr, [16000, 15000])[::2],
        32,
        8,
        D,
        16,
        device=pr.device,
    ).plan
    if free.groups:
        assert free.num_units > fixed.unit_cap
        assert long.num_units == 16 and not long.groups
    gd.check([3000, 1500], "fast")
    gd.check([16000, 2000], "partial")
    assert gd.check([16000, 16000], "plan").num_units == 16


@needs_device
@pytest.mark.parametrize("D,q_len", [(64, 1), (128, 1), (256, 1), (128, 3)])
@pytest.mark.parametrize("lse", [False, True])
def test_cuda_graph_null_requests(D, q_len, lse):
    """Padded slots of a captured batch -- requests without pages -- are null requests under ``use_cuda_graph=True``: their
    output rows are zeros (LSE ``-inf``) and the other requests keep the bits of an eager call on the live sub-batch; the
    slots change from replan to replan. A request with fewer keys than query tokens is still refused."""
    pr = Problem([1] * 4, [2100, 1300, 1300, 2100], 32, 8, D, 16, seed=14)
    gd = _GraphDecode(pr, q_len, lse=lse)
    kw = dict(run_kw=LSE) if lse else {}
    for kv_lens, how in (
        ([700, 0, 1300, 0], "plan"),
        ([0, 50, 0, 2100], "fast"),
        ([0, 0, 0, 0], "fast"),
        ([2100, 1300, 1300, 2100], "partial"),
        ([0, 0, 0, 3], "plan"),
    ):
        gd.check(kv_lens, how, **kw)
    if q_len > 1:
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            gd.plan([700, q_len - 1, 0, 9])


@needs_device
@pytest.mark.parametrize("D,q_len", [(64, 1), (128, 1), (256, 1), (128, 4)])
def test_cuda_graph_lse_and_sinks_replay(D, q_len):
    """The LSE member and the sink member under replan and replay: the caller's LSE buffer and sinks tensor are captured by
    address, the sinks are read in place at every replay, and every replay equals the eager wrapper's ``(out, lse)``; a null
    request's rows are zeros and ``-inf`` with sinks too."""
    pr = Problem([1] * 3, [5120, 5120, 5120], 32, 8, D, 16, seed=15)
    first, second = sink_logits(pr, seed=3), sink_logits(pr, seed=4)
    sinks = first.clone()
    gd = _GraphDecode(pr, q_len, lse=True, sinks=sinks)
    for kv_lens, how, values in (
        ([300, 40, 129], "plan", first),
        ([3000, 1500, 700], "fast", first),
        ([3000, 1500, 700], "fast", second),
        ([513, 0, 64], "partial", second),
        ([5120, 5120, 5120], "fast", first),
    ):
        sinks.copy_(values)
        gd.check(kv_lens, how, run_kw=dict(LSE, sinks=values))


@needs_device
def test_cuda_graph_sliding_window_and_serving_arguments():
    """A sliding window under replan and replay, and the arguments serving engines pass on every plan: ``seq_lens`` equal to
    the page table's KV lengths, ``fixed_split_size`` (-1 or a positive value: accepted and not used) and
    ``disable_split_kv`` (either value: the plan is the default plan). None of them changes a bit."""
    pr = Problem([1] * 3, [5120, 5120, 5120], 32, 8, 128, 16, seed=16)
    gd = _GraphDecode(pr, 1, window_left=700)
    seq = lambda lens: torch.tensor(lens, dtype=torch.int32)  # noqa: E731
    gd.check([300, 40, 129], seq_lens=seq([300, 40, 129]), fixed_split_size=-1)
    gd.check([3000, 1500, 700], "fast")
    split = gd.check([5120, 5120, 2049], fixed_split_size=2048)
    tables = (split.desc_array.copy(), split.groups_array.copy())
    same = gd.check([5120, 5120, 2049], fixed_split_size=2048, disable_split_kv=True)
    assert same.num_groups == split.num_groups and same.num_units == split.num_units
    assert (same.desc_array == tables[0]).all()
    assert (same.groups_array == tables[1]).all()
    gd.check([5120, 800, 2049], "fast", fixed_split_size=2048, disable_split_kv=True)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        gd.plan([300, 40, 129], seq_lens=seq([300, 41, 129]))
    # the same arguments on an eager wrapper
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    tables = _prefix_tables(pr, [3000, 1500, 700])
    args = (*tables, 32, 8, 128, 16)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    q = gd.q
    w.plan(*args, **kw)
    ref = bits(w.run(q, pr.cache("NHD"))).clone()
    w.plan(
        *args,
        seq_lens=seq([3000, 1500, 700]),
        fixed_split_size=-1,
        disable_split_kv=True,
        **kw,
    )
    assert torch.equal(bits(w.run(q, pr.cache("NHD"))), ref)
    flashinfer.decode.fast_decode_plan(w, *args, fixed_split_size=-1, **kw)
    assert torch.equal(bits(w.run(q, pr.cache("NHD"))), ref)
    w.plan(*args, fixed_split_size=2048, **kw)
    assert torch.equal(bits(w.run(q, pr.cache("NHD"))), ref)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.plan(*args, seq_lens=seq([3000, 1500, 701]), **kw)


@needs_device
def test_cuda_graph_frozen_shape_violations():
    """What a ``use_cuda_graph=True`` wrapper fixes for its lifetime: the batch size, ``q_len_per_req`` and the size of the
    page-index buffer raise ``ValueError`` as on the other backends; the head counts, head dim, page size, window, ``sm_scale``
    and -- from the first ``run()`` -- the LSE mode and the presence of sinks raise the class's typed error. A refused plan
    leaves the wrapper on its last plan. The ragged prefill wrapper still refuses the flag."""
    pr = Problem([1] * 3, [3000, 3000, 3000], 32, 8, 128, 16, seed=17)
    dev = pr.device
    gd = _GraphDecode(pr, 1)
    gd.check([300, 40, 129])
    ref = gd.replay()[0]
    indptr, idx, last = _prefix_tables(pr, [3000, 1500, 700])
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    too_many = torch.zeros(gd.indices_buf.numel() + 1, dtype=torch.int32, device=dev)
    for bad_args, bad_kw in (
        ((indptr[:3], idx, last[:2], 32, 8, 128, 16), {}),  # batch size
        ((indptr, too_many, last, 32, 8, 128, 16), {}),  # more indices than the buffer
        ((indptr, idx, last, 32, 8, 128, 16), dict(q_len_per_req=2)),
    ):
        for planner in (
            gd.w.plan,
            lambda *a, **k: flashinfer.decode.fast_decode_plan(gd.w, *a, **k),
        ):
            with pytest.raises(ValueError) as err:
                planner(*bad_args, **kw, **bad_kw)
            assert not isinstance(err.value, bi.BatchInvariantUnsupportedError)
    for bad_args, bad_kw in (
        ((indptr, idx, last, 32, 8, 128, 16), dict(window_left=64)),
        ((indptr, idx, last, 32, 8, 128, 16), dict(sm_scale=0.5)),
        ((indptr, idx, last, 16, 8, 128, 16), {}),
        ((indptr, idx, last, 32, 4, 128, 16), {}),
        ((indptr, idx, last, 32, 8, 64, 16), {}),
        ((indptr, idx, last, 32, 8, 128, 8), {}),
    ):
        for planner in (
            gd.w.plan,
            lambda *a, **k: flashinfer.decode.fast_decode_plan(gd.w, *a, **k),
        ):
            with pytest.raises(bi.BatchInvariantUnsupportedError):
                planner(*bad_args, **kw, **bad_kw)
    assert torch.equal(gd.replay()[0], ref)  # the refused plans changed nothing
    gd.check([3000, 1500, 700], "fast")
    cache = pr.cache("NHD")
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        gd.w.run(gd.q, cache, return_lse=True)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        gd.w.run(gd.q, cache, sinks=sink_logits(pr))
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        gd.w.reset_workspace_buffer(workspace(dev), gd.w._int_workspace_buffer)
    # the constructor: the page-table buffers are required, int32 and on the device
    ws = workspace(dev)
    bufs = dict(
        paged_kv_indptr_buffer=gd.indptr_buf,
        paged_kv_indices_buffer=gd.indices_buf,
        paged_kv_last_page_len_buffer=gd.last_buf,
    )
    for name, other in (
        ("paged_kv_indptr_buffer", None),
        ("paged_kv_indices_buffer", gd.indices_buf.to(torch.int64)),
        ("paged_kv_last_page_len_buffer", gd.last_buf.cpu()),
    ):
        with pytest.raises(ValueError):
            flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                ws,
                "NHD",
                use_cuda_graph=True,
                batch_invariant=True,
                **dict(bufs, **{name: other}),
            )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            ws, "NHD", use_cuda_graph=True, batch_invariant=True
        )


@needs_device
@pytest.mark.parametrize("D,q_len", [(128, 1), (256, 4)])
def test_cuda_graph_replans_without_synchronization(D, q_len):
    """A decode loop as serving engines run it: ``fast_decode_plan`` on host page tables and a replay, step after step
    with no synchronisation in between (the plan's table copies are stream-ordered with the replays). The loop runs
    under ``torch.cuda.set_sync_debug_mode("error")``, so a device readback in the replan would raise. Every step's
    output, cloned on the stream, equals the eager wrapper's."""
    pr = Problem([1] * 4, [4200] * 4, 32, 8, D, 16, seed=18)
    gd = _GraphDecode(pr, q_len)
    gd.check([300, 40, 129, 2000])
    g = torch.Generator(device="cpu").manual_seed(5)
    steps = [
        [int(x) for x in torch.randint(q_len, 4200, (4,), generator=g)]
        for _ in range(24)
    ]
    steps[5][2] = steps[11][0] = steps[11][3] = 0  # padded slots come and go
    # every step's page table on the host, built before anything is queued
    tables = [tuple(t.cpu() for t in _prefix_tables(pr, kv_lens)) for kv_lens in steps]
    opts = dict(
        q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, q_len_per_req=q_len
    )
    outs = []
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for indptr, idx, last in tables:
            flashinfer.decode.fast_decode_plan(
                gd.w,
                indptr,
                idx,
                last,
                pr.Hq,
                pr.Hkv,
                pr.D,
                pr.page,
                global_override_indptr_cpu=indptr,
                **opts,
            )
            gd.out.fill_(3.0)
            gd.graph.replay()
            outs.append(gd.out.clone())
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    for kv_lens, out in zip(steps, outs, strict=True):
        rows, ref = _eager_decode(pr, gd.q, kv_lens, q_len)
        null = torch.ones(out.shape[0], dtype=torch.bool, device=out.device)
        null[rows] = False
        assert torch.equal(bits(out[rows]), bits(ref)), kv_lens
        assert not bits(out[null]).any(), kv_lens


def _page_tables(pr: Problem, slots, device):
    """The page table whose slot ``b`` holds the first ``pages`` pages of request ``b`` of ``pr`` with the stated last-page
    length, for ``slots`` of ``(pages, last-page length)``: the forms ``_prefix_tables`` does not build (a page without a
    key, a last page without a key)."""
    indices = pr.kv_indices.cpu().tolist()
    starts = pr.kv_indptr.cpu().tolist()
    indptr, idx = [0], []
    for b, (pages, _) in enumerate(slots):
        idx += indices[starts[b] : starts[b] + pages]
        indptr.append(indptr[-1] + pages)
    mk = lambda x: torch.tensor(x, dtype=torch.int32, device=device)  # noqa: E731
    return mk(indptr), mk(idx), mk([last for _, last in slots])


@needs_device
@pytest.mark.parametrize("where", ["host", "device"])
@pytest.mark.parametrize("D,page", [(128, 1), (128, 2), (128, 4), (256, 1)])
@pytest.mark.parametrize("body", ["auto", "gather", "swaps"])
def test_cuda_graph_fast_replan_key_counts(D, page, where, body):
    """The key counts of a ``fast_decode_plan`` replan of a ``use_cuda_graph=True`` decode wrapper, against an eager wrapper
    on the same batch, bit for bit (output and LSE). A request without pages is a null row (zeros, LSE ``-inf``) at every
    page size, with the last-page lengths on the host or on the device. Last-page lengths on the host are read at every
    page size, as ``plan()`` reads them: one page with last-page length 0 is a null row, and ``n`` pages with last-page
    length 0 are ``(n - 1) * page_size`` keys. On the device they are read from page size 2 up; at page size 1 they are
    not (that would be a readback), and a request's key count is its page count: one page is one key and ``n`` pages are
    ``n`` keys, whatever the last-page length says. The host replans run under
    ``torch.cuda.set_sync_debug_mode("error")``. ``body``: the decode body setting the wrapper is first planned under (the
    default selection and each body forced); the launch keeps the body of that plan whatever keys a replan names, a
    wrapper replanned through ``plan()`` with the same key counts has the same body and replays the same bits, and the
    eager reference runs the Swaps body."""
    import functools

    from flashinfer.attention.batch_invariant import engine

    pr = Problem([1] * 4, [600] * 4, 32, 8, D, page, seed=23)
    with engine.decode_body(body):
        gd = _GraphDecode(pr, 1, lse=True)
        # the first plan and the capture
        gd.check([300, 40, 129, 600], run_kw=dict(return_lse=True))
        # the same wrapper, replanned through plan() only
        by_plan = _GraphDecode(pr, 1, lse=True)
        by_plan.check([300, 40, 129, 600], run_kw=dict(return_lse=True))
    fixed = gd.w._batch_invariant._fixed
    assert fixed.body == by_plan.w._batch_invariant._fixed.body
    if body != "auto":
        assert fixed.body == body
    counted = where == "device" and page == 1  # the key count is the page count

    def canonical(keys):
        pages = -(-keys // page)
        return (pages, keys - (pages - 1) * page if pages else 0)

    n = canonical(129)[0] + 1  # n pages whose last holds no key
    held = (n - 1) * page
    c = canonical
    cases = [
        # (slots as (pages, last-page length), entry point, the keys when the lengths are read, the keys when they are not)
        ([c(300), (0, 0), c(129), c(40)], "fast", [300, 0, 129, 40], [300, 0, 129, 40]),
        ([c(300), (1, 0), c(129), c(40)], "fast", [300, 0, 129, 40], [300, 1, 129, 40]),
        ([c(300), c(7), (n, 0), c(40)], "fast", [300, 7, held, 40], [300, 7, n, 40]),
        ([(1, 0), (0, 0), (n, 0), c(512)], "fast", [0, 0, held, 512], [1, 0, n, 512]),
        (
            [c(300), (1, 0), c(129), c(40)],
            "partial",
            [300, 0, 129, 40],
            [300, 1, 129, 40],
        ),
        ([(0, 0), c(64), (1, 0), (n, 0)], "partial", [0, 64, 0, held], [0, 64, 1, n]),
    ]
    opts = dict(
        q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, q_len_per_req=1
    )
    for slots, how, read, unread in cases:
        want = unread if counted else read
        indptr, idx, last = _page_tables(
            pr, slots, "cpu" if where == "host" else pr.device
        )
        args = (indptr, idx, last, pr.Hq, pr.Hkv, pr.D, pr.page)
        if how == "fast":
            planner = functools.partial(
                flashinfer.decode.fast_decode_plan,
                gd.w,
                fixed_split_size=-1,
                disable_split_kv=False,
            )
        else:  # the serving engines' replacement of the wrapper's planner
            gd.w.begin_forward = functools.partial(
                flashinfer.decode.fast_decode_plan, gd.w
            )
            planner = gd.w.begin_forward
        torch.cuda.synchronize()
        previous = torch.cuda.get_sync_debug_mode()
        if where == "host":
            torch.cuda.set_sync_debug_mode("error")
        try:
            planner(*args, global_override_indptr_cpu=indptr.cpu(), **opts)
        finally:
            if where == "host":
                torch.cuda.set_sync_debug_mode(previous)
        out, lse = gd.replay()
        assert gd.w._batch_invariant._fixed is fixed
        with engine.decode_body("swaps"):
            rows, ref = _eager_decode(pr, gd.q, want, 1, run_kw=dict(return_lse=True))
        by_plan.plan(want, "plan")
        assert all(
            torch.equal(a, b) for a, b in zip(by_plan.replay(), (out, lse), strict=True)
        ), (slots, how, want)
        null = torch.ones(out.shape[0], dtype=torch.bool, device=out.device)
        null[rows] = False
        assert torch.equal(out[rows], bits(ref[0])), (slots, how, want)
        assert torch.equal(lse[rows], bits(ref[1])), (slots, how, want)
        assert not out[null].any(), (slots, how, want)
        assert bool((gd.lse[null] == float("-inf")).all()), (slots, how, want)
        assert null.tolist() == [k == 0 for k in want], (slots, how, want)
    slots = [c(300), (1, 0), c(129), c(40)]
    # the same function on a wrapper without use_cuda_graph is plan(): it reads the last-page lengths wherever they are
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    flashinfer.decode.fast_decode_plan(
        w, *_page_tables(pr, slots, pr.device), pr.Hq, pr.Hkv, pr.D, pr.page, **opts
    )
    out, lse = w.run(gd.q, pr.cache("NHD"), return_lse=True)
    rows, ref = _eager_decode(
        pr, gd.q, [300, 0, 129, 40], 1, run_kw=dict(return_lse=True)
    )
    assert torch.equal(bits(out[rows]), bits(ref[0]))
    assert torch.equal(bits(lse[rows]), bits(ref[1]))
    assert not bits(out[1]).any() and bool((lse[1] == float("-inf")).all())


@needs_device
@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("where", ["host", "device"])
@pytest.mark.parametrize("window_left", [40, 100])
@pytest.mark.parametrize("page", [1, 16])
def test_cuda_graph_fast_replan_with_sliding_window(
    page, window_left, where, inference
):
    """The fast replan's key counts under a sliding window shorter than a key tile (the window is frozen at the wrapper's
    first plan): ``fast_decode_plan`` replans of a ``use_cuda_graph=True`` decode wrapper with requests without pages, one
    page without a key and ``n`` pages whose last holds no key, last-page lengths on the host or on the device, equal an
    eager wrapper with the same window bit for bit (output and LSE); requests without keys are null rows. ``inference``:
    the wrapper is built, planned, captured and replanned under ``torch.inference_mode()`` and runs with unit scales as
    device tensors created in that mode."""
    import contextlib

    pr = Problem([1] * 4, [600] * 4, 32, 8, 128, page, seed=31)
    counted = where == "device" and page == 1  # the key count is the page count

    def c(keys):
        pages = -(-keys // page)
        return (pages, keys - (pages - 1) * page if pages else 0)

    n = c(129)[0] + 1  # n pages whose last holds no key
    held = (n - 1) * page
    cases = [
        # (slots as (pages, last-page length), the keys when the lengths are read, the keys when they are not)
        ([c(300), (0, 0), c(129), c(40)], [300, 0, 129, 40], [300, 0, 129, 40]),
        ([c(300), (1, 0), c(7), c(41)], [300, 0, 7, 41], [300, 1, 7, 41]),
        ([c(101), c(39), (n, 0), c(600)], [101, 39, held, 600], [101, 39, n, 600]),
        ([(1, 0), (0, 0), (n, 0), c(512)], [0, 0, held, 512], [1, 0, n, 512]),
    ]
    opts = dict(
        window_left=window_left,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=1,
    )
    with torch.inference_mode() if inference else contextlib.nullcontext():
        gd = _GraphDecode(pr, 1, window_left=window_left, lse=True)
        if inference:
            scales = {
                name: torch.ones((), device=pr.device)
                for name in ("q_scale", "k_scale", "v_scale")
            }
            assert all(t.is_inference() for t in scales.values())
            gd.run_kw.update(scales)
        gd.check([300, 40, 129, 600], run_kw=LSE)
        for slots, read, unread in cases:
            want = unread if counted else read
            indptr, idx, last = _page_tables(
                pr, slots, "cpu" if where == "host" else pr.device
            )
            flashinfer.decode.fast_decode_plan(
                gd.w,
                indptr,
                idx,
                last,
                pr.Hq,
                pr.Hkv,
                pr.D,
                pr.page,
                global_override_indptr_cpu=indptr.cpu(),
                **opts,
            )
            out, lse = gd.replay()
            rows, ref = _eager_decode(pr, gd.q, want, 1, window_left, LSE)
            null = torch.ones(out.shape[0], dtype=torch.bool, device=out.device)
            null[rows] = False
            assert torch.equal(out[rows], bits(ref[0])), (slots, want)
            assert torch.equal(lse[rows], bits(ref[1])), (slots, want)
            assert not out[null].any(), (slots, want)
            assert bool((gd.lse[null] == float("-inf")).all()), (slots, want)
            assert null.tolist() == [k == 0 for k in want], (slots, want)


@needs_device
@pytest.mark.parametrize("where", ["host", "device"])
@pytest.mark.parametrize("page", [1, 4])
def test_cuda_graph_refused_fast_replan_keeps_the_last_plan(page, where):
    """A ``fast_decode_plan`` replan that is refused -- page-table metadata that is not one-dimensional, no last-page
    lengths, and, where the lengths are read (on the host, or from page size 2 up), a length outside ``0..page_size`` or
    one entry too few -- raises the typed error before anything is written: the wrapper keeps its plan, its page-table
    buffers are untouched and a replay gives the last plan's bits, output and LSE. A good replan then follows."""
    import functools

    E = bi.BatchInvariantUnsupportedError
    pr = Problem([1] * 4, [600] * 4, 32, 8, 128, page, seed=29)
    gd = _GraphDecode(pr, 1, lse=True)
    gd.check([300, 40, 129, 600], run_kw=dict(return_lse=True))
    good = gd.replay()
    planned = gd.w._batch_invariant._planned
    buffers = [b.clone() for b in (gd.indptr_buf, gd.indices_buf, gd.last_buf)]
    dev = "cpu" if where == "host" else pr.device
    indptr, idx, last = (t.to(dev) for t in _prefix_tables(pr, [64, 500, 7, 200]))
    opts = dict(
        q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, q_len_per_req=1
    )
    bad = [
        (indptr, idx, last.reshape(-1, 1)),
        (indptr, idx, last.reshape(1, -1)),
        (indptr, idx.reshape(1, -1), last),
        (indptr.reshape(1, -1), idx, last),
        (indptr, idx, None),
    ]
    if where == "host" or page > 1:  # the lengths are read
        bad.append((indptr, idx, torch.full_like(last, page + 1)))
        bad.append((indptr, idx, -torch.ones_like(last)))
        bad.append((indptr, idx, last[:-1]))
    gd.w.begin_forward = functools.partial(flashinfer.decode.fast_decode_plan, gd.w)
    for i, tables in enumerate(bad):
        for planner in (
            functools.partial(flashinfer.decode.fast_decode_plan, gd.w),
            gd.w.begin_forward,
        ):
            with pytest.raises(E):
                planner(
                    *tables,
                    pr.Hq,
                    pr.Hkv,
                    pr.D,
                    pr.page,
                    global_override_indptr_cpu=indptr.cpu().reshape(-1),
                    **opts,
                )
            assert gd.w._batch_invariant._planned is planned, i
            assert all(
                torch.equal(a, b)
                for a, b in zip(
                    (gd.indptr_buf, gd.indices_buf, gd.last_buf), buffers, strict=True
                )
            ), i
            assert all(
                torch.equal(a, b) for a, b in zip(gd.replay(), good, strict=True)
            ), i
    gd.check([64, 500, 7, 200], "fast", run_kw=dict(return_lse=True))


def test_fixed_launch_prefill_capacity_rule():
    """The unit capacity of a prefill wrapper's fixed launch comes from its request slots and its row capacity alone: any
    split of at most ``max_rows`` query tokens over the slots has at most ``ceil(max_rows / tokens per tile) + slots - 1``
    Q tiles per KV head (every request rounds up at most once)."""
    import random

    from flashinfer.attention.batch_invariant import plan as P

    rng = random.Random(3)
    for Hq, Hkv in ((32, 8), (8, 8), (64, 8), (24, 2)):
        tpt = 128 // (Hq // Hkv)
        for slots, max_rows in ((1, 700), (4, 700), (8, 4096), (16, 33)):
            bound = Hkv * (-(-max_rows // tpt) + slots - 1)
            for trial in range(40):
                cuts = sorted(rng.randint(0, max_rows) for _ in range(slots - 1))
                q_lens = [
                    b - a for a, b in zip([0] + cuts, cuts + [max_rows], strict=False)
                ]
                if trial == 0 and max_rows > (slots - 1) * (tpt + 1):
                    # every request but one a tile and a token: each of them rounds up
                    q_lens = [tpt + 1] * (slots - 1)
                    q_lens.append(max_rows - sum(q_lens))
                if trial % 5 == 4:
                    q_lens[rng.randrange(slots)] = 0
                qo = [0]
                for n in q_lens:
                    qo.append(qo[-1] + n)
                plan = P.build_plan(
                    qo,
                    [4800 * i for i in range(slots + 1)],
                    [16] * slots,
                    Hq,
                    Hkv,
                    128,
                    16,
                    split_policy="fused",
                )
                assert plan.num_units <= bound, (Hq, Hkv, slots, max_rows, q_lens)
                if trial == 0 and slots > 1 and max_rows > (slots - 1) * (tpt + 1):
                    assert plan.num_units >= Hkv * 2 * (slots - 1)


def _eager_prefill(
    pr: Problem, q, q_lens, kv_lens, window_left=-1, run_kw=None, causal=True
):
    """An eager batch-invariant paged prefill of the first ``sum(q_lens)`` rows of ``q`` over the first ``kv_lens[b]`` keys
    of every request of ``pr``; ``None`` when no request has a query token."""
    total = sum(q_lens)
    if not total:
        return None
    indptr, idx, last = _prefix_tables(pr, kv_lens)
    qo = torch.tensor(
        [sum(q_lens[:b]) for b in range(len(q_lens) + 1)],
        dtype=torch.int32,
        device=pr.device,
    )
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(
        qo,
        indptr,
        idx,
        last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        causal=causal,
        window_left=window_left,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    return w.run(q[:total].contiguous(), pr.cache("NHD"), **(run_kw or {}))


class _GraphPrefill:
    """A ``use_cuda_graph=True`` batch-invariant paged prefill wrapper over persistent buffers with ``max_rows`` query rows
    of capacity: ``run()`` is captured once on capacity-shaped ``q`` / ``out`` (/ ``lse``), and every later step is a
    ``plan()`` with its own query and KV lengths per request slot followed by a replay of that one graph."""

    JUNK = 3.0
    causal = True  # set to False for the non-causal class; every plan() states it

    def __init__(
        self, pr: Problem, max_rows, window_left=-1, lse=None, sinks=None, declare=True
    ):
        dev = pr.device
        self.pr, self.max_rows, self.window_left = pr, max_rows, window_left
        slots = len(pr.kv_lens)
        mk = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
        self.qo_buf, self.indptr_buf, self.last_buf = (
            mk(slots + 1),
            mk(slots + 1),
            mk(slots),
        )
        self.indices_buf = mk(pr.kv_indices.numel() + 5)
        self.w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(dev),
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=self.qo_buf,
            paged_kv_indptr_buf=self.indptr_buf,
            paged_kv_indices_buf=self.indices_buf,
            paged_kv_last_page_len_buf=self.last_buf,
            max_total_num_rows=max_rows if declare else None,
            batch_invariant=True,
        )
        g = torch.Generator(device="cpu").manual_seed(78)
        self.q = (
            (torch.randn(max_rows, pr.Hq, pr.D, generator=g) * 1.5)
            .to(torch.bfloat16)
            .to(dev)
        )
        self.out = torch.empty_like(self.q)
        self.run_kw = dict(out=self.out)
        self.lse = None
        self.hn = False
        if lse is not None:
            self.hn = lse.get("lse_layout") == "HN"
            shape = (pr.Hq, max_rows) if self.hn else (max_rows, pr.Hq)
            self.lse = torch.empty(shape, dtype=torch.float32, device=dev)
            self.run_kw.update(lse=self.lse, return_lse=True, **lse)
        if sinks is not None:
            self.run_kw.update(sinks=sinks)
        self.graph = None

    def plan(self, q_lens, kv_lens, **kw):
        pr = self.pr
        indptr, idx, last = _prefix_tables(pr, kv_lens)
        qo = torch.tensor(
            [sum(q_lens[:b]) for b in range(len(q_lens) + 1)],
            dtype=torch.int32,
            device=pr.device,
        )
        opts = dict(
            causal=self.causal,
            window_left=self.window_left,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        opts.update(kw)
        self.w.plan(qo, indptr, idx, last, pr.Hq, pr.Hkv, pr.D, pr.page, **opts)

    def launch(self):
        cache = self.pr.cache("NHD")
        if self.graph is None:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self.w.run(self.q, cache, **self.run_kw)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=s):
                    self.w.run(self.q, cache, **self.run_kw)
            torch.cuda.synchronize()
        self.out.fill_(self.JUNK)
        if self.lse is not None:
            self.lse.fill_(self.JUNK)
        self.graph.replay()

    def check(self, q_lens, kv_lens, run_kw=None, **kw):
        """Replan, replay, and compare with an eager wrapper: the planned rows bit for bit, the rows beyond untouched."""
        self.plan(q_lens, kv_lens, **kw)
        self.launch()
        torch.cuda.synchronize()
        total = sum(q_lens)
        ref = _eager_prefill(
            self.pr, self.q, q_lens, kv_lens, self.window_left, run_kw, self.causal
        )
        ref_out, ref_lse = ref if isinstance(ref, tuple) else (ref, None)
        if ref is not None:
            assert torch.equal(bits(self.out[:total]), bits(ref_out)), (q_lens, kv_lens)
        assert bool((self.out[total:] == self.JUNK).all()), (q_lens, kv_lens)
        if self.lse is not None:
            live = self.lse[:, :total] if self.hn else self.lse[:total]
            if ref is not None:
                assert torch.equal(bits(live), bits(ref_lse)), (q_lens, kv_lens)
            if self.hn:
                # one transposed copy rewrites the whole buffer: zeros beyond the plan, whatever earlier plans held
                assert not bits(self.lse[:, total:]).any(), (q_lens, kv_lens)
            else:
                assert bool((self.lse[total:] == self.JUNK).all()), (q_lens, kv_lens)
        return self.w._batch_invariant._planned.plan


PREFILL_GRAPH_STEPS = (
    # (query lengths, KV lengths) per request slot: a full bucket, slots without rows, prefixes growing across 512-key
    # chunks, Q tiles of 128 rows and more, a nearly empty batch, an empty one, the full bucket again
    ([300, 200, 150, 50], [300, 1200, 150, 2600]),
    ([5, 0, 130, 0], [600, 0, 2900, 0]),
    ([129, 1, 0, 33], [129, 3000, 77, 545]),
    ([0, 0, 1, 0], [0, 0, 1, 0]),
    ([0, 700, 0, 0], [0, 3000, 0, 0]),
    ([0, 0, 0, 0], [0, 40, 0, 0]),
    ([257, 64, 250, 129], [1025, 512, 3000, 513]),
    ([300, 200, 150, 50], [300, 1200, 150, 2600]),
)


@needs_device
@pytest.mark.parametrize(
    "D,Hq,Hkv,page",
    [
        (64, 32, 8, 16),
        (128, 32, 8, 16),
        (256, 32, 8, 16),
        (128, 8, 8, 1),
        (64, 8, 8, 16),
        (128, 64, 8, 16),
        (128, 16, 8, 1),
        (64, 16, 8, 2),
        (256, 16, 8, 4),
    ],
)
def test_cuda_graph_prefill_replan_equals_eager(D, Hq, Hkv, page):
    """``use_cuda_graph=True`` on the paged prefill wrapper: one capture of ``run()`` over capacity-shaped ``q`` / ``out``,
    then plans that change every slot's query and KV lengths (zero-length slots, prefixes growing across chunks, Q tiles
    of 128 rows and more, a full and a nearly empty bucket) each followed by a replay, give the bits of an eager wrapper
    on the same batch in the planned rows and leave the rows beyond untouched. The page table is a random permutation of the
    pool (token-pool indices at page size 1); pages of at most 4 keys take the split placement of the K / V boxes."""
    pr = Problem([1] * 4, [3000] * 4, Hq, Hkv, D, page, seed=21)
    gp = _GraphPrefill(pr, 700)
    for q_lens, kv_lens in PREFILL_GRAPH_STEPS:
        plan = gp.check(q_lens, kv_lens)
        fixed = gp.w._batch_invariant._fixed
        assert plan.num_units <= fixed.unit_cap and plan.num_groups <= fixed.group_cap
        assert plan.num_fixup_groups <= fixed.fixup_cap
    assert fixed.n_pad == 0 and gp.w.is_cuda_graph_enabled


@needs_device
def test_cuda_graph_prefill_paired_placement():
    """A prefill wrapper whose default is the paired placement (D = 64, GQA group 4) keeps the paired kernel for its
    lifetime under ``use_cuda_graph=True``: a batch with the units for it runs real pairs, a smaller one every unit alone in
    its pair, on the one captured graph, with the bits of the eager wrapper (which switches kernels instead)."""
    from flashinfer.attention.batch_invariant import engine

    pr = Problem([1, 1], [5000, 5000], 32, 8, 64, 16, seed=22)
    gp = _GraphPrefill(pr, 4096)
    fixed = None
    seen = set()
    for q_lens, kv_lens in (
        ([4000, 96], [4100, 600]),
        ([40, 0], [40, 0]),
        ([2048, 2048], [5000, 2048]),
        ([300, 7], [1300, 4000]),
        ([4096, 0], [5000, 0]),
    ):
        plan = gp.check(q_lens, kv_lens)
        fixed = gp.w._batch_invariant._fixed
        if not fixed.config.q2:
            pytest.skip("the paired placement is not this part's default")
        paired = plan.num_units >= engine.Q2_MIN_UNITS_PER_SM[64] * fixed.sm_count
        assert paired == (plan.num_launch < plan.num_units)
        assert paired or plan.num_launch == plan.num_units
        seen.add(paired)
    assert seen == {True, False}


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_cuda_graph_prefill_fixed_launch_unit_kinds_and_budget(D):
    """The fixed launch of a prefill geometry under every unit kind and fold placement, plan after plan on one captured
    graph: fused, split with in-kernel folds and with the fixup kernel (more groups than its fixed grid holds: the blocks
    stride), the planner's choice, and a capacity the split plan exhausts."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant import plan as P

    pr = Problem([1] * 3, [3000] * 3, 32, 8, D, 16, seed=23)
    dev = pr.device
    k, v = pr.cache("NHD")
    max_rows = 400
    g = torch.Generator(device="cpu").manual_seed(5)
    q = (torch.randn(max_rows, 32, D, generator=g) * 1.5).to(torch.bfloat16).to(dev)
    sm_scale = 1.0 / math.sqrt(D)
    cfg = engine.default_config(D=D)
    steps = (
        ([200, 100, 100], [3000, 1500, 700], "split", "auto"),
        ([40, 0, 9], [300, 0, 129], "split", "fixup"),
        ([100, 200, 100], [3000, 3000, 3000], "fused", "auto"),
        ([3, 300, 1], [513, 2049, 64], "split", "inkernel"),
        ([64, 65, 0], [1024, 512, 0], "auto", "auto"),
        ([200, 100, 100], [3000, 1500, 700], "split", "fixup"),
        ([1, 1, 1], [8, 4, 77], "auto", "auto"),
    )
    for unit_cap in (None, 150):
        fixed = engine.FixedLaunch(
            3,
            None,
            32,
            8,
            D,
            16,
            cfg,
            workspace(dev),
            dev,
            unit_cap=unit_cap,
            max_rows=max_rows,
            mask_mode="causal",
        )
        indptr_buf = torch.zeros(4, dtype=torch.int32, device=dev)
        indices_buf = torch.zeros(pr.kv_indices.numel(), dtype=torch.int32, device=dev)
        out = torch.empty_like(q)
        graph = None
        kinds = set()
        for q_lens, kv_lens, policy, merge in steps:
            step_cfg = replace(cfg, split_policy=policy, merge=merge)
            indptr, idx, last = _prefix_tables(pr, kv_lens)
            qo = torch.tensor(
                [sum(q_lens[:b]) for b in range(4)], dtype=torch.int32, device=dev
            )
            planned = engine.plan_attention(
                qo, indptr, last, 32, 8, D, 16, config=step_cfg, fixed=fixed
            )
            indptr_buf.copy_(indptr)
            indices_buf[: idx.numel()].copy_(idx)
            plan = planned.plan
            assert plan.num_units <= fixed.unit_cap
            kinds.add(
                (
                    any(d[P.F_MODE] == 1 for d in plan.desc),
                    plan.num_fixup_groups > fixed.fixup_grid_y,
                    any(plan.group_inkernel),
                )
            )
            run = lambda: engine.run_attention(  # noqa: E731
                planned, q, k, v, indptr_buf, indices_buf, sm_scale, out=out
            )
            if graph is None:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    run()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=s):
                        run()
                torch.cuda.synchronize()
            out.fill_(3.0)
            graph.replay()
            torch.cuda.synchronize()
            total = sum(q_lens)
            ref = engine.attention_paged(
                q[:total].contiguous(), k, v, qo, indptr, idx, last, config=step_cfg
            )
            assert torch.equal(bits(out[:total]), bits(ref)), (
                unit_cap,
                q_lens,
                policy,
                merge,
            )
            assert bool((out[total:] == 3.0).all())
        if unit_cap is None:
            assert {kd[0] for kd in kinds} == {True, False}
            assert any(kd[1] for kd in kinds) and any(kd[2] for kd in kinds)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("layout", ["NH", "HN"])
@pytest.mark.parametrize("base", ["log2", "ln"])
def test_cuda_graph_prefill_lse_and_sinks_replay(D, layout, base):
    """The LSE member (both bases, both layouts) and the sink member of a prefill wrapper under replan and replay: the
    caller's LSE buffer and sinks tensor are captured by address, the sinks are read in place, and the planned rows equal
    the eager wrapper's ``(out, lse)``. Beyond a plan's rows the ``"NH"`` buffer is untouched and the ``"HN"`` buffer,
    which one transposed copy rewrites whole, holds zeros -- also after a longer plan had written those rows."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, D, 16, seed=24)
    first, second = sink_logits(pr, seed=5), sink_logits(pr, seed=6)
    sinks = first.clone()
    lse = dict(lse_base=base, lse_layout=layout)
    gp = _GraphPrefill(pr, 500, lse=lse, sinks=sinks)
    for q_lens, kv_lens, values in (
        ([200, 250, 50], [300, 1200, 150], first),
        ([5, 0, 130], [600, 0, 2900], first),
        ([5, 0, 130], [600, 0, 2900], second),
        ([129, 1, 33], [129, 3000, 545], second),
        ([200, 250, 50], [3000, 2600, 150], first),
    ):
        sinks.copy_(values)
        gp.check(q_lens, kv_lens, run_kw=dict(LSE, sinks=values, **lse))


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_cuda_graph_prefill_uniform_window_and_chunked(D):
    """Verify-style batches (the same query length in every slot) with a sliding window, and a prefill fed in pieces
    through one captured graph: the pieces' rows, replay after replay, are the rows of the one-shot eager prefill."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, D, 16, seed=25)
    gp = _GraphPrefill(pr, 24, window_left=700)
    for kv_lens in ([300, 40, 129], [3000, 1500, 700], [513, 2049, 64], [8, 3000, 77]):
        gp.check([8, 8, 8], kv_lens, uniform_q_len=8)
    one = Problem([600], [600], 32, 8, D, 16, seed=26)
    ref = bits(run_paged_prefill(one)).clone()
    chunked = _GraphPrefill(one, 200)
    for piece in range(3):
        chunked.q.copy_(one.q[200 * piece : 200 * (piece + 1)])
        chunked.plan([200], [200 * (piece + 1)])
        chunked.launch()
        torch.cuda.synchronize()
        assert torch.equal(bits(chunked.out), ref[200 * piece : 200 * (piece + 1)])


@needs_device
def test_cuda_graph_prefill_replans_without_synchronization():
    """A sequence of prefill plans on host metadata and replays with no synchronisation in between, under
    ``torch.cuda.set_sync_debug_mode("error")`` (a device readback in a plan after the first would raise): every step's
    planned rows, cloned on the stream, equal the eager wrapper's."""
    pr = Problem([1] * 4, [3000] * 4, 32, 8, 128, 16, seed=27)
    gp = _GraphPrefill(pr, 600)
    gp.check([300, 100, 150, 50], [300, 1200, 150, 2600])
    rng = torch.Generator(device="cpu").manual_seed(9)
    steps = []
    for _ in range(16):
        kv = [int(x) for x in torch.randint(0, 3000, (4,), generator=rng)]
        ql = [
            min(L, int(x))
            for L, x in zip(
                kv, torch.randint(0, 150, (4,), generator=rng), strict=False
            )
        ]
        steps.append((ql, kv))
    # every step's metadata on the host, built before anything is queued
    tables = []
    for q_lens, kv_lens in steps:
        qo = torch.tensor(
            [sum(q_lens[:b]) for b in range(len(q_lens) + 1)], dtype=torch.int32
        )
        tables.append((qo, *(t.cpu() for t in _prefix_tables(pr, kv_lens))))
    opts = dict(causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    outs = []
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for step in tables:
            gp.w.plan(*step, pr.Hq, pr.Hkv, pr.D, pr.page, **opts)
            gp.out.fill_(gp.JUNK)
            gp.graph.replay()
            outs.append(gp.out.clone())
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    for (q_lens, kv_lens), out in zip(steps, outs, strict=True):
        total = sum(q_lens)
        ref = _eager_prefill(pr, gp.q, q_lens, kv_lens)
        if ref is not None:
            assert torch.equal(bits(out[:total]), bits(ref)), (q_lens, kv_lens)
        assert bool((out[total:] == gp.JUNK).all())


@needs_device
def test_cuda_graph_prefill_frozen_shape_violations():
    """What a ``use_cuda_graph=True`` prefill wrapper fixes: the request slots, the row capacity (``max_total_num_rows``, or
    the first plan's rows) and the size of the page-index buffer raise ``ValueError`` as on the other backends; head counts,
    head dim, page size, window, ``sm_scale`` and the LSE / sinks of the first ``run()`` raise the class's typed error, as
    do a request with fewer keys than query tokens (with no key at all, too) and the plan arguments outside the class. A
    refused plan leaves the wrapper on its last plan."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=28)
    dev = pr.device
    gp = _GraphPrefill(pr, 400)
    gp.check([200, 100, 100], [300, 1200, 150])
    ref = bits(gp.out).clone()
    indptr, idx, last = _prefix_tables(pr, [3000, 1500, 700])
    mk = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)  # noqa: E731
    qo = mk([0, 100, 200, 300])
    kw = dict(causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    too_many = torch.zeros(gp.indices_buf.numel() + 1, dtype=torch.int32, device=dev)
    for bad_args in (
        (qo[:3], indptr[:3], idx, last[:2], 32, 8, 128, 16),  # request slots
        (
            mk([0, 200, 300, 401]),
            indptr,
            idx,
            last,
            32,
            8,
            128,
            16,
        ),  # rows over capacity
        (qo, indptr, too_many, last, 32, 8, 128, 16),  # more indices than the buffer
    ):
        with pytest.raises(ValueError) as err:
            gp.w.plan(*bad_args, **kw)
        assert not isinstance(err.value, bi.BatchInvariantUnsupportedError)
    short = _prefix_tables(pr, [3000, 99, 700])
    nokeys = _prefix_tables(pr, [3000, 0, 700])
    for bad_args, bad_kw in (
        ((qo, indptr, idx, last, 32, 8, 128, 16), dict(window_left=64)),
        ((qo, indptr, idx, last, 32, 8, 128, 16), dict(sm_scale=0.5)),
        ((qo, indptr, idx, last, 16, 8, 128, 16), {}),
        ((qo, indptr, idx, last, 32, 8, 64, 16), {}),
        ((qo, *short, 32, 8, 128, 16), {}),
        ((qo, *nokeys, 32, 8, 128, 16), {}),
        ((qo, indptr, idx, last, 32, 8, 128, 16), dict(causal=False)),
        ((qo, indptr, idx, last, 32, 8, 128, 16), dict(logits_soft_cap=30.0)),
        (
            (qo, indptr, idx, last, 32, 8, 128, 16),
            dict(custom_mask=torch.ones(10, dtype=torch.bool, device=dev)),
        ),
        (
            (qo, indptr, idx, last, 32, 8, 128, 16),
            dict(prefix_len_ptr=torch.zeros(1, dtype=torch.int32, device=dev)),
        ),
    ):
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            gp.w.plan(*bad_args, **dict(kw, **bad_kw))
    gp.launch()
    torch.cuda.synchronize()
    assert torch.equal(bits(gp.out), ref)  # the refused plans changed nothing
    # the arguments serving engines pass on every plan
    gp.check(
        [100, 100, 100],
        [3000, 1500, 700],
        fixed_split_size=4096,
        non_blocking=True,
        custom_mask=None,
        prefix_len_ptr=None,
        token_pos_in_items_ptr=None,
        token_pos_in_items_len=0,
        max_item_len_ptr=None,
    )
    plain = gp.check([100, 100, 100], [3000, 1500, 700])
    tables = (plain.desc_array.copy(), plain.groups_array.copy(), plain.num_groups)
    same = gp.check([100, 100, 100], [3000, 1500, 700], disable_split_kv=True)
    assert same.num_groups == tables[2] and (same.desc_array == tables[0]).all()
    assert (same.groups_array == tables[1]).all()
    cache = pr.cache("NHD")
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        gp.w.run(gp.q, cache, return_lse=True)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        gp.w.run(gp.q, cache, sinks=sink_logits(pr))
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        gp.w.run(gp.q[:299], cache)  # fewer rows than planned
    # a slot with query rows and no keys is refused, by name; one with neither is padding
    with pytest.raises(
        bi.BatchInvariantUnsupportedError,
        match="request 1 with 7 query tokens over 0 keys",
    ):
        gp.plan([100, 7, 30], [300, 0, 129])
    gp.check([100, 0, 30], [300, 0, 129])
    # without max_total_num_rows the first plan's rows are the capacity
    first = _GraphPrefill(pr, 400, declare=False)
    first.check([100, 100, 50], [300, 1200, 150])
    first.check([250, 0, 0], [3000, 0, 0])
    with pytest.raises(ValueError):
        first.plan([251, 0, 0], [3000, 0, 0])
    # the constructor: the buffers are required, int32 and on the device
    ws = workspace(dev)
    bufs = dict(
        qo_indptr_buf=gp.qo_buf,
        paged_kv_indptr_buf=gp.indptr_buf,
        paged_kv_indices_buf=gp.indices_buf,
        paged_kv_last_page_len_buf=gp.last_buf,
    )
    for name, other in (
        ("qo_indptr_buf", None),
        ("paged_kv_indices_buf", gp.indices_buf.to(torch.int64)),
        ("qo_indptr_buf", gp.qo_buf.cpu()),
    ):
        with pytest.raises(ValueError):
            flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                ws,
                "NHD",
                use_cuda_graph=True,
                batch_invariant=True,
                **dict(bufs, **{name: other}),
            )


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_cuda_graph_decode_loop_token_by_token(D):
    """A decode loop on one captured graph: every step grows every request by one key, replans (``plan()`` and
    ``fast_decode_plan`` in turn) and replays -- 620 steps, across the 128-key tile and the 512-key chunk boundaries one
    token at a time -- and every step's output equals an eager wrapper's."""
    pr = Problem([1] * 3, [1000] * 3, 32, 8, D, 16, seed=31)
    gd = _GraphDecode(pr, 1)
    start = [1, 60, 300]
    gd.check(start)
    eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    cache = pr.cache("NHD")
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    for step in range(1, 621):
        kv_lens = [L + step for L in start]
        gd.plan(kv_lens, "fast" if step % 2 else "plan")
        gd.out.fill_(3.0)
        gd.graph.replay()
        eager.plan(*_prefix_tables(pr, kv_lens), 32, 8, D, 16, **kw)
        ref = eager.run(gd.q, cache)
        assert torch.equal(bits(gd.out), bits(ref)), (step, kv_lens)


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_cuda_graph_decode_bucket_churn(D):
    """The slots of a captured batch change hands: a request finishes and a new short one takes its slot, and a batch
    smaller than the bucket is padded with idle slots of one key (the padding of serving engines that give padded slots a
    length of 1). Every step equals an eager wrapper on the same page table."""
    pr = Problem([1] * 6, [900, 300, 2000, 40, 600, 1500], 32, 8, D, 16, seed=32)
    gd = _GraphDecode(pr, 1, batch=4)
    for reqs, kv_lens, how in (
        ([0, 1, 2, 3], [500, 200, 1500, 39], "plan"),
        ([0, 1, 2, 3], [501, 201, 1501, 40], "fast"),
        (
            [0, 1, 2, 4],
            [502, 202, 1502, 1],
            "fast",
        ),  # request 3 finished: request 4 starts in its slot
        ([0, 1, 2, 4], [503, 203, 1503, 2], "partial"),
        (
            [0, 5, 2, 4],
            [504, 7, 1504, 3],
            "fast",
        ),  # request 1 finished: request 5 starts
        (
            [0, 5, 0, 4],
            [505, 8, 1, 4],
            "fast",
        ),  # request 2 finished, nothing waiting: an idle slot of one key
        ([5, 5, 0, 0], [9, 1, 1, 1], "plan"),  # one live request, three idle slots
        ([1, 3, 5, 4], [300, 40, 1500, 600], "fast"),  # a full bucket of other requests
    ):
        gd.check(kv_lens, how, reqs=reqs)


@needs_device
def test_cuda_graph_capture_and_replay_streams():
    """Capture on a stream of the caller's (``torch.cuda.graph`` with its default error mode, with and without an explicit
    stream), plans issued from the default stream, replays from the default stream or from another one: the plan's table
    copies are stream-ordered work of the planning stream, so a replay on another stream follows a ``wait_stream`` of it
    (and the next plan a ``wait_stream`` of the replay's), with no host synchronisation; every step equals the eager
    wrapper."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=33)
    cache = pr.cache("NHD")
    g = torch.Generator(device="cpu").manual_seed(11)
    steps = [
        [int(x) for x in torch.randint(1, 3000, (3,), generator=g)] for _ in range(12)
    ]
    for explicit in (True, False):
        gd = _GraphDecode(pr, 1)
        gd.plan([300, 40, 129])
        own = torch.cuda.Stream()
        own.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(own):
            gd.w.run(gd.q, cache, **gd.run_kw)
            gd.graph = torch.cuda.CUDAGraph()
            if explicit:
                with torch.cuda.graph(gd.graph, stream=own):
                    gd.w.run(gd.q, cache, **gd.run_kw)
            else:
                with torch.cuda.graph(gd.graph):
                    gd.w.run(gd.q, cache, **gd.run_kw)
        torch.cuda.synchronize()
        outs = []
        for i, kv_lens in enumerate(steps):
            default = torch.cuda.current_stream()
            gd.plan(kv_lens, ("fast", "plan")[i % 2])  # on the default stream
            if i % 3 == 2:
                gd.graph.replay()  # on the default stream
                outs.append(gd.out.clone())
            else:
                own.wait_stream(default)
                with torch.cuda.stream(own):
                    gd.graph.replay()
                    outs.append(gd.out.clone())
                default.wait_stream(own)
        torch.cuda.synchronize()
        for kv_lens, out in zip(steps, outs, strict=True):
            _, ref = _eager_decode(pr, gd.q, kv_lens, 1)
            assert torch.equal(bits(out), bits(ref)), (explicit, kv_lens)


@needs_device
def test_cuda_graph_wrappers_share_one_workspace():
    """Several ``use_cuda_graph=True`` wrappers on ONE float workspace, as serving engines build them: a wrapper per batch
    bucket and two wrappers of one bucket, each captured once, then replanned and replayed in an interleaved order. The
    workspace holds only the partials of the launch that is running, so every replay equals the eager wrapper."""
    dev = torch.device("cuda")
    ws = workspace(dev)
    wrappers = []
    for i, batch in enumerate((1, 2, 2, 5)):
        pr = Problem([1] * batch, [5000] * batch, 32, 8, 128, 16, seed=40 + i)
        gd = _GraphDecode(pr, 1, ws=ws)
        gd.check([40 + 300 * b for b in range(batch)])
        wrappers.append(gd)
    assert len({gd.w._batch_invariant._fixed.ws.data_ptr() for gd in wrappers}) == 1
    g = torch.Generator(device="cpu").manual_seed(13)
    pending = []
    for step in range(24):
        gd = wrappers[int(torch.randint(0, len(wrappers), (1,), generator=g))]
        batch = len(gd.pr.kv_lens)
        kv_lens = [int(x) for x in torch.randint(1, 5000, (batch,), generator=g)]
        gd.plan(kv_lens, ("fast", "plan", "partial")[step % 3])
        if (
            step % 4 == 3
        ):  # a replan that is never replayed, then another wrapper's turn
            continue
        gd.out.fill_(3.0)
        gd.graph.replay()
        pending.append((gd, kv_lens, gd.out.clone()))
    torch.cuda.synchronize()
    for gd, kv_lens, out in pending:
        _, ref = _eager_decode(gd.pr, gd.q, kv_lens, 1)
        assert torch.equal(bits(out), bits(ref)), kv_lens


@needs_device
def test_cuda_graph_plan_argument_spellings():
    """The spellings serving engines use for a replan: ``data_type`` with or without ``q_data_type`` / ``kv_data_type``, as
    torch dtypes or strings, and ``non_blocking`` True or False, through ``plan()`` and ``fast_decode_plan``."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=34)
    gd = _GraphDecode(pr, 1)
    gd.check([300, 40, 129])
    none = dict(q_data_type=None, kv_data_type=None)
    for i, spelling in enumerate(
        (
            dict(none, data_type=torch.bfloat16),
            dict(none, data_type="bfloat16"),
            dict(
                data_type=torch.bfloat16, q_data_type=torch.bfloat16, kv_data_type=None
            ),
            dict(data_type="bfloat16", q_data_type="bfloat16", kv_data_type=None),
            dict(q_data_type="bfloat16", kv_data_type="bfloat16"),
        )
    ):
        for how in ("plan", "fast", "partial"):
            for non_blocking in (True, False):
                gd.check(
                    [3000 - 37 * i, 1500 + i, 700],
                    how,
                    non_blocking=non_blocking,
                    **spelling,
                )
    for how in ("plan", "fast"):
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            gd.plan([300, 40, 129], how, **dict(none, data_type=torch.float16))


@needs_device
def test_cuda_graph_sinks_declaration_and_neutral_arguments():
    """``use_cuda_graph=True`` with the plan-time sinks declaration and the neutral serving arguments: the first
    ``has_sinks`` given is the wrapper's (a fast replan, which has no such argument, keeps it; another value raises; a run
    that departs from it raises), a declaration after a first ``run()`` must agree with that run, unit scales are accepted
    at ``run()``, and ``_logits_soft_cap`` reads 0.0 after ``plan()`` and after ``fast_decode_plan``."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=35)
    cache = pr.cache("NHD")
    sinks = sink_logits(pr, seed=7)
    with_sinks = dict(run_kw=dict(sinks=sinks))
    gd = _GraphDecode(pr, 1, sinks=sinks)
    gd.check([300, 40, 129], has_sinks=True, **with_sinks)
    assert gd.w._logits_soft_cap == 0.0
    for how in ("fast", "partial", "plan"):
        gd.check([3000, 1500, 700], how, **with_sinks)
        assert gd.w._batch_invariant._planned.has_sinks is True
        assert gd.w._logits_soft_cap == 0.0
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        gd.plan([300, 40, 129], has_sinks=False)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        gd.w.run(gd.q, cache)
    gd.check([513, 2049, 64], "fast", **with_sinks)
    plain = _GraphDecode(pr, 1)
    plain.check([300, 40, 129], has_sinks=False)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        plain.w.run(plain.q, cache, sinks=sinks)
    late = _GraphDecode(pr, 1)
    late.check([300, 40, 129])
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        late.plan([300, 40, 129], has_sinks=True)
    late.check([3000, 1500, 700], has_sinks=False)
    unit = _GraphDecode(pr, 1)
    unit.run_kw.update(q_scale=1.0, k_scale=1.0, v_scale=1.0)
    unit.check([300, 40, 129])
    unit.check([3000, 1500, 700], "fast")
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        unit.w.run(unit.q, cache, k_scale=0.5)


@needs_device
@pytest.mark.parametrize("q_len", [1, 3])
@pytest.mark.parametrize("with_sinks", [False, True])
@pytest.mark.parametrize("is_causal", [None, False])
def test_eager_decode_requests_without_keys(q_len, with_sinks, is_causal):
    """An eager decode batch with requests without keys (no pages: padded slots): they are skipped, the rows of the
    requests with keys have the bits of the batch of those requests alone, and the skipped rows hold what the class
    gives on the init state: zeros and an LSE of ``-inf``, or with sinks zeros and the LSE of the sink alone. A request
    with some keys but fewer than its query tokens is refused, and a batch without any key gives the fills alone. The
    same under the non-causal class (``is_causal=False`` with several query tokens), where a request needs one key only."""
    pr = Problem([1] * 4, [3000] * 4, 32, 8, 128, 16, seed=38)
    cache = pr.cache("NHD")
    g = torch.Generator(device="cpu").manual_seed(5)
    q = (torch.randn(4 * q_len, pr.Hq, pr.D, generator=g) * 1.5).to(torch.bfloat16)
    q = q.to(pr.device)
    sinks = sink_logits(pr, seed=9) if with_sinks else None
    run_kw = dict(return_lse=True, **(dict(sinks=sinks) if with_sinks else {}))
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    opts = dict(
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        q_len_per_req=q_len,
        is_causal=is_causal,
    )
    causal = is_causal is None or q_len == 1
    for kv_lens in ([300, 0, 129, 2049], [0, 700, 0, 0], [0, 0, 0, 0]):
        w.plan(*_prefix_tables(pr, kv_lens), pr.Hq, pr.Hkv, pr.D, pr.page, **opts)
        assert (w._batch_invariant._planned.null_rows is not None) == (0 in kv_lens)
        out, lse = w.run(q, cache, **run_kw)
        rows, ref = _eager_decode(
            pr, q, kv_lens, q_len, run_kw=run_kw, is_causal=is_causal
        )
        assert w._batch_invariant._planned.causal is causal
        null = torch.ones(out.shape[0], dtype=torch.bool, device=out.device)
        null[rows] = False
        if ref is not None:
            assert torch.equal(bits(out[rows]), bits(ref[0])), kv_lens
            assert torch.equal(bits(lse[rows]), bits(ref[1])), kv_lens
        assert not bits(out[null]).any(), kv_lens
        if with_sinks:
            want = _sink_only_lse(sinks).expand_as(lse)[null]
            assert torch.equal(bits(lse[null]), bits(want)), kv_lens
        else:
            assert bool((lse[null] == float("-inf")).all()), kv_lens
    # a plan without such a request records nothing to fill
    w.plan(
        *_prefix_tables(pr, [300, 40, 129, 2049]), pr.Hq, pr.Hkv, pr.D, pr.page, **opts
    )
    assert w._batch_invariant._planned.null_rows is None
    if q_len > 1 and causal:
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="request 1 with"):
            w.plan(
                *_prefix_tables(pr, [300, q_len - 1, 129, 64]),
                pr.Hq,
                pr.Hkv,
                pr.D,
                pr.page,
                **opts,
            )


@needs_device
def test_prefill_empty_row_lse_bases_under_sinks_follow_the_sink_step():
    """The null-row values in both LSE bases against the declared step on the host, and where the sink's base-2 value is
    not finite: NaN for the output and the LSE, as the step gives on a row with keys."""
    from flashinfer.attention.batch_invariant import engine

    dev = torch.device("cuda")
    sinks = torch.tensor([0.5, -3.25, 7.0, -0.0, 1e-30, 250.0], device=dev)
    for base in ("log2", "ln"):
        o, lse = engine.null_row_values(sinks, engine.LSE_MODES[base])
        assert not bits(o).any()
        assert torch.equal(bits(lse), bits(_sink_only_lse(sinks, base)))
    o, lse = engine.null_row_values(
        torch.tensor([float("inf"), float("-inf"), float("nan"), 3e38], device=dev), 1
    )
    assert bool(torch.isnan(o).all()) and bool(torch.isnan(lse).all())
    assert engine.null_row_values(None, 1) == (0.0, float("-inf"))


def test_attention_cuda_graph_wrappers_flag_names_the_paged_wrappers():
    """``flashinfer.batch_invariant.ATTENTION_CUDA_GRAPH_WRAPPERS`` is public and names wrapper classes of ``flashinfer``
    (device-free: nothing is constructed)."""
    assert "ATTENTION_CUDA_GRAPH_WRAPPERS" in bi.__all__
    assert set(bi.ATTENTION_CUDA_GRAPH_WRAPPERS) == {
        "BatchDecodeWithPagedKVCacheWrapper",
        "BatchPrefillWithPagedKVCacheWrapper",
    }
    assert set(bi.ATTENTION_CUDA_GRAPH_WRAPPERS) < set(WRAPPERS)
    assert all(hasattr(flashinfer, name) for name in bi.ATTENTION_CUDA_GRAPH_WRAPPERS)


@needs_device
def test_attention_cuda_graph_wrappers_flag_lists_the_wrappers_that_take_it():
    """The flag names exactly the attention wrappers whose constructor takes ``use_cuda_graph=True`` with
    ``batch_invariant=True``; the others refuse it with the typed error."""
    dev = torch.device("cuda")
    ws = torch.empty(1 << 20, dtype=torch.uint8, device=dev)
    buf = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
    buffers = {
        "BatchDecodeWithPagedKVCacheWrapper": dict(
            paged_kv_indptr_buffer=buf(3),
            paged_kv_indices_buffer=buf(8),
            paged_kv_last_page_len_buffer=buf(2),
        ),
        "BatchPrefillWithPagedKVCacheWrapper": dict(
            qo_indptr_buf=buf(3),
            paged_kv_indptr_buf=buf(3),
            paged_kv_indices_buf=buf(8),
            paged_kv_last_page_len_buf=buf(2),
        ),
        "BatchPrefillWithRaggedKVCacheWrapper": dict(
            qo_indptr_buf=buf(3), kv_indptr_buf=buf(3)
        ),
    }
    assert set(buffers) == set(WRAPPERS)
    for name, kw in buffers.items():
        cls = getattr(flashinfer, name)
        if name in bi.ATTENTION_CUDA_GRAPH_WRAPPERS:
            w = cls(ws, "NHD", use_cuda_graph=True, batch_invariant=True, **kw)
            assert w.is_cuda_graph_enabled and w._batch_invariant.graph
        else:
            with pytest.raises(bi.BatchInvariantUnsupportedError):
                cls(ws, "NHD", use_cuda_graph=True, batch_invariant=True, **kw)


@needs_device
@pytest.mark.parametrize("kind", ["decode", "prefill"])
def test_cuda_graph_wrappers_across_inference_mode(kind):
    """A ``use_cuda_graph=True`` wrapper may be built, planned, captured and replanned on either side of
    ``torch.inference_mode()`` (and under ``torch.no_grad()``): the fixed launch's tables and the page-table buffers are
    written in place at every plan, whichever side created them, and the replays keep the eager bits."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=37)

    def make():
        return _GraphDecode(pr, 1) if kind == "decode" else _GraphPrefill(pr, 400)

    def step(g, i):
        if (
            kind == "decode"
        ):  # the last one leaves a request without keys: its rows are filled ahead of the kernels
            g.check(([300, 40, 129], [3000, 1500, 700], [513, 0, 64])[i])
        else:
            g.check(
                *(
                    ([100, 7, 30], [300, 40, 129]),
                    ([0, 390, 10], [0, 3000, 700]),
                    ([64, 64, 64], [513, 2049, 64]),
                )[i]
            )

    with torch.inference_mode():
        inside = (
            make()
        )  # the wrapper and its page-table buffers are created under inference mode
    # the test's own in-place fills need normal tensors on this side
    inside.q = inside.q.clone()
    inside.out = torch.empty_like(inside.q)
    inside.run_kw["out"] = inside.out
    step(
        inside, 0
    )  # the first plan (the fixed launch's tables) and the capture outside
    step(inside, 1)
    with torch.inference_mode():
        step(inside, 2)
    with torch.no_grad():
        step(inside, 0)
    outside = make()
    with torch.inference_mode():
        step(outside, 0)  # the first plan and the capture inside
        step(outside, 1)
    step(outside, 2)
    with torch.no_grad():
        step(outside, 1)
    step(outside, 0)


@needs_device
def test_cuda_graph_device_scale_tensors():
    """Unit scales as device tensors under ``use_cuda_graph=True``: a tensor resolved by the warm-up ``run()`` is served
    from memory inside the capture and the graph replays after replans; a tensor first seen inside a capture raises the
    typed error instead of reading the device."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=36)
    cache = pr.cache("NHD")
    one = torch.ones((), device=pr.device)
    gd = _GraphDecode(pr, 1)
    gd.run_kw.update(q_scale=one, k_scale=one, v_scale=one)
    gd.check([300, 40, 129])  # warm-up, then capture
    gd.check([3000, 1500, 700], "fast")
    cold = _GraphDecode(pr, 1)
    cold.plan([300, 40, 129])
    cold.w.run(cold.q, cache, out=cold.out)  # a warm-up without the scale
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="capture"):
            cold.w.run(
                cold.q, cache, out=cold.out, k_scale=torch.ones((), device=pr.device)
            )
        cold.w.run(cold.q, cache, out=cold.out, k_scale=one)


# ------------------------------------------------------------------------------------------------------ CUDA graphs x mask mode
def _record_kernel_names(monkeypatch):
    """The names of the kernels the engine asks for from here on (the compiled objects are the real ones)."""
    from flashinfer.attention.batch_invariant import fixup
    from flashinfer.attention.batch_invariant.blocks import compile as row
    from flashinfer.attention.batch_invariant.swaps import compile as swaps

    names = []

    def spy(module, attr):
        real = getattr(module, attr)

        def get(*args, **kw):
            names.append(module.kernel_name(*args, **kw))
            return real(*args, **kw)

        monkeypatch.setattr(module, attr, get)

    spy(row, "get_compiled_attention")
    spy(swaps, "get_compiled_swaps")
    spy(fixup, "get_fixup")
    return names


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("members", ["plain", "lse_sinks"])
def test_cuda_graph_noncausal_decode_replan_equals_eager(D, members, monkeypatch):
    """``use_cuda_graph=True`` on a multi-token decode wrapper of the non-causal class (``is_causal=False``): one capture,
    then replans through ``plan()`` and ``fast_decode_plan`` (which has no ``is_causal`` and keeps the wrapper's mode)
    each followed by a replay, give the bits of an eager non-causal wrapper on the same batch -- with requests without
    keys as null requests, as under the causal class. The launch's kernels are the non-causal ones of a fixed launch, by
    name, and another mask mode after the first plan raises."""
    names = _record_kernel_names(monkeypatch)
    pr = Problem([1] * 4, [3000] * 4, 32, 8, D, 16, seed=41)
    sinks = sink_logits(pr, seed=3) if members == "lse_sinks" else None
    gd = _GraphDecode(pr, 3, lse=sinks is not None, sinks=sinks)
    gd.is_causal = False
    run_kw = dict(LSE, sinks=sinks) if sinks is not None else None
    for kv_lens, how in (
        ([300, 40, 129, 2100], "plan"),
        ([3000, 1500, 700, 5], "fast"),
        (
            [513, 0, 64, 2049],
            "partial",
        ),  # a padded slot: a null request in this class too
        (
            [2, 1, 3000, 0],
            "fast",
        ),  # fewer keys than query tokens: members of the non-causal class
        ([1024, 512, 2600, 77], "plan"),
        ([0, 0, 0, 0], "fast"),
    ):
        gd.check(kv_lens, how, run_kw=run_kw)
        assert gd.w._batch_invariant._planned.causal is False, (kv_lens, how)
        assert gd.w._batch_invariant._causal is False
    fixed = gd.w._batch_invariant._fixed
    assert fixed.causal is False
    member = "_nc_sink_cg" if sinks is not None else "_nc_cg"
    launched = [n for n in names if n.endswith("_cg")]
    assert launched and all(n.endswith(member) for n in launched), names
    assert any(n.startswith("attn_fixup_") for n in launched) is bool(fixed.fixup_cap)
    # the eager wrappers of the comparison ran the non-causal kernels of their own launches
    assert all("_nc" in n for n in names), names
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="causal"):
        gd.w.plan(
            *_prefix_tables(pr, [300, 40, 129, 2100]),
            pr.Hq,
            pr.Hkv,
            D,
            16,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            q_len_per_req=3,
            is_causal=True,
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        gd.plan([300, 40, 129, 2100], window_left=100)  # no window in this class


@needs_device
def test_cuda_graph_decode_modes_differ_and_freeze():
    """The two mask modes of a multi-token decode step are different classes under ``use_cuda_graph=True`` as they are
    eagerly: a causal graph wrapper and a non-causal one give different bits on a batch where rows do not all see the
    whole key range, each the bits of its eager class; a single token per request is the causal class whatever
    ``is_causal`` says, so a one-token graph wrapper takes either value."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=42)
    causal, noncausal = _GraphDecode(pr, 4), _GraphDecode(pr, 4)
    noncausal.is_causal = False
    kv_lens = [700, 2100, 129]
    causal.check(kv_lens)
    noncausal.check(kv_lens)
    assert not torch.equal(bits(causal.out), bits(noncausal.out))
    assert causal.w._batch_invariant._fixed.causal is True
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="causal"):
        causal.plan(kv_lens, is_causal=False)
    one = _GraphDecode(pr, 1)
    one.check([300, 40, 129])
    one.check([3000, 1500, 700], is_causal=False)
    assert one.w._batch_invariant._fixed.causal is True


@needs_device
@pytest.mark.parametrize(
    "D,Hq,Hkv", [(64, 32, 8), (128, 32, 8), (256, 32, 8), (128, 8, 8)]
)
def test_cuda_graph_noncausal_prefill_replan_equals_eager(D, Hq, Hkv, monkeypatch):
    """``use_cuda_graph=True`` on the paged prefill wrapper under ``causal=False``: one capture over capacity-shaped
    ``q`` / ``out``, then plans that change every slot's query and KV lengths (more query tokens than keys, slots without
    rows, long key ranges under few rows) each followed by a replay, give the bits of an eager non-causal wrapper and
    leave the rows beyond untouched. The kernels are the non-causal ones of a fixed launch; a slot with rows and no key
    and another mask mode are refused."""
    names = _record_kernel_names(monkeypatch)
    pr = Problem([1] * 4, [3000] * 4, Hq, Hkv, D, 16, seed=43)
    gp = _GraphPrefill(pr, 700)
    gp.causal = False
    for q_lens, kv_lens in (
        ([300, 200, 150, 50], [300, 1200, 150, 2600]),
        ([5, 0, 130, 0], [3000, 0, 7, 0]),
        ([129, 1, 0, 33], [1, 3000, 77, 545]),
        ([0, 700, 0, 0], [0, 2049, 0, 0]),
        ([0, 0, 0, 0], [0, 40, 0, 0]),
        ([257, 64, 250, 129], [1025, 512, 3000, 513]),
        ([300, 200, 150, 50], [300, 1200, 150, 2600]),
    ):
        plan = gp.check(q_lens, kv_lens)
        fixed = gp.w._batch_invariant._fixed
        assert plan.num_units <= fixed.unit_cap and plan.num_groups <= fixed.group_cap
        assert plan.num_fixup_groups <= fixed.fixup_cap
        assert gp.w._batch_invariant._planned.causal is False
    assert fixed.causal is False and fixed.n_pad == 0
    launched = [n for n in names if n.endswith("_cg")]
    assert launched and all(n.endswith("_nc_cg") for n in launched), names
    assert all("_nc" in n for n in names), names
    with pytest.raises(
        bi.BatchInvariantUnsupportedError, match="request 1 with 7 query tokens"
    ):
        gp.plan([100, 7, 30, 0], [300, 0, 129, 0])
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="causal"):
        gp.plan([100, 7, 30, 0], [300, 40, 129, 0], causal=True)


@needs_device
@pytest.mark.parametrize("lse", [dict(), dict(lse_base="ln", lse_layout="HN")])
def test_cuda_graph_noncausal_prefill_lse_and_sinks(lse):
    """The LSE (both bases and layouts) and sinks of the non-causal class on one captured prefill graph: the eager
    non-causal bits after every replan, sinks read in place."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=44)
    sinks = sink_logits(pr, seed=5)
    gp = _GraphPrefill(pr, 500, lse=lse, sinks=sinks)
    gp.causal = False
    run_kw = dict(return_lse=True, sinks=sinks, **lse)
    for q_lens, kv_lens in (
        ([100, 7, 300], [300, 40, 129]),
        ([0, 390, 10], [0, 3000, 700]),
        ([64, 64, 64], [513, 2049, 1]),
    ):
        gp.check(q_lens, kv_lens, run_kw=run_kw, has_sinks=True)
    sinks.add_(1.5)  # read in place by the next replay
    gp.check([100, 7, 300], [300, 40, 129], run_kw=run_kw)


@needs_device
def test_fast_decode_plan_keeps_the_mask_mode_of_the_last_plan():
    """``fast_decode_plan`` has no ``is_causal``: on an eager batch-invariant wrapper too, a multi-token replan through it
    keeps the mask mode of the wrapper's last ``plan()`` instead of falling back to the causal class, and a one-token
    replan is the causal class."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=45)
    cache = pr.cache("NHD")
    g = torch.Generator(device="cpu").manual_seed(6)
    q = (torch.randn(9, pr.Hq, pr.D, generator=g) * 1.5).to(torch.bfloat16)
    q = q.to(pr.device)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, q_len_per_req=3)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    outs = {}
    for is_causal in (True, False):
        w.plan(
            *_prefix_tables(pr, [300, 40, 129]),
            32,
            8,
            128,
            16,
            is_causal=is_causal,
            **kw,
        )
        assert w._batch_invariant._planned.causal is is_causal
        tables = _prefix_tables(pr, [3000, 1500, 700])
        flashinfer.decode.fast_decode_plan(w, *tables, 32, 8, 128, 16, **kw)
        assert w._batch_invariant._planned.causal is is_causal
        outs[is_causal] = bits(w.run(q, cache)).clone()
        _, ref = _eager_decode(pr, q, [3000, 1500, 700], 3, is_causal=is_causal)
        assert torch.equal(outs[is_causal], bits(ref))
    assert not torch.equal(outs[True], outs[False])
    # one token per request: the causal class, whatever the last plan was
    flashinfer.decode.fast_decode_plan(
        w, *tables, 32, 8, 128, 16, **dict(kw, q_len_per_req=1)
    )
    assert w._batch_invariant._planned.causal is True


@needs_device
@pytest.mark.parametrize("kind", ["decode", "prefill"])
def test_cuda_graph_buffers_over_the_fixed_tables_are_refused(kind):
    """The buffer checks of ``run()`` on a ``use_cuda_graph=True`` wrapper: an LSE buffer, sinks or an output that shares
    bytes with the fixed launch's tables (the counts, the descriptors, the groups, the arrival counters), with the
    page-table buffers or with the float workspace is refused before anything is captured."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=46)
    cache = pr.cache("NHD")
    if kind == "decode":
        g = _GraphDecode(pr, 1)
        g.plan([300, 40, 129])
    else:
        g = _GraphPrefill(pr, 64)
        g.plan([10, 7, 30], [300, 40, 129])
    d = g.w._batch_invariant
    fixed = d._fixed
    rows = g.q.shape[0]
    assert fixed.table.numel() * 4 >= rows * pr.Hq * 4 + pr.Hq * 4

    def f32(t, n):  # n fp32 over the first bytes of an int32 / uint8 tensor
        return t.view(torch.uint8).reshape(-1)[: n * 4].view(torch.float32)

    ws = d.workspace
    assert ws.numel() >= rows * pr.Hq * pr.D * 2
    for lse in (
        f32(fixed.table, rows * pr.Hq),  # the counts and the first descriptors
        f32(fixed.desc, rows * pr.Hq),
        f32(ws, rows * pr.Hq),
    ):
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="lse buffer"):
            g.w.run(g.q, cache, return_lse=True, lse=lse.view(rows, pr.Hq))
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="sinks"):
        g.w.run(g.q, cache, sinks=f32(ws, pr.Hq))
    out_ws = (
        ws.view(torch.uint8).reshape(-1)[: g.q.numel() * 2].view(torch.bfloat16)
    ).view_as(g.q)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="workspace"):
        g.w.run(g.q, cache, out=out_ws)
    # nothing was frozen by the refused runs: the wrapper still captures and replays
    if kind == "decode":
        g.check([300, 40, 129])
    else:
        g.check([10, 7, 30], [300, 40, 129])


# ------------------------------------------------------------------------------------------------------ small pages
def test_split_placement_rule_and_kernel_names():
    """The split placement of the K / V boxes is a function of the page size alone (pages of at most 4 keys of a paged pool,
    never the ragged pool) and part of a kernel's name, so a kernel built for one placement is never loaded for the other."""
    from flashinfer.attention.batch_invariant.blocks import compile as row
    from flashinfer.attention.batch_invariant.blocks.operands import split_pages
    from flashinfer.attention.batch_invariant.swaps import compile as swaps

    assert [p for p in (1, 2, 4, 8, 16, 32, 64, 128) if split_pages(p)] == [1, 2, 4]
    assert not any(split_pages(p, True) for p in (1, 2, 4, 8, 16, 32, 64, 128))
    assert row.kernel_name(128, 2, 1, 4) == "attn_d128_g2_p1_s4_w1_spr"
    assert row.kernel_name(128, 2, 4, 4, fixed=True) == "attn_d128_g2_p4_s4_w1_sp_cg"
    assert row.kernel_name(128, 2, 8, 4) == "attn_d128_g2_p8_s4_w1"
    assert row.kernel_name(128, 2, 128, 4, ragged=True) == "attn_d128_g2_p128_s4_w1_rg"
    assert swaps.kernel_name(128, 2, 1, 8) == "attn_swaps_d128_g2_p1_n8_spr"
    assert (
        swaps.kernel_name(128, 2, 2, 8, fixed=True) == "attn_swaps_d128_g2_p2_n8_spr_cg"
    )
    assert swaps.kernel_name(128, 2, 8, 8) == "attn_swaps_d128_g2_p8_n8"
    assert (
        row.kernel_name(128, 2, 1, 4, mask_mode="non_causal")
        == "attn_d128_g2_p1_s4_w1_spr_nc"
    )
    assert (
        row.kernel_name(128, 2, 4, 4, mask_mode="non_causal", sinks=True, fixed=True)
        == "attn_d128_g2_p4_s4_w1_sp_nc_sink_cg"
    )
    assert (
        swaps.kernel_name(128, 2, 2, 8, mask_mode="non_causal", fixed=True)
        == "attn_swaps_d128_g2_p2_n8_spr_nc_cg"
    )
    # one name per (placement, fixed launch, sinks, mask mode) combination, in both bodies
    flags = (False, True)
    combos = [
        (p, dict(fixed=f, sinks=s, mask_mode=m))
        for p in (1, 4, 8)
        for f in flags
        for s in flags
        for m in ("causal", "non_causal")
    ]
    assert len({row.kernel_name(128, 2, p, 4, **kw) for p, kw in combos}) == 24
    assert len({swaps.kernel_name(128, 2, p, 8, **kw) for p, kw in combos}) == 24


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("page", [1, 2, 4])
def test_small_pages_scattered_prefill_decode_chunked(D, page):
    """Pages of 1, 2 and 4 keys with scattered page indices (a token pool: the page table is a random permutation of a pool with
    junk pages in between), two query heads per KV head: the paged prefill gives the bits of the ragged prefill (whose K / V
    load is one box per half: the split placement delivers the same bytes), in both pool layouts; the decode step of a
    request's last token and a chunked prefill of its last tokens give that prefill's rows; and a request alone, in another
    pool and page order, gives the bits it has in the batch."""
    q_lens = kv_lens = [700, 1300, 257, 129, 31]
    pr = Problem(q_lens, kv_lens, 16, 8, D, page, seed=41)
    full = bits(run_paged_prefill(pr))
    assert torch.equal(full, bits(run_ragged_prefill(pr)))
    assert torch.equal(full, bits(run_paged_prefill(pr, "HND")))
    rows = [
        slice(int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1]))
        for i in range(len(q_lens))
    ]
    kv_rows = [
        slice(int(pr.kv_indptr_rag[i]), int(pr.kv_indptr_rag[i + 1]))
        for i in range(len(q_lens))
    ]
    # decode: every request's last token over all its keys (the Swaps body: two live rows per unit)
    for layout in ("NHD", "HND"):
        dec, last = run_decode(pr, layout)
        assert torch.equal(bits(dec), full[last]), layout
    # chunked prefill: the last tokens of every request over all its keys
    tail = [200, 513, 129, 1, 31]
    ch = Problem(tail, kv_lens, 16, 8, D, page, seed=42)
    ch.q = torch.cat(
        [pr.q[rows[i]][q_lens[i] - tail[i] :] for i in range(len(tail))]
    ).contiguous()
    ch.k_rag, ch.v_rag = pr.k_rag.clone(), pr.v_rag.clone()
    ch = _repack(ch)
    out_ch = bits(run_paged_prefill(ch))
    off = 0
    for i, n in enumerate(tail):
        assert torch.equal(out_ch[off : off + n], full[rows[i]][q_lens[i] - n :]), i
        off += n
    # a request alone, in a fresh pool and page order, and the batch in another order
    for i in (1, 3):
        one = Problem([q_lens[i]], [kv_lens[i]], 16, 8, D, page, seed=43 + i)
        one.q = pr.q[rows[i]].clone()
        one.k_rag, one.v_rag = (
            pr.k_rag[kv_rows[i]].clone(),
            pr.v_rag[kv_rows[i]].clone(),
        )
        one = _repack(one)
        assert torch.equal(bits(run_paged_prefill(one)), full[rows[i]]), i
        dec1, _ = run_decode(one)
        assert torch.equal(bits(dec1), full[rows[i]][-1:]), i
    perm = [4, 2, 0, 3, 1]
    pp = Problem(
        [q_lens[i] for i in perm], [kv_lens[i] for i in perm], 16, 8, D, page, seed=47
    )
    pp.q = torch.cat([pr.q[rows[i]] for i in perm]).contiguous()
    pp.k_rag = torch.cat([pr.k_rag[kv_rows[i]] for i in perm]).contiguous()
    pp.v_rag = torch.cat([pr.v_rag[kv_rows[i]] for i in perm]).contiguous()
    pp = _repack(pp)
    permuted = bits(run_paged_prefill(pp))
    off = 0
    for i in perm:
        assert torch.equal(permuted[off : off + q_lens[i]], full[rows[i]]), i
        off += q_lens[i]


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("page", [1, 2, 4])
@pytest.mark.parametrize("run_len", [3, 40, 100000])
def test_small_pages_runs_of_consecutive_pages(D, page, run_len):
    """Small pages whose indices come in runs of consecutive pool pages (a pool filled in order: short runs, long runs, one run
    per pool): groups of 8 keys on consecutive pages load as one box, the others page by page, and the bits are those of the
    same keys in a scattered pool and of the ragged layout -- prefill in both pool layouts, decode, and the fixed launch under
    ``use_cuda_graph=True``."""
    q_lens = kv_lens = [700, 1300, 257, 129, 31]
    pr = Problem(q_lens, kv_lens, 16, 8, D, page, seed=51, run_len=run_len)
    ref = bits(run_ragged_prefill(pr))
    assert torch.equal(bits(run_paged_prefill(pr)), ref)
    assert torch.equal(bits(run_paged_prefill(pr, "HND")), ref)
    scattered = _repack(pr)  # the same keys behind a random page table
    assert torch.equal(bits(run_paged_prefill(scattered)), ref)
    dec, last = run_decode(pr)
    assert torch.equal(bits(dec), ref[last])
    dec_s, _ = run_decode(scattered)
    assert torch.equal(bits(dec_s), ref[last])
    # the fixed-launch kernels on the same tables
    ws = workspace(pr.device)
    n = len(kv_lens)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "NHD",
        batch_invariant=True,
        use_cuda_graph=True,
        paged_kv_indptr_buffer=torch.zeros(n + 1, dtype=torch.int32, device=pr.device),
        paged_kv_indices_buffer=torch.zeros(
            pr.kv_indices.numel(), dtype=torch.int32, device=pr.device
        ),
        paged_kv_last_page_len_buffer=torch.zeros(
            n, dtype=torch.int32, device=pr.device
        ),
    )
    w.plan(
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    assert torch.equal(bits(w.run(pr.q[last].contiguous(), pr.cache("NHD"))), ref[last])


def _small_page_kernels(names, fixed=False):
    """The attention kernels among ``names`` that load a paged pool (the ragged pool and the fixup have no page boxes), of the
    fixed launch or of the eager one."""
    return [
        n
        for n in names
        if not n.startswith("attn_fixup_")
        and "_rg" not in n
        and n.endswith("_cg") is fixed
    ]


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("page", [1, 2, 4])
@pytest.mark.parametrize("run_len", [0, 40, 100000])
def test_small_pages_noncausal_prefill_decode_invariance(D, page, run_len, monkeypatch):
    """The non-causal class over pages of 1, 2 and 4 keys, two query heads per KV head, with scattered page indices and with
    indices in runs of consecutive pool pages: the paged prefill gives the bits of the ragged prefill in both pool layouts
    and the values of fp32 non-causal attention; the multi-token decode step (``is_causal=False``) of a request's last
    tokens gives that prefill's rows; a request alone and the batch in another order, each in a fresh scattered pool, give
    the bits they have in the batch. The paged kernels are the non-causal ones of the split placement, by name."""
    names = _record_kernel_names(monkeypatch)
    q_lens, kv_lens = [300, 1000, 64, 8, 40], [700, 1300, 257, 129, 17]
    pr = Problem(q_lens, kv_lens, 16, 8, D, page, seed=61, run_len=run_len)
    out = run_paged_prefill(pr, causal=False)
    ref = reference_noncausal(pr)
    assert (out.float() - ref).abs().max().item() < 2e-2 + 1e-2 * ref.abs().max().item()
    full = bits(out)
    assert torch.equal(full, bits(run_ragged_prefill(pr, causal=False)))
    assert torch.equal(full, bits(run_paged_prefill(pr, "HND", causal=False)))
    rows = [
        slice(int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1]))
        for i in range(len(q_lens))
    ]
    kv_rows = [
        slice(int(pr.kv_indptr_rag[i]), int(pr.kv_indptr_rag[i + 1]))
        for i in range(len(q_lens))
    ]
    # multi-token decode: the Swaps body (8 and 16 live rows per unit) and the row body (64 live rows per unit)
    for q_len, layout in ((4, "NHD"), (8, "HND"), (32, "NHD")):
        sel = [i for i, n in enumerate(q_lens) if n >= q_len]
        sub = Problem(
            [q_lens[i] for i in sel], [kv_lens[i] for i in sel], 16, 8, D, page, seed=62
        )
        sub.q = torch.cat([pr.q[rows[i]] for i in sel]).contiguous()
        sub.k_rag = torch.cat([pr.k_rag[kv_rows[i]] for i in sel]).contiguous()
        sub.v_rag = torch.cat([pr.v_rag[kv_rows[i]] for i in sel]).contiguous()
        sub = _repack(sub, run_len)
        dec, _ = run_decode_noncausal(sub, q_len, layout)
        want = torch.cat([full[rows[i]][q_lens[i] - q_len :] for i in sel])
        assert torch.equal(bits(dec), want), (q_len, layout)
    # a request alone, in a fresh pool and page order, and the batch in another order
    for i in (1, 4):
        one = Problem([q_lens[i]], [kv_lens[i]], 16, 8, D, page, seed=63 + i)
        one.q = pr.q[rows[i]].clone()
        one.k_rag, one.v_rag = (
            pr.k_rag[kv_rows[i]].clone(),
            pr.v_rag[kv_rows[i]].clone(),
        )
        one = _repack(one)
        assert torch.equal(bits(run_paged_prefill(one, causal=False)), full[rows[i]]), i
        dec1, _ = run_decode_noncausal(one, 8)
        assert torch.equal(bits(dec1), full[rows[i]][-8:]), i
    perm = [4, 2, 0, 3, 1]
    pp = Problem(
        [q_lens[i] for i in perm], [kv_lens[i] for i in perm], 16, 8, D, page, seed=67
    )
    pp.q = torch.cat([pr.q[rows[i]] for i in perm]).contiguous()
    pp.k_rag = torch.cat([pr.k_rag[kv_rows[i]] for i in perm]).contiguous()
    pp.v_rag = torch.cat([pr.v_rag[kv_rows[i]] for i in perm]).contiguous()
    pp = _repack(pp)
    permuted = bits(run_paged_prefill(pp, causal=False))
    off = 0
    for i in perm:
        assert torch.equal(permuted[off : off + q_lens[i]], full[rows[i]]), i
        off += q_lens[i]
    paged = _small_page_kernels(names)
    # the row body's split placement, or the gather body where the units are the Swaps path's
    placement = "_spr_" if page <= 2 else "_sp_"
    assert all(f"_p{page}_" in n and (placement in n or "_ga_" in n) for n in paged), (
        names
    )
    assert {n.split("_")[1] for n in paged} == {"swaps", f"d{D}"}, names
    assert all("_nc" in n for n in names), names


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
@pytest.mark.parametrize("page", [1, 2, 4])
@pytest.mark.parametrize("run_len", [0, 40])
def test_small_pages_noncausal_cuda_graph_replan_equals_eager(
    D, page, run_len, monkeypatch
):
    """The non-causal class under ``use_cuda_graph=True`` over pages of 1, 2 and 4 keys (scattered indices, and runs of
    consecutive pool pages), two query heads per KV head: a multi-token decode wrapper (the Swaps body) and a paged prefill
    wrapper (the row body), each captured once, give the bits of an eager non-causal wrapper after every replan -- through
    ``plan``, ``fast_decode_plan`` and the ``begin_forward`` partial, with requests without keys and slots without rows.
    The fixed launches run the non-causal kernels of the split placement, by name."""
    names = _record_kernel_names(monkeypatch)
    pr = Problem([1] * 4, [3000] * 4, 16, 8, D, page, seed=81, run_len=run_len)
    gd = _GraphDecode(pr, 4)
    gd.is_causal = False
    for kv_lens, how in (
        ([300, 40, 129, 2100], "plan"),
        ([3000, 1500, 700, 5], "fast"),
        ([513, 0, 64, 2049], "partial"),
        ([2, 1, 3000, 0], "fast"),
        ([1024, 512, 2600, 77], "plan"),
    ):
        gd.check(kv_lens, how)
        assert gd.w._batch_invariant._planned.causal is False, (kv_lens, how)
    assert gd.w._batch_invariant._fixed.n_pad
    gp = _GraphPrefill(pr, 700)
    gp.causal = False
    for q_lens, kv_lens in (
        ([300, 200, 150, 50], [300, 1200, 150, 2600]),
        ([5, 0, 130, 0], [3000, 0, 7, 0]),
        ([129, 1, 0, 33], [1, 3000, 77, 545]),
        ([0, 700, 0, 0], [0, 2049, 0, 0]),
        ([257, 64, 250, 129], [1025, 512, 3000, 513]),
    ):
        gp.check(q_lens, kv_lens)
        assert gp.w._batch_invariant._planned.causal is False, (q_lens, kv_lens)
    assert gp.w._batch_invariant._fixed.n_pad == 0
    placement = "_spr_" if page <= 2 else "_sp_"
    launched = _small_page_kernels(names, fixed=True)
    assert {n.split("_")[1] for n in launched} == {"swaps", f"d{D}"}, names
    assert all(
        (placement in n or "_ga_" in n) and n.endswith("_nc_cg") for n in launched
    ), names
    assert all("_nc" in n for n in names), names


@needs_device
@pytest.mark.parametrize("D", [128, 256])
def test_cuda_graph_fixup_capacity_with_slots_without_keys(D):
    """The fixup capacity of a decode launch bounds the groups of any plan that fits the unit capacity, not only of plans
    with every slot live: with two of three slots without keys, the one live request's units all split into fixup groups
    within a unit capacity that the full batch's fused units alone would exhaust."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine

    pr = Problem([1, 1, 1], [3000, 3000, 3000], 32, 8, D, 16, seed=51)
    dev = pr.device
    k, v = pr.cache("NHD")
    q = pr.q[:3].contiguous()
    cfg = replace(engine.default_config(D=D), split_policy="split", merge="fixup")
    fixed = engine.FixedLaunch(
        3, 1, 32, 8, D, 16, cfg, workspace(dev), dev, unit_cap=24, mask_mode="causal"
    )
    assert fixed.unit_cap == 24 and fixed.fixup_cap >= 8
    qo = torch.arange(4, dtype=torch.int32)
    indptr, idx, last = _prefix_tables(pr, [1025, 0, 0])
    planned = engine.plan_attention(
        qo, indptr, last, 32, 8, D, 16, config=cfg, fixed=fixed
    )
    plan = planned.plan
    assert plan.num_units == 24 and plan.num_fixup_groups == 8
    out = torch.full_like(q, 3.0)
    engine.run_attention(planned, q, k, v, indptr, idx, 1.0 / math.sqrt(D), out=out)
    torch.cuda.synchronize()
    ref = engine.attention_paged(
        q[:1], k, v, qo[:2].to(dev), indptr[:2], idx, last[:1], config=cfg
    )
    assert torch.equal(bits(out[:1]), bits(ref)) and not bits(out[1:]).any()


@needs_device
def test_cuda_graph_prefill_first_plan_without_rows():
    """A prefill wrapper without ``max_total_num_rows`` takes its row capacity from its first plan: a first plan without
    any query row gives a launch of no capacity (no fixup either), and a later plan with rows is refused as beyond it."""
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=52)
    gp = _GraphPrefill(pr, 400, declare=False)
    gp.plan([0, 0, 0], [0, 0, 0])
    fixed = gp.w._batch_invariant._fixed
    assert (fixed.max_rows, fixed.rows_max, fixed.fixup_cap, fixed.fixup_grid_y) == (
        0,
        0,
        0,
        0,
    )
    gp.plan([0, 0, 0], [300, 0, 40])
    with pytest.raises(ValueError):
        gp.plan([1, 0, 0], [300, 0, 40])


@needs_device
@pytest.mark.parametrize("with_sinks", [False, True])
def test_decode_request_whose_pages_hold_no_key(with_sinks):
    """A decode request with a page and a last-page length of zero has no key, like one without pages: it is a null
    request in an eager run (its rows are filled, not left as they were) and under ``use_cuda_graph=True``, with the
    same rows either way."""
    pr = Problem([1] * 4, [3000] * 4, 32, 8, 128, 16, seed=53)
    cache = pr.cache("NHD")
    sinks = sink_logits(pr, seed=4) if with_sinks else None
    run_kw = dict(return_lse=True, **(dict(sinks=sinks) if with_sinks else {}))
    indptr, idx, last = _prefix_tables(pr, [300, 16, 129, 64])
    last[1] = 0  # one page, none of its keys
    kv_lens = [300, 0, 129, 64]
    g = torch.Generator(device="cpu").manual_seed(8)
    q = (torch.randn(4, pr.Hq, pr.D, generator=g) * 1.5).to(torch.bfloat16)
    q = q.to(pr.device)
    opts = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(indptr, idx, last, pr.Hq, pr.Hkv, pr.D, pr.page, **opts)
    assert w._batch_invariant._planned.null_rows.tolist() == [1]
    out = torch.full_like(q, 3.0)
    lse = torch.full((4, pr.Hq), 3.0, device=pr.device)
    w.run(q, cache, out=out, lse=lse, **run_kw)
    rows, ref = _eager_decode(pr, q, kv_lens, 1, run_kw=run_kw)
    assert torch.equal(bits(out[rows]), bits(ref[0]))
    assert torch.equal(bits(lse[rows]), bits(ref[1]))
    assert not bits(out[1]).any()
    if with_sinks:
        assert torch.equal(bits(lse[1]), bits(_sink_only_lse(sinks)))
    else:
        assert bool((lse[1] == float("-inf")).all())
    gd = _GraphDecode(pr, 1, lse=True, sinks=sinks)
    gd.q = q
    gd.w.plan(indptr, idx, last, pr.Hq, pr.Hkv, pr.D, pr.page, **opts)
    g_out, g_lse = gd.replay()
    assert torch.equal(g_out, bits(out)) and torch.equal(g_lse, bits(lse))


def test_array_planner_keeps_its_own_query_lengths():
    """The array planner's shortcut for a batch of the previous plan's shape compares query lengths too: a caller that
    reuses its length array for the next batch gets that batch's tables, not the previous plan's with new KV lengths."""
    import numpy as np

    from flashinfer.attention.batch_invariant import plan as P

    q_lens = np.array([1, 2], dtype=np.int64)
    kv_lens = np.array([128, 128], dtype=np.int64)
    first = P.build_array_plan(q_lens, kv_lens, 8, 8, 128, mask_mode="non_causal")
    q_lens[:] = [2, 1]
    again = P.build_array_plan(
        q_lens, kv_lens, 8, 8, 128, mask_mode="non_causal", previous=first
    )
    fresh = P.build_array_plan(
        np.array([2, 1]), kv_lens, 8, 8, 128, mask_mode="non_causal"
    )
    assert again.desc == fresh.desc and again.desc != first.desc
    assert [d[P.F_QBASE] for d in again.desc[-8:]] == [2] * 8


@needs_device
@pytest.mark.parametrize("kind", ["decode", "prefill"])
def test_cuda_graph_failed_first_plan_leaves_the_wrapper_unplanned(kind, monkeypatch):
    """A first plan of a ``use_cuda_graph=True`` wrapper that fails inside the planner leaves nothing behind: no fixed
    launch and no row capacity, so the next plan is the wrapper's first, with its own options and rows."""
    from flashinfer.attention.batch_invariant import engine

    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=54)
    g = (
        _GraphDecode(pr, 1)
        if kind == "decode"
        else _GraphPrefill(pr, 400, declare=False)
    )
    real = engine.plan_attention

    def failing(*args, **kw):
        raise RuntimeError("planner failure")

    monkeypatch.setattr(engine, "plan_attention", failing)
    with pytest.raises(RuntimeError, match="planner failure"):
        if kind == "decode":
            g.plan([300, 40, 129])
        else:
            g.plan([10, 7, 30], [300, 40, 129])
    d = g.w._batch_invariant
    assert d._fixed is None and d._frozen_plan is None and d._planned is None
    assert kind == "decode" or d._max_rows is None
    monkeypatch.setattr(engine, "plan_attention", real)
    if kind == "decode":
        g.check([3000, 1500, 700])
    else:
        g.check([100, 200, 90], [300, 3000, 129])  # more rows than the failed plan had


# ------------------------------------------------------------------------------------------------------ custom masks
# The explicit-key-set class behind ``custom_mask`` / ``packed_custom_mask`` on the two prefill wrappers.
def _random_masks(pr: Problem, seed=0, density=0.5):
    """One boolean ``(q_len, kv_len)`` mask per request (CPU), with the structures the class must get right: rows without a
    visible key, a tile and a chunk without one inside the range, and rows whose only key sits on a tile or chunk boundary
    (written after the bulk edits, so that each keeps exactly its one key)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    masks = []
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        m = torch.rand(ql, kl, generator=g) < density
        if kl > 300:
            m[: ql // 2, 128:256] = (
                False  # tile 1 absent for the first half of the rows
            )
        if kl > 1100:
            m[ql // 3 :, 512:1024] = False  # chunk 1 absent for the later rows
        if ql > 140:
            m[130:140] = True  # rows of the second Q tile that see every key
        if ql >= 8:
            m[1] = False  # no visible key
            m[2] = False
            m[2, kl - 1] = True  # the last key alone
            m[3] = False
            m[3, 0] = True  # the first key alone
            for i, k in ((4, 127), (5, 128), (6, 511), (7, 512)):
                m[i] = False
                m[i, min(k, kl - 1)] = True
            assert m[1].sum() == 0 and all(m[i].sum() == 1 for i in range(2, 8))
        masks.append(m)
    return masks


def _flat(masks, device):
    return torch.cat([m.reshape(-1) for m in masks]).to(device)


def _packed(masks, device):
    """Every request's bits from a byte boundary, little-endian: the layout of ``segment_packbits(..., bitorder="little")``."""
    import numpy as np

    return torch.cat(
        [
            torch.from_numpy(np.packbits(m.reshape(-1).numpy(), bitorder="little"))
            for m in masks
        ]
    ).to(device)


def run_masked(
    pr: Problem,
    masks,
    kind="paged",
    layout="NHD",
    window_left=-1,
    packed=False,
    causal=False,
    ws=None,
    run_kw=None,
    plan_kw=None,
):
    run_kw = run_kw or {}
    kw = dict(
        causal=causal,
        window_left=window_left,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        **(plan_kw or {}),
    )
    if packed:
        kw["packed_custom_mask"] = _packed(masks, pr.device)
    else:
        kw["custom_mask"] = _flat(masks, pr.device)
    ws = ws if ws is not None else workspace(pr.device)
    if kind == "paged":
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            ws, layout, batch_invariant=True
        )
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices,
            pr.kv_last,
            pr.Hq,
            pr.Hkv,
            pr.D,
            pr.page,
            **kw,
        )
        return w.run(pr.q, pr.cache(layout), **run_kw)
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        ws, layout, batch_invariant=True
    )
    w.plan(pr.qo_indptr, pr.kv_indptr_rag, pr.Hq, pr.Hkv, pr.D, **kw)
    k, v = pr.ragged(layout)
    return w.run(pr.q, k, v, **run_kw)


def _apply_window(masks, pr: Problem, window_left):
    """The regular kernels' AND of the window: token ``i`` keeps key ``k`` when ``k >= kv_len - q_len + i - window_left``."""
    out = []
    for m, ql, kl in zip(masks, pr.q_lens, pr.kv_lens, strict=True):
        pos = (kl - ql) + torch.arange(ql)[:, None]
        out.append(m & (torch.arange(kl)[None, :] >= pos - window_left))
    return out


def masked_reference(pr: Problem, masks):
    """fp32 attention over each row's visible keys (zeros for a row without one): the accuracy yardstick."""
    outs = []
    tok_q = tok_kv = 0
    g = pr.Hq // pr.Hkv
    for (ql, kl), m in zip(zip(pr.q_lens, pr.kv_lens, strict=True), masks, strict=True):
        q = pr.q[tok_q : tok_q + ql].float()
        k = pr.k_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        v = pr.v_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(pr.D)
        m = m.to(pr.device)
        s = s.masked_fill(~m[None], float("-inf"))
        p = torch.softmax(s, dim=-1)
        p = torch.where(m.any(-1)[None, :, None], p, torch.zeros_like(p))
        outs.append(torch.einsum("hqk,khd->qhd", p, v))
        tok_q += ql
        tok_kv += kl
    return torch.cat(outs)


def _causal_masks(pr: Problem):
    out = []
    for ql, kl in zip(pr.q_lens, pr.kv_lens, strict=True):
        pos = (kl - ql) + torch.arange(ql)[:, None]
        out.append(torch.arange(kl)[None, :] <= pos)
    return out


def test_mask_fingerprint_names_one_class_for_every_mask():
    """The explicit-key-set class has its own receipt per head dim (the mask is data: no mask value enters it), on the two
    prefill wrappers only; the causal receipts are unchanged. The mask replaces the position-derived keys, so the receipt
    neither requires nor reads ``causal`` with ``custom_mask=True`` (as ``plan()`` does not read it with a mask); without a
    mask the mode stays a required dimension."""
    from flashinfer.attention.batch_invariant import spec

    for D, pinned in spec.FINGERPRINTS.items():
        assert bi.fingerprint(WRAPPERS[1], head_dim=D, causal=True) == pinned
        fp = bi.fingerprint(WRAPPERS[1], head_dim=D, custom_mask=True)
        assert fp.startswith(f"attn-bf16-d{D}-mask-") and fp != pinned
        assert fp == spec.MASK_FINGERPRINTS[D] == spec.mask_fingerprint(D)
        for op in WRAPPERS[1:]:
            for causal in (None, True, False):
                assert (
                    bi.fingerprint(op, head_dim=D, causal=causal, custom_mask=True)
                    == fp
                )
            assert (
                bi.fingerprint(op, head_dim=D, causal=True, custom_mask=False) == pinned
            )
            assert bi.fingerprint(
                op, head_dim=D, causal=False, custom_mask=False
            ) == bi.fingerprint(op, head_dim=D, causal=False)
            with pytest.raises(TypeError, match="causal"):
                bi.fingerprint(op, head_dim=D, custom_mask=False)
    assert len({spec.mask_fingerprint(D) for D in spec.HEAD_DIMS}) == 3
    with pytest.raises(TypeError):
        bi.fingerprint(WRAPPERS[0], head_dim=128, custom_mask=True)  # decode: no mask


def test_mask_term_is_a_function_of_the_row_key_set():
    """The term of a row of the explicit-key-set class: a key outside the set is an absent leaf, a tile or chunk without a
    visible key is dropped, a row without one is ``cvt(+0)``; a key set equal to a causal range gives the causal row's term
    (the same object), with and without a window, whatever the request's key count beyond the range."""
    from flashinfer.attention.batch_invariant.spec import AttentionSpec, RowSpec
    from flashinfer.batch_invariant.fp_interface.term import sexpr

    S = AttentionSpec(64, T=16, C=32)
    for p, win in ((40, -1), (40, 20), (7, -1), (100, 0), (33, 5)):
        causal = RowSpec(p=p, window_left=win, row=2)
        keys = frozenset(k for k in range(p + 1) if causal.visible(k))
        for kv_len in (p + 1, p + 50):
            assert S.output(RowSpec(p=0, row=2, kv_len=kv_len, keys=keys), 1) is (
                S.output(causal, 1)
            ), (p, win, kv_len)
    empty = S.output(RowSpec(p=0, kv_len=70, keys=frozenset()), 0)
    assert sexpr(empty) == "(cvt bf16 (const 0.0))"
    # the term reads the row's own key set: other rows are other RowSpecs and never enter it; a different set, a different term
    a = S.output(RowSpec(p=0, kv_len=70, keys=frozenset({3, 17, 40, 69})), 0)
    b = S.output(RowSpec(p=0, kv_len=70, keys=frozenset({3, 17, 41, 69})), 0)
    assert a is not b and a is S.output(
        RowSpec(p=5, window_left=9, kv_len=70, keys=frozenset({3, 17, 40, 69})), 0
    )
    # a key set confined to chunk 1 drops chunk 0: the term's key leaves are exactly the two visible keys, and it is the
    # term of the same set over a shorter request and of the same keys seen through a longer one -- no absent key, tile or
    # chunk enters it
    import re

    only1 = S.output(RowSpec(p=0, kv_len=70, keys=frozenset({33, 47})), 0)
    assert {int(k) for k in re.findall(r"\(b \d+ (\d+)\)", sexpr(only1))} == {33, 47}
    assert only1 is S.output(RowSpec(p=0, kv_len=48, keys=frozenset({33, 47})), 0)
    assert only1 is S.output(RowSpec(p=0, kv_len=700, keys=frozenset({33, 47})), 0)
    with_chunk0 = S.output(RowSpec(p=0, kv_len=70, keys=frozenset({1, 33, 47})), 0)
    assert {int(k) for k in re.findall(r"\(b \d+ (\d+)\)", sexpr(with_chunk0))} == {
        1,
        33,
        47,
    }
    assert sexpr(with_chunk0) != sexpr(only1)


def test_mask_key_set_words():
    """``pack_key_sets``: bit ``k % 32`` of word ``k // 32`` of a row is the row's mask bit of key ``k`` (zero past ``kv_len``), the
    packed input gives the same words, the window is ANDed in, and a row's words depend on that row's mask bits alone."""
    from flashinfer.attention.batch_invariant import engine

    g = torch.Generator().manual_seed(0)
    q_lens, kv_lens = [3, 0, 5, 2], [200, 7, 130, 1]
    masks = [
        torch.rand(ql, kl, generator=g) < 0.5
        for ql, kl in zip(q_lens, kv_lens, strict=True)
    ]

    def rows(ks):
        out = []
        for b, (ql, kl) in enumerate(zip(q_lens, kv_lens, strict=True)):
            W = -(-kl // 128) * 4
            w = ks.words[ks.row_start[b] * 16 :][: ql * W].view(ql, W)
            bits_ = (w[:, :, None] >> torch.arange(32)) & 1
            out.append(bits_.reshape(ql, W * 32).bool())
        return out

    ks = engine.pack_key_sets(q_lens, kv_lens, _flat(masks, "cpu"))
    assert ks.words.dtype == torch.int32 and ks.words.numel() == 16 * ks.rows
    for m, r, kl in zip(masks, rows(ks), kv_lens, strict=True):
        assert torch.equal(r[:, :kl], m) and not r[:, kl:].any()
    kp = engine.pack_key_sets(q_lens, kv_lens, None, _packed(masks, "cpu"))
    assert torch.equal(kp.words, ks.words) and kp.row_start == ks.row_start
    # both given: the packed mask wins, as in the regular wrappers
    other = _flat([~m for m in masks], "cpu")
    assert torch.equal(
        engine.pack_key_sets(q_lens, kv_lens, other, _packed(masks, "cpu")).words,
        ks.words,
    )

    class _P:  # the lengths ``_apply_window`` reads
        pass

    pr = _P()
    pr.q_lens, pr.kv_lens = q_lens, kv_lens
    kw = engine.pack_key_sets(q_lens, kv_lens, _flat(masks, "cpu"), window_left=40)
    for m, r, kl in zip(_apply_window(masks, pr, 40), rows(kw), kv_lens, strict=True):
        assert torch.equal(r[:, :kl], m)
    # row locality: flipping every bit of one row leaves every other row's words unchanged
    flipped = [m.clone() for m in masks]
    flipped[2][3] = ~flipped[2][3]
    kf = engine.pack_key_sets(q_lens, kv_lens, _flat(flipped, "cpu"))
    for b, (ra, rb) in enumerate(zip(rows(ks), rows(kf), strict=True)):
        diff = (ra != rb).any(-1)
        assert diff.tolist() == [b == 2 and i == 3 for i in range(q_lens[b])]
    with pytest.raises(ValueError):
        engine.pack_key_sets(q_lens, kv_lens, _flat(masks, "cpu")[:-1])
    with pytest.raises(ValueError):
        engine.pack_key_sets(q_lens, kv_lens, None, _packed(masks, "cpu")[:-1])


def test_mask_planner_geometry():
    """The explicit-key-set plan: a row block walks the tiles between its rows' first and last visible key (the request's whole
    key range without the summary), one tile when none of its rows has a key; more query tokens than keys are allowed; the
    window is not read (it is folded into the sets)."""
    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant import plan as P

    def ranges(p):
        return sorted(
            {
                (
                    d[P.F_QTOK0],
                    d[P.F_TILE_LO],
                    d[P.F_TILE_HI],
                    d[P.F_CHUNK_LO],
                    d[P.F_CHUNK_HI],
                )
                for d in p.desc
            }
        )

    kw = dict(split_policy="fused", mask_mode="key_set")
    p = P.build_plan([0, 300], [0, 1500], [1], 32, 8, 128, 1, **kw)
    assert ranges(p) == [
        (t, 0, 12, 0, 3) for t in (0, 32, 64, 96, 128, 160, 192, 224, 256, 288)
    ]
    p = P.build_plan([0, 300], [0, 100], [1], 32, 8, 128, 1, **kw)
    assert {r[1:] for r in ranges(p)} == {(0, 1, 0, 1)}
    p = P.build_plan([0, 8], [0, 1500], [1], 32, 8, 128, 1, 200, **kw)
    assert ranges(p) == [(0, 0, 12, 0, 3)]  # the window is not read
    with pytest.raises(AssertionError):
        P.build_plan([0, 4], [0, 0], [0], 32, 8, 128, 1, mask_mode="key_set")
    # the summary of the key sets: 70 tokens over 1500 keys (12 tiles), three row blocks of 32 tokens
    m = torch.zeros(70, 1500, dtype=torch.bool)
    m[0, 700] = True  # block 0: tiles 5 .. 9
    m[31, 1200] = True
    m[40, 3] = True  # block 1: tile 0 alone (the other rows have no key)
    ks = engine.pack_key_sets([70], [1500], m.reshape(-1))
    assert ks.tile_first[0] == 5 and ks.tile_last[0] == 5
    assert ks.tile_first[31] == ks.tile_last[31] == 9
    assert ks.tile_first[1] > ks.tile_last[1]  # no visible key
    p = P.build_plan(
        [0, 70],
        [0, 1500],
        [1],
        32,
        8,
        128,
        1,
        key_tiles=(ks.tile_first, ks.tile_last),
        **kw,
    )
    assert ranges(p) == [(0, 5, 10, 1, 3), (32, 0, 1, 0, 1), (64, 0, 1, 0, 1)]
    # a window folded into the sets trims the leading tiles through the summary
    ones = torch.ones(8 * 1500, dtype=torch.bool)
    kw_ = engine.pack_key_sets([8], [1500], ones, window_left=200)
    p = P.build_plan(
        [0, 8],
        [0, 1500],
        [1],
        32,
        8,
        128,
        1,
        key_tiles=(kw_.tile_first, kw_.tile_last),
        **kw,
    )
    assert ranges(p) == [
        (0, 10, 12, 2, 3)
    ]  # the first token sits at 1492: key 1292 on, tile 10
    # a plan takes the lengths its key sets were packed for
    qo, kv, last = (
        torch.tensor(x, dtype=torch.int32) for x in ([0, 8], [0, 1500], [1])
    )
    with pytest.raises(ValueError):
        engine.plan_attention(
            qo, kv + kv, last, 32, 8, 128, 1, -1, ragged=True, key_sets=kw_
        )


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_mask_matches_reference_and_paged_equals_ragged(D):
    """Random masks with rows, tiles and chunks without a visible key, over requests with fewer and with more query tokens
    than keys: the fp32 reference within tolerance, zeros for the rows without a key, the paged and the ragged wrappers and
    both KV layouts the same bits, the packed input the same bits as the unpacked one."""
    pr = Problem([300, 5, 130, 40], [1500, 700, 100, 2500], 32, 8, D, 16, seed=21)
    masks = _random_masks(pr, seed=1)
    out = run_masked(pr, masks)
    ref = masked_reference(pr, masks)
    err = (out.float() - ref).abs().max().item()
    assert err < 2e-2 + 1e-2 * ref.abs().max().item(), err
    off = 0
    for m, ql in zip(masks, pr.q_lens, strict=True):
        empty = ~m.any(-1)
        if empty.any():
            rows = out[off : off + ql][empty.to(pr.device)]
            assert (bits(rows) == 0).all()  # +0, never NaN
        off += ql
    assert not torch.isnan(out.float()).any()
    ref_bits = bits(out)
    assert torch.equal(bits(run_masked(pr, masks, "ragged")), ref_bits)
    assert torch.equal(bits(run_masked(pr, masks, "paged", "HND")), ref_bits)
    assert torch.equal(bits(run_masked(pr, masks, "ragged", "HND")), ref_bits)
    assert torch.equal(bits(run_masked(pr, masks, packed=True)), ref_bits)
    assert torch.equal(bits(run_masked(pr, masks, "ragged", packed=True)), ref_bits)
    # the mask replaces the causal mask: ``causal`` is not read with one
    assert torch.equal(bits(run_masked(pr, masks, causal=True)), ref_bits)


@needs_device
@pytest.mark.parametrize("D", [64, 256])
def test_mask_blocks_and_requests_without_a_visible_key(D):
    """Whole Q tiles and a whole request without a visible key (the planner walks one tile for such a block), next to row blocks
    whose keys start late or end early (trimmed tile ranges): ``+0`` rows, the reference elsewhere, paged == ragged, and the
    split kind with both fold placements the same bits."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine

    pr = Problem([200, 40, 100], [1500, 900, 2600], 32, 8, D, 16, seed=32)
    masks = _random_masks(pr, seed=11)
    masks[0][:64] = False  # two Q tiles (32 tokens each) of request 0
    masks[0][64:96, :1100] = False  # a block whose keys start in chunk 2
    masks[0][96:128, 300:] = False  # a block whose keys end in chunk 0
    masks[1][:] = False  # request 1
    masks[2][:, 600:2000] = (
        False  # chunks 2 and 3 hold no key; chunks 1 and 3 hold a few
    )
    out = run_masked(pr, masks)
    ref = masked_reference(pr, masks)
    err = (out.float() - ref).abs().max().item()
    assert err < 2e-2 + 1e-2 * ref.abs().max().item(), err
    assert (bits(out[:64]) == 0).all() and (bits(out[200:240]) == 0).all()
    assert torch.equal(bits(run_masked(pr, masks, "ragged")), bits(out))
    base = engine.default_config(D=D)
    for cfg in (
        replace(base, split_policy="split", merge="fixup"),
        replace(base, split_policy="split", merge="inkernel"),
        replace(base, split_policy="fused"),
    ):
        got, _ = _run_masked_engine(pr, masks, cfg)
        assert torch.equal(bits(got), bits(out)), cfg
    got, _ = _run_masked_engine(pr, masks, base, summary=False)
    assert torch.equal(bits(got), bits(out))


@needs_device
@pytest.mark.parametrize("Hq,Hkv", [(24, 4), (8, 8), (64, 1)])
def test_mask_gqa_groups(Hq, Hkv):
    """GQA groups that do not divide the 128-row Q tile (g = 6: 126 live rows and two padding rows per tile), g = 1 and g = 64:
    the reference within tolerance and paged == ragged; every head of a token takes the token's mask row."""
    pr = Problem([300, 5, 40], [1500, 700, 2500], Hq, Hkv, 128, 16, seed=31)
    masks = _random_masks(pr, seed=10)
    out = run_masked(pr, masks)
    ref = masked_reference(pr, masks)
    err = (out.float() - ref).abs().max().item()
    assert err < 2e-2 + 1e-2 * ref.abs().max().item(), err
    assert torch.equal(bits(run_masked(pr, masks, "ragged")), bits(out))
    # a mask given on the host, in another dtype (nonzero = visible)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(
        pr.qo_indptr.cpu(),
        pr.kv_indptr_rag.cpu(),
        Hq,
        Hkv,
        128,
        custom_mask=_flat(masks, "cpu").to(torch.uint8) * 3,
        **kw,
    )
    assert torch.equal(bits(w.run(pr.q, *pr.ragged("NHD"))), bits(out))


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_mask_causal_range_equals_the_causal_class(D):
    """A mask whose rows are causal ranges gives the causal class's bits (the terms coincide: ``test_mask_term_is_a_function_of_
    the_row_key_set``), with the window ANDed in by ``window_left`` or written into the mask; hence also the decode step's."""
    pr = Problem([256, 1, 1000, 33], [1500, 2500, 1000, 4096], 32, 8, D, 16, seed=22)
    tri = _causal_masks(pr)
    causal = bits(run_paged_prefill(pr))
    assert torch.equal(bits(run_masked(pr, tri)), causal)
    assert torch.equal(bits(run_masked(pr, tri, "ragged")), causal)
    dec, last = run_decode(pr)
    assert torch.equal(bits(run_masked(pr, tri))[last], bits(dec))
    win = bits(run_paged_prefill(pr, window_left=600))
    assert torch.equal(bits(run_masked(pr, tri, window_left=600)), win)
    assert torch.equal(bits(run_masked(pr, _apply_window(tri, pr, 600))), win)


@needs_device
def test_mask_window_is_anded():
    """``window_left`` with a custom mask: the bits of the mask ANDed with the window and no ``window_left``."""
    pr = Problem([300, 64, 200], [1500, 3000, 150], 32, 8, 128, 16, seed=23)
    masks = _random_masks(pr, seed=2, density=0.7)
    for w in (0, 100, 700):
        a = bits(run_masked(pr, masks, window_left=w))
        b = bits(run_masked(pr, _apply_window(masks, pr, w)))
        assert torch.equal(a, b), w
        assert torch.equal(bits(run_masked(pr, masks, "ragged", window_left=w)), a), w


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_mask_batch_permutation_and_subbatch_invariance(D):
    """R2 with per-request masks: a request's bits do not depend on its neighbours (or their masks), its position in the batch
    or the batch size."""
    q_lens, kv_lens = [300, 1000, 64, 700, 1], [700, 2500, 3000, 600, 5000]
    pr = Problem(q_lens, kv_lens, 32, 8, D, 16, seed=24)
    masks = _random_masks(pr, seed=3)
    full = bits(run_masked(pr, masks, "ragged"))
    assert torch.equal(bits(run_masked(pr, masks)), full)
    rows = [
        slice(int(pr.qo_indptr[i]), int(pr.qo_indptr[i + 1]))
        for i in range(len(q_lens))
    ]

    def sub(idx):
        p = Problem(
            [q_lens[i] for i in idx], [kv_lens[i] for i in idx], 32, 8, D, 16, seed=5
        )
        p.q = torch.cat([pr.q[rows[i]] for i in idx]).contiguous()
        for name in ("k_rag", "v_rag"):
            src = getattr(pr, name)
            setattr(
                p,
                name,
                torch.cat(
                    [
                        src[int(pr.kv_indptr_rag[i]) : int(pr.kv_indptr_rag[i + 1])]
                        for i in idx
                    ]
                ).contiguous(),
            )
        return p, [masks[i] for i in idx]

    for idx in ([0], [2], [4], [3, 0, 4, 1, 2], [1, 3]):
        p, ms = sub(idx)
        got = bits(run_masked(p, ms, "ragged"))
        off = 0
        for i in idx:
            assert torch.equal(got[off : off + q_lens[i]], full[rows[i]]), (idx, i)
            off += q_lens[i]


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_mask_row_bits_depend_on_the_row_mask_alone(D):
    """A row's bits are unchanged when other requests' masks change and when other rows' masks of its own request (of its own Q
    tile, and so of its own warp) change: all-visible, all-masked and random neighbours."""
    pr = Problem([300, 200, 16], [1500, 900, 700], 32, 8, D, 16, seed=25)
    masks = _random_masks(pr, seed=4)
    base = bits(run_masked(pr, masks))
    g = torch.Generator().manual_seed(9)
    keep = [torch.rand(ql, generator=g) < 0.3 for ql in pr.q_lens]
    keep[2][:] = (
        True  # request 2 keeps every row; the other requests' masks change around it
    )
    for variant in ("ones", "zeros", "random"):
        changed = []
        for m, kp in zip(masks, keep, strict=True):
            n = m.clone()
            if variant == "ones":
                n[~kp] = True
            elif variant == "zeros":
                n[~kp] = False
            else:
                n[~kp] = torch.rand(int((~kp).sum()), m.shape[1], generator=g) < 0.5
            changed.append(n)
        got = bits(run_masked(pr, changed))
        off = 0
        for kp, ql in zip(keep, pr.q_lens, strict=True):
            sel = kp.to(pr.device)
            assert torch.equal(got[off : off + ql][sel], base[off : off + ql][sel]), (
                variant
            )
            off += ql


@needs_device
def test_mask_snapshot_at_plan():
    """The masks are snapshotted at ``plan()``: a later in-place change by the caller does not reach the plan."""
    pr = Problem([200], [900], 32, 8, 128, 16, seed=26)
    masks = _random_masks(pr, seed=5)
    flat = _flat(masks, pr.device)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_indices,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        custom_mask=flat,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    a = bits(w.run(pr.q, pr.cache("NHD"))).clone()
    flat.zero_()
    assert torch.equal(bits(w.run(pr.q, pr.cache("NHD"))), a)
    assert torch.equal(a, bits(run_masked(pr, masks)))


def _run_masked_engine(
    pr: Problem,
    masks,
    cfg,
    sm_count=None,
    window_left=-1,
    summary=True,
    return_lse=False,
):
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine

    ks = engine.pack_key_sets(
        pr.q_lens, pr.kv_lens, _flat(masks, pr.device), window_left=window_left
    )
    if not summary:
        ks = replace(ks, tile_first=None, tile_last=None)
    planned = engine.plan_attention(
        pr.qo_indptr,
        pr.kv_indptr,
        pr.kv_last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        window_left,
        cfg,
        None,
        pr.device,
        sm_count=sm_count,
        key_sets=ks,
    )
    out = engine.run_attention(
        planned,
        pr.q,
        pr.k_nhd,
        pr.v_nhd,
        pr.kv_indptr,
        pr.kv_indices,
        1.0 / math.sqrt(pr.D),
        window_left,
        "NHD",
        None,
        cfg,
        return_lse=return_lse,
    )
    return out if return_lse else (out, planned)


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_mask_config_agreement(D):
    """R3 for the explicit-key-set class: the unit kinds (fused, split with the fixup kernel's and the in-kernel fold), the
    softmax warpgroups, ring depths, the SM count and the launch grid give the wrapper's bits; at D = 64 the paired placement
    too, and at D = 128 on the parts it fits. The problem mixes full Q tiles with units of at most 32 live rows (the
    replicated-row placement: the small-unit body of this class under either ``small`` setting) and multi-chunk requests with
    rows, tiles and chunks without a visible key."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant.swaps.operands import arch_smem_cap

    pr = Problem(
        [300, 1, 1000, 2, 600], [3000, 2500, 1000, 5000, 700], 32, 8, D, 16, seed=27
    )
    masks = _random_masks(pr, seed=6)
    ref = bits(run_masked(pr, masks))
    base = engine.default_config(D=D)
    cfgs = [
        replace(base, split_policy=p, merge=m, softmax_wgs=w, small=s)
        for p, m in (
            ("fused", "auto"),
            ("split", "fixup"),
            ("split", "inkernel"),
            ("auto", "auto"),
        )
        for w in (1, 2)
        for s in ("swap", "rep")
        if not (w == 2 and s == "rep" and p != "split")
    ]
    cfgs += [replace(base, kv_slots=s) for s in engine.valid_kv_slots(D)[:1]]
    for cfg in cfgs:
        out, planned = _run_masked_engine(pr, masks, cfg)
        assert planned.mask_mode == "key_set"
        assert torch.equal(bits(out), ref), cfg
    for sm in (1, 8, 1000):
        out, _ = _run_masked_engine(pr, masks, base, sm_count=sm)
        assert torch.equal(bits(out), ref), sm
    # without the planner's summary of the key sets every block walks its request's whole key range: the same bits
    out, planned = _run_masked_engine(pr, masks, base, summary=False)
    assert torch.equal(bits(out), ref)
    for grid in (1, 3):
        out, _ = _run_masked_engine(pr, masks, replace(base, grid=grid))
        assert torch.equal(bits(out), ref), grid
    big = arch_smem_cap(pr.device) >= (300 << 10)
    if D == 64 or (D == 128 and big):
        two = replace(base, softmax_wgs=2, q2=True)
        rings = (2, 3) + ((4,) if big else ()) if D == 64 else (2, 3)
        for s in rings:
            for p, m in (("auto", "auto"), ("split", "auto"), ("split", "inkernel")):
                cfg = replace(two, kv_slots=s, split_policy=p, merge=m)
                out, planned = _run_masked_engine(pr, masks, cfg, sm_count=1)
                assert planned.plan.num_launch is not None, cfg
                assert torch.equal(bits(out), ref), cfg


@needs_device
@pytest.mark.parametrize("D", [64, 128])
def test_mask_hardware_row_max_equals_the_register_tree(D, monkeypatch):
    """A tile every live row of a warp sees whole takes the hardware row maximum where the part has it; the register-tree kernel
    gives the same bits on fully visible, partly masked and empty tiles."""
    from flashinfer.attention.batch_invariant import engine

    dev = torch.device("cuda")
    if not engine.hw_row_max_enabled(dev):
        pytest.skip("this part has no hardware row maximum")
    pr = Problem([300, 64], [1500, 3000], 32, 8, D, 16, seed=28)
    masks = _random_masks(pr, seed=7)
    masks[1][:] = True
    masks[1][:, 1024:1536] = False
    hw = bits(run_masked(pr, masks))
    monkeypatch.setattr(engine, "hw_row_max_enabled", lambda device=None, D=128: False)
    assert torch.equal(bits(run_masked(pr, masks)), hw)


@needs_device
def test_mask_refusals():
    pr = Problem([63, 3], [701, 41], 32, 8, 128, 16, seed=29)
    masks = _random_masks(pr, seed=8)
    flat = _flat(masks, pr.device)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    paged = (pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, 32, 8, 128, 16)

    def wrapper():
        return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(pr.device, mb=8), "NHD", batch_invariant=True
        )

    with pytest.raises(bi.BatchInvariantUnsupportedError):
        wrapper().plan(*paged, custom_mask=flat[:-1], **kw)  # not sum(q_len * kv_len)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        wrapper().plan(*paged, packed_custom_mask=_packed(masks, pr.device)[:-1], **kw)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        # the flat ``packbits`` of the whole batch is another layout: the second request's bits do not start at a byte
        import numpy as np

        whole = torch.from_numpy(np.packbits(flat.cpu().numpy(), bitorder="little")).to(
            pr.device
        )
        assert whole.numel() != _packed(masks, pr.device).numel()
        wrapper().plan(*paged, packed_custom_mask=whole, **kw)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        # without a mask ``causal=False`` is the non-causal class, which takes no window; with one the window is ANDed in
        wrapper().plan(*paged, causal=False, window_left=4, **kw)
    wrapper().plan(*paged, causal=False, window_left=4, custom_mask=flat, **kw)
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        wrapper().plan(*paged, custom_mask=flat, logits_soft_cap=30.0, **kw)
    # a request with query tokens and no key
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
        workspace(pr.device, mb=8), "NHD", batch_invariant=True
    )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        w.plan(
            torch.tensor([0, 4, 8], dtype=torch.int32),
            torch.tensor([0, 0, 10], dtype=torch.int32),
            32,
            8,
            128,
            custom_mask=torch.ones(40, dtype=torch.bool),
            **kw,
        )
    # a refused plan leaves the previous plan in place
    good = wrapper()
    good.plan(*paged, custom_mask=flat, **kw)
    a = bits(good.run(pr.q, pr.cache("NHD"))).clone()
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        good.plan(*paged, custom_mask=flat[:-1], **kw)
    assert torch.equal(bits(good.run(pr.q, pr.cache("NHD"))), a)
    # the delegate of the decode wrapper refuses a mask (its plan() has no mask argument)
    from flashinfer.attention.batch_invariant.wrappers import BatchInvariantAttention

    dec = BatchInvariantAttention(
        workspace(pr.device, mb=8), "NHD", "decode", "auto", None
    )
    with pytest.raises(bi.BatchInvariantUnsupportedError):
        dec.plan(
            qo_indptr=None,
            kv_indptr=pr.kv_indptr,
            kv_indices=pr.kv_indices,
            kv_last_page_len=pr.kv_last,
            num_qo_heads=32,
            num_kv_heads=8,
            head_dim_qk=128,
            head_dim_vo=None,
            page_size=16,
            causal=True,
            window_left=-1,
            logits_soft_cap=None,
            pos_encoding_mode="NONE",
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            o_data_type=torch.bfloat16,
            sm_scale=None,
            custom_mask=torch.ones(2, dtype=torch.bool),
        )


@needs_device
def test_mask_workspace_size_and_small_workspace():
    """``workspace_size`` with a mask sizes the explicit-key-set plan; a workspace too small for the split partials plans
    fused units (the same bits)."""
    pr = Problem([4, 2], [6000, 9000], 32, 8, 128, 16, seed=30)
    masks = _random_masks(pr, seed=9)
    flat = _flat(masks, pr.device)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    paged = (pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, 32, 8, 128, 16)
    need, _ = w.workspace_size(*paged, custom_mask=flat)
    assert need > 0
    ref = bits(run_masked(pr, masks))
    small = torch.empty(4096, dtype=torch.uint8, device=pr.device)
    assert small.numel() < need
    assert torch.equal(bits(run_masked(pr, masks, ws=small)), ref)


# ------------------------------------------------------------------------------------------------------ masks x LSE, sinks, CUDA graphs, call shapes
def masked_lse_reference(pr: Problem, masks):
    """The natural-log LSE of each row's visible scaled scores, ``(total_q, Hq)`` fp32 (``-inf`` for a row without a key)."""
    lses = []
    tok_q = tok_kv = 0
    g = pr.Hq // pr.Hkv
    for (ql, kl), m in zip(zip(pr.q_lens, pr.kv_lens, strict=True), masks, strict=True):
        q = pr.q[tok_q : tok_q + ql].float()
        k = pr.k_rag[tok_kv : tok_kv + kl].float().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(pr.D)
        s = s.masked_fill(~m.to(pr.device)[None], float("-inf"))
        lses.append(torch.logsumexp(s, dim=-1).t())
        tok_q += ql
        tok_kv += kl
    return torch.cat(lses)


@pytest.mark.cpu_only
def test_mask_and_range_lse_receipts():
    """The LSE member of the explicit-key-set class and of the ranged class: a receipt per (head dim, base), pinned, apart
    from every receipt on main; neither class has a sink member; the LSE term of a row without a visible key is ``-inf``."""
    from flashinfer.attention.batch_invariant import spec
    from flashinfer.batch_invariant.fp_interface.term import sexpr

    ranges_op = "BatchPrefillWithCausalBidirectionalRangesWrapper"
    seen = set()
    for D in spec.HEAD_DIMS:
        for base in spec.LSE_BASES:
            mk = spec.lse_fingerprint(D, base, mask_mode="key_set")
            br = spec.lse_fingerprint(D, base, mask_mode="key_ranges")
            assert mk == spec.MASK_LSE_FINGERPRINTS[(D, base)]
            assert br == spec.RANGE_LSE_FINGERPRINTS[(D, base)]
            assert mk.startswith(f"attn-bf16-d{D}-mask-lse-{base}-")
            assert br.startswith(f"attn-bf16-d{D}-br-lse-{base}-")
            for op in WRAPPERS[1:]:
                dims = dict(head_dim=D, custom_mask=True, lse_base=base)
                assert bi.fingerprint(op, **dims) == mk
                assert bi.fingerprint(op, causal=True, **dims) == mk
            assert bi.fingerprint(ranges_op, head_dim=D, lse_base=base) == br
            # main's receipts through the same function: the mode stated as ``causal`` or as ``mask_mode``
            assert spec.lse_fingerprint(D, base) == spec.LSE_FINGERPRINTS[(D, base)]
            assert (
                spec.lse_fingerprint(D, base, mask_mode="non_causal")
                == spec.NC_LSE_FINGERPRINTS[(D, base)]
            )
            assert (
                spec.lse_fingerprint(D, base, True, causal=False)
                == spec.NC_SINK_LSE_FINGERPRINTS[(D, base)]
            )
            seen |= {mk, br}
            for mode in ("key_set", "key_ranges"):
                with pytest.raises(ValueError, match="sink"):
                    spec.lse_fingerprint(D, base, True, mask_mode=mode)
            with pytest.raises(ValueError, match="once"):
                spec.lse_fingerprint(D, base, causal=False, mask_mode="key_set")
        with pytest.raises(ValueError, match="sink"):
            bi.fingerprint(WRAPPERS[1], head_dim=D, custom_mask=True, sinks=True)
        with pytest.raises(TypeError):
            bi.fingerprint(ranges_op, head_dim=D, sinks=True)
    assert len(seen) == 12
    S = spec.AttentionSpec(64, T=16, C=32)
    empty = spec.RowSpec(p=0, kv_len=70, keys=frozenset())
    for base in spec.LSE_BASES:
        assert sexpr(S.lse(empty, base)) == "(const -inf)"
    with pytest.raises(AssertionError):
        S.lse(empty, "log2", sinks=True)
    with pytest.raises(AssertionError):
        S.output(empty, 0, sinks=True)
    # a row with keys: the LSE member of its visible set, whatever mode states the set
    causal = spec.RowSpec(p=40, window_left=20, row=2)
    assert S.lse(causal.as_key_set(60), "ln") is S.lse(causal, "ln")
    nc = spec.RowSpec(p=3, row=2, causal=False, kv_len=45)
    assert S.lse(nc.as_key_set(), "log2") is S.lse(nc, "log2")
    ranged = spec.RowSpec(p=40, row=2, brange=(50, 60))
    assert S.lse(ranged.as_key_set(64), "ln") is S.lse(ranged, "ln")


@pytest.mark.cpu_only
def test_mask_mode_is_keyword_only_at_every_kernel_facing_signature():
    """The mode never travels as a positional argument: a positional value where the mode, the sink member or the fixed launch
    is selected raises, and the array planner and the fixed launch have no default mode."""
    import inspect

    import numpy as np

    from flashinfer.attention.batch_invariant import engine, fixup
    from flashinfer.attention.batch_invariant import plan as P
    from flashinfer.attention.batch_invariant.blocks import compile as row
    from flashinfer.attention.batch_invariant.blocks import kernel as row_kernel
    from flashinfer.attention.batch_invariant.blocks import operands as row_operands
    from flashinfer.attention.batch_invariant.swaps import compile as swaps
    from flashinfer.attention.batch_invariant.swaps import kernel as swaps_kernel

    kw_only = inspect.Parameter.KEYWORD_ONLY
    for fn, names in (
        (row.kernel_name, ("mask_mode", "sinks", "fixed")),
        (row.get_compiled_attention.__wrapped__, ("mask_mode", "sinks", "fixed")),
        (row_kernel.AttentionKernel.__init__, ("mask_mode", "sinks", "fixed")),
        (row_operands.StaticPlan.__init__, ("mask_mode",)),
        (swaps.kernel_name, ("mask_mode", "sinks", "fixed")),
        (swaps.get_compiled_swaps.__wrapped__, ("mask_mode", "sinks", "fixed")),
        (swaps_kernel.SwapsKernel.__init__, ("mask_mode", "sinks", "fixed")),
        (fixup.kernel_name, ("mask_mode", "sinks", "fixed")),
        (fixup.get_fixup.__wrapped__, ("mask_mode", "sinks", "fixed")),
        (fixup.SplitKVFixup.__init__, ("mask_mode", "sinks", "fixed")),
        (P.build_plan, ("mask_mode", "key_tiles", "key_first", "ranges")),
        (P.build_array_plan, ("mask_mode",)),
        (engine.FixedLaunch.__init__, ("mask_mode",)),
        (engine.workspace_bytes, ("mask_mode", "ranges")),
        (engine.plan_attention, ("causal", "key_sets", "ranges", "fixed")),
    ):
        params = inspect.signature(fn).parameters
        assert "causal" not in params or fn is engine.plan_attention, fn
        for name in names:
            assert params[name].kind is kw_only, (fn, name)
    for fn in (P.build_array_plan, engine.FixedLaunch.__init__):
        assert inspect.signature(fn).parameters["mask_mode"].default is (
            inspect.Parameter.empty
        ), fn
    with pytest.raises(TypeError):
        row.kernel_name(128, 4, 16, 4, 1, False, False, False, 0, "key_set")
    with pytest.raises(TypeError):
        fixup.kernel_name(128, 4, "key_set")
    with pytest.raises(TypeError):
        swaps.kernel_name(128, 8, 16, 8, False, 228 << 10, True, "non_causal")
    with pytest.raises(TypeError):
        P.build_array_plan(np.array([3]), np.array([300]), 8, 8, 128)
    for bad in ("masked", True, None):
        with pytest.raises(ValueError):
            row.kernel_name(128, 4, 16, 4, mask_mode=bad)
        with pytest.raises(ValueError):
            fixup.kernel_name(128, 4, mask_mode=bad)
    # the name of every (mode, member, launch) the row body and the fixup can be asked for is its own
    names = {
        fn(*args, mask_mode=mode, sinks=sinks, fixed=fixed)
        for fn, args in (
            (row.kernel_name, (128, 4, 16, 4)),
            (fixup.kernel_name, (128, 4)),
        )
        for mode in ("causal", "non_causal", "key_ranges", "key_set")
        for sinks in (False, True)
        for fixed in (False, True)
    }
    assert len(names) == 32
    assert row.kernel_name(128, 4, 16, 4, mask_mode="key_set", fixed=True).endswith(
        "_mk_cg"
    )
    assert fixup.kernel_name(128, 4, mask_mode="key_ranges").endswith("_br")
    # the array planner does not plan the ranged class, and the key_set mode needs the requests' row-visibility rows
    for mode in ("key_set", "key_ranges"):
        with pytest.raises(AssertionError):
            P.build_array_plan(
                np.array([3]), np.array([300]), 8, 8, 128, mask_mode=mode
            )
    with pytest.raises(AssertionError):
        P.build_array_plan(
            np.array([3]),
            np.array([300]),
            8,
            8,
            128,
            mask_mode="causal",
            vis_rows=np.array([0]),
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("page", [1, 2, 4])
def test_small_page_masked_plans_take_the_row_body_never_a_decode_body(
    monkeypatch, page
):
    """Device-free: over pages of 1, 2 and 4 keys a decode-shaped batch without a mask takes the Swaps path and, where it is
    selected, its gather body; the same batch with a custom mask or with key ranges takes the row body under every setting
    of the decode body and on both sides of the selection rule's unit threshold -- with a request without keys and a row
    without a visible key in it. The unit count the rule reads is the planner's: the fused plan's of either mode and the
    array planner's (the non-causal walk a masked fixed launch plans with) agree with it."""
    from dataclasses import replace

    import numpy as np

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant import plan as P

    D, Hq, Hkv, sm = 128, 16, 8, 148
    q_lens, kv_lens = [1, 1, 1, 1], [300, 0, 40, 129]
    n_pages = [-(-n // page) for n in kv_lens]
    qo, kv = _i32([0, 1, 2, 3, 4]), _i32([0] + list(np.cumsum(n_pages)))
    last = _i32(
        [n - (p - 1) * page if p else 0 for n, p in zip(kv_lens, n_pages, strict=True)]
    )
    mask = torch.ones(sum(kv_lens), dtype=torch.bool)
    mask[: kv_lens[0]] = False
    ranges = torch.tensor([[0, 0], [0, 0], [3, 40], [0, 129]], dtype=torch.int32)
    cfg = replace(engine.default_config(D=D), split_policy="fused")
    fused = Hkv * sum(1 for n in kv_lens if n)

    def plan(**kw):
        return engine.plan_attention(
            qo,
            kv,
            last,
            Hq,
            Hkv,
            D,
            page,
            -1,
            cfg,
            None,
            torch.device("cpu"),
            sm_count=sm,
            null_requests=True,
            **kw,
        )

    monkeypatch.delenv(engine.DECODE_BODY_ENV, raising=False)
    for threshold in (0, 1, 2):
        monkeypatch.setattr(engine, "GATHER_MIN_UNITS_PER_SM", threshold)
        for body in engine.DECODE_BODIES:
            with engine.decode_body(body):
                plain = plan(causal=False)
                want = (
                    "gather"
                    if body == "gather" or body == "auto" and fused >= threshold * sm
                    else "swaps"
                )
                assert plain.body == want, (threshold, body)
                masked = plan(
                    causal=False, key_sets=engine.pack_key_sets(q_lens, kv_lens, mask)
                )
                ranged = plan(causal=False, ranges=ranges)
                for p, mode in ((masked, "key_set"), (ranged, "key_ranges")):
                    assert (p.body, p.mask_mode) == ("row", mode), (threshold, body)
                    assert not any(d[P.F_REQ] == 1 for d in p.plan.desc)
                assert len(plain.plan.desc) == len(masked.plan.desc) == fused
    walk = P.build_array_plan(
        np.array(q_lens),
        np.array(kv_lens),
        Hq,
        Hkv,
        D,
        split_policy="fused",
        sm_count=sm,
        null_requests=True,
        mask_mode="key_set",
        vis_rows=np.arange(4),
    )
    assert len(walk.desc) == fused
    assert [d[P.F_VIS] for d in walk.desc] == [d[P.F_REQ] for d in walk.desc]


@pytest.mark.cpu_only
def test_small_page_row_body_reads_the_page_table_offset_from_its_operand():
    """Device-free: descriptor field 14 is the page-table offset and field 15 the page count for the Swaps path's bodies; under
    a mode whose keys are data, field 14 is the row of the request's row-visibility block (``F_VIS``) and field 15 the first key
    any row of the unit sees (``F_KEY_LO``), which the row body reads (``blocks.mma.unit_first_key`` and the paired loop). The
    row body -- the only body of those modes -- takes a request's page range from the page-table operand at every page size,
    the split placement included, and names neither page-table field of the descriptor (``F_KVPTR0`` / ``F_NPAGES``); the
    Swaps path, which reads them, refuses those modes."""
    import inspect

    from flashinfer.attention.batch_invariant import plan as P
    from flashinfer.attention.batch_invariant.blocks import kernel as row_kernel
    from flashinfer.attention.batch_invariant.blocks import mma as row_mma
    from flashinfer.attention.batch_invariant.blocks import producer as row_producer
    from flashinfer.attention.batch_invariant.blocks import softmax as row_softmax
    from flashinfer.attention.batch_invariant.swaps import compile as swaps
    from flashinfer.attention.batch_invariant.swaps import kernel as swaps_kernel
    from flashinfer.attention.batch_invariant.swaps.operands import SwapsPlan

    assert P.F_VIS == P.F_KVPTR0 == 14 and P.F_KEY_LO == P.F_NPAGES == 15
    for module in (row_kernel, row_mma):
        assert "F_KEY_LO" in inspect.getsource(module), module.__name__
    for module in (row_kernel, row_mma, row_producer, row_softmax):
        src = inspect.getsource(module)
        assert "F_KVPTR0" not in src and "F_NPAGES" not in src, module.__name__
    src = inspect.getsource(row_producer)
    assert src.count("kv_ptr0 = mKvIndptr[req]") == 2
    assert src.count("n_pages = mKvIndptr[req + 1] - kv_ptr0") == 2
    assert "F_KVPTR0" in inspect.getsource(swaps_kernel)
    for mode in ("key_set", "key_ranges"):
        for gather in (False, True):
            with pytest.raises(ValueError, match="Swaps body"):
                swaps.kernel_name(128, 1, 1, 8, mask_mode=mode, gather=gather)
            with pytest.raises(ValueError, match="Swaps body"):
                SwapsPlan(128, 1, 1, 8, mask_mode=mode, gather=gather)


@pytest.mark.cpu_only
def test_kernel_names_are_distinct_across_placements_modes_members_and_launches():
    """Device-free: every kernel the engine can ask for has its own name -- the row body over (page placement, ragged pool,
    mask mode, sink member, fixed launch), the Swaps path over (page placement or the gather body, the two modes it
    implements, sink member, fixed launch) and the fixup -- with the suffixes in one order: placement, mode, ``_sink``,
    ``_cg``. The combinations no kernel exists for raise."""
    from flashinfer.attention.batch_invariant import engine, fixup
    from flashinfer.attention.batch_invariant.blocks import compile as row
    from flashinfer.attention.batch_invariant.swaps import compile as swaps

    flags = (False, True)
    modes = ("causal", "non_causal", "key_ranges", "key_set")
    suffix = {"causal": "", "non_causal": "_nc", "key_ranges": "_br", "key_set": "_mk"}
    place = {1: "_spr", 2: "_spr", 4: "_sp", 8: "", 16: "", 64: ""}
    names, count = set(), 0
    for D in (64, 128, 256):
        cfg = engine.default_config(D=D)
        for page, ragged in [(p, False) for p in place] + [(1, True)]:
            sp = "_rg" if ragged else place[page]
            for sinks in flags:
                for fixed in flags:
                    tail = ("_sink" if sinks else "") + ("_cg" if fixed else "")
                    for mode in modes:
                        # the modes whose keys are data have no sink member, and a fixed launch does not run key ranges
                        if (sinks and mode in ("key_ranges", "key_set")) or (
                            fixed and mode == "key_ranges"
                        ):
                            continue
                        name = row.kernel_name(
                            D,
                            2,
                            page,
                            4,
                            ragged=ragged,
                            mask_mode=mode,
                            sinks=sinks,
                            fixed=fixed,
                        )
                        assert (
                            name
                            == f"attn_d{D}_g2_p{page}_s4_w1{sp}{suffix[mode]}{tail}"
                        )
                        names.add(name)
                        count += 1
                    for mode in modes[:2]:
                        bodies = [False]
                        if engine.gather_body_implemented(D, page, ragged, 8, cfg):
                            bodies.append(True)
                        for gather in bodies:
                            name = swaps.kernel_name(
                                D,
                                2,
                                page,
                                8,
                                ragged,
                                mask_mode=mode,
                                sinks=sinks,
                                fixed=fixed,
                                gather=gather,
                            )
                            body = "_ga" if gather else sp
                            assert (
                                name
                                == f"attn_swaps_d{D}_g2_p{page}_n8{body}{suffix[mode]}{tail}"
                            )
                            names.add(name)
                            count += 1
        for mode in modes:
            for fixed in flags:
                if fixed and mode == "key_ranges":
                    continue
                names.add(fixup.kernel_name(D, 4, mask_mode=mode, fixed=fixed))
                count += 1
    assert len(names) == count
    # the gather body exists for paged pools of small pages alone, and no Swaps-path kernel for a mode whose keys are data
    assert not engine.gather_body_implemented(
        128, 8, False, 8, engine.default_config(D=128)
    )
    assert not engine.gather_body_implemented(
        128, 1, True, 8, engine.default_config(D=128)
    )
    for mode in modes[2:]:
        for gather in flags:
            with pytest.raises(ValueError):
                swaps.kernel_name(128, 2, 1, 8, mask_mode=mode, gather=gather)
    with pytest.raises(ValueError):
        row.kernel_name(128, 2, 1, 4, mask_mode="masked")
    # the engine refuses the members no kernel is named for
    i32 = dict(dtype=torch.int32)
    tables = (
        torch.tensor([0, 1], **i32),
        torch.tensor([0, 9], **i32),
        torch.tensor([1], **i32),
    )
    host = dict(sm_count=148)
    with pytest.raises(ValueError, match="has_sinks"):
        engine.plan_attention(
            *tables,
            8,
            8,
            128,
            1,
            -1,
            None,
            None,
            torch.device("cpu"),
            has_sinks=True,
            key_sets=engine.pack_key_sets([1], [9], torch.ones(9)),
            **host,
        )
    with pytest.raises(ValueError, match="has_sinks"):
        engine.plan_attention(
            *tables,
            8,
            8,
            128,
            1,
            -1,
            None,
            None,
            torch.device("cpu"),
            has_sinks=True,
            ranges=torch.tensor([[0, 9]], **i32),
            **host,
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("kind", ["prefill", "ragged"])
def test_masked_plan_reaches_the_key_set_kernels_with_and_without_the_lse(
    monkeypatch, kind
):
    """Device-free: a plan with a custom mask through the wrappers' delegate records the ``key_set`` mode whatever ``causal``
    says, and a run -- with and without the LSE -- asks for the row body and the fixup of that mode (``_mk``), never the
    Swaps body and never a sink kernel; sinks raise the typed error. The kernels are stubbed."""
    from flashinfer import utils
    from flashinfer.attention.batch_invariant import engine, fixup
    from flashinfer.attention.batch_invariant.blocks import compile as row
    from flashinfer.attention.batch_invariant.blocks import operands as row_operands
    from flashinfer.attention.batch_invariant.swaps import compile as swaps
    from flashinfer.attention.batch_invariant.wrappers import BatchInvariantAttention

    names = []

    def stub(module):
        def get(*args, **kw):
            names.append(module.kernel_name(*args, **kw))
            return lambda *operands: None

        return get

    def no_swaps(*args, **kw):
        raise AssertionError("a plan whose keys are data never takes the Swaps body")

    monkeypatch.setattr(row, "get_compiled_attention", stub(row))
    monkeypatch.setattr(swaps, "get_compiled_swaps", no_swaps)
    monkeypatch.setattr(fixup, "get_fixup", stub(fixup))
    monkeypatch.setattr(engine, "device_sm_count", lambda device: 204)
    monkeypatch.setattr(engine, "hw_row_max_enabled", lambda device=None, D=128: False)
    monkeypatch.setattr(row_operands, "arch_smem_cap", lambda device=None: 228 << 10)
    monkeypatch.setattr(utils, "device_support_pdl", lambda device: False)

    D, Hq, Hkv, page = 256, 4, 2, 16
    q_lens, kv_lens = [3, 700, 2], [5000, 40, 2100]
    paged = kind != "ragged"
    n_pages = [-(-L // page) for L in kv_lens]
    mask = torch.ones(
        sum(a * b for a, b in zip(q_lens, kv_lens, strict=True)), dtype=torch.bool
    )
    for causal in (True, False):
        d = object.__new__(BatchInvariantAttention)
        d.kind, d.kv_layout, d.device = kind, "NHD", torch.device("cpu")
        d.workspace = torch.empty(64 << 20, dtype=torch.uint8)
        d._planned = None
        d._masked = False
        d._range_meta, d._range_plans = None, {}
        args = dict(
            qo_indptr=_i32([0] + list(torch.cumsum(torch.tensor(q_lens), 0))),
            kv_indptr=_i32(
                [0] + list(torch.cumsum(torch.tensor(n_pages if paged else kv_lens), 0))
            ),
            kv_indices=torch.arange(sum(n_pages), dtype=torch.int32) if paged else None,
            kv_last_page_len=_i32(
                [L - (n - 1) * page for L, n in zip(kv_lens, n_pages, strict=True)]
            )
            if paged
            else None,
            num_qo_heads=Hq,
            num_kv_heads=Hkv,
            head_dim_qk=D,
            head_dim_vo=D,
            page_size=page,
            causal=causal,
            window_left=-1,
            logits_soft_cap=None,
            pos_encoding_mode="NONE",
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
            o_data_type=torch.bfloat16,
            sm_scale=None,
            custom_mask=mask,
        )
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="sink"):
            d.plan(**args, has_sinks=True)
        assert d._planned is None
        # the neutral serving arguments do not change the plan of a masked batch either
        d.plan(**args, fixed_split_size=4096, disable_split_kv=True, has_sinks=False)
        assert d._masked and d._planned.mask_mode == "key_set"
        plan = d._planned.plan
        assert plan.groups and engine.swaps_n_pad(plan) == 0
        q = torch.zeros(sum(q_lens), Hq, D, dtype=torch.bfloat16)
        if paged:
            k = torch.zeros(sum(n_pages), page, Hkv, D, dtype=torch.bfloat16)
        else:
            k = torch.zeros(sum(kv_lens), Hkv, D, dtype=torch.bfloat16)
        run = dict(out=None, lse=None, window_left=None)
        for return_lse in (False, True):
            names.clear()
            d.run(
                q, k, k.clone(), return_lse=return_lse, scales=(1.0, None, 1.0), **run
            )
            assert names and all(n.endswith("_mk") for n in names), names
            assert any(n.startswith("attn_fixup_") for n in names) is bool(
                plan.fixup_groups
            )
        names.clear()
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="sinks"):
            d.run(q, k, k.clone(), return_lse=False, sinks=torch.zeros(Hq), **run)
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            d.run(q, k, k.clone(), return_lse=False, scales=(0.5,), **run)
        assert not names
    # the engine's own entry points refuse the sink member under a mode whose keys are data
    ks = engine.pack_key_sets([3], [300], torch.ones(900, dtype=torch.bool))
    one = (_i32([0, 3]), _i32([0, 300]), None, Hq, Hkv, D, 1, -1, None, None, "cpu")
    with pytest.raises(ValueError, match="sink"):
        engine.plan_attention(*one, ragged=True, key_sets=ks, has_sinks=True)
    planned = engine.plan_attention(*one, ragged=True, key_sets=ks)
    assert planned.mask_mode == "key_set" and planned.causal is True


@needs_device
@pytest.mark.parametrize("D", [64, 128, 256])
def test_mask_lse_member(D):
    """``return_lse`` with a custom mask: the output bits are those of the run without it, the LSE is the reference's over
    each row's visible keys and ``-inf`` for a row without one (whose output stays ``+0``), paged == ragged, both bases and
    layouts agree, and the LSE of a row is that of the class whose visible set it has: an all-ones mask gives the non-causal
    class's LSE bits and a causal-range mask the causal class's."""
    pr = Problem([300, 5, 130, 40], [1500, 700, 100, 2500], 32, 8, D, 16, seed=21)
    masks = _random_masks(pr, seed=1)
    plain = bits(run_masked(pr, masks))
    out, lse = run_masked(pr, masks, run_kw=LSE)
    assert torch.equal(bits(out), plain)
    assert lse.shape == (sum(pr.q_lens), pr.Hq) and lse.dtype == torch.float32
    ref = masked_lse_reference(pr, masks) / math.log(2.0)
    empty = torch.cat([~m.any(-1) for m in masks]).to(pr.device)
    assert empty.any() and (lse[empty] == float("-inf")).all()
    assert (bits(out[empty]) == 0).all()
    assert torch.isfinite(lse[~empty]).all()
    assert (lse[~empty] - ref[~empty]).abs().max().item() < 2e-2
    lse_bits = lse.view(torch.int32)
    out_r, lse_r = run_masked(pr, masks, "ragged", run_kw=LSE)
    assert torch.equal(bits(out_r), plain)
    assert torch.equal(lse_r.view(torch.int32), lse_bits)
    out_e, lse_e = run_masked(pr, masks, run_kw=dict(LSE, lse_base="ln"))
    assert torch.equal(bits(out_e), plain)
    want = (lse * torch.tensor(math.log(2.0), dtype=torch.float32)).view(torch.int32)
    assert torch.equal(lse_e.view(torch.int32)[~empty], want[~empty])
    assert (lse_e[empty] == float("-inf")).all()
    _, lse_hn = run_masked(pr, masks, run_kw=dict(LSE, lse_layout="HN"))
    assert torch.equal(lse_hn.t().contiguous().view(torch.int32), lse_bits)
    # the classes the key-set class contains: the same LSE bits for the same visible set
    small = Problem([256, 1, 100, 33], [1500, 2500, 100, 1100], 32, 8, D, 16, seed=22)
    o_c, l_c = run_paged_prefill(small, run_kw=LSE)
    o_m, l_m = run_masked(small, _causal_masks(small), run_kw=LSE)
    assert torch.equal(bits(o_m), bits(o_c))
    assert torch.equal(l_m.view(torch.int32), l_c.view(torch.int32))
    ones = [
        torch.ones(ql, kl, dtype=torch.bool)
        for ql, kl in zip(small.q_lens, small.kv_lens, strict=True)
    ]
    o_n, l_n = run_paged_prefill(small, causal=False, run_kw=LSE)
    o_a, l_a = run_masked(small, ones, run_kw=LSE)
    assert torch.equal(bits(o_a), bits(o_n))
    assert torch.equal(l_a.view(torch.int32), l_n.view(torch.int32))


@needs_device
@pytest.mark.parametrize("D", [64, 256])
def test_mask_lse_of_blocks_without_a_key_under_every_unit_kind(D):
    """Whole Q tiles and a whole request without a visible key, chunks without one: the LSE (``-inf`` for the rows without a
    key) is the same bits under fused units and under split units folded in-kernel and by the fixup kernel."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine

    pr = Problem([200, 40, 100], [1500, 900, 2600], 32, 8, D, 16, seed=32)
    masks = _random_masks(pr, seed=11)
    masks[0][:64] = False
    masks[0][64:96, :1100] = False
    masks[0][96:128, 300:] = False
    masks[1][:] = False
    masks[2][:, 600:2000] = False
    out, lse = run_masked(pr, masks, run_kw=LSE)
    assert (lse[:64] == float("-inf")).all() and (lse[200:240] == float("-inf")).all()
    assert (bits(out[:64]) == 0).all() and (bits(out[200:240]) == 0).all()
    ref = masked_lse_reference(pr, masks) / math.log(2.0)
    live = torch.isfinite(ref)
    assert torch.equal(live, torch.isfinite(lse))
    assert (lse[live] - ref[live]).abs().max().item() < 2e-2
    base = engine.default_config(D=D)
    for cfg in (
        replace(base, split_policy="split", merge="fixup"),
        replace(base, split_policy="split", merge="inkernel"),
        replace(base, split_policy="fused"),
    ):
        got, got_lse = _run_masked_engine(pr, masks, cfg, return_lse=True)
        assert torch.equal(bits(got), bits(out)), cfg
        assert torch.equal(got_lse.view(torch.int32), lse.view(torch.int32)), cfg


@needs_device
def test_mask_sinks_cuda_graph_and_neutral_arguments():
    """What a plan with a custom mask composes with: sinks are refused (``has_sinks=True`` at ``plan()``, ``sinks`` at
    ``run()``), a ``use_cuda_graph=True`` wrapper takes a mask only when built with ``custom_mask_buf``, and the neutral
    arguments of the serving call shapes are accepted without changing a bit; every refusal leaves the plan in place."""
    E = bi.BatchInvariantUnsupportedError
    pr = Problem([63, 3], [701, 41], 32, 8, 128, 16, seed=29)
    masks = _random_masks(pr, seed=8)
    flat = _flat(masks, pr.device)
    kw = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    paged = (pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last, 32, 8, 128, 16)
    cache = pr.cache("NHD")
    ref = bits(run_masked(pr, masks)).clone()
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device, mb=8), "NHD", batch_invariant=True
    )
    with pytest.raises(E, match="sink"):
        w.plan(*paged, custom_mask=flat, has_sinks=True, **kw)
    kv_lens = torch.tensor(pr.kv_lens, dtype=torch.int32)
    q_lens = torch.tensor(pr.q_lens, dtype=torch.int32)
    w.plan(
        *paged,
        custom_mask=flat,
        has_sinks=False,
        fixed_split_size=4096,
        disable_split_kv=True,
        seq_lens=kv_lens,
        seq_lens_q=q_lens,
        **kw,
    )
    sinks = torch.zeros(32, dtype=torch.float32, device=pr.device)
    with pytest.raises(E, match="sink"):
        w.run(pr.q, cache, sinks=sinks)
    with pytest.raises(E):
        w.run(pr.q, cache, q_scale=0.5)
    got = w.run(pr.q, cache, q_scale=1.0, k_scale=1.0, v_scale=None)
    assert torch.equal(bits(got), ref)
    with pytest.raises(E):
        w.plan(*paged, custom_mask=flat, seq_lens=kv_lens + 1, **kw)
    assert torch.equal(bits(w.run(pr.q, cache)), ref)
    # use_cuda_graph=True on a wrapper built without custom_mask_buf: a mask raises as on the regular wrapper, and the
    # refusal leaves the wrapper unplanned
    g = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device, mb=8),
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=torch.zeros(3, dtype=torch.int32, device=pr.device),
        paged_kv_indptr_buf=torch.zeros(3, dtype=torch.int32, device=pr.device),
        paged_kv_indices_buf=torch.zeros(
            pr.kv_indices.numel(), dtype=torch.int32, device=pr.device
        ),
        paged_kv_last_page_len_buf=torch.zeros(2, dtype=torch.int32, device=pr.device),
        batch_invariant=True,
    )
    with pytest.raises(ValueError, match="custom_mask_buf must be initialized"):
        g.plan(*paged, custom_mask=flat, **kw)
    assert g._batch_invariant._planned is None and g._batch_invariant._fixed is None


# ------------------------------------------------------------------------------------------------------ custom masks under CUDA graphs
@pytest.mark.cpu_only
def test_mask_key_words_packed_without_a_summary_equal_the_key_sets():
    """``engine.pack_key_words`` (the pack of a ``use_cuda_graph=True`` plan: queued work, nothing read back) writes the words
    of ``engine.pack_key_sets`` in the layout ``engine.key_set_layout`` states from the lengths alone -- requests without query
    tokens, with more query tokens than keys, key counts on and around tile boundaries, bool and integer masks, the window,
    a reused scratch -- and the eight-keys-per-byte pack is ``numpy.packbits(bitorder="little")``."""
    import numpy as np

    from flashinfer.attention.batch_invariant import engine

    rng = np.random.default_rng(3)
    key_bytes = rng.integers(0, 2, size=(4096, 8), dtype=np.uint8)
    v = torch.from_numpy(key_bytes.copy()).reshape(-1).view(torch.int64)
    v.mul_(engine._KEY_BYTE_PACK)
    v.bitwise_right_shift_(56)
    v.bitwise_and_(255)
    want = np.packbits(key_bytes, axis=1, bitorder="little").reshape(-1)
    assert np.array_equal(v.numpy().astype(np.uint8), want)

    g = torch.Generator().manual_seed(5)
    scratch = None
    for q_lens, kv_lens in (
        ([3, 0, 5, 2], [200, 7, 130, 1]),
        ([4, 4, 4], [128, 127, 129]),
        ([300, 1], [40, 1500]),
        ([0, 0], [10, 0]),
        ([16] * 5, [1040, 2064, 16, 512, 513]),
    ):
        flat = torch.cat(
            [
                (torch.rand(ql, kl, generator=g) < 0.5).reshape(-1)
                for ql, kl in zip(q_lens, kv_lens, strict=True)
            ]
            + [torch.zeros(0, dtype=torch.bool)]
        )
        words, rows, row_start, need = engine.key_set_layout(q_lens, kv_lens)
        for mask, window in ((flat, -1), (flat.to(torch.uint8) * 3, -1), (flat, 40)):
            ks = engine.pack_key_sets(q_lens, kv_lens, flat, window_left=window)
            assert ks.rows == need and ks.row_start == row_start.tolist()
            out = torch.full((64 * need + 17,), 0xAB, dtype=torch.uint8)
            scratch = engine.pack_key_words(mask, q_lens, kv_lens, out, window, scratch)
            assert torch.equal(out[: 64 * need], ks.words.view(torch.uint8))
            assert bool((out[64 * need :] == 0xAB).all())
        for b, (ql, kl) in enumerate(zip(q_lens, kv_lens, strict=True)):
            assert words[b] == 4 * -(-kl // 128) and rows[b] == -(-ql * words[b] // 16)
    # the capacity arithmetic of the verify shape: D draft rows over prefix + D keys, per request
    for B, D, P in ((1, 4, 1024), (16, 8, 8192), (64, 16, 32768)):
        _, _, _, need = engine.key_set_layout([D] * B, [P + D] * B)
        assert need == B * -(-D * 4 * -(-(P + D) // 128) // 16)


@pytest.mark.cpu_only
def test_array_planner_key_set_mode_and_its_visibility_rows():
    """The array planner under the ``key_set`` mode: the tables of ``build_plan(mask_mode="key_set")`` without a summary,
    entry for entry, except field 14, which holds the request's row-visibility row (``F_VIS``) where the other modes hold its
    page-table offset -- after a fresh plan, after the same-shape shortcut of the next plan, and in the paired placement's
    tables; a slot without rows gets no unit."""
    import random

    import numpy as np

    from flashinfer.attention.batch_invariant import plan as P

    assert P.F_VIS == P.F_KVPTR0 == 14
    rng = random.Random(11)
    for case in range(40):
        Hq, Hkv = rng.choice([(8, 8), (32, 8), (4, 1)])
        D = rng.choice([64, 128, 256])
        n = rng.randint(1, 6)
        q_lens = [rng.choice([0, 1, 4, 16, 130, 300]) for _ in range(n)]
        kv_lens = [rng.choice([1, 100, 513, 1040, 3000]) for _ in range(n)]
        sm = rng.choice([1, 8, 148])
        opts = dict(
            split_policy=rng.choice(["auto", "split", "fused"]),
            sm_count=sm,
            merge=rng.choice(["auto", "fixup", "inkernel"]),
            unit_budget=rng.choice([0, 64, 10**9]),
            row_budget=rng.choice([-1, 0, 5000]),
            mask_mode="key_set",
        )
        qo = [0]
        for q in q_lens:
            qo.append(qo[-1] + q)
        indptr = [0]
        for L in kv_lens:
            indptr.append(indptr[-1] + L)
        ref = P.build_plan(
            qo, indptr, [1] * n, Hq, Hkv, D, 1, rng.choice([-1, 50]), **opts
        )
        vis_rows = np.arange(n, dtype=np.int64) * 7 + 1000
        args = (np.array(q_lens), np.array(kv_lens), Hq, Hkv, D, rng.choice([-1, 50]))
        got = P.build_array_plan(
            *args, kv_indptr=np.array(indptr), vis_rows=vis_rows, **opts
        )

        def strip(desc):
            return [d[: P.F_VIS] + d[P.F_VIS + 1 :] for d in desc]

        assert strip(got.desc) == strip(ref.desc), (case, q_lens, kv_lens, opts)
        assert got.groups == ref.groups and got.ws_rows == ref.ws_rows
        assert {d[P.F_REQ] for d in got.desc} == {b for b in range(n) if q_lens[b] > 0}
        for plan, rows in ((got, vis_rows),):
            assert all(d[P.F_VIS] == rows[d[P.F_REQ]] for d in plan.desc)
        # the next plan of the same shape: the shortcut rewrites the lengths and keeps the mode's field 14
        grown = [L + 1 if L % 128 else L for L in kv_lens]
        grown_indptr = [0]
        for L in grown:
            grown_indptr.append(grown_indptr[-1] + L)
        moved = vis_rows + 13
        nxt = P.build_array_plan(
            np.array(q_lens),
            np.array(grown),
            *args[2:],
            kv_indptr=np.array(grown_indptr),
            vis_rows=moved,
            previous=got,
            **opts,
        )
        fresh = P.build_array_plan(
            np.array(q_lens),
            np.array(grown),
            *args[2:],
            kv_indptr=np.array(grown_indptr),
            vis_rows=moved,
            **opts,
        )
        assert nxt.desc == fresh.desc and nxt.groups == fresh.groups
        assert all(d[P.F_VIS] == moved[d[P.F_REQ]] for d in nxt.desc)
        for table in (
            P.lone_units_array(nxt.desc_array),
            P.pair_units_array(nxt.desc_array, sm),
        ):
            assert all(row[P.F_VIS] == moved[row[P.F_REQ]] for row in table.tolist()), (
                case
            )


def _eager_masked(pr: Problem, q, q_lens, kv_lens, masks, window_left=-1, run_kw=None):
    """An eager batch-invariant paged prefill with ``masks`` (one ``(q_len, kv_len)`` bool tensor per slot) of the first
    ``sum(q_lens)`` rows of ``q`` over the first ``kv_lens[b]`` keys of every request; ``None`` without a query token."""
    total = sum(q_lens)
    if not total:
        return None
    indptr, idx, last = _prefix_tables(pr, kv_lens)
    qo = torch.tensor(
        [sum(q_lens[:b]) for b in range(len(q_lens) + 1)], dtype=torch.int32
    )
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", batch_invariant=True
    )
    w.plan(
        qo,
        indptr,
        idx,
        last,
        pr.Hq,
        pr.Hkv,
        pr.D,
        pr.page,
        custom_mask=_flat(masks, pr.device),
        window_left=window_left,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    return w.run(q[:total].contiguous(), pr.cache("NHD"), **(run_kw or {}))


def _slot_masks(q_lens, kv_lens, seed, density=0.5):
    """Random masks per slot with rows without a visible key, absent tiles and absent leading / trailing chunks, and a row
    whose only key is the request's last (written after the bulk edits, so that it keeps that key)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    masks = []
    for ql, kl in zip(q_lens, kv_lens, strict=True):
        m = torch.rand(ql, kl, generator=g) < density
        if kl > 300:
            m[: ql // 2, 128:256] = False  # tile 1 absent for half the rows
        if kl > 1100:
            m[ql // 3 :, :512] = False  # the first chunk absent for the later rows
            m[: ql // 3, 1024:] = (
                False  # the chunks past the second absent for the others
            )
        if ql >= 4:
            m[1] = False  # no visible key
            m[2] = False
            m[2, kl - 1] = True  # the last key alone
        masks.append(m)
    return masks


class _GraphPrefillMasked(_GraphPrefill):
    """``_GraphPrefill`` built with ``custom_mask_buf`` / ``mask_indptr_buf``: every plan brings the batch's flat mask."""

    def __init__(self, pr, max_rows, mask_bytes, window_left=-1, lse=None):
        super().__init__(pr, max_rows, window_left=window_left, lse=lse)
        dev = pr.device
        self.mask_buf = torch.zeros(mask_bytes, dtype=torch.uint8, device=dev)
        self.mask_indptr_buf = torch.zeros(
            len(pr.kv_lens) + 1, dtype=torch.int32, device=dev
        )
        self.w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(dev),
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=self.qo_buf,
            paged_kv_indptr_buf=self.indptr_buf,
            paged_kv_indices_buf=self.indices_buf,
            paged_kv_last_page_len_buf=self.last_buf,
            custom_mask_buf=self.mask_buf,
            mask_indptr_buf=self.mask_indptr_buf,
            max_total_num_rows=max_rows,
            batch_invariant=True,
        )

    def plan(self, q_lens, kv_lens, masks, **kw):
        pr = self.pr
        indptr, idx, last = _prefix_tables(pr, kv_lens)
        qo = torch.tensor(
            [sum(q_lens[:b]) for b in range(len(q_lens) + 1)], dtype=torch.int32
        )
        opts = dict(
            custom_mask=_flat(masks, pr.device),
            window_left=self.window_left,
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
        opts.update(kw)
        self.w.plan(qo, indptr, idx, last, pr.Hq, pr.Hkv, pr.D, pr.page, **opts)

    def check(self, q_lens, kv_lens, masks, run_kw=None, **kw):
        """Replan, replay, and compare with an eager masked wrapper: the planned rows bit for bit, the rows beyond untouched."""
        self.plan(q_lens, kv_lens, masks, **kw)
        self.launch()
        torch.cuda.synchronize()
        total = sum(q_lens)
        ref = _eager_masked(
            self.pr, self.q, q_lens, kv_lens, masks, self.window_left, run_kw
        )
        ref_out, ref_lse = ref if isinstance(ref, tuple) else (ref, None)
        if ref is not None:
            assert torch.equal(bits(self.out[:total]), bits(ref_out)), (q_lens, kv_lens)
        assert bool((self.out[total:] == self.JUNK).all()), (q_lens, kv_lens)
        if self.lse is not None:
            if ref is not None:
                assert torch.equal(bits(self.lse[:total]), bits(ref_lse))
            assert bool((self.lse[total:] == self.JUNK).all()), (q_lens, kv_lens)
        return self.w._batch_invariant._planned.plan


MASKED_GRAPH_STEPS = (
    # (query lengths, KV lengths) per request slot: more query tokens than keys, Q tiles of 128 rows and more, slots
    # without rows, prefixes across 512-key chunks, a nearly empty batch, an empty one, the first batch again
    ([300, 200, 150, 50], [300, 1200, 150, 2600]),
    ([5, 0, 130, 0], [600, 0, 2900, 0]),
    ([64, 64, 64, 64], [513, 2049, 1, 3000]),
    ([0, 0, 1, 0], [0, 0, 77, 0]),
    ([0, 0, 0, 0], [0, 0, 0, 0]),
    ([300, 200, 150, 50], [300, 1200, 150, 2600]),
)


@needs_device
@pytest.mark.parametrize("page", [1, 16])
@pytest.mark.parametrize("D,Hq,Hkv", [(64, 32, 8), (128, 32, 8), (256, 8, 8)])
def test_cuda_graph_masked_prefill_replans_equal_eager(D, Hq, Hkv, page):
    """Custom masks under ``use_cuda_graph=True``: one capture, then a ``plan(custom_mask=...)`` with other lengths and another
    mask before every replay. Every plan's rows have the bits of an eager masked wrapper on the same batch -- rows, tiles
    and leading chunks without a visible key included --, the rows beyond the plan are untouched, the kernel is the row
    body of the ``key_set`` mode for every plan and the LSE member follows (``-inf`` for a row without a key)."""
    pr = Problem([1] * 4, [3000] * 4, Hq, Hkv, D, page, seed=61)
    for lse in (None, {}):
        gp = _GraphPrefillMasked(pr, 700, 1 << 20, lse=lse)
        run_kw = None if lse is None else LSE
        for i, (q_lens, kv_lens) in enumerate(MASKED_GRAPH_STEPS):
            masks = _slot_masks(q_lens, kv_lens, seed=i)
            gp.check(q_lens, kv_lens, masks, run_kw=run_kw)
        d = gp.w._batch_invariant
        assert d._planned.mask_mode == "key_set" and d._masked
        assert d._fixed.n_pad == 0 and d._fixed.key_table is not None
        if lse is not None:
            masks = _slot_masks(*MASKED_GRAPH_STEPS[0], seed=9)
            gp.check(*MASKED_GRAPH_STEPS[0], masks, run_kw=run_kw)
            assert bool((gp.lse[1] == float("-inf")).all())
    # the classes the key-set class contains, on the captured graph: an all-ones mask is the non-causal class and a
    # causal-range mask the causal class
    q_lens, kv_lens = [100, 7, 300, 0], [300, 40, 300, 0]
    ones = [
        torch.ones(ql, kl, dtype=torch.bool)
        for ql, kl in zip(q_lens, kv_lens, strict=True)
    ]
    gp.check(q_lens, kv_lens, ones, run_kw=run_kw)
    total = sum(q_lens)
    nc = _eager_prefill(pr, gp.q, q_lens, kv_lens, causal=False)
    assert torch.equal(bits(gp.out[:total]), bits(nc))
    tri = [
        torch.arange(kl)[None, :] <= (kl - ql) + torch.arange(ql)[:, None]
        for ql, kl in zip(q_lens, kv_lens, strict=True)
    ]
    gp.check(q_lens, kv_lens, tri, run_kw=run_kw)
    assert torch.equal(
        bits(gp.out[:total]), bits(_eager_prefill(pr, gp.q, q_lens, kv_lens))
    )


@needs_device
def test_cuda_graph_masked_prefill_window_and_unit_kinds():
    """A window with a mask under ``use_cuda_graph=True`` is ANDed into the key bits (and frozen with the wrapper); and the
    fixed launch of the ``key_set`` mode under every unit kind and fold placement, plan after plan on one captured graph:
    fused, split with in-kernel folds and with the fixup kernel, with chunks that hold no visible key."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine

    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=62)
    gp = _GraphPrefillMasked(pr, 400, 1 << 20, window_left=700)
    for i, (q_lens, kv_lens) in enumerate(
        (([200, 100, 100], [3000, 1500, 700]), ([40, 0, 9], [300, 0, 129]))
    ):
        gp.check(
            q_lens, kv_lens, _slot_masks(q_lens, kv_lens, seed=20 + i, density=0.8)
        )
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="window_left"):
        gp.plan(
            [1, 1, 1], [8, 4, 77], _slot_masks([1, 1, 1], [8, 4, 77], 1), window_left=-1
        )
    # the engine's fixed launch, the unit kind and the fold placement chosen per plan
    dev = pr.device
    k, v = pr.cache("NHD")
    max_rows = 400
    g = torch.Generator(device="cpu").manual_seed(5)
    q = (torch.randn(max_rows, 32, 128, generator=g) * 1.5).to(torch.bfloat16).to(dev)
    cfg = engine.default_config(D=128)
    key_buffer = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
    fixed = engine.FixedLaunch(
        3,
        None,
        32,
        8,
        128,
        16,
        cfg,
        workspace(dev),
        dev,
        max_rows=max_rows,
        mask_mode="key_set",
        key_buffer=key_buffer,
    )
    indices_buf = torch.zeros(pr.kv_indices.numel(), dtype=torch.int32, device=dev)
    out = torch.empty_like(q)
    graph = None
    kinds = set()
    for n, (q_lens, kv_lens, policy, merge) in enumerate(
        (
            ([200, 100, 100], [3000, 1500, 700], "split", "auto"),
            ([40, 0, 9], [300, 0, 129], "split", "fixup"),
            ([100, 200, 100], [3000, 3000, 3000], "fused", "auto"),
            ([3, 300, 1], [513, 2049, 64], "split", "inkernel"),
            ([200, 100, 100], [3000, 1500, 700], "split", "fixup"),
        )
    ):
        masks = _slot_masks(q_lens, kv_lens, seed=30 + n)
        indptr, idx, last = _prefix_tables(pr, kv_lens)
        qo = torch.tensor([sum(q_lens[:b]) for b in range(4)], dtype=torch.int32)
        planned = engine.plan_attention(
            qo,
            indptr,
            last,
            32,
            8,
            128,
            16,
            -1,
            replace(cfg, split_policy=policy, merge=merge),
            fixed=fixed,
            key_mask=_flat(masks, dev),
        )
        indices_buf[: idx.numel()].copy_(idx)
        plan = planned.plan
        kinds.add((bool(plan.num_groups), bool(plan.num_fixup_groups)))
        args = (planned, q, k, v, fixed.kv_indptr, indices_buf, 1.0 / math.sqrt(128))
        if graph is None:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                engine.run_attention(*args, out=out)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=s):
                    engine.run_attention(*args, out=out)
            torch.cuda.synchronize()
        out.fill_(3.0)
        graph.replay()
        torch.cuda.synchronize()
        total = sum(q_lens)
        ref = _eager_masked(pr, q, q_lens, kv_lens, masks)
        assert torch.equal(bits(out[:total]), bits(ref)), (q_lens, policy, merge)
        assert bool((out[total:] == 3.0).all())
    assert kinds == {(False, False), (True, False), (True, True)}


@needs_device
def test_cuda_graph_masked_prefill_contract():
    """The contract of custom masks under ``use_cuda_graph=True``: the mask buffer decides for the wrapper's lifetime
    (a plan without a mask raises, a wrapper without the buffer refuses a mask as the regular wrapper does), the capacity
    is the buffer's size in the class's layout, a packed mask, sinks and a mask of another size raise, the buffers the
    kernels read may not be an output, and a refused plan leaves the last plan's replay in place."""
    E = bi.BatchInvariantUnsupportedError
    assert tuple(bi.ATTENTION_CUDA_GRAPH_CUSTOM_MASK_WRAPPERS) == WRAPPERS[1:2]
    assert "ATTENTION_CUDA_GRAPH_CUSTOM_MASK_WRAPPERS" in bi.__all__
    assert set(bi.ATTENTION_CUDA_GRAPH_CUSTOM_MASK_WRAPPERS) <= set(
        bi.ATTENTION_CUDA_GRAPH_WRAPPERS
    )
    from flashinfer.attention.batch_invariant import engine

    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=63)
    q_lens, kv_lens = [10, 7, 30], [300, 40, 129]
    masks = _slot_masks(q_lens, kv_lens, seed=3)
    _, _, _, need = engine.key_set_layout(q_lens, kv_lens)
    gp = _GraphPrefillMasked(pr, 64, 64 * need)
    gp.check(q_lens, kv_lens, masks)  # exactly the capacity
    good = bits(gp.out).clone()
    big_q, big_kv = [10, 7, 30], [300, 40, 257]
    with pytest.raises(ValueError, match="custom_mask_buf"):
        gp.plan(big_q, big_kv, _slot_masks(big_q, big_kv, seed=4))
    with pytest.raises(E, match="without a custom mask"):
        _GraphPrefill.plan(gp, q_lens, kv_lens)
    with pytest.raises(E, match="packed_custom_mask"):
        gp.plan(q_lens, kv_lens, masks, packed_custom_mask=_packed(masks, pr.device))
    with pytest.raises(E, match="sink"):
        gp.plan(q_lens, kv_lens, masks, has_sinks=True)
    with pytest.raises(E, match="custom_mask"):
        gp.plan(q_lens, kv_lens, [m[:, :-1] for m in masks])
    cache = pr.cache("NHD")
    with pytest.raises(E, match="sink"):
        gp.w.run(gp.q, cache, sinks=torch.zeros(32, device=pr.device))
    gp.launch()
    torch.cuda.synchronize()
    assert torch.equal(bits(gp.out), good)
    # a first plan without a mask on a wrapper built with the buffer, and a mask on a wrapper built without it
    fresh = _GraphPrefillMasked(pr, 64, 1 << 16)
    with pytest.raises(E, match="without a custom mask"):
        _GraphPrefill.plan(fresh, q_lens, kv_lens)
    assert fresh.w._batch_invariant._fixed is None
    fresh.check(q_lens, kv_lens, masks)
    lse = fresh.mask_buf.view(torch.float32)[: 64 * 32].view(64, 32)
    with pytest.raises(E, match="lse buffer"):
        fresh.w.run(fresh.q, cache, return_lse=True, lse=lse)
    plain = _GraphPrefill(pr, 64)
    with pytest.raises(ValueError, match="custom_mask_buf must be initialized"):
        _GraphPrefillMasked.plan(plain, q_lens, kv_lens, masks)
    assert plain.w._batch_invariant._fixed is None
    plain.check(q_lens, kv_lens)
    # the buffer's dtype and device are the constructor's to refuse; the decode wrapper has no mask buffer
    with pytest.raises(E, match="custom_mask_buf"):
        flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(pr.device),
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=gp.qo_buf,
            paged_kv_indptr_buf=gp.indptr_buf,
            paged_kv_indices_buf=gp.indices_buf,
            paged_kv_last_page_len_buf=gp.last_buf,
            custom_mask_buf=torch.zeros(1024, dtype=torch.int32, device=pr.device),
            mask_indptr_buf=gp.mask_indptr_buf,
            batch_invariant=True,
        )


# ------------------------------------------------------------------------------------------------------ the graph follow-ups on the masked path
@pytest.mark.cpu_only
def test_array_planner_key_set_mode_keeps_its_own_query_lengths():
    """The same-shape shortcut under the ``key_set`` mode compares against the planner's own copy of the query lengths: a
    caller that reuses its array for the next batch gets that batch's tables, with that batch's visibility rows."""
    import numpy as np

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant import plan as P

    kv_lens = np.array([700, 700, 300])
    q_lens = np.array([8, 8, 0])

    def rows(q):
        return engine.key_set_layout(q, kv_lens)[2]

    kw = dict(mask_mode="key_set")
    first = P.build_array_plan(q_lens, kv_lens, 8, 8, 128, vis_rows=rows(q_lens), **kw)
    assert first.shape[1] is not q_lens
    q_lens[:] = [8, 4, 8]  # the caller's array, reused in place
    again = P.build_array_plan(
        q_lens, kv_lens, 8, 8, 128, vis_rows=rows(q_lens), previous=first, **kw
    )
    fresh = P.build_array_plan(
        np.array([8, 4, 8]), kv_lens, 8, 8, 128, vis_rows=rows(q_lens), **kw
    )
    assert again.desc == fresh.desc and again.groups == fresh.groups
    assert {d[P.F_REQ] for d in again.desc} == {0, 1, 2}
    assert not first.same_shape(again.shape)
    # the layout's rows are a function of what the key holds: a same-shape plan has the same visibility rows
    grown = kv_lens + 1
    hit = P.build_array_plan(
        q_lens, grown, 8, 8, 128, vis_rows=rows(q_lens), previous=again, **kw
    )
    assert hit.shape is again.shape
    assert (engine.key_set_layout(q_lens, grown)[2] == rows(q_lens)).all()
    assert all(d[P.F_VIS] == rows(q_lens)[d[P.F_REQ]] for d in hit.desc)


@needs_device
@pytest.mark.parametrize("lse", [False, True])
def test_cuda_graph_masked_prefill_rows_and_slots_without_a_key(lse):
    """Every way a row of a masked graph plan can be without a key, plan after plan on one capture: a slot without rows
    (with and without keys named), a request whose mask is all False, single rows without a visible key next to live
    ones. Rows without a visible key are zeros with an LSE of ``-inf``, the others have the eager bits, nothing beyond the
    plan is written; a slot with rows and no key (no pages, or pages whose last-page length is zero) raises and leaves the
    last plan's replay in place."""
    E = bi.BatchInvariantUnsupportedError
    pr = Problem([1] * 4, [3000] * 4, 32, 8, 128, 16, seed=71)
    gp = _GraphPrefillMasked(pr, 256, 1 << 18, lse={} if lse else None)
    run_kw = LSE if lse else None
    steps = (
        ([16, 16, 16, 16], [700, 40, 1300, 513]),
        (
            [16, 0, 16, 0],
            [700, 40, 1300, 0],
        ),  # slots without rows, with keys and without
        ([0, 0, 16, 0], [0, 0, 77, 0]),
        ([16, 16, 16, 16], [700, 40, 1300, 513]),
    )
    for i, (q_lens, kv_lens) in enumerate(steps):
        g = torch.Generator(device="cpu").manual_seed(100 + i)
        masks = [
            torch.rand(ql, kl, generator=g) < 0.5
            for ql, kl in zip(q_lens, kv_lens, strict=True)
        ]
        if q_lens[0]:
            masks[0][:] = (
                False  # a request with rows and keys and no visible key at all
            )
        if q_lens[2]:
            masks[2][3] = False  # one row without a visible key among live ones
            masks[2][5] = False
            masks[2][5, -1] = True  # the last key alone
        gp.check(q_lens, kv_lens, masks, run_kw=run_kw)
        off = 0
        for ql, m in zip(q_lens, masks, strict=True):
            empty = (~m.any(-1)).to(pr.device)
            assert bool((bits(gp.out[off : off + ql][empty]) == 0).all())
            if lse:
                assert bool((gp.lse[off : off + ql][empty] == float("-inf")).all())
                assert bool(torch.isfinite(gp.lse[off : off + ql][~empty]).all())
            off += ql
    good = bits(gp.out).clone()
    q_lens, kv_lens = [16, 16, 16, 16], [700, 0, 1300, 513]
    masks = [
        torch.ones(ql, kl, dtype=torch.bool)
        for ql, kl in zip(q_lens, kv_lens, strict=True)
    ]
    with pytest.raises(E, match="no key"):
        gp.plan(q_lens, kv_lens, masks)
    # pages whose last-page length is zero hold no key either: the planner's own key count decides
    indptr, idx, last = _prefix_tables(pr, [700, 16, 1300, 513])
    last = last.clone()
    last[1] = 0
    qo = torch.tensor([0, 16, 32, 48, 64], dtype=torch.int32)
    with pytest.raises(E, match="no key"):
        gp.w.plan(
            qo,
            indptr,
            idx,
            last,
            pr.Hq,
            pr.Hkv,
            pr.D,
            pr.page,
            custom_mask=_flat(masks, pr.device),
            q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16,
        )
    gp.launch()
    torch.cuda.synchronize()
    assert torch.equal(bits(gp.out), good)


@needs_device
@pytest.mark.parametrize("where", ["host", "device"])
@pytest.mark.parametrize("masked", [False, True])
def test_cuda_graph_prefill_reads_last_page_lengths_at_one_key_pages(masked, where):
    """The paged prefill wrappers under ``use_cuda_graph=True`` have no fast replan: every ``plan()`` reads the last-page
    lengths, on the host or on the device, at page size 1 as at any other, with and without a custom mask. ``n`` pages
    with last-page length 0 are ``n - 1`` keys (the bits of an eager wrapper over those keys; a mask is sized for them),
    a slot without rows whose one page holds no key is planned, and a slot with rows whose one page holds no key raises
    and leaves the last plan's replay in place."""
    E = bi.BatchInvariantUnsupportedError
    pr = Problem([1] * 4, [600] * 4, 16, 8, 128, 1, seed=83)
    gp = _GraphPrefillMasked(pr, 256, 1 << 18) if masked else _GraphPrefill(pr, 256)
    dev = "cpu" if where == "host" else pr.device

    def masks_of(q_lens, kv_lens, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        return [
            torch.rand(ql, kl, generator=g) < 0.5
            for ql, kl in zip(q_lens, kv_lens, strict=True)
        ]

    def plan(q_lens, slots, masks):
        qo = torch.tensor(
            [sum(q_lens[:b]) for b in range(len(q_lens) + 1)],
            dtype=torch.int32,
            device=dev,
        )
        opts = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
        if masked:
            opts.update(custom_mask=_flat(masks, pr.device))
        else:
            opts.update(causal=True)
        gp.w.plan(
            qo, *_page_tables(pr, slots, dev), pr.Hq, pr.Hkv, pr.D, pr.page, **opts
        )

    def check(q_lens, slots, kv_lens, seed):
        masks = masks_of(q_lens, kv_lens, seed)
        plan(q_lens, slots, masks)
        gp.launch()
        torch.cuda.synchronize()
        total = sum(q_lens)
        if masked:
            ref = _eager_masked(pr, gp.q, q_lens, kv_lens, masks)
        else:
            ref = _eager_prefill(pr, gp.q, q_lens, kv_lens)
        assert torch.equal(bits(gp.out[:total]), bits(ref)), (q_lens, slots)
        assert bool((gp.out[total:] == gp.JUNK).all()), (q_lens, slots)

    q_lens, kv_lens = [16, 16, 16, 16], [300, 40, 129, 64]
    first = masks_of(q_lens, kv_lens, 1)
    if masked:
        gp.check(q_lens, kv_lens, first)
    else:
        gp.check(q_lens, kv_lens)
    # n pages whose last holds no key: n - 1 keys
    check(q_lens, [(300, 1), (40, 1), (130, 0), (64, 1)], kv_lens, 2)
    check(q_lens, [(301, 0), (40, 1), (129, 1), (65, 0)], kv_lens, 3)
    # a slot without rows whose one page holds no key
    check([16, 0, 16, 16], [(300, 1), (1, 0), (129, 1), (64, 1)], [300, 0, 129, 64], 4)
    good = bits(gp.out).clone()
    # a slot with rows whose one page holds no key
    with pytest.raises(E):
        plan(
            q_lens,
            [(300, 1), (1, 0), (129, 1), (64, 1)],
            masks_of(q_lens, [300, 0, 129, 64], 5),
        )
    gp.launch()
    torch.cuda.synchronize()
    assert torch.equal(bits(gp.out), good)


@needs_device
@pytest.mark.parametrize("failure", ["capacity", "size", "no_mask", "engine"])
def test_cuda_graph_masked_failed_first_plan_leaves_the_wrapper_unplanned(
    failure, monkeypatch
):
    """A first plan of a masked graph wrapper that fails -- a mask beyond the buffer's capacity, a mask of another size, no
    mask at all, or an error inside the planner -- leaves the wrapper as it was built: no launch, no row capacity, no
    frozen option; the next correct plan (with other lengths and more rows than the failed one) is the first plan, and it
    captures and replays with the eager bits. The same failure on a later plan leaves that plan's replay in place."""
    from flashinfer.attention.batch_invariant import engine

    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=72)
    q_lens, kv_lens = [10, 7, 30], [300, 40, 129]
    masks = _slot_masks(q_lens, kv_lens, seed=3)
    _, _, _, need = engine.key_set_layout(q_lens, kv_lens)
    big_q, big_kv = [10, 7, 30], [300, 40, 2000]
    big = _slot_masks(big_q, big_kv, seed=4)

    def fail(gp):
        if failure == "capacity":
            with pytest.raises(ValueError, match="custom_mask_buf"):
                gp.plan(big_q, big_kv, big)
        elif failure == "size":
            with pytest.raises(bi.BatchInvariantUnsupportedError, match="custom_mask"):
                gp.plan(q_lens, kv_lens, [m[:-1] for m in masks])
        elif failure == "no_mask":
            with pytest.raises(
                bi.BatchInvariantUnsupportedError, match="without a custom mask"
            ):
                _GraphPrefill.plan(gp, q_lens, kv_lens)
        else:
            real = engine.plan_attention

            def failing(*args, **kw):
                real(
                    *args, **kw
                )  # the launch's tables and the key bits are written, then the plan fails
                raise RuntimeError("planner failure")

            monkeypatch.setattr(engine, "plan_attention", failing)
            with pytest.raises(RuntimeError, match="planner failure"):
                gp.plan(
                    [3, 3, 3], [300, 40, 129], _slot_masks([3, 3, 3], [300, 40, 129], 5)
                )
            monkeypatch.setattr(engine, "plan_attention", real)

    gp = _GraphPrefillMasked(pr, 64, 64 * need)
    gp.w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device),
        "NHD",
        use_cuda_graph=True,
        qo_indptr_buf=gp.qo_buf,
        paged_kv_indptr_buf=gp.indptr_buf,
        paged_kv_indices_buf=gp.indices_buf,
        paged_kv_last_page_len_buf=gp.last_buf,
        custom_mask_buf=gp.mask_buf,
        mask_indptr_buf=gp.mask_indptr_buf,
        batch_invariant=True,  # no declared row capacity: the first successful plan's rows
    )
    d = gp.w._batch_invariant
    fail(gp)
    assert d._fixed is None and d._frozen_plan is None and d._planned is None
    assert d._max_rows is None and not d._masked
    gp.check(q_lens, kv_lens, masks)  # more rows than the failed engine plan had
    assert d._max_rows == sum(q_lens) and d._masked
    good = bits(gp.out).clone()
    if (
        failure != "engine"
    ):  # refused before anything is written: the last plan's replay is in place
        fail(gp)
        gp.launch()
        torch.cuda.synchronize()
        assert torch.equal(bits(gp.out), good)
    gp.check([10, 0, 30], [300, 0, 129], [masks[0], masks[1][:0, :0], masks[2]])


@needs_device
def test_cuda_graph_masked_fixed_launch_capacities_at_the_verify_shape():
    """The fixed launch of the ``key_set`` mode holds any plan of the verify shape within its capacities: 64 requests of 16
    draft rows over a 32K-key prefix, where splitting every unit into its 65 chunks would need far more units and fixup
    groups than the launch has -- the planner keeps units fused to fit, under every unit kind and fold placement asked
    for; a fixup group costs at least two units, so the groups stay within half the unit capacity and within the Q tiles.
    Then a many-chunk batch under the fixup kernel on a captured graph has the eager bits."""
    from dataclasses import replace

    from flashinfer.attention.batch_invariant import engine
    from flashinfer.attention.batch_invariant import plan as P

    dev = torch.device("cuda")
    B, draft, prefix, Hq, Hkv, D = 64, 16, 32768, 32, 8, 128
    L = prefix + draft
    cfg = engine.default_config(D=D)
    _, _, _, need = engine.key_set_layout([draft] * B, [L] * B)
    key_buffer = torch.zeros(64 * need, dtype=torch.uint8, device=dev)
    fixed = engine.FixedLaunch(
        B,
        None,
        Hq,
        Hkv,
        D,
        1,
        cfg,
        workspace(dev),
        dev,
        max_rows=B * draft,
        mask_mode="key_set",
        key_buffer=key_buffer,
    )
    tiles = B * Hkv
    assert fixed.n_pad == 0 and fixed.key_rows_cap == need
    assert fixed.fixup_cap == min(fixed.group_cap, fixed.unit_cap // 2)
    assert fixed.group_cap >= tiles and fixed.unit_cap >= tiles
    qo = torch.arange(0, B + 1, dtype=torch.int32) * draft
    mask = torch.ones(B * draft * L, dtype=torch.bool, device=dev)
    seen = set()
    for kv_len in (L, 4096 + draft, 513, 16):
        indptr = torch.arange(0, B + 1, dtype=torch.int32) * kv_len
        last = torch.ones(B, dtype=torch.int32)
        for policy, merge in (
            ("auto", "auto"),
            ("split", "fixup"),
            ("split", "inkernel"),
            ("fused", "auto"),
        ):
            planned = engine.plan_attention(
                qo,
                indptr,
                last,
                Hq,
                Hkv,
                D,
                1,
                -1,
                replace(cfg, split_policy=policy, merge=merge),
                fixed=fixed,
                key_mask=mask[: B * draft * kv_len],
            )
            plan = planned.plan
            assert plan.num_units <= fixed.unit_cap, (kv_len, policy, merge)
            assert plan.num_groups <= fixed.group_cap
            assert plan.num_fixup_groups <= fixed.fixup_cap
            assert plan.ws_rows <= fixed.row_budget
            assert {d[P.F_REQ] for d in plan.desc} == set(range(B))
            assert all(d[P.F_ROWS] == draft * (Hq // Hkv) for d in plan.desc)
            seen.add((kv_len, bool(plan.num_groups), bool(plan.num_fixup_groups)))
    torch.cuda.synchronize()
    # splitting every unit of the longest prefix into its 65 chunks is far beyond the capacity: those plans stay fused;
    # the two-chunk prefix splits, into fixup groups too, within it
    assert not any(kv == L and groups for kv, groups, _ in seen)
    assert (16, False, False) in seen
    if (
        fixed.unit_cap >= 2 * tiles
    ):  # room for every tile of the two-chunk prefix as two units
        assert (513, True, True) in seen
    del fixed, key_buffer, mask
    # many-chunk prefixes under the fixup kernel on a captured graph: the eager bits
    pr = Problem([1] * 8, [9000] * 8, 32, 8, 64, 1, seed=73)
    gp = _GraphPrefillMasked(pr, 8 * 16, 1 << 20)
    folded = 0
    for i, (q_lens, kv_lens) in enumerate(
        (
            ([16] * 8, [8208] * 8),
            ([16] * 8, [8208, 600, 4100, 16, 9000, 513, 2049, 1300]),
            # one live slot: few Q tiles, so the planner splits them and the fixup kernel folds 17 chunks per group
            ([16] + [0] * 7, [8208] + [0] * 7),
            ([0, 16, 0, 16, 0, 0, 0, 0], [0, 9000, 0, 4100, 0, 0, 0, 0]),
        )
    ):
        plan = gp.check(
            q_lens, kv_lens, _slot_masks(q_lens, kv_lens, seed=40 + i, density=0.9)
        )
        folded += plan.num_fixup_groups
    assert folded > 0  # the fixup kernel of the fixed launch folded masked groups


@needs_device
@pytest.mark.parametrize("stage", ["size", "capacity", "prepare", "fill"])
def test_cuda_graph_masked_replan_is_a_transaction(stage, monkeypatch):
    """A replan of a masked graph wrapper either takes effect whole or not at all: a failure while the mask is checked
    (its size, the buffer's capacity), while its key bits are prepared (the scratch allocation) or while the unit tables
    are staged leaves what the captured launch reads -- the unit tables, the key bits, the page table -- as the last plan
    left them, so the next replay has that plan's bits, and a correct replan then works. Without the order (prepare
    first, publish last) a failure after the unit tables were written replayed the new units over the old key bits."""
    from flashinfer.attention.batch_invariant import engine

    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=74)
    q_lens, kv_lens = [10, 7, 30], [300, 40, 129]
    masks = _slot_masks(q_lens, kv_lens, seed=3)
    _, _, _, need = engine.key_set_layout(q_lens, kv_lens)
    # another batch on other key tiles, other units and other key bits; it fits the buffer except in the capacity case
    new_q, new_kv = [30, 10, 7], [129, 700, 513]
    new = _slot_masks(new_q, new_kv, seed=5)
    _, _, _, new_need = engine.key_set_layout(new_q, new_kv)
    assert new_need > need
    gp = _GraphPrefillMasked(pr, 64, 64 * (need if stage == "capacity" else new_need))
    gp.check(q_lens, kv_lens, masks)
    good = bits(gp.out).clone()
    d = gp.w._batch_invariant
    fixed, planned = d._fixed, d._planned
    torch.cuda.synchronize()
    snapshot = [
        t.clone()
        for t in (
            fixed.table,
            fixed.key_words,
            gp.indptr_buf,
            gp.indices_buf,
            gp.last_buf,
        )
    ]
    boom = RuntimeError("CUDA out of memory (injected)")

    def raising(*args, **kw):
        raise boom

    if stage == "size":
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="custom_mask"):
            gp.plan(new_q, new_kv, [m[:-1] for m in new])
    elif stage == "capacity":
        with pytest.raises(ValueError, match="custom_mask_buf"):
            gp.plan(new_q, new_kv, new)
    else:
        if stage == "prepare":
            monkeypatch.setattr(engine, "prepare_key_words", raising)
        elif stage == "fill":
            monkeypatch.setattr(engine.FixedLaunch, "fill", raising)
        with pytest.raises(RuntimeError, match="injected"):
            gp.plan(new_q, new_kv, new)
        monkeypatch.undo()
    torch.cuda.synchronize()
    assert d._planned is planned and d._fixed is fixed
    # nothing the captured launch reads moved
    now = (fixed.table, fixed.key_words, gp.indptr_buf, gp.indices_buf, gp.last_buf)
    for before, after in zip(snapshot, now, strict=True):
        assert torch.equal(before, after)
    gp.launch()
    torch.cuda.synchronize()
    assert torch.equal(bits(gp.out), good)
    # a correct replan afterwards is whole again
    if stage == "capacity":
        gp.check(q_lens, kv_lens, _slot_masks(q_lens, kv_lens, seed=6))
    else:
        gp.check(new_q, new_kv, new)
    gp.check(q_lens, kv_lens, masks)
    assert torch.equal(bits(gp.out), good)


@needs_device
def test_cuda_graph_mask_buffer_may_not_share_bytes_with_other_buffers():
    """The mask buffer of a graph wrapper is written at every plan and read by the captured kernels: one that shares bytes
    with the wrapper's page-table buffers, its query or mask indptr buffer or its float workspace is refused when the
    wrapper is built (disjoint slices of one allocation are accepted, as is one mask buffer under several wrappers), and
    an ``out`` or ``lse`` that shares bytes with it is refused at ``run()``."""
    E = bi.BatchInvariantUnsupportedError
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=75)
    dev = pr.device
    arena = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
    ws = workspace(dev)

    def build(mask_buf):
        return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            ws,
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=arena[0:4],
            paged_kv_indptr_buf=arena[16:20],
            paged_kv_indices_buf=arena[64:1024],
            paged_kv_last_page_len_buf=arena[32:35],
            custom_mask_buf=mask_buf,
            mask_indptr_buf=arena[48:52],
            batch_invariant=True,
        )

    u8 = arena.view(torch.uint8)
    for name, lo in (
        ("qo_indptr_buf", 0),
        ("paged_kv_indptr_buf", 16 * 4),
        ("paged_kv_last_page_len_buf", 32 * 4),
        ("mask_indptr_buf", 48 * 4),
        ("paged_kv_indices_buf", 64 * 4),
        ("paged_kv_indices_buf", 1023 * 4),  # the last element alone
    ):
        with pytest.raises(E, match=name):
            build(u8[lo : lo + 8])
    with pytest.raises(E, match="workspace"):
        build(ws.view(torch.uint8)[1024 : 1024 + 4096])
    # disjoint slices of the same allocation, and the same mask buffer under a second wrapper
    shared = u8[4096 * 4 : 4096 * 4 + (1 << 15)]
    a, b = build(shared), build(shared)
    assert a._batch_invariant._mask_buffer is b._batch_invariant._mask_buffer
    # a workspace given after construction is held to the same rule, and a refused one leaves the workspace in place
    inside = shared[1024 : 1024 + (1 << 12)]
    with pytest.raises(E, match="custom_mask_buf"):
        a.reset_workspace_buffer(
            inside, torch.empty(8 << 20, dtype=torch.uint8, device=dev)
        )
    assert a._batch_invariant.workspace is ws
    # an output or an LSE buffer inside the mask buffer
    gp = _GraphPrefillMasked(pr, 64, 1 << 20)
    q_lens, kv_lens = [10, 7, 30], [300, 40, 129]
    gp.check(q_lens, kv_lens, _slot_masks(q_lens, kv_lens, seed=3))
    good = bits(gp.out).clone()
    cache = pr.cache("NHD")
    for start in (
        0,
        1 << 19,
    ):  # over the words the plan wrote, and over the rest of the buffer
        out = gp.mask_buf[start : start + gp.q.numel() * 2].view(torch.bfloat16)
        with pytest.raises(E, match="custom mask buffer"):
            gp.w.run(gp.q, cache, out=out.view_as(gp.q))
        lse = gp.mask_buf[start : start + 64 * 32 * 4].view(torch.float32)
        with pytest.raises(E, match="lse buffer"):
            gp.w.run(gp.q, cache, return_lse=True, lse=lse.view(64, 32))
    gp.launch()
    torch.cuda.synchronize()
    assert torch.equal(bits(gp.out), good)


@pytest.mark.cpu_only
def test_engine_entry_points_refuse_what_they_would_otherwise_ignore():
    """The engine's own entry points, for callers below the wrappers: a ``key_mask`` without a fixed launch (it would be
    ignored: an eager plan takes ``key_sets``), ranges that are not integers, sinks in the terms of a class whose keys
    are data (whatever the row's keys), an ``out`` inside the plan's tables; and the key sets' summary holds an entry for
    every packed query token, also for a request without keys that the planner skips."""
    from flashinfer.attention.batch_invariant import engine, spec
    from flashinfer.attention.batch_invariant import plan as P

    one = (_i32([0, 3]), _i32([0, 300]), None, 4, 2, 128, 1, -1, None, None, "cpu")
    mask = torch.ones(900, dtype=torch.bool)
    with pytest.raises(ValueError, match="key_mask"):
        engine.plan_attention(*one, ragged=True, key_mask=mask)
    for bad in (
        torch.tensor([[-0.5, 1.5]] * 3),
        torch.ones(3, 2, dtype=torch.bool),
    ):
        with pytest.raises(ValueError, match="integer"):
            engine.plan_attention(*one, ragged=True, ranges=bad)
    S = spec.AttentionSpec(64, T=16, C=32)
    for row in (
        spec.RowSpec(p=0, kv_len=70, keys=frozenset({1})),
        spec.RowSpec(p=40, brange=(50, 60)),
    ):
        with pytest.raises(AssertionError, match="sink"):
            S.output(row, 0, sinks=True)
        with pytest.raises(AssertionError, match="sink"):
            S.lse(row, "log2", sinks=True)
    S.output(spec.RowSpec(p=40), 0, sinks=True)
    S.lse(spec.RowSpec(p=3, causal=False, kv_len=45), "ln", sinks=True)
    # an output inside the descriptor table of the plan
    planned = engine.plan_attention(*one, ragged=True)
    q = torch.zeros(3, 4, 128, dtype=torch.bfloat16)
    k = torch.zeros(300, 2, 128, dtype=torch.bfloat16)
    inside = torch.zeros(3 * 4 * 128 // 2 + 64, dtype=torch.int32)
    planned.desc = inside.view(-1, 16)
    out = inside.view(torch.bfloat16)[: q.numel()].view_as(q)
    with pytest.raises(ValueError, match="tables"):
        engine.run_attention(
            planned,
            q,
            k,
            k.clone(),
            _i32([0, 300]),
            _i32([0]),
            0.1,
            ragged=True,
            out=out,
        )
    # one summary entry per packed query token: the first request has a token and no key
    ks = engine.pack_key_sets([1, 1], [0, 1], torch.ones(1, dtype=torch.bool))
    assert ks.tile_first == [0, 0] and ks.tile_last == [-1, 0]
    packed = torch.tensor([1], dtype=torch.uint8)
    kp = engine.pack_key_sets([1, 1], [0, 1], None, packed)
    assert (kp.tile_first, kp.tile_last) == (ks.tile_first, ks.tile_last)
    plan = P.build_plan(
        [0, 1, 2],
        [0, 0, 1],
        [0, 1],
        8,
        8,
        128,
        1,
        null_requests=True,
        mask_mode="key_set",
        key_tiles=(ks.tile_first, ks.tile_last),
    )
    assert [d[P.F_REQ] for d in plan.desc] == [1] * len(plan.desc) and plan.desc


@needs_device
def test_page_table_metadata_is_one_dimensional_before_anything_is_planned():
    """Page-table metadata that is not one-dimensional (the regular wrappers' contract) is refused before a plan touches
    anything: on a captured graph wrapper the unit tables, the key bits and the page-table buffers are those of the last
    plan and its replay is bit for bit what it was -- without the check, a two-dimensional ``paged_kv_indices`` of the
    right element count failed in the page-table refresh, after the new tables were published. The eager wrappers refuse
    it the same way, and the sizing call of a graph wrapper refuses the packed mask its ``plan()`` refuses."""
    E = bi.BatchInvariantUnsupportedError
    pr = Problem([1] * 3, [3000] * 3, 32, 8, 128, 16, seed=76)
    q_lens, kv_lens = [10, 7, 30], [300, 40, 129]
    masks = _slot_masks(q_lens, kv_lens, seed=3)
    gp = _GraphPrefillMasked(pr, 64, 1 << 16)
    gp.check(q_lens, kv_lens, masks)
    good = bits(gp.out).clone()
    d = gp.w._batch_invariant
    fixed, planned = d._fixed, d._planned
    torch.cuda.synchronize()
    watched = (fixed.table, fixed.key_words, gp.indptr_buf, gp.indices_buf, gp.last_buf)
    snapshot = [t.clone() for t in watched]
    new_q, new_kv = [30, 10, 7], [129, 700, 513]
    new = _slot_masks(new_q, new_kv, seed=5)
    indptr, idx, last = _prefix_tables(pr, new_kv)
    qo = torch.tensor([0, 30, 40, 47], dtype=torch.int32)
    kw = dict(
        custom_mask=_flat(new, pr.device),
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    for bad in (
        (qo, indptr, idx.view(1, -1), last),
        (qo, indptr, idx.view(-1, 1), last),
        (qo, indptr, idx, last.view(1, -1)),
        (qo, indptr.view(-1, 1), idx, last),
        (qo.view(1, -1), indptr, idx, last),
    ):
        with pytest.raises(E, match="one-dimensional"):
            gp.w.plan(*bad, pr.Hq, pr.Hkv, pr.D, pr.page, **kw)
        torch.cuda.synchronize()
        assert d._planned is planned and d._fixed is fixed
        for before, after in zip(snapshot, watched, strict=True):
            assert torch.equal(before, after)
        gp.launch()
        torch.cuda.synchronize()
        assert torch.equal(bits(gp.out), good)
    gp.check(new_q, new_kv, new)  # the same batch with one-dimensional metadata
    sizing = (qo, indptr, idx, last, pr.Hq, pr.Hkv, pr.D, pr.page)
    with pytest.raises(E, match="packed_custom_mask"):
        gp.w.workspace_size(*sizing, packed_custom_mask=_packed(new, pr.device))
    assert gp.w.workspace_size(*sizing, custom_mask=kw["custom_mask"])[0] >= 0
    # eager: refused at plan(), and the previous plan runs on
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device, mb=8), "NHD", batch_invariant=True
    )
    eager_kw = dict(
        causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16
    )
    paged = (pr.qo_indptr, pr.kv_indptr, pr.kv_indices, pr.kv_last)
    w.plan(*paged, pr.Hq, pr.Hkv, pr.D, pr.page, **eager_kw)
    ref = bits(w.run(pr.q, pr.cache("NHD"))).clone()
    with pytest.raises(E, match="one-dimensional"):
        w.plan(
            pr.qo_indptr,
            pr.kv_indptr,
            pr.kv_indices.view(1, -1),
            pr.kv_last,
            pr.Hq,
            pr.Hkv,
            pr.D,
            pr.page,
            **eager_kw,
        )
    assert torch.equal(bits(w.run(pr.q, pr.cache("NHD"))), ref)
