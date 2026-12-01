# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Custom masks of the batch-invariant attention in the shape a serving engine's speculative-decoding verify step calls the
paged prefill wrapper with: ``D`` draft tokens per request over ``prefix + D`` keys, a flat boolean mask of the full
``q x kv`` rectangle per request (every prefix column visible, a tree over the last ``D`` columns), token-level page indices
at page size 1. Bitwise tests against the causal and the non-causal class and across batch compositions, on an eager
wrapper and on a ``use_cuda_graph=True`` wrapper with caller mask buffers that is replanned before every replay."""

import itertools
import math
import os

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

# The one switch of the graph-mode variants (FLASHINFER_BI_MASK_GRAPH): "on" = they must pass, "xfail" = they run and may
# fail, "off" = skipped. A base without graph mode on the batch-invariant paged prefill wrapper skips them whatever it says.
GRAPH_MASKS = os.environ.get("FLASHINFER_BI_MASK_GRAPH", "on")
# The full head / head-dim / draft / page matrix instead of the default subset.
FULL_MATRIX = os.environ.get("FLASHINFER_BI_SPEC_VERIFY_FULL", "0") == "1"

# What a graph-mode wrapper raises on a capacity or frozen-state violation, per violation: the one place to state the type.
# ``ValueError`` where the regular wrapper raises one for the same misuse (``BatchInvariantUnsupportedError`` is a
# ``ValueError``, so that entry admits both), the typed error where the class refuses.
EXPECTED_ERRORS = {
    "mask_over_capacity": ValueError,
    "mask_without_mask_buffer": ValueError,
    "mask_buffer_without_mask": bi.BatchInvariantUnsupportedError,
    "mask_presence_change": bi.BatchInvariantUnsupportedError,
    "packed_mask": bi.BatchInvariantUnsupportedError,
}

PAGED = "BatchPrefillWithPagedKVCacheWrapper"
DTYPES = dict(q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
JUNK = 3.0


def _graph_marks():
    exported = PAGED in getattr(bi, "ATTENTION_CUDA_GRAPH_CUSTOM_MASK_WRAPPERS", ())
    # "on" (the default) runs the graph cases whatever the export says: a missing export then fails them
    # (``test_cuda_graph_custom_mask_capability_is_exported``) instead of skipping the file's graph half
    if not exported and GRAPH_MASKS != "on":
        return [
            pytest.mark.skip(
                reason="no custom masks under use_cuda_graph=True on the paged prefill wrapper"
            )
        ]
    if GRAPH_MASKS == "off":
        return [pytest.mark.skip(reason="FLASHINFER_BI_MASK_GRAPH=off")]
    if GRAPH_MASKS == "xfail":
        return [
            pytest.mark.xfail(
                strict=False, reason="custom masks under use_cuda_graph=True"
            )
        ]
    return []


MODES = [
    pytest.param(False, id="eager"),
    pytest.param(True, id="graph", marks=_graph_marks()),
]


def graph_only(fn):
    for mark in _graph_marks():
        fn = mark(fn)
    return fn


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


def workspace(device, mb=128):
    return torch.empty(mb << 20, dtype=torch.uint8, device=device)


# ------------------------------------------------------------------------------------------------------ problems
class VerifyProblem:
    """``len(prefix_lens)`` requests of a verify step: request ``b`` holds ``prefix_lens[b] + draft`` keys in a paged pool
    (random page table with junk pages in between; request 0's pages are consecutive pool pages, the others' scattered)
    and ``draft`` query rows. A step may take any subset of the requests, in any order, over the first keys of each."""

    def __init__(self, prefix_lens, draft, Hq, Hkv, D, page, seed=0, device="cuda"):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.prefix, self.draft = list(prefix_lens), draft
        self.Hq, self.Hkv, self.D, self.page = Hq, Hkv, D, page
        self.device = torch.device(device)
        self.kv_lens = [p + draft for p in self.prefix]
        n_pages = [-(-L // page) for L in self.kv_lens]
        pool_pages = sum(n_pages) + 7
        run = list(range(3, 3 + n_pages[0]))
        rest = [p for p in range(pool_pages) if p < 3 or p >= 3 + n_pages[0]]
        rest = [rest[i] for i in torch.randperm(len(rest), generator=g).tolist()]
        self.pages, off = [run], 0
        for n in n_pages[1:]:
            self.pages.append(rest[off : off + n])
            off += n
        mk = lambda *shape: (  # noqa: E731
            (torch.randn(*shape, generator=g) * 1.5).to(torch.bfloat16).to(device)
        )
        self.q = mk(len(self.prefix) * draft, Hq, D)
        self.k = mk(pool_pages, page, Hkv, D)
        self.v = mk(pool_pages, page, Hkv, D)

    def cache(self):
        return self.k, self.v

    def keys(self, b, kv_len):
        idx = torch.tensor(self.pages[b], device=self.device)
        shape = (-1, self.Hkv, self.D)
        return self.k[idx].reshape(shape)[:kv_len], self.v[idx].reshape(shape)[:kv_len]

    def rows(self, b, q_len=None):
        q_len = self.draft if q_len is None else q_len
        return self.q[b * self.draft : b * self.draft + q_len]


def tree_block(draft, kind, gen):
    """The ``draft x draft`` block of a verify mask: token ``i`` sees its ancestors and itself. ``tree``: every token after
    the root draws its parent among the earlier tokens (a draft tree in the order a tree drafter emits it); ``chain``: one
    branch (the lower triangle); ``ones``: every draft token."""
    if kind == "ones":
        return torch.ones(draft, draft, dtype=torch.bool)
    m = torch.zeros(draft, draft, dtype=torch.bool)
    for i in range(draft):
        if i:
            parent = (
                i - 1
                if kind == "chain"
                else int(torch.randint(0, i, (1,), generator=gen))
            )
            m[i] = m[parent]
        m[i, i] = True
    return m


class Step:
    """One plan of a verify step: per slot the request of the problem, its query length (``draft``, or 0 for a slot
    without rows), its KV length and its ``(q_len, kv_len)`` boolean mask (prefix columns visible, the tree block last)."""

    def __init__(self, pr, kind="tree", seed=0, reqs=None, prefix=None, q_lens=None):
        self.reqs = list(range(len(pr.prefix))) if reqs is None else list(reqs)
        prefix = [pr.prefix[b] for b in self.reqs] if prefix is None else list(prefix)
        self.q_lens = [pr.draft] * len(self.reqs) if q_lens is None else list(q_lens)
        self.kv_lens = [0 if p is None else p + pr.draft for p in prefix]
        self.masks = []
        for b, ql, p in zip(self.reqs, self.q_lens, prefix, strict=True):
            assert ql in (0, pr.draft) and (p is None or p <= pr.prefix[b])
            assert ql == 0 or p is not None
            gen = torch.Generator(device="cpu").manual_seed(1000 * seed + b)
            m = torch.ones(pr.draft, 0 if p is None else p + pr.draft, dtype=torch.bool)
            if p is not None:
                m[:, p:] = tree_block(pr.draft, kind, gen)
            self.masks.append(m[:ql])
        self.total = sum(self.q_lens)

    def flat(self, device):
        return torch.cat([m.reshape(-1) for m in self.masks]).to(device)

    def q(self, pr):
        return torch.cat(
            [pr.rows(b, ql) for b, ql in zip(self.reqs, self.q_lens, strict=True)]
        ).contiguous()

    def row_slices(self):
        out, off = [], 0
        for ql in self.q_lens:
            out.append(slice(off, off + ql))
            off += ql
        return out

    def tables(self, pr, device):
        """``qo_indptr`` and the page table of the first ``kv_lens[slot]`` keys of every slot's request, on ``device``."""
        indptr, idx, last = [0], [], []
        for b, L in zip(self.reqs, self.kv_lens, strict=True):
            n = -(-L // pr.page)
            idx += pr.pages[b][:n]
            indptr.append(indptr[-1] + n)
            last.append(L - (n - 1) * pr.page if n else 0)
        qo = [sum(self.q_lens[:s]) for s in range(len(self.q_lens) + 1)]
        mk = lambda x: torch.tensor(x, dtype=torch.int32, device=device)  # noqa: E731
        return mk(qo), mk(indptr), mk(idx), mk(last)

    def plan_args(self, pr, device=None):
        tables = self.tables(pr, pr.device if device is None else device)
        return (*tables, pr.Hq, pr.Hkv, pr.D, pr.page)


def reference(pr: VerifyProblem, step: Step):
    """fp64 attention over each row's visible keys (zeros for a row without one): the accuracy yardstick, never the bits."""
    outs = []
    g = pr.Hq // pr.Hkv
    for b, ql, kl, m in zip(
        step.reqs, step.q_lens, step.kv_lens, step.masks, strict=True
    ):
        if ql == 0:
            continue
        q = pr.rows(b, ql).double()
        k, v = (t.double().repeat_interleave(g, dim=1) for t in pr.keys(b, kl))
        m = m.to(pr.device)
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(pr.D)
        p = torch.softmax(s.masked_fill(~m[None], float("-inf")), dim=-1)
        p = torch.where(m.any(-1)[None, :, None], p, torch.zeros_like(p))
        outs.append(torch.einsum("hqk,khd->qhd", p, v))
    return torch.cat(outs)


def close(out, ref):
    err = (out.double() - ref).abs().max().item()
    assert err < 2e-2 + 1e-2 * ref.abs().max().item(), err


# ------------------------------------------------------------------------------------------------------ runners
def eager_wrapper(pr):
    return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
        workspace(pr.device), "NHD", backend="auto", batch_invariant=True
    )


def run_class(pr, step, causal):
    """The causal (bottom-right aligned) or the non-causal class on the step's geometry, without a mask, eagerly."""
    w = eager_wrapper(pr)
    w.plan(*step.plan_args(pr), causal=causal, **DTYPES)
    return w.run(step.q(pr), pr.cache())


def run_eager(pr, step, lse=False):
    w = eager_wrapper(pr)
    w.plan(*step.plan_args(pr), custom_mask=step.flat(pr.device), **DTYPES)
    if lse:
        return w.run(step.q(pr), pr.cache(), return_lse=True)
    return w.run(step.q(pr), pr.cache())


class GraphVerify:
    """A ``use_cuda_graph=True`` batch-invariant paged prefill wrapper as a serving engine builds it for verify: fixed
    request slots, the page-table buffers, a uint8 mask buffer of ``max_tokens * max_context`` zeros and a mask indptr
    buffer. ``run()`` (or the deprecated ``forward()``) is captured once on capacity-shaped ``q`` / ``out``; every later
    step is a ``plan(custom_mask=...)`` followed by a replay of that one graph."""

    def __init__(
        self,
        pr,
        slots,
        max_ctx=None,
        mask_bytes=None,
        with_mask=True,
        lse=False,
        mask_buf=None,
    ):
        dev = pr.device
        self.pr, self.slots = pr, slots
        max_ctx = max(pr.kv_lens) if max_ctx is None else max_ctx
        rows = slots * pr.draft
        mk = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
        self.qo_buf, self.indptr_buf, self.last_buf = (
            mk(slots + 1),
            mk(slots + 1),
            mk(slots),
        )
        self.indices_buf = mk(slots * -(-max_ctx // pr.page) + 8)
        self.mask_buf = (
            torch.zeros(
                rows * max_ctx if mask_bytes is None else mask_bytes,
                dtype=torch.uint8,
                device=dev,
            )
            if mask_buf is None
            else mask_buf
        )
        self.mask_indptr_buf = mk(slots + 1)
        buffers = (
            dict(custom_mask_buf=self.mask_buf, mask_indptr_buf=self.mask_indptr_buf)
            if with_mask
            else {}
        )
        self.w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(dev),
            "NHD",
            backend="auto",
            batch_invariant=True,
            use_cuda_graph=True,
            qo_indptr_buf=self.qo_buf,
            paged_kv_indptr_buf=self.indptr_buf,
            paged_kv_indices_buf=self.indices_buf,
            paged_kv_last_page_len_buf=self.last_buf,
            **buffers,
        )
        self.q = torch.zeros(rows, pr.Hq, pr.D, dtype=torch.bfloat16, device=dev)
        self.out = torch.empty_like(self.q)
        self.lse = (
            torch.empty(rows, pr.Hq, dtype=torch.float32, device=dev) if lse else None
        )
        self.graph = None

    def plan(self, step, device=None, mask=None, **kw):
        """``causal`` is left out, as the engine does; ``mask``: the step's mask already on the device."""
        opts = dict(custom_mask=step.flat(self.pr.device) if mask is None else mask)
        opts.update(DTYPES)
        opts.update(kw)
        self.w.plan(*step.plan_args(self.pr, device), **opts)

    def _call(self, forward_kw):
        cache = self.pr.cache()
        if forward_kw is not None:
            self.out = self.w.forward(self.q, cache, **forward_kw)
        elif self.lse is not None:
            self.w.run(self.q, cache, out=self.out, return_lse=True, lse=self.lse)
        else:
            self.w.run(self.q, cache, out=self.out)

    def launch(self, step, forward_kw=None):
        """Queue the step's query rows and one replay (the capture on the first call); nothing is synchronised."""
        self.q[: step.total].copy_(step.q(self.pr))
        if self.graph is None:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self._call(forward_kw)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=s):
                    self._call(forward_kw)
            torch.cuda.synchronize()
        self.out.fill_(JUNK)
        if self.lse is not None:
            self.lse.fill_(JUNK)
        self.graph.replay()

    def run(self, step, forward_kw=None, **plan_kw):
        """Replan, replay and return the planned rows (the rows beyond are untouched)."""
        self.plan(step, **plan_kw)
        self.launch(step, forward_kw)
        torch.cuda.synchronize()
        assert bool((self.out[step.total :] == JUNK).all())
        out = self.out[: step.total].clone()
        if self.lse is None:
            return out
        assert bool((self.lse[step.total :] == JUNK).all())
        return out, self.lse[: step.total].clone()


def run_masked(pr, step, graph, lse=False):
    """The step with its mask: on a fresh eager wrapper, or planned, captured and replayed on a fresh graph wrapper with
    one slot per request of the step."""
    if not graph:
        return run_eager(pr, step, lse=lse)
    return GraphVerify(pr, len(step.reqs), lse=lse).run(step)


# ------------------------------------------------------------------------------------------------------ the matrix
HEADS = ((32, 8), (8, 8), (64, 8))
DIMS = (64, 128, 256)
DRAFTS = (4, 8, 16)
PAGES = (1, 16, 64)
# prefixes around the 128-key tile and the 512-key chunk boundaries, one key and none
PREFIXES = (700, 1, 2049, 130, 513)


def _cases(default):
    cases = (
        [
            (Hq, Hkv, D, draft, page)
            for (Hq, Hkv), D, draft, page in itertools.product(
                HEADS, DIMS, DRAFTS, PAGES
            )
        ]
        if FULL_MATRIX
        else default
    )
    return [pytest.param(*c, id="h%d:%d-d%d-t%d-p%d" % c) for c in cases]


# (Hq, Hkv, head dim, draft tokens, page size): the serving shape (page 1) under every head config, head dim and draft
# count, and real pages
CASES = _cases(
    [
        (32, 8, 128, 8, 1),
        (32, 8, 64, 4, 1),
        (32, 8, 256, 16, 1),
        (8, 8, 128, 16, 1),
        (64, 8, 128, 4, 1),
        (8, 8, 64, 8, 1),
        (32, 8, 128, 16, 16),
        (64, 8, 64, 8, 16),
        (8, 8, 256, 4, 64),
    ]
)
FEW = _cases(
    [
        (32, 8, 128, 8, 1),
        (32, 8, 64, 16, 1),
        (64, 8, 256, 4, 1),
        (8, 8, 128, 4, 16),
        (32, 8, 64, 8, 64),
    ]
)
ONE_PER_DIM = _cases([(32, 8, 64, 8, 1), (32, 8, 128, 4, 1), (32, 8, 256, 16, 1)])


def problem(Hq, Hkv, D, draft, page, seed, prefixes=PREFIXES):
    return VerifyProblem(prefixes, draft, Hq, Hkv, D, page, seed=seed)


# ------------------------------------------------------------------------------------------------------ tests
@needs_device
@pytest.mark.parametrize("graph", MODES)
@pytest.mark.parametrize("Hq,Hkv,D,draft,page", CASES)
def test_verify_mask_matches_reference(Hq, Hkv, D, draft, page, graph):
    """Tree, chain and all-visible verify masks against the fp64 reference of the masked attention."""
    pr = problem(Hq, Hkv, D, draft, page, seed=41)
    for kind in ("tree", "chain", "ones"):
        step = Step(pr, kind, seed=1)
        out = run_masked(pr, step, graph)
        assert not torch.isnan(out.float()).any()
        close(out, reference(pr, step))


@needs_device
@pytest.mark.parametrize("graph", MODES)
@pytest.mark.parametrize("Hq,Hkv,D,draft,page", CASES)
def test_all_visible_and_chain_masks_equal_the_classes(Hq, Hkv, D, draft, page, graph):
    """A mask with every key visible gives the bits of the non-causal class (``causal=False``, no mask) and a chain mask
    (the lower triangle over the draft tokens) the bits of the causal class with ``q_len = draft`` over the same keys."""
    pr = problem(Hq, Hkv, D, draft, page, seed=42)
    ones, chain = Step(pr, "ones"), Step(pr, "chain")
    assert torch.equal(
        bits(run_masked(pr, ones, graph)), bits(run_class(pr, ones, causal=False))
    )
    assert torch.equal(
        bits(run_masked(pr, chain, graph)), bits(run_class(pr, chain, causal=True))
    )


@needs_device
@pytest.mark.parametrize("graph", MODES)
@pytest.mark.parametrize("body", ["auto", "gather"])
@pytest.mark.parametrize("page", [1, 2, 4])
def test_small_page_masks_run_the_row_body_of_the_split_placement(
    page, body, graph, monkeypatch
):
    """Pages of 1, 2 and 4 keys with units of four live rows -- the geometry whose kernels without a mask are the Swaps
    path's, the gather body where it is selected: a masked step runs the row body of the page size's split placement and
    of the ``key_set`` mode alone, eagerly and as a fixed launch, under either setting of the decode body. Its rows match
    the fp64 reference, and under the all-visible mask they are the bits of the non-causal class, whatever body that
    class's kernel is."""
    import re

    from flashinfer.attention.batch_invariant import engine

    from .test_batch_invariant_attention import _record_kernel_names

    names = _record_kernel_names(monkeypatch)
    pr = problem(8, 8, 128, 4, page, seed=47)
    tree, ones = Step(pr, "tree", seed=3), Step(pr, "ones", seed=3)
    with engine.decode_body(body):
        close(run_masked(pr, tree, graph), reference(pr, tree))
        masked = run_masked(pr, ones, graph)
        bodies = [n for n in names if not n.startswith("attn_fixup_")]
        want = re.compile(
            r"attn_d128_g1_p%d_s\d+_w\d+%s(_hwm)?(_c\d+)?_mk%s"
            % (page, "_spr" if page <= 2 else "_sp", "_cg" if graph else "")
        )
        assert bodies and all(want.fullmatch(n) for n in bodies), bodies
        assert all(
            n.endswith("_mk_cg" if graph else "_mk") for n in names if n not in bodies
        ), names
        names.clear()
        plain = run_class(pr, ones, causal=False)
        assert any(n.startswith("attn_swaps_") for n in names), names
        if body == "gather":
            assert all("_ga" in n for n in names if n.startswith("attn_swaps_")), names
    assert torch.equal(bits(masked), bits(plain))


@needs_device
@pytest.mark.parametrize("graph", MODES)
@pytest.mark.parametrize("Hq,Hkv,D,draft,page", FEW)
def test_tree_mask_batch_permutation_and_subbatch_invariance(
    Hq, Hkv, D, draft, page, graph
):
    """A request's bits under its tree mask do not depend on its position in the batch, on the batch size or on its
    neighbours: alone, permuted and in a sub-batch it gives the bits it has in the full batch."""
    pr = problem(Hq, Hkv, D, draft, page, seed=43)
    full = Step(pr, "tree", seed=2)
    ref = bits(run_masked(pr, full, graph))
    rows = full.row_slices()
    for reqs in ([0], [2], [4], [3, 0, 4, 1, 2], [1, 3]):
        step = Step(pr, "tree", seed=2, reqs=reqs)
        got = bits(run_masked(pr, step, graph))
        for b, sl in zip(reqs, step.row_slices(), strict=True):
            assert torch.equal(got[sl], ref[rows[b]]), (reqs, b)


@needs_device
@pytest.mark.parametrize("graph", MODES)
@pytest.mark.parametrize("Hq,Hkv,D,draft,page", FEW)
def test_request_bits_do_not_depend_on_the_other_requests(
    Hq, Hkv, D, draft, page, graph
):
    """A request's bits are unchanged when the OTHER requests' masks change (other trees, every key visible, no key
    visible) and when their prefix lengths change."""
    pr = problem(Hq, Hkv, D, draft, page, seed=44)
    keep = 2
    base = Step(pr, "tree", seed=3)
    rows = base.row_slices()[keep]
    ref = bits(run_masked(pr, base, graph))[rows]
    others = [b for b in range(len(pr.prefix)) if b != keep]

    def check(step, what):
        assert torch.equal(bits(run_masked(pr, step, graph))[rows], ref), what

    for variant in ("trees", "ones", "none"):
        step = Step(pr, "tree", seed=3)
        other = Step(pr, "ones" if variant == "ones" else "tree", seed=7)
        for b in others:
            step.masks[b] = other.masks[b]
            if variant == "none":
                step.masks[b] = torch.zeros_like(step.masks[b])
        check(step, variant)
    for shrink in (lambda p: p // 2, lambda p: min(p, 127), lambda p: 0):
        prefix = [
            pr.prefix[b] if b == keep else shrink(pr.prefix[b]) for b in base.reqs
        ]
        check(Step(pr, "tree", seed=3, prefix=prefix), prefix)


def _with_masked_rows(pr, seed):
    """A tree step with rows that see no key: two rows of request 0, the last row of request 2 and all of request 3."""
    step = Step(pr, "tree", seed=seed)
    empty = [torch.zeros(pr.draft, dtype=torch.bool) for _ in step.reqs]
    empty[0][[1, pr.draft - 1]] = True
    empty[2][pr.draft - 1] = True
    empty[3][:] = True
    for m, e in zip(step.masks, empty, strict=True):
        m[e] = False
    return step, torch.cat(empty).to(pr.device)


@needs_device
@pytest.mark.parametrize("graph", MODES)
@pytest.mark.parametrize("Hq,Hkv,D,draft,page", ONE_PER_DIM)
def test_fully_masked_rows_are_zero(Hq, Hkv, D, draft, page, graph):
    """A row whose mask hides every key (prefix columns included) is ``+0``; the other rows keep the bits they have
    without the masked rows."""
    pr = problem(Hq, Hkv, D, draft, page, seed=45)
    step, empty = _with_masked_rows(pr, seed=4)
    out = run_masked(pr, step, graph)
    assert not bits(out[empty]).any()
    close(out, reference(pr, step))
    plain = run_masked(pr, Step(pr, "tree", seed=4), graph)
    assert torch.equal(bits(out[~empty]), bits(plain[~empty]))


@needs_device
@pytest.mark.parametrize("graph", MODES)
@pytest.mark.parametrize("Hq,Hkv,D,draft,page", ONE_PER_DIM[:1])
def test_fully_masked_rows_have_an_lse_of_minus_infinity(
    Hq, Hkv, D, draft, page, graph
):
    """The LSE of a masked call: ``-inf`` for a row without a visible key, the fp64 log-sum-exp elsewhere in the wrapper's
    default base 2, and the output bits of the call without the LSE."""
    pr = problem(Hq, Hkv, D, draft, page, seed=45)
    step, empty = _with_masked_rows(pr, seed=4)
    out, lse = run_masked(pr, step, graph, lse=True)
    assert torch.equal(bits(out), bits(run_masked(pr, step, graph)))
    assert bool((lse[empty] == float("-inf")).all())
    g = pr.Hq // pr.Hkv
    off = 0
    err = 0.0
    for b, ql, kl, m in zip(
        step.reqs, step.q_lens, step.kv_lens, step.masks, strict=True
    ):
        k = pr.keys(b, kl)[0].double().repeat_interleave(g, dim=1)
        s = torch.einsum("qhd,khd->qhk", pr.rows(b, ql).double(), k) / math.sqrt(D)
        ref = torch.logsumexp(
            s.masked_fill(~m.to(pr.device)[:, None], float("-inf")), dim=-1
        )
        live = m.any(-1).to(pr.device)
        got = lse[off : off + ql][live].double()
        if got.numel():
            assert bool(torch.isfinite(got).all())
            # base 2 by default: times ln 2 it is the natural-log reference
            err = max(err, (got * math.log(2.0) - ref[live]).abs().max().item())
        off += ql
    assert err < 2e-2, err


def _replan_steps(pr):
    """The plans of one graph wrapper, each followed by a replay: other trees over the same lengths, other prefix
    lengths (across tile and chunk boundaries, down to no prefix), slots without rows (with and without keys), rows
    and a request without a visible key, the chain and the all-visible mask, and the first plan again."""
    n = len(pr.prefix)
    first = Step(pr, "tree", seed=5)
    shorter = [max(0, p - 1) // 3 for p in pr.prefix]
    boundary = [
        min(p, c) for p, c in zip(pr.prefix, (512, 0, 1023, 128, 129), strict=True)
    ]
    padded_q = [pr.draft if s % 2 == 0 else 0 for s in range(n)]
    padded_prefix = [p if s % 2 == 0 else None for s, p in enumerate(pr.prefix)]
    padded_prefix[1] = pr.prefix[1]  # a slot without rows that still names keys
    hidden, _ = _with_masked_rows(pr, seed=8)
    return [
        first,
        Step(pr, "tree", seed=6),
        Step(pr, "tree", seed=7, prefix=shorter),
        Step(pr, "tree", seed=5, prefix=boundary),
        Step(pr, "tree", seed=6, q_lens=padded_q, prefix=padded_prefix),
        Step(pr, "tree", seed=6, q_lens=[pr.draft] + [0] * (n - 1)),
        hidden,
        Step(pr, "chain"),
        Step(pr, "ones"),
        first,
    ]


@pytest.mark.skipif(GRAPH_MASKS != "on", reason="FLASHINFER_BI_MASK_GRAPH is not on")
def test_cuda_graph_custom_mask_capability_is_exported():
    """The public capability a serving engine keys on: the paged prefill wrapper is listed among the wrappers that take
    custom masks under ``use_cuda_graph=True`` (and among those that take ``use_cuda_graph=True`` at all)."""
    assert PAGED in bi.ATTENTION_CUDA_GRAPH_CUSTOM_MASK_WRAPPERS
    assert PAGED in bi.ATTENTION_CUDA_GRAPH_WRAPPERS


@needs_device
@graph_only
@pytest.mark.parametrize("Hq,Hkv,D,draft,page", CASES)
def test_cuda_graph_replans_equal_eager(Hq, Hkv, D, draft, page):
    """``use_cuda_graph=True`` with the caller's mask buffers: one capture, then ``plan(custom_mask=...)`` and a replay per
    step. Every step's planned rows have the bits of a fresh eager wrapper on the same batch and mask; the rows beyond
    the plan are not written."""
    pr = problem(Hq, Hkv, D, draft, page, seed=46)
    gv = GraphVerify(pr, len(pr.prefix))
    for i, step in enumerate(_replan_steps(pr)):
        got = gv.run(step)
        ref = run_eager(pr, step) if step.total else got
        assert torch.equal(bits(got), bits(ref)), (i, step.q_lens, step.kv_lens)
    assert gv.w.is_cuda_graph_enabled


@needs_device
@graph_only
@pytest.mark.parametrize("Hq,Hkv,D,draft,page", ONE_PER_DIM)
def test_cuda_graph_uniform_q_len_hint_and_one_request(Hq, Hkv, D, draft, page):
    """The engine's ``uniform_q_len`` plan hint on every plan of a full bucket, and a one-slot wrapper: the bits of the
    eager wrapper without the hint."""
    pr = problem(Hq, Hkv, D, draft, page, seed=47)
    gv = GraphVerify(pr, len(pr.prefix))
    for seed in (1, 2, 3):
        step = Step(pr, "tree", seed=seed)
        assert torch.equal(
            bits(gv.run(step, uniform_q_len=draft)), bits(run_eager(pr, step))
        )
    one = GraphVerify(pr, 1)
    for b in (2, 0, 4):
        step = Step(pr, "tree", seed=b, reqs=[b])
        assert torch.equal(bits(one.run(step)), bits(run_eager(pr, step)))


@needs_device
@graph_only
@pytest.mark.parametrize("mask_device", ["cuda", "cpu"])
@pytest.mark.parametrize("Hq,Hkv,D,draft,page", ONE_PER_DIM[:2])
def test_cuda_graph_replans_without_synchronization(
    Hq, Hkv, D, draft, page, mask_device
):
    """Replans on host metadata and a mask on the device (or on the host), each followed by a replay, with no
    synchronisation in between and under ``torch.cuda.set_sync_debug_mode("error")``: a device readback in a plan after
    the first (of the mask or of the tables) would raise. Every step's rows, cloned on the stream, equal the eager
    wrapper's."""
    pr = problem(Hq, Hkv, D, draft, page, seed=48)
    gv = GraphVerify(pr, len(pr.prefix))
    steps = _replan_steps(pr)
    gv.run(steps[0])
    # every step's tables on the host and its mask and query rows on the device, before anything is queued
    staged = [
        (step, step.plan_args(pr, "cpu"), step.flat(mask_device), step.q(pr))
        for step in steps[1:]
    ]
    outs = []
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for step, args, mask, q in staged:
            gv.w.plan(*args, custom_mask=mask, non_blocking=True, **DTYPES)
            gv.q[: step.total].copy_(q)
            gv.out.fill_(JUNK)
            gv.graph.replay()
            outs.append(gv.out.clone())
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    for (step, *_), out in zip(staged, outs, strict=True):
        if step.total:
            assert torch.equal(bits(out[: step.total]), bits(run_eager(pr, step)))
        assert bool((out[step.total :] == JUNK).all())


@needs_device
@graph_only
@pytest.mark.parametrize("mask_device", ["cuda", "cpu"])
def test_cuda_graph_back_to_back_replans_follow_the_last_plan(mask_device):
    """Several replans in a row with no replay and no synchronisation between them, under
    ``torch.cuda.set_sync_debug_mode("error")``: every plan's table copies and key bits are queued behind the previous
    plan's, so the one replay that follows has the last plan's eager bits -- never a mix of two plans. (The fixed launch
    stages its tables in two page-locked blocks used in turn and waits for a block's last copy before rewriting it: a
    host wait at most, never a device readback and never a block rewritten under a pending copy.)"""
    pr = problem(32, 8, 128, 8, 1, seed=53)
    gv = GraphVerify(pr, len(pr.prefix))
    steps = _replan_steps(pr)
    gv.run(steps[0])
    staged = [
        (step, step.plan_args(pr, "cpu"), step.flat(mask_device), step.q(pr))
        for step in steps[1:]
        if step.total
    ]
    assert len(staged) >= 6
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        outs = []
        for first in range(0, len(staged), 3):
            burst = staged[first : first + 3]
            for (
                _,
                args,
                mask,
                _,
            ) in burst:  # three plans queued back to back, none replayed but the last
                gv.w.plan(*args, custom_mask=mask, non_blocking=True, **DTYPES)
            step, _, _, q = burst[-1]
            gv.q[: step.total].copy_(q)
            gv.out.fill_(JUNK)
            gv.graph.replay()
            outs.append((step, gv.out.clone()))
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    for step, out in outs:
        assert torch.equal(bits(out[: step.total]), bits(run_eager(pr, step)))
        assert bool((out[step.total :] == JUNK).all())


@needs_device
@graph_only
@pytest.mark.parametrize("violation", sorted(EXPECTED_ERRORS))
def test_cuda_graph_mask_capacity_and_frozen_state(violation):
    """A mask beyond the capacity of ``custom_mask_buf``, a wrapper built with a mask buffer and planned without a mask,
    one built without and planned with a mask, a mask that goes away after the first plan and a packed mask: each
    raises, and a refused replan leaves the previous plan's replay in place."""
    pr = problem(32, 8, 128, 8, 1, seed=49)
    n = len(pr.prefix)
    step = Step(pr, "tree", seed=1)
    small = Step(pr, "tree", seed=1, prefix=[0] * n)
    error = EXPECTED_ERRORS[violation]
    if violation == "mask_over_capacity":
        # too small for the step's mask as bytes and as packed bits; then a buffer that holds the short step's mask in
        # any layout (64 bytes per query row and more) and not the long step's bits
        with pytest.raises(error):
            GraphVerify(pr, n, mask_bytes=64).plan(step)
        gv = GraphVerify(pr, n, mask_bytes=64 * n * pr.draft)
        assert 8 * gv.mask_buf.numel() < step.flat("cpu").numel()
        before = bits(gv.run(small))
        with pytest.raises(error):
            gv.plan(step)
    elif violation == "mask_buffer_without_mask":
        gv = GraphVerify(pr, n)
        with pytest.raises(error):
            gv.w.plan(*step.plan_args(pr), causal=True, **DTYPES)
        return
    elif violation == "mask_without_mask_buffer":
        gv = GraphVerify(pr, n, with_mask=False)
        with pytest.raises(error):
            gv.plan(step)
        return
    elif violation == "packed_mask":
        import numpy as np

        packed = torch.cat(
            [
                torch.from_numpy(np.packbits(m.reshape(-1).numpy(), bitorder="little"))
                for m in small.masks
            ]
        ).to(pr.device)
        gv = GraphVerify(pr, n)
        before = bits(gv.run(small))
        with pytest.raises(error):
            gv.w.plan(*small.plan_args(pr), packed_custom_mask=packed, **DTYPES)
    else:
        gv = GraphVerify(pr, n)
        before = bits(gv.run(small))
        with pytest.raises(error):
            gv.w.plan(*small.plan_args(pr), causal=True, **DTYPES)
    gv.launch(small)
    torch.cuda.synchronize()
    assert torch.equal(bits(gv.out[: small.total]), before)
    assert torch.equal(before, bits(run_eager(pr, small)))


@needs_device
@graph_only
def test_cuda_graph_wrappers_share_one_mask_buffer():
    """Two graph wrappers of different slot counts built on ONE ``custom_mask_buf`` (a serving engine's batch buckets),
    planned and replayed in turn: each replay follows its own wrapper's plan and has the eager bits."""
    pr = problem(32, 8, 128, 8, 1, seed=52)
    n = len(pr.prefix)
    shared = torch.zeros(
        n * pr.draft * max(pr.kv_lens), dtype=torch.uint8, device=pr.device
    )
    wide = GraphVerify(pr, n, mask_buf=shared)
    narrow = GraphVerify(pr, 2, mask_buf=shared)
    for seed in (1, 2, 3):
        for gv, reqs in ((wide, None), (narrow, [seed, 0]), (wide, None)):
            step = Step(pr, "tree", seed=seed, reqs=reqs)
            assert torch.equal(bits(gv.run(step)), bits(run_eager(pr, step))), seed


@needs_device
def test_mask_of_another_size_raises():
    """A flat mask that is not ``sum(q_len * kv_len)`` elements (the draft block alone, one element short) raises the
    typed error and nothing is planned."""
    pr = problem(32, 8, 128, 8, 1, seed=50)
    step = Step(pr, "tree", seed=1)
    flat = step.flat(pr.device)
    block = torch.cat([m[:, -pr.draft :].reshape(-1) for m in step.masks]).to(pr.device)
    for bad in (flat[:-1], block):
        w = eager_wrapper(pr)
        with pytest.raises(bi.BatchInvariantUnsupportedError):
            w.plan(*step.plan_args(pr), custom_mask=bad, **DTYPES)
        with pytest.raises(RuntimeError):
            w.run(step.q(pr), pr.cache())


@needs_device
@pytest.mark.parametrize("graph", MODES)
@pytest.mark.parametrize("metadata", ["cuda", "cpu"])
@pytest.mark.parametrize("Hq,Hkv,D,draft,page", ONE_PER_DIM)
def test_serving_engine_call_sequence(Hq, Hkv, D, draft, page, metadata, graph):
    """The verify step as the serving engine writes it: ``begin_forward`` at page size 1 with the flat mask, without
    ``causal``, with the ``uniform_q_len`` hint and the multi-item arguments at their empty values, then the deprecated
    ``forward(q, kv, causal=True, ...)``. The bits of ``plan`` / ``run`` with the same mask; with a chain mask, of the
    causal class."""
    pr = problem(Hq, Hkv, D, draft, page, seed=51)
    forward_kw = dict(
        causal=True,
        sm_scale=1.0 / math.sqrt(D),
        window_left=-1,
        logits_soft_cap=0.0,
        k_scale=None,
        v_scale=None,
    )
    plan_kw = dict(
        non_blocking=True,
        uniform_q_len=draft,
        prefix_len_ptr=None,
        token_pos_in_items_ptr=None,
        token_pos_in_items_len=0,
        max_item_len_ptr=None,
    )
    gv = GraphVerify(pr, len(pr.prefix)) if graph else None
    for kind in ("tree", "chain"):
        step = Step(pr, kind, seed=9)
        if graph:
            out = gv.run(step, forward_kw, device=metadata, **plan_kw)
        else:
            w = eager_wrapper(pr)
            w.begin_forward(
                *step.plan_args(pr, metadata),
                custom_mask=step.flat(pr.device),
                **DTYPES,
                **plan_kw,
            )
            out = w.forward(step.q(pr), pr.cache(), **forward_kw)
        assert torch.equal(bits(out), bits(run_eager(pr, step))), kind
        if kind == "chain":
            assert torch.equal(bits(out), bits(run_class(pr, step, causal=True)))
