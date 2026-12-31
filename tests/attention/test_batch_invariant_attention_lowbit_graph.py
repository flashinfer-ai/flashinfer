# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The low-bit KV classes of the batch-invariant attention (``attention.e4m3kv`` / ``attention.e5m2kv`` /
``attention.nvfp4kv`` / ``attention.e4m3kv_th`` / ``attention.e5m2kv_th``) under ``use_cuda_graph=True`` and under the
argument lists of serving engines: bitwise tests only.

A graph-mode wrapper of a low-bit class captures ``run()`` once; every later step is a replan (``plan``,
``fast_decode_plan``, the ``begin_forward`` partial) followed by a replay, compared bit for bit with an eager wrapper of
the same class on the same batch (the eager classes have their own oracles in the other low-bit suites). The scale rules
under a capture: the scale tensors of ``kv_cache_sf`` are read in place by every replay; the per-tensor ``k_scale`` /
``v_scale`` are launch constants, frozen at the first ``run()``, and a device-tensor scale is read once per tensor version
and never inside a capture.
"""

import functools

import pytest
import torch

import flashinfer
from flashinfer import batch_invariant as bi
from flashinfer.attention.batch_invariant import engine, neutral, spec
from tests.attention.test_batch_invariant_attention import (
    _prefix_tables,
    _record_kernel_names,
    _sink_only_lse,
    bits,
    sink_logits,
    workspace,
)
from tests.attention.test_batch_invariant_attention_lowbit_kv import needs_device
from tests.attention.test_batch_invariant_attention_lowbit_noncausal import (
    BF16,
    FP8,
    KINDS,
    Case,
)

KIND = pytest.mark.parametrize("kind", KINDS)
PER_TENSOR = ("e4m3", "e5m2", "nvfp4")
KV_LEN = 3000


def make_case(kind, D, slots=3, page=16, seed=5, Hq=32, Hkv=8):
    return Case.make(kind, [1] * slots, [KV_LEN] * slots, D, seed, page, Hq, Hkv)


def fast_kw(case):
    """The plan keywords :func:`flashinfer.decode.fast_decode_plan` has an argument for (the dtypes)."""
    return {k: v for k, v in case.plan_kw().items() if k != "use_token_head_sf"}


def scale_kw(case):
    return case.run_kw(case.pool)


def cache(case):
    return (case.pool["k"], case.pool["v"])


class GraphDecode:
    """A ``use_cuda_graph=True`` decode wrapper of a low-bit class over persistent buffers: ``run()`` is captured once after
    the first plan; ``check`` replans, replays and compares every row with an eager wrapper of the class."""

    def __init__(self, case, q_len=1, lse=False, sinks=None, is_causal=None, **plan):
        pr = case.pr
        dev = pr.device
        self.case, self.q_len, self.is_causal, self.plan_extra = (
            case,
            q_len,
            is_causal,
            plan,
        )
        batch = len(pr.kv_lens)
        mk = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
        self.bufs = (mk(batch + 1), mk(pr.kv_indices.numel() + 5), mk(batch))
        self.w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace(dev),
            "NHD",
            use_cuda_graph=True,
            paged_kv_indptr_buffer=self.bufs[0],
            paged_kv_indices_buffer=self.bufs[1],
            paged_kv_last_page_len_buffer=self.bufs[2],
            batch_invariant=True,
        )
        g = torch.Generator(device="cpu").manual_seed(91)
        self.q = (
            (torch.randn(batch * q_len, pr.Hq, pr.D, generator=g) * 1.5)
            .to(torch.bfloat16)
            .to(dev)
        )
        self.out = torch.empty_like(self.q)
        self.members = {}
        self.lse = None
        if lse:
            self.lse = torch.empty(
                self.q.shape[0], pr.Hq, dtype=torch.float32, device=dev
            )
            self.members.update(return_lse=True)
        if sinks is not None:
            self.members.update(sinks=sinks)
        self.scales = scale_kw(case)
        self.graph = None

    def run_kw(self):
        kw = dict(self.members, out=self.out, **self.scales)
        if self.lse is not None:
            kw.update(lse=self.lse)
        return kw

    def plan(self, kv_lens, how="plan", **kw):
        pr = self.case.pr
        args = (*_prefix_tables(pr, kv_lens), pr.Hq, pr.Hkv, pr.D, pr.page)
        if how == "plan":
            opts = dict(
                self.case.plan_kw(), q_len_per_req=self.q_len, **self.plan_extra
            )
            if self.is_causal is not None:
                opts.update(is_causal=self.is_causal)
            opts.update(kw)
            self.w.plan(*args, **opts)
            return
        opts = dict(fast_kw(self.case), q_len_per_req=self.q_len, **kw)
        if how == "fast":
            flashinfer.decode.fast_decode_plan(
                self.w,
                *args,
                fixed_split_size=-1,
                disable_split_kv=False,
                global_override_indptr_cpu=args[0].cpu(),
                **opts,
            )
        else:  # the serving engines' replacement of the wrapper's planner
            self.w.begin_forward = functools.partial(
                flashinfer.decode.fast_decode_plan, self.w
            )
            self.w.begin_forward(*args, non_blocking=True, **opts)

    def capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self.w.run(self.q, cache(self.case), **self.run_kw())
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=s):
                self.w.run(self.q, cache(self.case), **self.run_kw())
        torch.cuda.synchronize()

    def replay(self):
        if self.graph is None:
            self.capture()
        self.out.fill_(3.0)  # every row is rewritten by the replay
        if self.lse is not None:
            self.lse.fill_(3.0)
        self.graph.replay()
        torch.cuda.synchronize()
        return bits(self.out).clone(), (
            bits(self.lse).clone() if self.lse is not None else None
        )

    def eager(self, kv_lens, scales=None):
        """An eager wrapper of the class on the same batch (null requests included): ``(out, lse)`` bits."""
        pr = self.case.pr
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace(pr.device), "NHD", batch_invariant=True
        )
        opts = dict(self.case.plan_kw(), q_len_per_req=self.q_len, **self.plan_extra)
        if self.is_causal is not None:
            opts.update(is_causal=self.is_causal)
        w.plan(*_prefix_tables(pr, kv_lens), pr.Hq, pr.Hkv, pr.D, pr.page, **opts)
        r = w.run(
            self.q,
            cache(self.case),
            **dict(self.members, **(self.scales if scales is None else scales)),
        )
        out, lse = r if isinstance(r, tuple) else (r, None)
        return bits(out), (bits(lse) if lse is not None else None)

    def check(self, kv_lens, how="plan", scales=None, **kw):
        self.plan(kv_lens, how, **kw)
        out, lse = self.replay()
        ref_out, ref_lse = self.eager(kv_lens, scales)
        assert torch.equal(out, ref_out), (self.case.kind, kv_lens, how)
        if lse is not None:
            assert torch.equal(lse, ref_lse), (self.case.kind, kv_lens, how)
        return out, lse


DECODE_STEPS = (
    # (KV lengths, replan entry point): short, long over several 512-key chunks, lengths around the chunk and tile
    # boundaries, a null request, short again
    ([300, 40, 129], "plan"),
    ([3000, 1500, 700], "fast"),
    ([513, 2049, 64], "partial"),
    ([1024, 0, 2500], "fast"),
    ([8, 4, 77], "plan"),
    ([3000, 1500, 700], "partial"),
)


@needs_device
@pytest.mark.parametrize(
    "kind,D,q_len,page",
    [(kind, 128, 1, 16) for kind in KINDS]
    + [
        ("e4m3", 64, 2, 16),
        ("e4m3", 256, 1, 16),
        ("nvfp4", 64, 1, 16),
        ("nvfp4", 256, 3, 16),
        ("e5m2th", 64, 4, 16),
        ("e4m3", 128, 1, 1),
    ],
)
def test_lowbit_graph_decode_replan_equals_eager(kind, D, q_len, page):
    """One capture of ``run()`` on a decode wrapper of a low-bit class, then replans through ``plan``, ``fast_decode_plan``
    and the ``begin_forward`` partial, each followed by a replay: the bits of an eager wrapper of the class on the same
    batch, the null request's rows included. The launch is the row body's for every geometry."""
    gd = GraphDecode(make_case(kind, D, page=page), q_len)
    for kv_lens, how in DECODE_STEPS:
        if q_len > 1:
            # the causal class needs kv_len >= q_len for a request with keys
            kv_lens = [max(L, q_len) if L else 0 for L in kv_lens]
        gd.check(kv_lens, how)
    delegate = gd.w._batch_invariant
    fixed = delegate._fixed
    assert fixed.n_pad == 0 and fixed.kv_fmt == kind and not fixed.config.q2
    assert spec.class_name(kind) == delegate.CLASS
    assert gd.w.is_cuda_graph_enabled


@needs_device
@KIND
@pytest.mark.parametrize("mode", ["causal", "noncausal"])
def test_lowbit_graph_decode_members(kind, mode):
    """The LSE and sink members of every low-bit class under a capture, in both mask modes (multi-token decode), with a
    null request: replay == eager, and the null request's rows are zeros with the LSE of the sink alone."""
    case = make_case(kind, 128, seed=7)
    sinks = sink_logits(case.pr, seed=3)
    q_len = 4
    gd = GraphDecode(
        case,
        q_len,
        lse=True,
        sinks=sinks,
        is_causal=None if mode == "causal" else False,
        has_sinks=True,
    )
    for kv_lens, how in (
        ([700, 60, 1300], "plan"),
        ([2600, 0, 513], "fast"),
        ([5, 2047, 0], "partial"),
    ):
        out, lse = gd.check(kv_lens, how)
        for b, L in enumerate(kv_lens):
            if L:
                continue
            rows = slice(b * q_len, (b + 1) * q_len)
            assert not out[rows].any()
            want = _sink_only_lse(sinks).expand(q_len, -1).contiguous()
            assert torch.equal(lse[rows], bits(want))


class GraphPrefill:
    """A ``use_cuda_graph=True`` paged prefill wrapper of a low-bit class with ``max_rows`` query rows of capacity."""

    JUNK = 3.0

    def __init__(self, case, max_rows, causal=True, lse=None, sinks=None):
        pr = case.pr
        dev = pr.device
        self.case, self.causal = case, causal
        slots = len(pr.kv_lens)
        mk = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)  # noqa: E731
        self.w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(dev),
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=mk(slots + 1),
            paged_kv_indptr_buf=mk(slots + 1),
            paged_kv_indices_buf=mk(pr.kv_indices.numel() + 5),
            paged_kv_last_page_len_buf=mk(slots),
            max_total_num_rows=max_rows,
            batch_invariant=True,
        )
        g = torch.Generator(device="cpu").manual_seed(92)
        self.q = (
            (torch.randn(max_rows, pr.Hq, pr.D, generator=g) * 1.5)
            .to(torch.bfloat16)
            .to(dev)
        )
        self.out = torch.empty_like(self.q)
        self.members = {}
        self.lse = None
        if lse is not None:
            self.lse = torch.empty(max_rows, pr.Hq, dtype=torch.float32, device=dev)
            self.members.update(return_lse=True, **lse)
        if sinks is not None:
            self.members.update(sinks=sinks)
        self.scales = scale_kw(case)
        self.graph = None

    def tables(self, q_lens, kv_lens):
        pr = self.case.pr
        qo = torch.tensor(
            [sum(q_lens[:b]) for b in range(len(q_lens) + 1)],
            dtype=torch.int32,
            device=pr.device,
        )
        return (qo, *_prefix_tables(pr, kv_lens), pr.Hq, pr.Hkv, pr.D, pr.page)

    def check(self, q_lens, kv_lens):
        """Replan, replay and compare with an eager wrapper of the class: the planned rows bit for bit, the rows beyond
        untouched."""
        opts = dict(self.case.plan_kw(), causal=self.causal)
        self.w.plan(*self.tables(q_lens, kv_lens), **opts)
        kw = dict(self.members, out=self.out, **self.scales)
        if self.lse is not None:
            kw.update(lse=self.lse)
        if self.graph is None:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self.w.run(self.q, cache(self.case), **kw)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=s):
                    self.w.run(self.q, cache(self.case), **kw)
            torch.cuda.synchronize()
        self.out.fill_(self.JUNK)
        if self.lse is not None:
            self.lse.fill_(self.JUNK)
        self.graph.replay()
        torch.cuda.synchronize()
        total = sum(q_lens)
        assert bool((self.out[total:] == self.JUNK).all()), (q_lens, kv_lens)
        if self.lse is not None:
            assert bool((self.lse[total:] == self.JUNK).all()), (q_lens, kv_lens)
        if not total:
            return
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(self.case.pr.device), "NHD", batch_invariant=True
        )
        w.plan(*self.tables(q_lens, kv_lens), **opts)
        r = w.run(
            self.q[:total].contiguous(),
            cache(self.case),
            **dict(self.members, **self.scales),
        )
        ref_out, ref_lse = r if isinstance(r, tuple) else (r, None)
        assert torch.equal(bits(self.out[:total]), bits(ref_out)), (q_lens, kv_lens)
        if self.lse is not None:
            assert torch.equal(bits(self.lse[:total]), bits(ref_lse)), (q_lens, kv_lens)


PREFILL_STEPS = (
    # (query lengths, KV lengths) per request slot: a full bucket, slots without rows, prefixes growing across 512-key
    # chunks, Q tiles of 128 rows and more, an empty batch, the full bucket again
    ([300, 200, 150, 50], [300, 1200, 150, 2600]),
    ([5, 0, 130, 0], [600, 0, 2900, 0]),
    ([129, 1, 0, 33], [129, 3000, 77, 545]),
    ([0, 0, 0, 0], [0, 40, 0, 0]),
    ([257, 64, 250, 129], [1025, 512, 3000, 513]),
    ([300, 200, 150, 50], [300, 1200, 150, 2600]),
)


@needs_device
@pytest.mark.parametrize(
    "kind,D",
    [(kind, 128) for kind in KINDS] + [("e4m3", 64), ("nvfp4", 256), ("e4m3th", 64)],
)
def test_lowbit_graph_prefill_replan_equals_eager(kind, D):
    """One capture of ``run()`` on a paged prefill wrapper of a low-bit class over capacity-shaped ``q`` / ``out``, then
    plans that change every slot's query and KV lengths, each followed by a replay: the bits of an eager wrapper of the
    class in the planned rows, the rows beyond untouched. No pairing: the low-bit launch is the one-warpgroup row body."""
    gp = GraphPrefill(make_case(kind, D, slots=4, seed=9), 700)
    for q_lens, kv_lens in PREFILL_STEPS:
        gp.check(q_lens, kv_lens)
    fixed = gp.w._batch_invariant._fixed
    assert fixed.n_pad == 0 and not fixed.config.q2 and fixed.kv_fmt == kind


@needs_device
@KIND
def test_lowbit_graph_prefill_noncausal_members(kind):
    """The non-causal class of every low-bit format under a prefill capture, with the base-e LSE and sinks."""
    case = make_case(kind, 128, slots=4, seed=13)
    gp = GraphPrefill(
        case,
        400,
        causal=False,
        lse=dict(lse_base="ln"),
        sinks=sink_logits(case.pr, seed=4),
    )
    for q_lens, kv_lens in (
        ([100, 200, 60, 40], [300, 1200, 150, 2600]),
        ([0, 130, 0, 7], [0, 2900, 0, 513]),
        ([399, 0, 0, 1], [77, 0, 0, 3000]),
    ):
        gp.check(q_lens, kv_lens)


@needs_device
@KIND
def test_lowbit_graph_kernels_are_the_fixed_launch_row_body(kind, monkeypatch):
    """The kernels a graph-mode wrapper of a low-bit class launches: the row body and the fixup of the class, in their
    fixed-launch variants (``_cg``), never the Swaps body -- at a decode geometry where the bf16 class runs it."""
    names = _record_kernel_names(monkeypatch)
    gd = GraphDecode(make_case(kind, 128, seed=17))
    gd.plan([3000, 1500, 700])
    gd.replay()
    gd.plan([300, 40, 129], "fast")
    gd.replay()
    assert names and all(n.endswith("_cg") for n in names), names
    body = [n for n in names if not n.startswith("attn_fixup")]
    fix = [n for n in names if n.startswith("attn_fixup")]
    assert body and all(f"_kv{kind}" in n and "swaps" not in n for n in body), names
    assert fix and all(("_vs" in n) == (kind in PER_TENSOR) for n in fix), names


@needs_device
def test_lowbit_graph_nvfp4_swizzled_v_scales():
    """The swizzled V block-scale layout under a capture: stated at the full plan, kept by the fast replans (which have no
    argument for it), frozen for the wrapper, and equal to an eager wrapper planned with the same layout."""
    case = make_case("nvfp4", 128, seed=19)
    gd = GraphDecode(case, v_sf_swizzled=True)
    for kv_lens, how in DECODE_STEPS:
        gd.check(kv_lens, how)
    assert gd.w._batch_invariant._v_sf_swizzled is True
    linear = GraphDecode(case)
    linear.plan([300, 40, 129])
    a, _ = gd.check([300, 40, 129])
    b, _ = linear.replay()
    assert not torch.equal(
        a, b
    )  # the same bytes read in the other layout are another cache
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="v_sf_swizzled"):
        gd.plan([300, 40, 129], v_sf_swizzled=False)
    gd.check([3000, 1500, 700], "fast")  # the refused plan left the wrapper as it was


@needs_device
@pytest.mark.parametrize("kind", ["nvfp4", "e4m3th", "e5m2th"])
def test_lowbit_graph_scale_tensors_are_read_in_place(kind):
    """The ``kv_cache_sf`` tensors of the capture are operands of the captured kernels: new scale values written into them
    reach the next replay, which equals an eager wrapper over the tensors' current contents."""
    case = make_case(kind, 128, seed=23)
    gd = GraphDecode(case)
    before, _ = gd.check([3000, 1500, 700])
    k_sf, v_sf = gd.scales["kv_cache_sf"]
    # the key and the value scales trade places: other finite values of the same form at every live key
    swap = k_sf.clone()
    k_sf.copy_(v_sf)
    v_sf.copy_(swap)
    after, _ = gd.check([3000, 1500, 700], "fast")
    assert not torch.equal(before, after)


@needs_device
@pytest.mark.parametrize("kind", PER_TENSOR)
def test_lowbit_graph_owned_scales_follow_the_device_tensor_rule(kind, monkeypatch):
    """The per-tensor ``k_scale`` / ``v_scale`` of a low-bit class as device tensors under a capture: each is read once (by
    the warm-up ``run()``), never inside the capture and never again while its version stands; the replays equal an eager
    wrapper given the same scales as Python numbers."""
    reads = []
    real = neutral._read_device_scale
    monkeypatch.setattr(
        neutral, "_read_device_scale", lambda t: reads.append(id(t)) or real(t)
    )
    case = make_case(kind, 128, seed=29)
    host = dict(scale_kw(case))
    dev = case.pr.device
    gd = GraphDecode(case)
    k_t = torch.tensor(host["k_scale"], dtype=torch.float32, device=dev)
    v_t = torch.tensor([host["v_scale"]], dtype=torch.float32, device=dev)
    gd.scales = dict(host, k_scale=k_t, v_scale=v_t)
    numbers = dict(host, k_scale=float(k_t.item()), v_scale=float(v_t.item()))
    gd.check([300, 40, 129], scales=numbers)  # warm-up, then capture
    gd.check([3000, 1500, 700], "fast", scales=numbers)
    gd.plan([513, 2049, 64])
    gd.w.run(gd.q, cache(case), **gd.run_kw())  # an eager run() between replays
    assert sorted(reads) == sorted([id(k_t), id(v_t)])
    # the same values as Python numbers are the frozen scales
    gd.w.run(gd.q, cache(case), **dict(gd.run_kw(), **numbers))
    assert len(reads) == 2


@needs_device
@pytest.mark.parametrize("kind", PER_TENSOR)
def test_lowbit_graph_owned_scales_are_frozen_at_the_first_run(kind):
    """A captured launch holds the softmax constant and the value scale: a later ``run()`` with another ``k_scale`` or
    ``v_scale`` raises instead of leaving a graph that replays the old one; a scale tensor first seen inside a capture
    raises instead of reading the device; the wrapper keeps replaying its first scales."""
    case = make_case(kind, 128, seed=31)
    host = dict(scale_kw(case))
    dev = case.pr.device
    gd = GraphDecode(case)
    gd.check([300, 40, 129])
    for name in ("k_scale", "v_scale"):
        other = dict(gd.run_kw(), **{name: host[name] * 2.0})
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="first run"):
            gd.w.run(gd.q, cache(case), **other)
    # a scale tensor whose value changes in place is another scale: read again (a new version), then refused
    k_t = torch.tensor(host["k_scale"], dtype=torch.float32, device=dev)
    gd.w.run(gd.q, cache(case), **dict(gd.run_kw(), k_scale=k_t))
    k_t.mul_(2.0)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="first run"):
        gd.w.run(gd.q, cache(case), **dict(gd.run_kw(), k_scale=k_t))
    gd.check([3000, 1500, 700], "fast")
    # inside a capture nothing is read from the device
    cold = GraphDecode(case)
    cold.plan([300, 40, 129])
    cold.w.run(cold.q, cache(case), **cold.run_kw())
    fresh = torch.tensor(host["v_scale"], dtype=torch.float32, device=dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="capture"):
            cold.w.run(cold.q, cache(case), **dict(cold.run_kw(), v_scale=fresh))
        cold.w.run(cold.q, cache(case), **cold.run_kw())


@needs_device
@pytest.mark.parametrize("kind", PER_TENSOR)
def test_lowbit_graph_failed_first_launch_does_not_freeze_the_scales(kind, monkeypatch):
    """The per-tensor scales are frozen by the first launch that is issued: a first ``run()`` whose launch raises leaves the
    wrapper free to run, and to be captured, with other scales, which are then the wrapper's."""
    case = make_case(kind, 128, seed=37)
    host = dict(scale_kw(case))
    gd = GraphDecode(case)
    gd.plan([300, 40, 129])

    def fail(*args, **kwargs):
        raise RuntimeError("launch failed")

    with monkeypatch.context() as m:
        m.setattr(engine, "_run_attention_validated", fail)
        with pytest.raises(RuntimeError, match="launch failed"):
            gd.w.run(gd.q, cache(case), **gd.run_kw())
    assert gd.w._batch_invariant._frozen_scales is None
    gd.scales = dict(host, k_scale=host["k_scale"] * 2.0, v_scale=host["v_scale"] * 0.5)
    # the first launch that succeeds freezes them, before any capture
    gd.w.run(gd.q, cache(case), **gd.run_kw())
    assert gd.w._batch_invariant._frozen_scales is not None
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="first run"):
        gd.w.run(gd.q, cache(case), **dict(gd.run_kw(), k_scale=host["k_scale"]))
    gd.check([300, 40, 129])
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="first run"):
        gd.w.run(gd.q, cache(case), **dict(gd.run_kw(), k_scale=host["k_scale"]))
    gd.check([3000, 1500, 700], "fast")


@needs_device
def test_lowbit_graph_empty_query_does_not_freeze_the_scales():
    """A ``run()`` over an empty query issues no launch, so it freezes no scale: the first launch after a plan with rows
    may use other scales, and those are the wrapper's."""
    case = make_case("e4m3", 128, slots=4, seed=41)
    host = dict(scale_kw(case))
    gp = GraphPrefill(case, 700)
    opts = dict(case.plan_kw(), causal=True)
    gp.w.plan(*gp.tables([300, 200, 150, 50], [300, 1200, 150, 2600]), **opts)
    gp.w.plan(*gp.tables([0, 0, 0, 0], [0, 40, 0, 0]), **opts)
    empty = gp.w.run(gp.q[:0], cache(case), **host)
    assert empty.shape[0] == 0 and gp.w._batch_invariant._frozen_scales is None
    gp.scales = dict(host, k_scale=host["k_scale"] * 2.0, v_scale=host["v_scale"] * 0.5)
    gp.check([300, 200, 150, 50], [300, 1200, 150, 2600])
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="first run"):
        gp.w.run(gp.q, cache(case), out=gp.out, **host)


@needs_device
def test_lowbit_graph_plan_identity_of_a_per_tensor_class_is_sm_scale():
    """A per-tensor class forms its softmax constant with ``k_scale`` at ``run()``, so a graph-mode replan with another
    ``sm_scale`` is refused even when both have the same constant under a unit key scale (here: none, both are beyond
    the binary32 range); the same ``sm_scale`` replans."""
    gd = GraphDecode(make_case("e4m3", 128, seed=43))
    gd.plan([300, 40, 129], sm_scale=2.0**130)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="sm_scale"):
        gd.plan([300, 40, 129], sm_scale=2.0**131)
    gd.plan([3000, 1500, 700], sm_scale=2.0**130)


@needs_device
def test_block_scale_placeholder_of_a_capture_is_not_kept(monkeypatch):
    """The placeholder the kernels without block scales receive in the block-scale slots is one tensor per device, kept for
    the process -- unless the first launch on the device happens inside a CUDA-graph capture: that tensor comes from the
    graph's private pool and is not cached."""
    dev = torch.device("cuda")
    monkeypatch.setattr(engine, "_DUMMY", {})
    scratch = torch.zeros(4, device=dev)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            a = engine._dummy(dev)
            b = engine._dummy(dev)
            scratch.add_(1.0)
        assert a is not b and not engine._DUMMY
        assert a.dtype == torch.uint8 and a.numel() == 1 and a.device.type == "cuda"
    kept = engine._dummy(dev)
    assert engine._dummy(dev) is kept and engine._DUMMY[dev] is kept
    with torch.cuda.stream(s):
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2, stream=s):
            assert engine._dummy(dev) is kept
            scratch.add_(1.0)
    torch.cuda.synchronize()


@needs_device
@KIND
def test_lowbit_graph_cache_format_is_frozen(kind):
    """The KV cache format of a graph-mode wrapper is that of its first plan: a plan for another dtype or another
    token-head choice raises, and the wrapper keeps replaying its class."""
    case = make_case(kind, 128, seed=37)
    gd = GraphDecode(case)
    gd.check([300, 40, 129])
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="KV cache format"):
        gd.plan([300, 40, 129], kv_data_type=BF16, use_token_head_sf=False)
    if kind in FP8 or kind.endswith("th"):
        with pytest.raises(bi.BatchInvariantUnsupportedError, match="KV cache format"):
            gd.plan([300, 40, 129], use_token_head_sf=not kind.endswith("th"))
    gd.check([3000, 1500, 700], "fast")


@needs_device
def test_lowbit_graph_ragged_wrapper_refuses_the_flag():
    """The ragged prefill wrapper refuses ``use_cuda_graph=True`` at construction, whatever cache a plan would name."""
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="ragged"):
        flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            workspace("cuda"), "NHD", use_cuda_graph=True, batch_invariant=True
        )


# ------------------------------------------------------------------------------------------------------ call shapes
@needs_device
@KIND
def test_lowbit_decode_call_shape_of_serving_engines(kind):
    """The neutral arguments of serving engines on an eager decode wrapper of a low-bit class: the split knobs, the KV
    lengths and the block table that restate the page table, and the unit query scale leave every bit as the minimal
    call's; a value that does not restate the page table raises."""
    case = make_case(kind, 128, seed=41)
    pr = case.pr
    kv_lens = [700, 2600, 129]
    indptr, idx, last = _prefix_tables(pr, kv_lens)

    def run(plan_kw=None, run_kw=None):
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace(pr.device), "NHD", batch_invariant=True
        )
        w.plan(
            indptr,
            idx,
            last,
            pr.Hq,
            pr.Hkv,
            pr.D,
            pr.page,
            **dict(case.plan_kw(), **(plan_kw or {})),
        )
        q = pr.q[: len(kv_lens)].contiguous()
        return bits(w.run(q, cache(case), **dict(scale_kw(case), **(run_kw or {}))))

    ref = run()
    seq = torch.tensor(kv_lens, dtype=torch.int32, device=pr.device)
    spans = (indptr[1:] - indptr[:-1]).tolist()
    table = torch.zeros(len(kv_lens), max(spans) + 2, dtype=torch.int32)
    for b, n in enumerate(spans):
        table[b, :n] = idx[int(indptr[b]) : int(indptr[b]) + n].cpu()
    table = table.to(pr.device)
    for plan_kw, run_kw in (
        (dict(disable_split_kv=True), None),
        (dict(fixed_split_size=64), None),
        (dict(fixed_split_size=-1, disable_split_kv=False, seq_lens=seq), None),
        (dict(seq_lens=seq, block_tables=table), None),
        (None, dict(q_scale=1.0)),
        (None, dict(q_scale=torch.ones((), device=pr.device))),
    ):
        assert torch.equal(run(plan_kw, run_kw), ref), (plan_kw, run_kw)
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="seq_lens"):
        run(dict(seq_lens=seq + 1))
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="block_tables"):
        run(dict(block_tables=table + 1))
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="q_scale"):
        run(None, dict(q_scale=0.5))
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="fixed_split_size"):
        run(dict(fixed_split_size=0))


@needs_device
@KIND
@pytest.mark.parametrize("members", ["plain", "lse", "lse_sinks"])
def test_lowbit_eager_decode_null_requests(kind, members):
    """A decode request without pages on an eager wrapper of a low-bit class: no unit, zeros in its rows and an LSE of
    ``-inf`` (with sinks: the LSE of the sink alone), whatever the class's scales; the other requests' bits are those of
    the batch without it."""
    case = make_case(kind, 128, seed=43)
    pr = case.pr
    sinks = sink_logits(pr, seed=5) if members == "lse_sinks" else None
    kw = dict(scale_kw(case))
    if members != "plain":
        kw.update(return_lse=True)
    if sinks is not None:
        kw.update(sinks=sinks)

    def run(kv_lens, reqs):
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace(pr.device), "NHD", batch_invariant=True
        )
        tables = _prefix_tables(pr, kv_lens, reqs)
        w.plan(*tables, pr.Hq, pr.Hkv, pr.D, pr.page, **case.plan_kw())
        q = pr.q[reqs].contiguous()
        r = w.run(q, cache(case), **kw)
        return r if isinstance(r, tuple) else (r, None)

    out, lse = run([700, 0, 2600], [0, 1, 2])
    ref_out, ref_lse = run([700, 2600], [0, 2])
    assert torch.equal(bits(out[[0, 2]]), bits(ref_out))
    assert not bits(out[1]).any()
    if lse is not None:
        assert torch.equal(bits(lse[[0, 2]]), bits(ref_lse))
        if sinks is None:
            assert bool((lse[1] == float("-inf")).all())
        else:
            assert torch.equal(bits(lse[1]), bits(_sink_only_lse(sinks)))


@needs_device
@KIND
def test_lowbit_prefill_call_shape_of_serving_engines(kind):
    """The neutral arguments on an eager paged prefill wrapper of a low-bit class: the split knobs and the lengths that
    restate the CSR metadata leave every bit as the minimal call's."""
    case = Case.make(kind, [40, 7, 130], [700, 2600, 130], 128, 47)
    pr = case.pr

    def run(**plan_kw):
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
            **case.plan_kw(),
            **plan_kw,
        )
        return bits(w.run(pr.q, cache(case), **scale_kw(case)))

    ref = run()
    seq = torch.tensor([700, 2600, 130], dtype=torch.int32, device=pr.device)
    seq_q = torch.tensor([40, 7, 130], dtype=torch.int32)
    for plan_kw in (
        dict(disable_split_kv=True),
        dict(fixed_split_size=128),
        dict(seq_lens=seq, seq_lens_q=seq_q),
    ):
        assert torch.equal(run(**plan_kw), ref), plan_kw
    with pytest.raises(bi.BatchInvariantUnsupportedError, match="seq_lens_q"):
        run(seq_lens_q=seq_q + 1)
