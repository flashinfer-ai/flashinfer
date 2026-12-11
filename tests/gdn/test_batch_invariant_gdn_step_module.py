# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The launch module of the GDN class gdn.bf16.c64: what its entries refuse and what its first use leaves behind."""

import pytest
import torch

import flashinfer
from flashinfer.batch_invariant import BatchInvariantUnsupportedError
from flashinfer.batch_invariant.gdn import pool as gdn_pool
from flashinfer.batch_invariant.gdn import spec
from flashinfer.batch_invariant.gdn.pool import get_pool
from flashinfer.utils import get_compute_capability

D = 128
HQ, HV = 4, 8


def _supported():
    if not torch.cuda.is_available():
        return False
    if int((torch.version.cuda or "0").split(".")[0]) < 13:
        return False
    return tuple(get_compute_capability(torch.device("cuda"))) in spec.GDN_ARCHS


pytestmark = pytest.mark.skipif(
    not _supported(),
    reason="the class gdn.bf16.c64 needs SM100 / SM103 / SM107 and CUDA 13",
)


def _inputs(L, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device="cuda")

    q, k, v = (randn(L, h, D).to(torch.bfloat16) for h in (HQ, HQ, HV))
    g = -torch.nn.functional.softplus(randn(L, HV) - 6.0)
    return (q, k, v, g, torch.sigmoid(randn(L, HV))), randn(HV, D, D) * 0.1


def _i32(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _reference(x, s0):
    q, k, v, g, beta = x
    return flashinfer.chunk_gated_delta_rule(
        q, k, v, g, beta, initial_state=s0[None].clone(), cu_seqlens=_i32([0, q.shape[0]]),
        use_qk_l2norm_in_kernel=True, backend="flashinfer", use_cp=False, gate_domain="log",
    )  # fmt: skip


def _bi(pool, slots, x):
    q, k, v, g, beta = x
    return flashinfer.chunk_gated_delta_rule(
        q, k, v, g, beta, initial_state=pool, state_indices=_i32(slots),
        cu_seqlens=_i32(list(range(len(slots) + 1))) if len(slots) > 1 else None,
        use_qk_l2norm_in_kernel=True, gate_domain="log", batch_invariant=True,
    )  # fmt: skip


def _cut(x, a, b):
    return tuple(t[a:b] for t in x)


def _strided(t):
    wide = torch.zeros((2 * t.shape[0], *t.shape[1:]), dtype=t.dtype, device=t.device)
    return wide[::2]


CASES = {
    "out_fewer_rows": lambda a: a.update(out=a["out"][:1]),
    "out_fewer_heads": lambda a: a.update(out=a["out"][:, : HV // 2].contiguous()),
    "head_dim_64": lambda a: a.update(
        {n: a[n][..., :64].contiguous() for n in ("q", "k", "v", "out")}
    ),
    "g_fewer_rows": lambda a: a.update(g=a["g"][:1]),
    "q_strided_rows": lambda a: a.update(q=_strided(a["q"])),
    "kn_too_small": lambda a: a.update(kn=a["kn"][:1]),
    "nv_rows_strided": lambda a: a.update(nv_rows=_strided(a["nv_rows"])),
    "cnt_strided": lambda a: a.update(cnt=_strided(a["cnt"])),
    "cnt_0d": lambda a: a.update(cnt=torch.zeros((), dtype=torch.int32, device="cuda")),
    "q_0d": lambda a: a.update(q=torch.zeros((), dtype=torch.bfloat16, device="cuda")),
    "pool_larger_than_side": lambda a: a.update(
        state=torch.zeros(a["cnt"].shape[0] + 2, HV, D, D, device="cuda")
    ),
    "scale_tensor": lambda a: a.update(scale=torch.tensor(D**-0.5, device="cuda")),
}
NAMES = ("q", "k", "v", "g", "beta", "slots", "out", "state", "state_bf16", "cnt", "ring_l", "ring_b", "kn",
         "m_rows", "x_rows", "vks_rows", "nv_rows", "scale")  # fmt: skip


@pytest.mark.parametrize("case", sorted(CASES))
def test_step_entry_refuses_what_it_cannot_index(case):
    """The entry under the nvcc module's name raises before launching, and nothing is written."""
    x, s0 = _inputs(4, 3)
    pool = torch.zeros(3, HV, D, D, device="cuda")
    pool[:2] = s0
    _bi(pool, [0, 1], _cut(x, 0, 2))
    gp = get_pool(pool, HQ)
    q, k, v, g, beta = _cut(x, 2, 4)
    out = torch.full_like(v, 7.0)
    args = dict(
        zip(
            NAMES,
            (q, k, v, g, beta, _i32([0, 1]), out, pool, *gp._side(), D**-0.5),
            strict=True,
        )
    )
    CASES[case](args)
    before = [t.clone() for t in (pool, out, *gp._side())]
    with pytest.raises((RuntimeError, TypeError)):
        gdn_pool._module().gdn_batch_invariant_decode_step(*(args[n] for n in NAMES))
    torch.cuda.synchronize()
    for t, b in zip((pool, out, *gp._side()), before, strict=True):
        assert torch.equal(t, b)


def test_state_kept_for_another_storage_is_not_used():
    """State registered under an address is dropped when the pool found there is another storage (a pool that was
    resized leaves its old address registered until its storage object dies)."""
    x, s0 = _inputs(3, 5)
    ref = _reference(x, s0)
    small = torch.zeros(2, HV, D, D, device="cuda")
    small[0] = s0
    assert torch.equal(_bi(small, [0], _cut(x, 0, 1)), ref[0:1])
    stale = get_pool(small, HQ)
    big = torch.zeros(8, HV, D, D, device="cuda")
    big[5] = s0
    gdn_pool._POOLS[gdn_pool.pool_key(big)] = stale
    guard = torch.full((1 << 20,), 0x5A, dtype=torch.uint8, device="cuda")
    rows = [_bi(big, [5], _cut(x, t, t + 1)) for t in range(3)]
    assert torch.equal(torch.cat(rows), ref)
    assert get_pool(big, HQ) is not stale and get_pool(big, HQ).slots >= 8
    assert bool((guard == 0x5A).all())
    assert get_pool(small, HQ) is stale
    gdn_pool._POOLS.pop(gdn_pool.pool_key(big), None)


def test_state_follows_the_pool_through_another_tensor_object():
    """A pool handed over as another storage object on the same memory (DLPack) keeps its open rows."""
    x, s0 = _inputs(6, 13)
    ref = _reference(x, s0)
    pool = torch.zeros(2, HV, D, D, device="cuda")
    pool[1] = s0
    aliases = []
    rows = []
    for t in range(6):
        p = pool if t % 2 == 0 else torch.from_dlpack(pool)
        aliases.append(p)
        rows.append(_bi(p, [1], _cut(x, t, t + 1)))
    assert torch.equal(torch.cat(rows), ref)


def test_a_longer_pool_on_memory_registered_through_a_shorter_import_is_refused():
    """An import of two slots has a storage of two slots: the whole buffer on the same memory is refused, not run on
    side buffers that do not hold its slots, and the open rows stay."""
    x, s0 = _inputs(4, 21)
    ref = _reference(x, s0)
    whole = torch.zeros(6, HV, D, D, device="cuda")
    whole[0] = s0
    short = torch.from_dlpack(whole[:2])
    assert torch.equal(_bi(short, [0], _cut(x, 0, 1)), ref[0:1])
    with pytest.raises(BatchInvariantUnsupportedError):
        _bi(whole, [0], _cut(x, 1, 2))
    assert torch.equal(_bi(short, [0], _cut(x, 1, 2)), ref[1:2])


def test_span_and_stash_entries_refuse_what_they_cannot_index():
    x, s0 = _inputs(4, 17)
    pool = torch.zeros(3, HV, D, D, device="cuda")
    pool[0] = s0
    _bi(pool, [0], _cut(x, 0, 1))
    gp = get_pool(pool, HQ)
    mod = gdn_pool._module()
    q, k, v, g, beta = _cut(x, 1, 4)
    out = torch.empty_like(v)
    one, zero, three = _i32([0]), _i32([0]), _i32([3])
    side = gp._side()
    before = [t.clone() for t in (pool, *side)]
    bad_side = list(side)
    bad_side[1] = _strided(side[1])
    for args in (
        (q, k, v, g, beta, one, zero, three, _i32([1, 1]), out, pool, *side),
        (q, k, v, g, beta, one, zero, three, _i32([1]), out[:2], pool, *side),
        (q, k, v, g, beta, one, zero, three, _i32([1]), out, pool, *bad_side),
    ):
        with pytest.raises(RuntimeError):
            mod.gdn_batch_invariant_decode_span(*args, D**-0.5)
    rows = gp.slots * spec.CHUNK
    hist = (
        torch.zeros(rows, HQ, D, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(rows, HV, D, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(rows, HV, device="cuda"),
        torch.zeros(rows, HV, device="cuda"),
    )
    for args in (
        (k, v, g, beta, one, zero, three, pool, _strided(gp.cnt), *hist),
        (k, v, g, beta, one, zero, three, pool, gp.cnt, hist[0][:1], *hist[1:]),
        (k, v, g, beta, one, _i32([0, 0]), three, pool, gp.cnt, *hist),
    ):
        with pytest.raises(RuntimeError):
            mod.gdn_batch_invariant_stash(*args)
    torch.cuda.synchronize()
    for t, b in zip((pool, *side), before, strict=True):
        assert torch.equal(t, b)


def _inside(t):
    """A copy of ``t`` as the middle of a buffer with one slot's rows of margin on both sides."""
    n = t.shape[0]
    wide = torch.zeros((3 * n, *t.shape[1:]), dtype=t.dtype, device=t.device)
    wide[n : 2 * n] = t
    return wide, wide[n : 2 * n]


@pytest.mark.parametrize("slot", [-1, 2, 1 << 30, -(1 << 30)])
def test_launches_on_a_slot_that_does_not_exist_write_nothing(slot):
    """What the module's first launches rely on: a launch whose slot is out of range writes nothing, neither in the
    pool, its side buffers and the kept rows nor around them (a step returns NaN rows)."""
    x, s0 = _inputs(3, 9)
    ref = _reference(x, s0)
    pool = torch.zeros(2, HV, D, D, device="cuda")
    pool[1] = s0
    assert torch.equal(_bi(pool, [1], _cut(x, 0, 1)), ref[0:1])
    gp = get_pool(pool, HQ)
    assert gp.slots == 2
    mod = gdn_pool._module()
    rows = gp.slots * spec.CHUNK
    wides, views = zip(
        *(
            _inside(t)
            for t in (
                pool,
                *gp._side(),
                torch.full((rows, HQ, D), 3.0, dtype=torch.bfloat16, device="cuda"),
                torch.full((rows, HV, D), 3.0, dtype=torch.bfloat16, device="cuda"),
                torch.full((rows, HV), 3.0, device="cuda"),
                torch.full((rows, HV), 3.0, device="cuda"),
            )
        ),
        strict=True,
    )
    state, side, hist = views[0], views[1:10], views[10:]
    before = [t.clone() for t in wides]
    q, k, v, g, beta = _cut(x, 1, 2)
    none, zero, one = _i32([slot]), _i32([0]), _i32([1])
    out = torch.zeros_like(v)
    mod.step(q, k, v, g, beta, none, out, state, *side, D**-0.5)
    assert torch.isnan(out.float()).all()
    no_out = gp._no_out
    mod.span(q, k, v, g, beta, none, zero, zero, zero, no_out, state, *side, D**-0.5)
    mod.span(q, k, v, g, beta, none, zero, one, zero, out, state, *side, D**-0.5)
    mod.stash(k, v, g, beta, none, zero, zero, state, side[1], *hist)
    mod.stash(k, v, g, beta, none, zero, one, state, side[1], *hist)
    torch.cuda.synchronize()
    for t, b in zip(wides, before, strict=True):
        assert torch.equal(t, b)
    assert torch.equal(_bi(pool, [1], _cut(x, 1, 2)), ref[1:2])


def _guarded_pool_views(x, s0, ref):
    pool = torch.zeros(2, HV, D, D, device="cuda")
    pool[1] = s0
    assert torch.equal(_bi(pool, [1], _cut(x, 0, 1)), ref[0:1])
    gp = get_pool(pool, HQ)
    rows = gp.slots * spec.CHUNK
    wides, views = zip(
        *(
            _inside(t)
            for t in (
                pool,
                *gp._side(),
                torch.full((rows, HQ, D), 3.0, dtype=torch.bfloat16, device="cuda"),
                torch.full((rows, HV, D), 3.0, dtype=torch.bfloat16, device="cuda"),
                torch.full((rows, HV), 3.0, device="cuda"),
                torch.full((rows, HV), 3.0, device="cuda"),
            )
        ),
        strict=True,
    )
    return pool, wides, views[0], views[1:10], views[10:]


INT_MIN = -(1 << 31)


@pytest.mark.parametrize(
    "start,end", [(0, 2), (-1, 1), (1, 0), (1, INT_MIN), ((1 << 31) - 1, -2)]
)
def test_span_and_stash_skip_a_row_range_outside_the_inputs(start, end):
    """Rows ``[start, end)`` that are not rows of the inputs are neither read nor kept, also when ``end - start``
    does not fit an int32."""
    x, s0 = _inputs(3, 10)
    ref = _reference(x, s0)
    pool, wides, state, side, hist = _guarded_pool_views(x, s0, ref)
    before = [t.clone() for t in wides]
    mod = gdn_pool._module()
    q, k, v, g, beta = _cut(x, 1, 2)
    slot, st, en, one = _i32([1]), _i32([start]), _i32([end]), _i32([1])
    out = torch.full_like(v, 7.0)
    mod.span(q, k, v, g, beta, slot, st, en, one, out, state, *side, D**-0.5)
    mod.stash(k, v, g, beta, slot, st, en, state, side[1], *hist)
    torch.cuda.synchronize()
    assert torch.equal(out, torch.full_like(v, 7.0))
    for t, b in zip(wides, before, strict=True):
        assert torch.equal(t, b)
    assert torch.equal(_bi(pool, [1], _cut(x, 1, 2)), ref[1:2])
    # the same launch on the row the inputs do hold writes it
    mod.span(q, k, v, g, beta, slot, _i32([0]), one, one, out, state, *side, D**-0.5)
    torch.cuda.synchronize()
    assert not torch.isnan(out.float()).any()
    assert not (out == 7.0).all(dim=-1).any()


@pytest.mark.parametrize("slot", [-1, 0])
def test_a_pool_without_slots_gives_nan_rows(slot):
    """A step or a span on empty pool and side buffers has no slot to read: NaN rows, no fault."""
    x, _ = _inputs(1, 11)
    q, k, v, g, beta = x
    mod = gdn_pool._module()

    def empty(*shape, dtype=torch.bfloat16):
        return torch.zeros((0, *shape), dtype=dtype, device="cuda")

    f32, ch = torch.float32, spec.CHUNK
    state = empty(HV, D, D, dtype=f32)
    side = (
        empty(HV, D, D), empty(HV, dtype=torch.int32), empty(HV, ch, dtype=f32), empty(HV, ch, dtype=f32),
        empty(ch, HV, D), empty(HV, ch, ch), empty(HV, ch, ch), empty(HV, ch, D), empty(HV, ch, D),
    )  # fmt: skip
    none, zero, one = _i32([slot]), _i32([0]), _i32([1])
    out = torch.zeros_like(v)
    mod.gdn_batch_invariant_decode_step(
        q, k, v, g, beta, none, out, state, *side, D**-0.5
    )
    torch.cuda.synchronize()
    assert torch.isnan(out.float()).all()
    out.zero_()
    mod.gdn_batch_invariant_decode_span(
        q, k, v, g, beta, none, zero, one, zero, out, state, *side, D**-0.5
    )
    torch.cuda.synchronize()
    assert torch.isnan(out.float()).all()


@pytest.mark.parametrize("kind", ["step", "span", "stash"])
def test_kernel_name_carries_kind_and_architecture_only(kind, monkeypatch):
    """The cached object is per architecture: the device index of the compile key stays out of its name."""
    from flashinfer.batch_invariant.gdn import step
    from flashinfer.gdn_kernels.device_target import gdn_device_target

    seen = []
    monkeypatch.setattr(
        step.jit, "build_and_load", lambda module, name, fn: seen.append((module, name))
    )
    key = gdn_device_target(torch.device("cuda", 0)).compile_key
    step._compiled.__wrapped__(kind, key)
    name = step.jit.sanitize_symbol_name(f"gdn_bi_{kind}_{key[1]}")
    assert seen == [(step.MODULE, name)]


def test_decode_equals_prefill_when_a_decay_is_subnormal():
    """Rows whose only term is a decay below 2^-126: the step and span kernels flush it to zero as the prefill does."""
    (q, k, v, g, beta), s0 = _inputs(128, 12)
    g = torch.full_like(g, -1.4405)
    beta = beta.clone()
    beta[:64] = 0
    x = (q, k, v, g, beta)

    def pool():
        p = torch.zeros(2, HV, D, D, device="cuda")
        p[0] = s0 * 40
        return p

    a, b, c = pool(), pool(), pool()
    ref = flashinfer.chunk_gated_delta_rule(
        q, k, v, g, beta, initial_state=a, state_indices=_i32([0]), cu_seqlens=_i32([0, 128]),
        use_qk_l2norm_in_kernel=True, gate_domain="log", batch_invariant=True,
    )  # fmt: skip
    steps = torch.cat([_bi(b, [0], _cut(x, p, p + 1)) for p in range(128)])
    spans = torch.cat(
        [
            flashinfer.chunk_gated_delta_rule(
                *_cut(x, p, p + 8),
                initial_state=c,
                state_indices=_i32([0]),
                cu_seqlens=_i32([0, 8]),
                prefix_lens=_i32([p]),
                use_qk_l2norm_in_kernel=True,
                gate_domain="log",
                batch_invariant=True,
            )  # fmt: skip
            for p in range(0, 128, 8)
        ]
    )
    # the input reaches the regime: late rows of the first chunk are the flushed decay alone
    assert (ref[60:64] == 0).all() and (ref[:40] != 0).any(dim=-1).all()
    assert torch.equal(steps.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(spans.view(torch.int16), ref.view(torch.int16))
    assert torch.equal(b, a) and torch.equal(c, a)


def test_warm_up_launches_skipped_in_a_capture_run_at_the_next_call(monkeypatch):
    """A first load inside a graph capture leaves the device unrecorded, so the launches happen once outside one."""
    from flashinfer.batch_invariant.gdn import step

    device = torch.device("cuda", torch.cuda.current_device())
    calls = []
    monkeypatch.setattr(step, "_KEYS", {})
    monkeypatch.setattr(step, "_launch_on_no_slot", lambda d, k: calls.append(d))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    step._kernel("step", device)
    assert calls == [] and device not in step._KEYS
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    step._kernel("step", device)
    step._kernel("span", device)
    assert calls == [device] and device in step._KEYS
