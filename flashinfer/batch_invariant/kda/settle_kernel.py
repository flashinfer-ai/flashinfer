# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Record and settlement of the multi-token verify of ``kda.bf16.c16`` as a CuTe-DSL kernel: bytes and counts, no row
arithmetic. CTA = (sequence, head), 256 threads, no shared memory.

The layout, the count word, the test for a replaced state and the bf16 copy of a state are the step kernel's
(:mod:`.step_kernel`); the only floating-point instruction is the ``cvt.rn.bf16x2.f32`` that rebuilds the bf16 copy
of a boundary state the settlement puts back.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32

from ...gdn_kernels.device_target import gdn_device_target
from . import ptx
from .step_kernel import (
    CH,
    D,
    NTHR,
    STAMP,
    _bf16_words,
    _stamp_diff,
    _fake,
    _next_count,
    _p,
    _sel,
    _sel64,
)

#: Per (slot, head): rows pending, the count word after them, the open rows before them, cached rows recorded (-1: none).
META = 4

MODULE = "batch_invariant_kda_verify"

_NAMES = (
    "state",
    "state16",
    "cnt",
    "pref",
    "Kc",
    "Kf",
    "Rc",
    "Uc",
    "Lc",
    "stamp",
    "meta",
    "vpref",
    "phist",
    "vstate",
    "vK",
    "vF",
    "vR",
    "vU",
    "vL",
)

# (live rows, their record, bytes per cached row, 16-byte pieces per thread for a whole chunk)
_ROWS = (
    ("Kc", "vK", D * 2, 1),
    ("Kf", "vF", D * 4, 2),
    ("Rc", "vR", D * 2, 1),
    ("Uc", "vU", D * 2, 1),
    ("Lc", "vL", CH * 2, 1),
)


def _not(cond):
    return _p(cond) == 0


def _copy16(dst, src, nbytes, pieces: int):
    """``nbytes`` (a multiple of 16, at most ``pieces * NTHR * 16``) from ``src`` to ``dst``, 16 bytes per thread and
    piece; a thread issues its loads before its first store."""
    tid = ptx.thread_id()
    offs = [(tid + i * NTHR) * 16 for i in range(pieces)]
    on = [_p(u < nbytes) for u in offs]
    words = [ptx.ldg(src + Int32(u), 4, p) for u, p in zip(offs, on, strict=True)]
    for u, p, w in zip(offs, on, words, strict=True):
        ptx.stg(dst + Int32(u), w, p)


def _copy_rows(t, sh, rows, back: bool):
    """The first ``rows`` cached rows of the open chunk into the record, or ``back`` from it."""
    for live, rec, row_bytes, pieces in _ROWS:
        a = ptx.At(t[live], sh, CH * row_bytes)
        b = ptx.At(t[rec], sh, CH * row_bytes)
        _copy16(a if back else b, b if back else a, rows * row_bytes, pieces)


def _restore_state(S32, S16, V32, stamp):
    """The recorded boundary state back into the pool, with its bf16 copy and stamp as the step's begin writes them."""
    tid = ptx.thread_id()
    e8 = [8 * (tid + i * NTHR) for i in range(D * D // 8 // NTHR)]
    xy = [
        (ptx.ldg_f(V32 + Int32(e) * 4, 4), ptx.ldg_f(V32 + Int32(e) * 4 + 16, 4))
        for e in e8
    ]
    for e, (x, y) in zip(e8, xy, strict=True):
        ptx.stg_f(S32 + Int32(e) * 4, x)
        ptx.stg_f(S32 + Int32(e) * 4 + 16, y)
        ptx.stg(S16 + Int32(e) * 2, _bf16_words(x, y))
    lt = _p(tid < STAMP)
    ptx.stg_f(stamp + Int32(tid) * 4, [ptx.ldg_f(V32 + Int32(tid) * 4, 1, lt)], lt)


def _settle(t, sh, b, n, cap, has_accepted, accepted):
    at = ptx.At
    tid = ptx.thread_id()
    S32 = at(t["state"], sh, D * D * 4)
    V32 = at(t["vstate"], sh, D * D * 4)
    pref = at(t["pref"], sh, D * 4)
    vpref = at(t["vpref"], sh, D * 4)
    cnt = at(t["cnt"], sh, 4)
    meta = at(t["meta"], sh, META * 4)
    pending, after, before, saved = (ptx.ldg(meta + 4 * i) for i in range(META))
    c0 = ptx.ldg(cnt)
    diff = _stamp_diff(S32, at(t["stamp"], sh, STAMP * 4))
    moved = (c0 < 0) | (diff != 0)
    # the record stands only while the count word (every later write renumbers it), the state and the prefix are
    # as the verify left them
    last = at(t["phist"], sh * cap + _sel(pending > 0, pending - 1, 0), D * 4)
    live = (pending > 0) & (c0 == after) & _not(moved) & (_stamp_diff(pref, last) == 0)
    given = ptx.ldg(at(accepted, b, 4), 1, has_accepted)
    a = _sel(has_accepted != 0, _sel(given < 0, 0, given), pending)
    back = live & (a < pending)
    pos = before + a
    # kept rows stop before the boundary the verify crossed: its state and rows come back
    undo = back & (saved >= 0) & (pos < CH)
    # the prefix of the kept position: as found, after kept row a - 1, or the one before the verify
    kept = back & (a > 0)
    src = at(
        _sel64(back, _sel64(a > 0, t["phist"], t["vpref"]), t["pref"]),
        _sel(kept, sh * cap + a - 1, sh),
        D * 4,
    )
    lt_d = _p(tid < D)
    pv = ptx.ldg_f(src + Int32(tid) * 4, 1, lt_d)
    cute.arch.barrier()
    tid = ptx.thread_id()
    lt_d = _p(tid < D)
    ptx.stg_f(pref + Int32(tid) * 4, [pv], lt_d & _p(back))

    def put_back():
        _restore_state(
            S32, at(t["state16"], sh, D * D * 2), V32, at(t["stamp"], sh, STAMP * 4)
        )
        _copy_rows(t, sh, saved, True)

    cutlass.if_generate(undo, put_back)
    # the slot's count now: where the kept rows leave it, else as found
    p = _sel(back, pos & (CH - 1), _sel(moved, 0, c0 & (CH - 1)))
    c1 = _sel(back, _next_count(c0, p), c0)

    def settle_only():
        first = _p(ptx.thread_id() == 0)
        ptx.stg(meta, [0], first)
        ptx.stg(cnt, [c1], first & _p(back))

    def record():
        cute.arch.barrier()
        tid = ptx.thread_id()
        rows = p + n - CH
        ptx.stg_f(vpref + Int32(tid) * 4, [pv], _p(tid < D))

        def crossing():
            # after an undo the record already holds this boundary state
            cutlass.if_generate(
                _not(undo),
                lambda: _copy16(V32, S32, Int32(D * D * 4), D * D * 4 // (16 * NTHR)),
            )
            _copy_rows(t, sh, rows, False)

        cutlass.if_generate(rows >= 0, crossing)
        tid = ptx.thread_id()
        # the word the span leaves: one more write behind the count as this kernel leaves it
        c2 = _next_count(c1, (p + n) & (CH - 1))
        word = _sel(
            tid == 0, n, _sel(tid == 1, c2, _sel(tid == 2, p, _sel(rows < 0, -1, rows)))
        )
        ptx.stg(meta + Int32(tid) * 4, [word], _p(tid < META))
        ptx.stg(cnt, [c1], _p(tid == 0) & _p(back))

    cutlass.if_generate(n <= 0, settle_only, record)


@cute.kernel
def _settle_kernel(
    slots: cute.Tensor,
    accepted: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    pref: cute.Tensor,
    Kc: cute.Tensor,
    Kf: cute.Tensor,
    Rc: cute.Tensor,
    Uc: cute.Tensor,
    Lc: cute.Tensor,
    stamp: cute.Tensor,
    meta: cute.Tensor,
    vpref: cute.Tensor,
    phist: cute.Tensor,
    vstate: cute.Tensor,
    vK: cute.Tensor,
    vF: cute.Tensor,
    vR: cute.Tensor,
    vU: cute.Tensor,
    vL: cute.Tensor,
    has_accepted: Int32,
    n: Int32,
):
    bidx, _, _ = cute.arch.block_idx()
    tensors = (
        state,
        state16,
        cnt,
        pref,
        Kc,
        Kf,
        Rc,
        Uc,
        Lc,
        stamp,
        meta,
        vpref,
        phist,
        vstate,
        vK,
        vF,
        vR,
        vU,
        vL,
    )
    t = {name: x.iterator.toint() for name, x in zip(_NAMES, tensors, strict=True)}
    H = Int32(state.shape[1])
    S = Int32(state.shape[0])
    cap = Int32(phist.shape[2])
    b = bidx // H
    slot = ptx.ldg(ptx.At(slots.iterator.toint(), b, 4))
    cutlass.if_generate(
        (slot >= 0) & (slot < S),
        lambda: _settle(
            t, slot * H + bidx % H, b, n, cap, has_accepted, accepted.iterator.toint()
        ),
    )


@cute.jit
def _settle_launch(
    slots: cute.Tensor,
    accepted: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    pref: cute.Tensor,
    Kc: cute.Tensor,
    Kf: cute.Tensor,
    Rc: cute.Tensor,
    Uc: cute.Tensor,
    Lc: cute.Tensor,
    stamp: cute.Tensor,
    meta: cute.Tensor,
    vpref: cute.Tensor,
    phist: cute.Tensor,
    vstate: cute.Tensor,
    vK: cute.Tensor,
    vF: cute.Tensor,
    vR: cute.Tensor,
    vU: cute.Tensor,
    vL: cute.Tensor,
    has_accepted: Int32,
    n: Int32,
    stream: cuda.CUstream,
):
    _settle_kernel(
        slots,
        accepted,
        state,
        state16,
        cnt,
        pref,
        Kc,
        Kf,
        Rc,
        Uc,
        Lc,
        stamp,
        meta,
        vpref,
        phist,
        vstate,
        vK,
        vF,
        vR,
        vU,
        vL,
        has_accepted,
        n,
    ).launch(
        grid=[cute.size(slots.shape[0]) * cute.size(state.shape[1]), 1, 1],
        block=[NTHR, 1, 1],
        stream=stream,
    )


def _compile_settle(arch: str, **compile_options):
    bf, f32, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32
    rows = (_fake(bf, 4, 16), _fake(f32, 4, 16), *(_fake(bf, 4, 16) for _ in range(3)))
    return cute.compile(
        _settle_launch,
        _fake(i32, 1, 4),
        _fake(i32, 1, 4),
        _fake(f32, 4, 16),
        _fake(bf, 4, 16),
        _fake(i32, 2, 4),
        _fake(f32, 3, 4),
        *rows,
        _fake(f32, 3, 4),
        _fake(i32, 3, 4),
        _fake(f32, 3, 4),
        _fake(f32, 4, 4),
        _fake(f32, 4, 16),
        *rows,
        Int32(0),
        Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--gpu-arch {arch} --enable-tvm-ffi --opt-level 3",
        **compile_options,
    )


_KERNELS: dict = {}


def kernel(device: torch.device):
    """The settle kernel compiled for ``device``'s architecture."""
    arch = gdn_device_target(device).arch
    fn = _KERNELS.get(arch)
    if fn is None:
        from .. import jit

        with torch.cuda.device(device):
            fn = jit.build_and_load(
                MODULE, "settle", functools.partial(_compile_settle, arch)
            )
        fn = _KERNELS.setdefault(arch, fn)
    return fn
