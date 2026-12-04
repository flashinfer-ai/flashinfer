# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The per-pool state of the KDA class and its two placements.

An fp32 state pool ``[S, HV, 128, 128]`` passed as ``initial_state`` holds, per slot, the state at the sequence's last
16-token boundary. The class keeps next to it, keyed by the pool tensor, what the pool cannot hold: per (slot, head) the
rows of the open chunk that later rows of the chunk depend on (the decayed-inverse keys in bf16 and fp32, the ``rhs`` and
bf16 ``update`` rows, the rows of ``L``, the running log2 decay prefix), a bf16 copy of the boundary state, the open-row
count (the low four bits of a word whose upper bits number its writes) and a stamp of the state's first fp32 values that tells a state the caller replaced (a new request in the slot)
from one the class wrote. Two placements compute the class's term:

* the step kernel (:meth:`ExactPool.step`): one launch appends one token per slot and returns its row; the 16th row of a
  chunk commits the next boundary state. Count and stamp are read on the device, so a step needs no host metadata and
  is one node of a captured CUDA graph;
* the chunked prefill on its pinned route (``api._pinned``) for the rows that form whole chunks from a boundary.

``api._append`` appends several tokens per sequence with both: the step kernel up to the next boundary, the prefill
kernel over the whole chunks, the step kernel for the tail. :meth:`ExactPool.span` is the step kernel looping over
several rows per slot in one launch.

A multi-token verify (:meth:`ExactPool.verify`) is that span behind a record of what it overwrites (the count and the
decay prefix; the boundary state and the cached rows a completed chunk replaces, only when the span crosses a boundary),
with the span writing the decay prefix after each of its rows into the record. Settling a verify with fewer rows kept
than were run (:meth:`ExactPool.accept`, or the next verify) sets the slot's count and prefix to the kept position
and, when the kept rows stop before a boundary the span crossed, puts the recorded boundary state and rows back: the
slot is then what that many single steps leave, without running a row again. The kernel of ``settle_kernel.py``
moves bytes and counts only; every row and prefix value is the step kernel's.
"""

from __future__ import annotations

import math
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..support import unsupported
from .spec import CHUNK, CLASS, GATE_LOG2_E, HEAD_DIM, STAMP

_IO = torch.bfloat16
_Key = Tuple[int, int, Tuple[int, ...]]
_POOLS: Dict[_Key, Tuple["ExactPool", Any]] = {}
#: Side states an overlapping extent took over from: kept with the buffer, since a captured graph may still write them.
_RETIRED: Dict[_Key, "ExactPool"] = {}


#: What the step entries raise for a q / k / v (/ g) pointer the kernels cannot load from.
_MISALIGNED = "a tensor read 16 bytes at a time (v of a step: 4) does not start at such a boundary"


def _refuse(what: str):
    return unsupported(CLASS, what, "tensors of the shapes the step kernels address")


def _release(storage: int) -> None:
    # a creation reads the tables through snapshots: a free may run inside it
    for table in (_POOLS, _RETIRED):
        for key in [k for k in list(table) if k[0] == storage]:
            table.pop(key, None)


def _own_tensors():
    """The context in which the class allocates and refills its own tensors: outside inference mode, so later
    calls may write them in either mode."""
    return torch.inference_mode(False)


def _filled(dev: torch.device) -> None:
    # fills run on the caller's stream: wait, so a call on another stream cannot land before them
    torch.cuda.current_stream(dev).synchronize()


def _open(cnt: torch.Tensor) -> torch.Tensor:
    """Where a count word holds open rows (the bits above the low four number its writes; negative: never begun)."""
    return (cnt >= 0) & ((cnt & (CHUNK - 1)) > 0)


def pool_key(pool: torch.Tensor) -> _Key:
    """The identity of a pool: its storage, its offset in it and its shape, so every alias of the same extent of one
    buffer (a full view, a ``detach()``) is the same pool."""
    return (pool.untyped_storage()._cdata, pool.storage_offset(), tuple(pool.shape))


def get_pool(pool: torch.Tensor) -> "ExactPool":
    """The class's state next to ``pool``: created on first use, released when the pool's storage is freed."""
    key = pool_key(pool)
    entry = _POOLS.get(key)
    if entry is not None and not entry[1].expired():
        return entry[0]
    return _new_pool(pool, key)


def _new_pool(pool: torch.Tensor, key: _Key) -> "ExactPool":
    entry = _POOLS.get(key)
    if entry is not None and not entry[1].expired():
        return entry[0]
    if torch.cuda.is_current_stream_capturing():
        raise unsupported(
            CLASS,
            "a pool first used inside a CUDA graph capture",
            "one eager call on the pool before the capture",
        )
    from torch.multiprocessing.reductions import StorageWeakRef

    # keys only: building item tuples could start the collector, whose finalizers change the table
    for k in list(_POOLS):
        found = _POOLS.get(k)
        if found is not None and found[1].expired():
            _release(k[0])
    if pool.data_ptr() % 16:
        raise unsupported(
            CLASS,
            "a state pool that does not start at a 16-byte boundary",
            "a pool whose first element is 16-byte aligned (the kernels load 16 bytes at a time)",
        )
    first, last = key[1], key[1] + pool.numel()
    taken = []
    for other in list(_POOLS):
        storage, offset, shape = other
        if storage != key[0] or offset >= last or first >= offset + math.prod(shape):
            continue
        # another extent of a tracked buffer starts with empty rows: fine only if the tracked one has none open
        found = _POOLS.get(other)
        if found is None:
            continue
        tracked = found[0]
        if bool(_open(tracked.cnt).any()) or (
            tracked.record is not None and bool((tracked.record.meta[..., 0] > 0).any())
        ):
            raise unsupported(
                CLASS,
                "a state pool that overlaps a pool of another shape or offset on the same buffer while that pool has open chunks or a verify to settle",
                "the same pool extent on every call (its open rows and its verify record are kept per extent; settle or reset the slots before another extent takes over)",
            )
        taken.append(other)
    # a refused switch retires nothing
    for other in taken:
        gone = _POOLS.pop(other, None)
        if gone is not None:
            _RETIRED[other] = gone[0]
    ep = _RETIRED.pop(key, None)
    if ep is None:
        ep = ExactPool(pool)
    else:
        with _own_tensors():
            ep.cnt.fill_(-1)
            if ep.record is not None:
                ep.record.meta.zero_()
        _filled(pool.device)
    storage = pool.untyped_storage()
    if not any(k[0] == key[0] for k in (*list(_POOLS), *list(_RETIRED))):
        weakref.finalize(storage, _release, key[0])
    # the first registration stays: a finalizer run during this creation may have made one
    return _POOLS.setdefault(key, (ep, StorageWeakRef(storage)))[0]


class ExactPool:
    #: The verify record, allocated by the first verify on the pool.
    record: Optional["VerifyRecord"] = None

    def __init__(self, pool: torch.Tensor) -> None:
        S, HV = int(pool.shape[0]), int(pool.shape[1])
        dev = pool.device
        self.slots, self.H, self.device = S, HV, dev
        self._fns: dict = {}

        def zeros(*shape, dtype=_IO):
            return torch.zeros(shape, dtype=dtype, device=dev)

        with _own_tensors():
            # a negative count: never begun, so every (slot, head) builds its bf16 copy at its first step
            self.cnt = torch.full((S, HV), -1, dtype=torch.int32, device=dev)
            self.stamp = zeros(S, HV, STAMP, dtype=torch.float32)
            self.state_bf16 = zeros(S, HV, HEAD_DIM, HEAD_DIM)
            self.prefix = zeros(S, HV, HEAD_DIM, dtype=torch.float32)
            self.k_inv_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.k_inv_f32_rows = zeros(S, HV, CHUNK, HEAD_DIM, dtype=torch.float32)
            self.rhs_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.update_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.l_rows = zeros(S, HV, CHUNK, CHUNK)
        _filled(dev)

    def mutable(self) -> Tuple[torch.Tensor, ...]:
        """The tensors a step may change besides the pool and the cached rows of the row it writes."""
        return (self.cnt, self.stamp, self.state_bf16, self.prefix)

    def _check_pool(self, pool) -> None:
        if (
            tuple(pool.shape) != (self.slots, self.H, HEAD_DIM, HEAD_DIM)
            or pool.dtype != torch.float32
            or pool.device != self.device
            or not pool.is_contiguous()
            or pool.data_ptr() % 16
        ):
            raise _refuse(
                "a pool of another extent, layout or device than the one this state was made for"
            )

    def _check_ints(self, pool, *ids) -> None:
        for t in ids:
            if (
                t.ndim != 1
                or t.dtype != torch.int32
                or t.device != pool.device
                or not t.is_contiguous()
                or t.data_ptr() % 4
            ):
                raise _refuse(
                    "slot ids, starts or lens that are not contiguous int32 vectors on the pool's device"
                )

    def _check(self, pool, rows, tokens, beta, out, A_log, dt_bias) -> None:
        """The kernels address every tensor by its base and the batch's shape: refuse any other shape or layout.
        ``api.py`` has made these checks on its own arguments and skips them (``checked=False``)."""
        H = self.H
        shape = (rows, H, HEAD_DIM)
        self._check_pool(pool)
        for t, want in (*((t, shape) for t in (*tokens, out)), (beta, (rows, H))):
            if (
                tuple(t.shape) != want
                or t.dtype != _IO
                or t.device != pool.device
                or not t.is_contiguous()
                or t.data_ptr() % 2
            ):
                raise _refuse(
                    f"a token, beta or output tensor {tuple(t.shape)} {t.dtype}, not contiguous bf16 {want} on the pool's device"
                )
        for t, n in ((A_log, H), (dt_bias, H * HEAD_DIM)):
            if (
                t.numel() != n
                or t.dtype != torch.float32
                or t.device != pool.device
                or t.data_ptr() % 4
            ):
                raise _refuse(
                    "A_log / dt_bias that are not fp32 of the pool's head count on its device"
                )

    def step(
        self,
        pool: torch.Tensor,
        slot_ids: torch.Tensor,
        q_t: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        g_t: torch.Tensor,
        beta_t: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        scale: float,
        out: torch.Tensor,
        checked: bool = True,
    ) -> torch.Tensor:
        """One token per active slot (``slot_ids`` int32 ``[B]``; token inputs ``[B, HV, 128]`` / ``[B, HV]`` bf16,
        contiguous); writes bf16 ``[B, HV, 128]`` into ``out`` and returns it. One launch."""
        if checked:
            self._check_ints(pool, slot_ids)
            self._check(
                pool,
                slot_ids.shape[0],
                (q_t, k_t, v_t, g_t),
                beta_t,
                out,
                A_log,
                dt_bias,
            )
        if (q_t.data_ptr() | k_t.data_ptr()) % 16 or v_t.data_ptr() % 4:
            raise RuntimeError(_MISALIGNED)
        (self._fns.get("step") or self._kernel("step"))(
            q_t,
            k_t,
            v_t,
            g_t,
            beta_t,
            slot_ids,
            out,
            pool,
            self.state_bf16,
            self.cnt,
            self.prefix,
            self.k_inv_rows,
            self.k_inv_f32_rows,
            self.rhs_rows,
            self.update_rows,
            self.l_rows,
            self.stamp,
            A_log.reshape(self.H).contiguous(),
            dt_bias.reshape(self.H, HEAD_DIM).contiguous(),
            float(scale),
            float(lower_bound) * GATE_LOG2_E * 0.5,
        )
        return out

    def begin(self, pool: torch.Tensor, slots: torch.Tensor) -> None:
        """The pool states of ``slots`` (int32) are taken as chunk boundaries: open rows dropped, stamp and bf16 copy
        refreshed. One launch."""
        if slots.numel():
            self._check_ints(pool, slots)
            self._check_pool(pool)
            (self._fns.get("begin") or self._kernel("begin"))(
                slots, pool, self.state_bf16, self.cnt, self.stamp
            )
            if self.record is not None:
                # a slot taken as a boundary has no verify left to settle
                self.record.meta.index_fill_(0, slots.long(), 0)

    def _kernel(self, name: str):
        from .step_kernel import kernel

        fn = self._fns[name] = kernel(name, self.device)
        return fn

    def counts(self, pool: torch.Tensor, slot_list: Sequence[int]) -> List[int]:
        """The open rows of each slot (one device read). A slot whose state the caller replaced is begun first, as
        the step kernel would; heads of one slot that disagree are refused."""
        idx = torch.as_tensor(list(slot_list), dtype=torch.int64, device=self.device)
        cur = pool[:, :, 0, :STAMP].index_select(0, idx).view(torch.int32)
        old = self.stamp.index_select(0, idx).view(torch.int32)
        fresh = self.cnt.index_select(0, idx) < 0
        moved = ((cur != old).flatten(1).any(1) | fresh.any(1)).tolist()
        self.begin(
            pool,
            torch.tensor(
                [s for s, m in zip(slot_list, moved, strict=True) if m],
                dtype=torch.int32,
                device=self.device,
            ),
        )
        cells = self.cnt.index_select(0, idx) & (CHUNK - 1)
        if bool((cells != cells[:, :1]).any()):
            raise unsupported(
                CLASS,
                "a slot whose heads hold different open-row counts",
                "one sequence per slot, every head stepped together",
            )
        return cells[:, 0].tolist()

    def span(
        self,
        pool: torch.Tensor,
        slot_ids: torch.Tensor,
        packed: Tuple[torch.Tensor, ...],
        out: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        scale: float,
        *,
        starts: Optional[torch.Tensor] = None,
        lens: Optional[torch.Tensor] = None,
        stride: int = 0,
        prefix_rows: Optional[torch.Tensor] = None,
        checked: bool = True,
    ) -> None:
        """Sequence ``i`` appends packed rows ``[starts[i], starts[i] + lens[i])`` (int32, on the device; ``stride``
        rows from row ``i * stride`` when ``stride`` is given instead) to slot ``slot_ids[i]`` and writes their rows
        into ``out`` at the same positions. One launch: each block loops over its rows and commits every chunk it
        completes. ``prefix_rows`` (fp32 ``[slots, HV, cap, 128]``) receives the decay prefix after each row. A checked
        ragged call reads ``starts`` and ``lens`` on the host."""
        q, k, v, g, beta = packed
        if stride < 0 or (not stride and (starts is None or lens is None)):
            raise _refuse("a span without starts and lens or a positive stride")
        if checked:
            self._check_ints(pool, slot_ids, *(() if stride else (starts, lens)))
            if not (stride or starts.shape == lens.shape == slot_ids.shape):
                raise _refuse("starts and lens that are not one entry per sequence")
            self._check(pool, q.shape[0], (q, k, v, g), beta, out, A_log, dt_bias)
            if stride and slot_ids.shape[0] * int(stride) > q.shape[0]:
                raise _refuse("spans that leave the packed rows")
            if not stride:
                if torch.cuda.is_current_stream_capturing():
                    raise unsupported(
                        CLASS,
                        "a checked ragged span inside a CUDA graph capture",
                        "checked=False or a stride (the bounds are read on the host)",
                    )
                past = (starts < 0) | (starts.long() + lens > q.shape[0])
                if bool(((lens > 0) & past).any()):
                    raise _refuse("spans that leave the packed rows")
            if prefix_rows is not None and (
                prefix_rows.ndim != 4
                or tuple(prefix_rows.shape[:2]) != (self.slots, self.H)
                or prefix_rows.shape[3] != HEAD_DIM
                or prefix_rows.dtype != torch.float32
                or prefix_rows.device != pool.device
                or not prefix_rows.is_contiguous()
            ):
                raise _refuse(
                    "prefix_rows that is not contiguous fp32 [slots, heads, cap, 128] on the pool's device"
                )
        if (q.data_ptr() | k.data_ptr() | v.data_ptr() | g.data_ptr()) % 16:
            raise RuntimeError(_MISALIGNED)
        # with a stride the kernel ignores starts and lens, without prefix_rows the history: any tensor of the
        # type stands in for them
        (self._fns.get("span") or self._kernel("span"))(
            q,
            k,
            v,
            g,
            beta,
            slot_ids,
            out,
            pool,
            self.state_bf16,
            self.cnt,
            self.prefix,
            self.k_inv_rows,
            self.k_inv_f32_rows,
            self.rhs_rows,
            self.update_rows,
            self.l_rows,
            self.stamp,
            A_log.reshape(self.H).contiguous(),
            dt_bias.reshape(self.H, HEAD_DIM).contiguous(),
            slot_ids if stride else starts,
            slot_ids if stride else lens,
            self.k_inv_f32_rows if prefix_rows is None else prefix_rows,
            float(scale),
            float(lower_bound) * GATE_LOG2_E * 0.5,
            int(stride),
            0 if prefix_rows is None else int(prefix_rows.shape[2]),
        )

    def verify_record(self) -> "VerifyRecord":
        """The pool's verify record: allocated once, outside a graph capture, with room for a whole chunk of rows."""
        if self.record is None:
            if torch.cuda.is_current_stream_capturing():
                raise unsupported(
                    CLASS,
                    "a verify or a settlement first run on a pool inside a CUDA graph capture",
                    "one eager verify on the pool before the capture",
                )
            from .settle_kernel import kernel

            rec = VerifyRecord(self.slots, self.H, CHUNK, self.device)
            # built here, on an eager call: a settlement may first run inside a capture
            rec.settle = kernel(self.device)
            # the first record stays: a finalizer run during the allocation may have made and used one
            self.__dict__.setdefault("record", rec)
        return self.record

    def settle(
        self,
        pool: torch.Tensor,
        slot_ids: torch.Tensor,
        accepted: Optional[torch.Tensor],
        tokens: int = 0,
    ) -> None:
        """Settle each slot's pending verify with ``accepted[i]`` of its rows kept (``None``: all of them) and, for
        ``tokens > 0``, record what a span of that many rows will overwrite. One launch, nothing read back; a no-op
        on a pool that never ran a verify (refused inside a capture, where the graph would stay empty)."""
        rec = self.record
        if rec is None:
            if torch.cuda.is_current_stream_capturing():
                self.verify_record()
            return
        # the kernel reads the vectors by element: any contiguous shape of one entry per sequence
        slot_ids, accepted = (
            t.view(-1) if t is not None and t.ndim != 1 and t.is_contiguous() else t
            for t in (slot_ids, accepted)
        )
        self._check_ints(pool, slot_ids, *(() if accepted is None else (accepted,)))
        self._check_pool(pool)
        if (
            not self.slots * self.H
            or not slot_ids.numel()
            or not 0 <= int(tokens) <= min(CHUNK, rec.cap)
            or (accepted is not None and accepted.numel() != slot_ids.numel())
        ):
            raise _refuse(
                "a settlement on a pool without slots, without slot ids, with other counts than slot ids or with more rows than a chunk"
            )
        rec.settle(
            slot_ids,
            slot_ids if accepted is None else accepted,
            pool,
            self.state_bf16,
            self.cnt,
            self.prefix,
            self.k_inv_rows,
            self.k_inv_f32_rows,
            self.rhs_rows,
            self.update_rows,
            self.l_rows,
            self.stamp,
            *rec.buffers(),
            int(accepted is not None),
            int(tokens),
        )

    def verify(
        self,
        pool: torch.Tensor,
        slot_ids: torch.Tensor,
        accepted: Optional[torch.Tensor],
        packed: Tuple[torch.Tensor, ...],
        out: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        scale: float,
        tokens: int,
        caller_output: bool = False,
        checked: bool = True,
    ) -> None:
        """The slots' pending verifies settled with ``accepted``, then ``tokens`` packed rows per sequence appended
        behind a record; their rows go to ``out``. Two launches, nothing read back. A ``caller_output`` that shares
        memory with a tensor the span reads is refused before anything runs."""
        rec = self.verify_record()
        # every copy the span needs is made before the settlement changes the slot
        if not (A_log.is_contiguous() and dt_bias.is_contiguous()):
            A_log, dt_bias = A_log.contiguous(), dt_bias.contiguous()
        if caller_output:
            # blocks write their rows while others still read: byte ranges of what the kernel is handed
            lo = out.data_ptr()
            n = out.numel() * 2
            hi = lo + n
            q, k, v, g, beta = packed
            ids = 4 * slot_ids.numel()
            read = (
                (q, n, "q"),
                (k, n, "k"),
                (v, n, "v"),
                (g, n, "g"),
                (beta, n // HEAD_DIM, "beta"),
                (slot_ids, ids, "ssm_state_indices"),
                (
                    slot_ids if accepted is None else accepted,
                    ids,
                    "num_accepted_tokens",
                ),
                (A_log, 4 * self.H, "A_log"),
                (dt_bias, 4 * self.H * HEAD_DIM, "dt_bias"),
            )
            for t, size, name in read:
                a = t.data_ptr()
                if a < hi and lo < a + size:
                    raise unsupported(
                        CLASS,
                        f"an output that shares memory with {name}",
                        "an output buffer of its own",
                    )
        if checked:
            # a refusal comes before the settlement changes the slot
            q, k, v, g, beta = packed
            lower_bound, scale = float(lower_bound), float(scale)
            self._check_ints(pool, slot_ids, *(() if accepted is None else (accepted,)))
            self._check(pool, q.shape[0], (q, k, v, g), beta, out, A_log, dt_bias)
            if tokens <= 0 or slot_ids.shape[0] * int(tokens) > q.shape[0]:
                raise _refuse("spans that leave the packed rows")
            if (q.data_ptr() | k.data_ptr() | v.data_ptr() | g.data_ptr()) % 16:
                raise RuntimeError(_MISALIGNED)
        if slot_ids.ndim != 1:
            # the span takes a vector: refused before the settlement changes the slot
            raise _refuse("slot ids that are not a vector")
        self.settle(pool, slot_ids, accepted, tokens)
        self.span(
            pool,
            slot_ids,
            packed,
            out,
            A_log,
            dt_bias,
            lower_bound,
            scale,
            stride=tokens,
            prefix_rows=rec.prefix_rows,
            checked=False,
        )


class VerifyRecord:
    """Per slot: what the last verify's span overwrote, and the decay prefix after each of its rows (``cap`` rows of
    room: a chunk)."""

    def __init__(self, S: int, HV: int, cap: int, dev: torch.device) -> None:
        self.cap = cap
        #: The settle kernel for the pool's device.
        self.settle: Any = None

        def zeros(*shape, dtype=_IO):
            return torch.zeros(shape, dtype=dtype, device=dev)

        with _own_tensors():
            # per (slot, head): rows pending, the count word after them, the open rows before them, the cached
            # rows recorded
            self.meta = zeros(S, HV, 4, dtype=torch.int32)
            self.prefix = zeros(S, HV, HEAD_DIM, dtype=torch.float32)
            self.prefix_rows = zeros(S, HV, cap, HEAD_DIM, dtype=torch.float32)
            self.state = zeros(S, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32)
            self.k_inv_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.k_inv_f32_rows = zeros(S, HV, CHUNK, HEAD_DIM, dtype=torch.float32)
            self.rhs_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.update_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.l_rows = zeros(S, HV, CHUNK, CHUNK)
        _filled(dev)

    def buffers(self) -> Tuple[torch.Tensor, ...]:
        return (
            self.meta,
            self.prefix,
            self.prefix_rows,
            self.state,
            self.k_inv_rows,
            self.k_inv_f32_rows,
            self.rhs_rows,
            self.update_rows,
            self.l_rows,
        )
