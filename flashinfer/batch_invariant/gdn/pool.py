# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The per-pool state of the GDN class and its placements.

An fp32 state pool ``[S, HV, 128, 128]`` passed as ``initial_state`` holds, per slot, the state at the sequence's last
64-token boundary. The class keeps next to it, keyed by the pool's storage, what the pool cannot hold: the rows of the
open chunk's solve that the step kernel caches per (slot, v-head) (the normalized keys, the log2 gates and betas, the M
and X rows of the blocked inverse, the VKS and NV rows), a bf16 copy of the boundary state and the open-row count. Two
kernels compute the class's term:

* the step kernel: one launch appends one token per slot and returns its row (:meth:`GdnPool.step`), or, in its span
  form, a run of tokens per slot (:meth:`GdnPool.span`); the 64th row of a chunk commits the next boundary state. It
  reads its count on the device, so neither form needs host metadata;
* the pinned prefill for whole chunks from a boundary (:meth:`GdnPool.extend_whole_chunks`, :meth:`GdnPool.extend`):
  one call in place that also returns the rows of the open tails and stores each sequence's last boundary state as a
  checkpoint. The tails' raw rows are kept next to the pool (one launch) and their cached rows built by one span
  launch before the slot's next step (:meth:`GdnPool.rebuild`); until then the slot's count cell is negative and a
  step launched without that rebuild (a captured graph) returns NaN rows for it.
"""

from __future__ import annotations

import functools
import threading
import weakref
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..support import byte_range, unsupported
from .spec import CHUNK, CLASS, HEAD_DIM

_IO = torch.bfloat16
#: Count-cell value of the step kernel that asks for a refresh of the bf16 state copy (negative marks unbuilt rows).
STALE = 256
_POOLS: Dict[Tuple[int, int, int, torch.device], "GdnPool"] = {}


@functools.cache
def _module():
    from .step import StepModule

    return StepModule


def pool_key(pool: torch.Tensor) -> Tuple[int, int, int, torch.device]:
    """The pool's identity: its storage, where it starts in it and its head count (a view from the same first slot is
    the same pool; a view that starts at another slot is another pool with its own open rows)."""
    return (
        pool.untyped_storage().data_ptr(),
        pool.storage_offset(),
        int(pool.shape[1]),
        pool.device,
    )


def refuse_shared(name: str, buffer: torch.Tensor, others) -> None:
    """A buffer the call writes may share no memory with another argument: ``others`` are ``(name, value)`` pairs."""
    lo, hi = byte_range(buffer)
    for other_name, other in others:
        if isinstance(other, torch.Tensor) and other.device == buffer.device:
            a, b = byte_range(other)
            if lo < b and a < hi:
                raise unsupported(
                    CLASS,
                    f"{name} that shares memory with {other_name}",
                    "a buffer of its own",
                )
    if overlaps_a_pool(buffer):
        raise unsupported(
            CLASS,
            f"{name} that shares memory with a state pool of the class",
            "a buffer of its own",
        )


def overlaps_a_pool(t: torch.Tensor) -> bool:
    """Whether ``t`` shares memory with any slot of a registered pool on its device."""
    lo, hi = byte_range(t)
    for (base, offset, HV, dev), gp in list(_POOLS.items()):
        start = base + 4 * offset
        end = start + 4 * gp.slots * HV * HEAD_DIM * HEAD_DIM
        if dev == t.device and lo < end and start < hi:
            return True
    return False


def capturing(device: torch.device) -> bool:
    """Whether a CUDA graph capture is open on ``device`` (which need not be the current device)."""
    if device.index is None or device.index == torch.cuda.current_device():
        return torch.cuda.is_current_stream_capturing()
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def get_pool(pool: torch.Tensor, num_q_heads: int) -> "GdnPool":
    """The class's state next to ``pool`` (created on first use for every slot the pool's storage can hold from the
    pool's offset, released when that storage is freed, so any view of a long-lived buffer keeps its state)."""
    key = pool_key(pool)
    gp = _POOLS.get(key)
    if gp is not None:
        held = gp.storage()
        if held is None or held.data_ptr() != key[0]:
            # registered for a storage whose memory has since moved or been released
            gp = None
        elif int(pool.shape[0]) > gp.slots:
            raise unsupported(
                CLASS,
                f"a pool of {int(pool.shape[0])} slots on memory the class holds the state of {gp.slots} slots for",
                "the pool the first call named, or a view of it",
            )
    if gp is None:
        if capturing(pool.device):
            raise RuntimeError(
                "the first call on a pool allocates the class's state next to it: run it outside the CUDA graph"
                " capture"
            )
        storage = pool.untyped_storage()
        slot_bytes = 4 * int(pool.shape[1]) * HEAD_DIM * HEAD_DIM
        capacity = (storage.nbytes() - 4 * pool.storage_offset()) // slot_bytes
        gp = GdnPool(max(capacity, int(pool.shape[0])), pool, num_q_heads)
        _POOLS[key] = gp
        weakref.finalize(storage, _release, key, weakref.ref(gp))
    return gp


def _release(key, gp_ref) -> None:
    if _POOLS.get(key) is gp_ref():
        _POOLS.pop(key, None)


def _raise_if_misaligned(e: Exception) -> None:
    if "% 16 == 0" in str(e) or "Misaligned Tensor data" in str(e):
        raise unsupported(
            CLASS,
            "a buffer that is not 16-byte aligned",
            "16-byte aligned inputs, output and pool",
        ) from e


def _pinned(
    rows,
    cu,
    cu_cpu,
    pool,
    read_slots,
    write_slots,
    scale,
    output=None,
    checkpoints=None,
):
    """The class's term: the chunked prefill without context parallelism, from the pool's fp32 states.
    ``checkpoints = (rows, starts)`` stores 64-token boundary states in the pool rows listed (-1 skips one)."""
    from ...gdn_prefill import chunk_gated_delta_rule

    q, k, v, g, beta = rows
    extra = {}
    if checkpoints is not None:
        extra = dict(
            state_checkpoints=pool,
            checkpoint_every_n_tokens=CHUNK,
            checkpoint_state_indices=checkpoints[0],
            checkpoint_cu_starts=checkpoints[1],
        )
    try:
        out, _ = chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu_cpu,
            state_indices=read_slots,
            output_state_indices=write_slots,
            output=output,
            use_qk_l2norm_in_kernel=True,
            backend="flashinfer",
            use_cp=False,
            gate_domain="log",
            **extra,
        )
    except (RuntimeError, ValueError) as e:
        _raise_if_misaligned(e)
        raise
    return out


_ZERO: Dict[Tuple[torch.device, int], Tuple[torch.Tensor, torch.Tensor]] = {}
#: replaced index tensors, kept so that a launch still queued on another stream never reads freed memory
_RETIRED: List[torch.Tensor] = []


_ZERO_LOCK = threading.Lock()
_INDEX: "OrderedDict[tuple, Tuple[torch.Tensor, ...]]" = OrderedDict()
_INDEX_LOCK = threading.Lock()


def index_tensors(
    kind: str, offs: Sequence[int], dev: torch.device, build, dtypes=(torch.int32,)
):
    """Device index tensors derived from the host offsets (``build()`` returns one list per dtype), complete when
    returned and never written. The last 16 are kept, keyed by stream, so a call with the offsets of an earlier one
    copies nothing."""
    key = (kind, dev, torch.cuda.current_stream(dev).cuda_stream, tuple(offs))
    with _INDEX_LOCK:
        got = _INDEX.get(key)
        if got is not None:
            _INDEX.move_to_end(key)
            return got
    got = tuple(
        torch.tensor(values, dtype=dtype, device=dev)
        for values, dtype in zip(build(), dtypes, strict=True)
    )
    with _INDEX_LOCK:
        _INDEX[key] = got
        while len(_INDEX) > 16:
            _INDEX.popitem(last=False)
    return got


def _grown(cached, dev, HV, N) -> Tuple[torch.Tensor, torch.Tensor]:
    if cached is not None:
        state = cached[0]
    else:
        state = torch.zeros(1, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device=dev)
    skip = torch.full((max(2 * N, 64),), -1, dtype=torch.int32, device=dev)
    if cached is not None:
        _RETIRED.append(cached[1])
    # returned only once filled: another stream may use them next
    torch.cuda.current_stream(dev).synchronize()
    return state, skip


def zero_state_prefill(rows, cu, offs, scale, out) -> torch.Tensor:
    """The class's term for whole sequences from the zero state: one pinned launch, no pool read or written."""
    v = rows[2]
    dev, HV, N = v.device, int(v.shape[1]), len(offs) - 1
    cached = _ZERO.get((dev, HV))
    if cached is None or cached[1].numel() < N:
        with _ZERO_LOCK:
            cached = _ZERO.get((dev, HV))
            if cached is None or cached[1].numel() < N:
                cached = _ZERO[(dev, HV)] = _grown(cached, dev, HV, N)
    state, skip = cached
    if cu is None:
        (cu,) = index_tensors("cu", offs, dev, lambda: (offs,))
    return _pinned(rows, cu, list(offs), state, skip[:N], skip[:N], scale, output=out)


class GdnPool:
    def __init__(self, slots: int, pool: torch.Tensor, num_q_heads: int) -> None:
        S, HV, HQ = int(slots), int(pool.shape[1]), int(num_q_heads)
        dev = pool.device
        self.slots, self.HV, self.HQ, self.device = S, HV, HQ, dev
        self.storage = weakref.ref(pool.untyped_storage())

        def zeros(*shape, dtype=_IO):
            return torch.zeros(shape, dtype=dtype, device=dev)

        self.kn = zeros(S, CHUNK, HV, HEAD_DIM)
        self.state_bf16 = zeros(S, HV, HEAD_DIM, HEAD_DIM)
        self.cnt = torch.full((S, HV), STALE, dtype=torch.int32, device=dev)
        self.ring_l = zeros(S, HV, CHUNK, dtype=torch.float32)
        self.ring_b = zeros(S, HV, CHUNK, dtype=torch.float32)
        self.m_rows = zeros(S, HV, CHUNK, CHUNK)
        self.x_rows = zeros(S, HV, CHUNK, CHUNK)
        self.vks_rows = zeros(S, HV, CHUNK, HEAD_DIM)
        self.nv_rows = zeros(S, HV, CHUNK, HEAD_DIM)
        #: the ``prefix_lens`` of a call whose sequences all start at a chunk boundary
        self.zero_prefix = zeros(S, dtype=torch.int32)
        #: slot -> open rows a prefill left for the next step to build (their raw rows are in ``_hist``)
        self.pending: Dict[int, int] = {}
        self._hist: Optional[Tuple[torch.Tensor, ...]] = None
        self._no_out = torch.empty((0, HV, HEAD_DIM), dtype=_IO, device=dev)
        # a pool is never created inside a graph capture: the kernels' first launches happen here
        _module().load(dev)

    def _side(self):
        return (
            self.state_bf16,
            self.cnt,
            self.ring_l,
            self.ring_b,
            self.kn,
            self.m_rows,
            self.x_rows,
            self.vks_rows,
            self.nv_rows,
        )

    def _idx(self, values, dtype=torch.int32) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values), dtype=dtype, device=self.device)

    def stash(self, slots, starts, ends, slot_list, tails, packed, pool) -> None:
        """Keep rows ``[starts[i], ends[i])`` of ``packed``, the open tail a prefill left in ``slots[i]``, for
        :meth:`rebuild`; a slot without a tail is marked for a refresh of its bf16 state copy."""
        rows = packed[1:]
        if self._hist is None:
            n = self.slots * CHUNK
            self._hist = tuple(
                torch.zeros((n, *x.shape[1:]), dtype=x.dtype, device=self.device)
                for x in rows
            )
        _module().stash(*rows, slots, starts, ends, pool, self.cnt, *self._hist)
        for slot, n in zip(slot_list, tails, strict=True):
            if n:
                self.pending[slot] = n
            else:
                self.pending.pop(slot, None)

    def rebuild(self, pool: torch.Tensor) -> None:
        """Build the cached rows of every pending tail ``pool`` can address (a shorter view leaves the others pending):
        one span launch over the kept rows, which skips a slot whose count cell no longer marks it (a later call
        restarted it)."""
        if not self.pending:
            return
        limit = int(pool.shape[0])
        work = [(s, n) for s, n in self.pending.items() if s < limit]
        if not work:
            return
        if capturing(self.device):
            raise RuntimeError(
                "a slot of this pool holds a prefill's open tail: run the first call after the prefill outside the"
                " CUDA graph capture"
            )
        m = self._idx(
            [
                [s for s, _ in work],
                [s * CHUNK for s, _ in work],
                [s * CHUNK + n for s, n in work],
            ]
        )
        k, v, g, beta = self._hist
        self.span(
            pool,
            m[0],
            m[1],
            m[2],
            self.zero_prefix[: len(work)],
            (k, k, v, g, beta),
            1.0,
            self._no_out,
        )
        for s, _ in work:
            del self.pending[s]

    def step(self, pool, slots, q, k, v, g, beta, scale, out) -> None:
        """One token per slot: ``out[i]`` is the row of ``slots[i]``'s sequence at its position."""
        self.rebuild(pool)
        try:
            _module().step(q, k, v, g, beta, slots, out, pool, *self._side(), scale)
        except RuntimeError as e:
            _raise_if_misaligned(e)
            raise

    def span(self, pool, slots, starts, ends, prefix, packed, scale, out) -> None:
        """Rows ``[starts[i], ends[i])`` of ``packed`` appended to ``slots[i]`` in one launch (int32 device tensors).
        ``prefix[i] % 64`` must be the slot's open-row count, or 0 to start from the slot's state as a chunk boundary;
        the rows of a slot that holds another count are NaN and the slot is left as it was. An empty run at a boundary
        only marks the bf16 state copy for a refresh."""
        q, k, v, g, beta = packed
        try:
            _module().span(
                q,
                k,
                v,
                g,
                beta,
                slots,
                starts,
                ends,
                prefix,
                out,
                pool,
                *self._side(),
                scale,
            )
        except RuntimeError as e:
            _raise_if_misaligned(e)
            raise

    def extend_whole_chunks(
        self, pool, slots, slot_list, offs, cu, packed, scale, out, default=False
    ) -> None:
        """A prefill of whole chunks from the slots' states, over the caller's tensors as they are; it drops the
        pending tails of ``slot_list`` (None inside a graph capture, where the slots are not read)."""
        if cu is None:
            cu = self._idx(offs)
        _pinned(packed, cu, list(offs), pool, slots, slots, scale, output=out)
        if default:
            self.cnt[: len(offs) - 1].fill_(STALE)
        else:
            self.cnt.index_fill_(0, slots.long(), STALE)
        if self.pending and slot_list is not None:
            for s in slot_list:
                self.pending.pop(s, None)

    def extend(
        self,
        pool: torch.Tensor,
        slots: torch.Tensor,
        slot_list: Sequence[int],
        counts: Sequence[int],
        offs: Sequence[int],
        cu: Optional[torch.Tensor],
        packed: Tuple[torch.Tensor, ...],
        scale,
        out: torch.Tensor,
    ) -> None:
        """Append tokens ``[offs[i], offs[i + 1])`` of ``packed`` to slot ``slot_list[i]`` (``slots`` and the int32
        offsets ``cu`` on the device), which holds ``counts[i]`` open rows; a slot at 0 starts from its state as a chunk
        boundary. ``out`` receives the rows. At least one sequence brings a whole chunk."""
        N = len(slot_list)
        if not any(counts):
            # one prefill call in place with the last boundary states as checkpoints; the tails' rows are kept
            rows, starts, tail_starts = [], [0], []
            for i, slot in enumerate(slot_list):
                chunks = (offs[i + 1] - offs[i]) // CHUNK
                rows += [-1] * (chunks - 1) + [slot] * (chunks > 0)
                starts.append(len(rows))
                tail_starts.append(offs[i] + chunks * CHUNK)
            meta = self._idx(
                np.concatenate([rows, starts, [-1] * N, tail_starts, offs[1:], offs])
            )
            cuts = np.cumsum([0, len(rows), N + 1, N, N, N, N + 1])
            ck_rows, ck_starts, no_write, t0, t1, cu_up = (
                meta[a:b] for a, b in zip(cuts, cuts[1:], strict=False)
            )
            _pinned(
                packed,
                cu if cu is not None else cu_up,
                list(offs),
                pool,
                slots,
                no_write,
                scale,
                output=out,
                checkpoints=(ck_rows, ck_starts),
            )
            tails = [offs[i + 1] - t for i, t in enumerate(tail_starts)]
            self.stash(slots, t0, t1, slot_list, tails, packed, pool)
            return
        # open chunks first (to their boundary, or the whole piece), then whole chunks, then open tails
        self.rebuild(pool)
        cont = [i for i, c in enumerate(counts) if c]
        held = self.cnt[:, 0].index_select(
            0, self._idx([slot_list[i] for i in cont], torch.int64)
        )
        for i, h in zip(cont, held.tolist(), strict=True):
            if h != counts[i]:
                raise unsupported(
                    CLASS,
                    f"prefix_lens[{i}] at chunk row {counts[i]} on a slot holding {h} open rows",
                    "a sequence continued where its slot's open chunk ends",
                )
        pre, body, post = [], [], []
        for i, slot in enumerate(slot_list):
            c, start, end = counts[i], offs[i], offs[i + 1]
            if c:
                cut = min(end, start + CHUNK - c)
                pre.append((slot, start, cut, c))
                if cut - start < CHUNK - c:
                    continue
                start = cut
            whole = (end - start) // CHUNK * CHUNK
            if whole:
                body.append((slot, start, whole))
            if whole or end > start:
                post.append((slot, start + whole, end, 0))
        for runs in (pre, None, post):
            if runs is None:
                if body:
                    self._pinned_gathered(pool, body, packed, scale, out)
            elif runs:
                m = self._idx(np.asarray(runs).T.copy())
                self.span(pool, m[0], m[1], m[2], m[3], packed, scale, out)

    def _pinned_gathered(self, pool, segs, packed, scale, out) -> None:
        """One pinned call over whole-chunk pieces ``(slot, first row, rows)`` that do not tile the packed rows."""
        cu = [0]
        for _, _, n in segs:
            cu.append(cu[-1] + n)
        slots = self._idx([s for s, _, _ in segs])
        src = self._idx(
            np.concatenate([st + np.arange(n) for _, st, n in segs]), torch.int64
        )
        rows = tuple(x.index_select(0, src) for x in packed)
        o = _pinned(rows, self._idx(cu), cu, pool, slots, slots, scale)
        out.index_copy_(0, src, o)
