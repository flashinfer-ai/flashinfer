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

"""LL all-reduce consumed by a gated residual and the next RMSNorm.

Two-shot: every rank sends each column slice of its ``[M, H]`` BF16 partial
to the slice's owner, which sums it in FP32 in rank order and multicasts the
BF16 sum. One-shot: every rank multicasts its whole partial into slot
``[rank]`` of every rank, and each rank sums the ``tp`` copies in rank order;
a producer GEMM may already have stored them (``pushed``). Each token's CTAs
then run the boundary on the reduced row (see
:func:`all_reduce_gated_residual_next_rmsnorm`). The exchange is this op's
three-generation LL mailbox or a caller's :class:`PushPlane`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir import ir
from cutlass.cute.runtime import make_fake_compact_tensor

from ..cute_dsl_primitives import (
    VEC_BF16,
    WARP_SIZE,
    bf16x8_to_packed_u32x4,
    fragment_has_negative_zero,
    fragment_has_sentinel,
    load_bf16x8_as_f32,
    load_f32x8,
    load_global_u32x4_address,
    mark_zero_u32x4,
    packed_u32x4_to_bf16x8,
    sanitize_negative_zero_u32x4,
    stmc_bf16x8,
    store_f32x8,
    store_global_u32,
    store_global_u32x4,
    store_lamport_sentinel_u32x4,
)
from ....batch_invariant.fp_interface.cute import CuteF32 as F
from ....cute_dsl.utils import mbarrier_wait_acquire_cluster
from ..runtime import (
    current_cu_stream,
    make_fake_dynamic_compact_tensor,
    to_cute,
    to_cute_dynamic,
)
from ..symmetric_buffer import SymmetricBuffer
from .column_gather import PushPlane, commit_push_plane_epoch
from .device_kernels import LAMPORT_GENERATIONS, push_plane_phase

MAILBOX, PLANE = "mailbox", "plane"
# Sizes the mailbox's one-shot slots: one-shot pays off while M * tp is at most this.
ONE_SHOT_MAX_TOKENS_X_TP = 128
# Maximum CTAs launched when cluster_size > 1 so every token's cluster stays
# co-resident across ranks (larger grids can deadlock waiting on unscheduled peers).
MAX_CLUSTER_CTAS = 128


@dataclass(frozen=True, slots=True)
class LLAllReduceDualNormTuning:
    """CTAs per token (a cluster) and threads per CTA; ``8 * threads *
    cluster_size`` must divide the hidden size. When ``cluster_size > 1``,
    ``num_tokens * cluster_size`` must not exceed ``min(128, sm_count)`` so
    every token's cluster is co-resident across ranks."""

    cluster_size: int
    threads: int


def default_all_reduce_dual_norm_tuning(
    hidden: int, num_tokens: int
) -> LLAllReduceDualNormTuning:
    """More CTAs per token for fewer tokens, capped at <= 128 CTAs for co-residency."""
    # Keep M * cluster_size <= 128 so every token's cluster is co-resident across ranks.
    cluster_size = next(
        (c for m, c in ((8, 16), (16, 8), (32, 4), (64, 2)) if num_tokens <= m), 1
    )
    while cluster_size > 1:
        if hidden % (cluster_size * VEC_BF16) == 0:
            fragments_per_cta = hidden // (cluster_size * VEC_BF16)
            max_t = min(256, fragments_per_cta) // WARP_SIZE * WARP_SIZE
            for threads in range(max_t, WARP_SIZE - 1, -WARP_SIZE):
                if fragments_per_cta % threads == 0:
                    return LLAllReduceDualNormTuning(cluster_size, threads)
        cluster_size //= 2
    # Single CTA per token: prefer fewer packs per thread (packs <= 2) to avoid spills,
    # including non-power-of-two hidden sizes (e.g. 7168 = 7 * 1024).
    if hidden % (WARP_SIZE * VEC_BF16) == 0:
        fragments = hidden // VEC_BF16
        for max_threads in (512, 1024):
            for threads in range(
                min(max_threads, fragments), WARP_SIZE - 1, -WARP_SIZE
            ):
                if fragments % threads == 0 and (
                    max_threads == 1024 or fragments // threads <= 2
                ):
                    return LLAllReduceDualNormTuning(1, threads)
    raise ValueError("hidden_size must be a multiple of 256")


@dataclass(frozen=True, slots=True)
class _DualNormConstants:
    post_eps: float
    next_eps: float
    has_post_weight: bool
    post_weight_is_input_scale: bool
    has_next_weight: bool
    gate: str  # "none", "scalar" ([1] alpha / beta) or "channel" ([H])
    has_router: bool
    pushed: bool  # requires one_shot
    one_shot: bool
    tuning: LLAllReduceDualNormTuning


class _Slots(NamedTuple):
    """One call's exchange state (device values)."""

    local: Int64  # this rank's scatter mailbox or plane
    gather: Int64  # this rank's gather mailbox or plane
    multicast: Int64  # multicast address of the gather mailbox or plane
    sync: cute.Tensor  # per-token generations, or the plane epoch
    phase: Int64  # byte offset of the plane's phase half (mailbox: 0)
    slot_bytes: Int64  # plane bytes per source rank
    m: Int32


VALID_CLUSTER_SIZES = (1, 2, 4, 8, 16)
MAX_THREADS_PER_CTA = 1024


def validate_dual_norm_tuning(
    tuning: LLAllReduceDualNormTuning, hidden: int, tp: int
) -> str | None:
    """Return an error message if ``tuning`` cannot compile for ``(hidden, tp)``, else None."""
    cluster_size, threads = tuning.cluster_size, tuning.threads
    if cluster_size not in VALID_CLUSTER_SIZES:
        return "cluster_size must be 1, 2, 4, 8 or 16"
    if (
        threads <= 0
        or threads > MAX_THREADS_PER_CTA
        or threads % WARP_SIZE
        or threads < cluster_size
    ):
        return (
            f"threads must be a positive warp multiple in "
            f"[{cluster_size}, {MAX_THREADS_PER_CTA}]"
        )
    if hidden % (VEC_BF16 * threads * cluster_size) or hidden % (VEC_BF16 * tp):
        return "hidden must split into 8-element fragments per thread and rank"
    return None


class _AllReduceDualNormDeviceKernel:
    def __init__(
        self,
        *,
        hidden: int,
        tp: int,
        rank: int,
        capacity_m: int,
        one_shot_rows: int,
        constants: _DualNormConstants,
        exchange: str,
        atom_bytes: int,
        enable_pdl: bool,
    ) -> None:
        err = validate_dual_norm_tuning(constants.tuning, hidden, tp)
        if err is not None:
            raise ValueError(err)
        cluster_size, threads = constants.tuning.cluster_size, constants.tuning.threads
        self.hidden, self.tp, self.rank, self.capacity_m = hidden, tp, rank, capacity_m
        self.one_shot_rows = one_shot_rows
        # Mailbox: the one-shot slots follow the [3, capacity_m, H] gather rows.
        self.broadcast_offset = LAMPORT_GENERATIONS * capacity_m * hidden * 2
        self.constants, self.exchange, self.atom_bytes = constants, exchange, atom_bytes
        self.enable_pdl = enable_pdl
        self.cluster_size, self.num_threads = cluster_size, threads
        self.warps = threads // WARP_SIZE
        self.fragments = hidden // VEC_BF16
        self.shard_fragments = self.fragments // tp
        self.num_row_threads = threads * cluster_size
        self.packs = self.fragments // self.num_row_threads

    def smem_size_in_bytes(self) -> int:
        if self.cluster_size == 1:
            # (2, warps) reduction banks (post-norm & next-norm); barriers separate passes & tokens.
            return 2 * self.warps * 4
        # (2, C) peer scalar sums (post & next), 2 mbarriers, (2, warps) warp sums
        return 2 * self.cluster_size * 4 + 2 * 8 + 2 * self.warps * 4

    @cute.jit
    def __call__(
        self,
        partial: cute.Tensor,
        residual: cute.Tensor,
        alpha: cute.Tensor | None,
        beta: cute.Tensor | None,
        post_weight: cute.Tensor | None,
        next_weight: cute.Tensor | None,
        residual_output: cute.Tensor,
        norm_output: cute.Tensor,
        router_output: cute.Tensor | None,
        buffer: cute.Tensor,
        peer_buffers: cute.Tensor | None,
        gather_buffer: cute.Tensor,
        multicast_address: Int64,
        sync: cute.Tensor,
        slot_bytes: Int64,
        m: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ) -> None:
        # A cluster per token, or ``ctas`` persistent CTAs over the tokens.
        kernel = self.kernel(
            partial,
            residual,
            alpha,
            beta,
            post_weight,
            next_weight,
            residual_output,
            norm_output,
            router_output,
            buffer,
            peer_buffers,
            gather_buffer,
            multicast_address,
            sync,
            slot_bytes,
            m,
        )
        if cutlass.const_expr(self.cluster_size == 1):
            kernel.launch(
                grid=(ctas, 1, 1),
                block=(self.num_threads, 1, 1),
                smem=self.smem_size_in_bytes(),
                stream=stream,
                use_pdl=self.enable_pdl,
            )
        else:
            kernel.launch(
                grid=(m, self.cluster_size, 1),
                block=(self.num_threads, 1, 1),
                cluster=(1, self.cluster_size, 1),
                smem=self.smem_size_in_bytes(),
                stream=stream,
                use_pdl=self.enable_pdl,
            )

    # -------------------------------------------------------------------------
    # Exchange
    # -------------------------------------------------------------------------
    @cute.jit
    def _sanitize_sentinel(self, packed):
        """Producer side: no Lamport atom of ``packed`` reads as "not arrived"."""
        if cutlass.const_expr(self.exchange == MAILBOX):
            return sanitize_negative_zero_u32x4(packed)
        return mark_zero_u32x4(packed, self.atom_bytes)

    @cute.jit
    def _has_sentinel(self, packed):
        """Consumer side: some atom of ``packed`` has not arrived yet."""
        if cutlass.const_expr(self.exchange == MAILBOX):
            return fragment_has_negative_zero(packed)
        return fragment_has_sentinel(packed, 0, self.atom_bytes)

    @cute.jit
    def _store_sentinel(self, address: Int64) -> None:
        """Re-arm a read slot for the next exchange."""
        if cutlass.const_expr(self.exchange == MAILBOX):
            store_lamport_sentinel_u32x4(address)
        else:
            store_lamport_sentinel_u32x4(address, 0)

    @cute.jit
    def _load_stage(self, s: _Slots, token: Int32) -> Uint32:
        """Load this token's Lamport generation once (mailbox) or 0 (plane)."""
        if cutlass.const_expr(self.exchange == MAILBOX):
            return Uint32(
                cute.arch.load(
                    (s.sync.iterator + token).llvm_ptr,
                    Int32,
                    sem="relaxed",
                    scope="gpu",
                )
            )
        return Uint32(0)

    @cute.jit
    def _owner_of(self, ufrag: Uint32) -> Uint32:
        """Rank owning ``ufrag``; warp-uniform when ``shard_fragments`` is a warp multiple."""
        owner = ufrag // Uint32(self.shard_fragments)
        if cutlass.const_expr(self.shard_fragments % WARP_SIZE == 0):
            owner = cute.arch.make_warp_uniform(owner)
        return owner

    @cute.jit
    def _load_fragment(self, values: cute.Tensor, i: int, address: Int64):
        """One relaxed poll load into ``values[i]``; True if it has not arrived."""
        pointer = cute.make_ptr(
            Uint32, address, cute.AddressSpace.gmem, assumed_align=16
        )
        packed = cute.TensorSSA(
            cute.arch.load(
                pointer,
                ir.VectorType.get([4], Uint32.mlir_type),
                sem="relaxed",
                scope="gpu",
            ),
            4,
            Uint32,
        )
        for word in cutlass.range_constexpr(4):
            values[i, word] = packed[word]
        return self._has_sentinel(packed)

    @cute.jit
    def _poll(
        self, values: cute.Tensor, addresses: cute.Tensor, sparse: bool = False
    ) -> None:
        """Spin until every fragment at ``addresses`` has arrived; all loads of
        a round are in flight before any is tested. ``sparse``: skip address 0."""
        count = cute.size(addresses)
        dirty = cutlass.Boolean(True)
        while dirty:
            dirty = False
            for i in cutlass.range_constexpr(count):
                if cutlass.const_expr(sparse):
                    if addresses[i] != Int64(0):
                        dirty = dirty | self._load_fragment(values, i, addresses[i])
                else:
                    dirty = dirty | self._load_fragment(values, i, addresses[i])

    @cute.jit
    def _sum_bf16(self, values: cute.Tensor, first: int, own=None):
        """BF16 of the FP32 rank-order sum of ``tp`` rows starting at ``first``
        (substituting ``own`` at ``self.rank`` when given)."""
        total = None
        for source in cutlass.range_constexpr(self.tp):
            if cutlass.const_expr(own is not None and source == self.rank):
                packed = own
            else:
                i = (
                    first
                    + source
                    - (1 if own is not None and source > self.rank else 0)
                )
                packed = values[i, None].load()
            term = packed_u32x4_to_bf16x8(packed).to(Float32)
            total = term if source == 0 else total + term
        return bf16x8_to_packed_u32x4(total.to(BFloat16))

    @cute.jit
    def _scatter_area(self, s: _Slots, stage: Uint32) -> Int64:
        """Offset of this call's scatter slots: the token's generation or the phase."""
        if cutlass.const_expr(self.exchange == MAILBOX):
            stage_bytes = self.tp * self.capacity_m * self.shard_fragments * 16
            return Int64(stage) * stage_bytes
        return s.phase

    @cute.jit
    def _scatter_slot(self, s: _Slots, area: Int64, source, token, local) -> Int64:
        """Mailbox ``[tp, capacity_m, H / tp]`` or plane ``[tp][m, H / tp]``."""
        if cutlass.const_expr(self.exchange == MAILBOX):
            row = Int64(source) * self.capacity_m + token
            return area + (row * self.shard_fragments + Int64(local)) * 16
        row = Int64(token) * self.shard_fragments + Int64(local)
        return area + Int64(source) * s.slot_bytes + row * 16

    @cute.jit
    def _gather_slot(
        self, s: _Slots, base: Int64, owner, token, local, stage: Uint32
    ) -> Int64:
        """Mailbox ``[3, capacity_m, H]``, or plane ``[phase][owner]`` after the
        ``[m, H / tp]`` scatter rows."""
        if cutlass.const_expr(self.exchange == MAILBOX):
            row = Int64(stage) * self.capacity_m + token
            column = (Int64(owner) * self.shard_fragments + Int64(local)) * VEC_BF16
            return base + (row * self.hidden + column) * 2
        row = (Int64(s.m) + token) * self.shard_fragments + Int64(local)
        return base + s.phase + Int64(owner) * s.slot_bytes + row * 16

    @cute.jit
    def _broadcast_area(self, s: _Slots, stage: Uint32) -> Int64:
        """Offset of this call's one-shot slots: the token's generation or the phase."""
        if cutlass.const_expr(self.exchange == MAILBOX):
            source_bytes = self.one_shot_rows * self.hidden * 2
            return self.broadcast_offset + Int64(stage) * (self.tp * source_bytes)
        return s.phase

    @cute.jit
    def _broadcast_slot(self, s: _Slots, area: Int64, source, token, fragment):
        """Mailbox ``[3, tp, one_shot_rows, H]`` or plane ``[phase][source]``
        ``[m, H]`` (the peer-store GEMM's ``broadcast`` layout)."""
        row = Int64(token) * self.hidden + Int64(fragment) * VEC_BF16
        if cutlass.const_expr(self.exchange == MAILBOX):
            source_bytes = self.one_shot_rows * self.hidden * 2
            return area + source * source_bytes + row * 2
        return area + source * s.slot_bytes + row * 2

    @cute.jit
    def _row_address(self, tensor: cute.Tensor, token, fragment) -> Int64:
        element = Int64(token) * self.hidden + Int64(fragment) * VEC_BF16
        return Int64((tensor.iterator + element).toint())

    @cute.jit
    def _scatter(
        self, s: _Slots, row_tidx, partial, peer_bases, token, stage: Uint32
    ) -> None:
        """Scatter: this rank's partial fragments to their owners."""
        shard = Uint32(self.shard_fragments)
        area = self._scatter_area(s, stage)
        loaded = cute.make_rmem_tensor(
            cute.make_layout((self.packs, 4), stride=(4, 1)), Uint32
        )
        for p in cutlass.range_constexpr(self.packs):
            fragment = row_tidx + p * self.num_row_threads
            if self._owner_of(Uint32(fragment)) != Uint32(self.rank):
                loaded[p, None].store(
                    load_global_u32x4_address(
                        self._row_address(partial, token, fragment)
                    )
                )
        for p in cutlass.range_constexpr(self.packs):
            ufrag = Uint32(row_tidx + p * self.num_row_threads)
            if self._owner_of(ufrag) != Uint32(self.rank):
                packed = self._sanitize_sentinel(loaded[p, None].load())
                slot = self._scatter_slot(
                    s, peer_bases[p] + area, self.rank, token, ufrag % shard
                )
                store_global_u32x4(slot, packed)

    @cute.jit
    def _broadcast(
        self, s: _Slots, row_tidx, partial, token, stage: Uint32, own=None
    ) -> None:
        """One-shot: this rank's partial row into slot ``[rank]`` of every rank."""
        area = s.multicast + self._broadcast_area(s, stage)
        for p in cutlass.range_constexpr(self.packs):
            fragment = row_tidx + p * self.num_row_threads
            packed = self._sanitize_sentinel(
                load_global_u32x4_address(self._row_address(partial, token, fragment))
            )
            if cutlass.const_expr(own is not None):
                own[p, None].store(packed)
            slot = self._broadcast_slot(s, area, self.rank, token, fragment)
            stmc_bf16x8(slot, packed, word_atoms=self.atom_bytes == 4)

    @cute.jit
    def _reduce_slice(
        self, s: _Slots, row_tidx, partial, token, stage: Uint32, owned
    ) -> None:
        """Sum the fragments of ``token`` that this rank owns and this thread
        gathers, in rank order; multicast the BF16 sums and keep them in ``owned``."""
        tp, rank, shard = self.tp, self.rank, Uint32(self.shard_fragments)
        area = s.local + self._scatter_area(s, stage)
        for p in cutlass.range_constexpr(self.packs):
            fragment = row_tidx + p * self.num_row_threads
            ufrag = Uint32(fragment)
            if self._owner_of(ufrag) == Uint32(rank):
                local = ufrag % shard
                # Peers from their slots; this rank's own fragment from the partial.
                peers = cute.make_rmem_tensor(cute.make_layout((tp - 1,)), Int64)
                for i in cutlass.range_constexpr(tp - 1):
                    source = i + (1 if i >= rank else 0)
                    peers[i] = self._scatter_slot(s, area, source, token, local)
                own = load_global_u32x4_address(
                    self._row_address(partial, token, fragment)
                )
                peer_values = cute.make_rmem_tensor(
                    cute.make_layout((tp - 1, 4), stride=(4, 1)), Uint32
                )
                self._poll(peer_values, peers)
                reduced = self._sanitize_sentinel(self._sum_bf16(peer_values, 0, own))
                owned[p, None].store(reduced)
                slot = self._gather_slot(s, s.multicast, rank, token, local, stage)
                stmc_bf16x8(slot, reduced, word_atoms=self.atom_bytes == 4)
                for i in cutlass.range_constexpr(tp - 1):
                    self._store_sentinel(peers[i])

    @cute.jit
    def _receive(
        self, addresses: cute.Tensor, values: cute.Tensor, sparse: bool = False
    ) -> None:
        """Poll ``addresses`` into ``values``, reconverge the warp, re-arm the slots."""
        self._poll(values, addresses, sparse)
        # The warp must reconverge before the norm's shuffles: lanes leave the spin
        # at different rounds.
        cute.arch.sync_warp()
        for i in cutlass.range_constexpr(cute.size(addresses)):
            if cutlass.const_expr(sparse):
                if addresses[i] != Int64(0):
                    self._store_sentinel(addresses[i])
            else:
                self._store_sentinel(addresses[i])

    @cute.jit
    def _reduce_rows(
        self,
        s: _Slots,
        row_tidx,
        partial,
        token,
        stage: Uint32,
        branch: cute.Tensor,
        own=None,
    ) -> None:
        """One-shot: wait for every rank's row of ``token``, sum it in rank order into
        ``branch`` (P,4):(4,1). Published: this rank's row from ``own`` or ``partial``."""
        tp, rank, packs = self.tp, self.rank, self.packs
        pushed = self.constants.pushed
        # A published call never reads its own multicast store back.
        sources = tp if pushed else tp - 1
        base = s.gather if self.exchange == MAILBOX else s.local
        area = base + self._broadcast_area(s, stage)
        addresses = cute.make_rmem_tensor(cute.make_layout((packs * sources,)), Int64)
        load_own = not pushed and own is None
        if cutlass.const_expr(load_own):
            own = cute.make_rmem_tensor(
                cute.make_layout((packs, 4), stride=(4, 1)), Uint32
            )
        for p in cutlass.range_constexpr(packs):
            fragment = row_tidx + p * self.num_row_threads
            for i in cutlass.range_constexpr(sources):
                source = i + (1 if not pushed and i >= rank else 0)
                addresses[p * sources + i] = self._broadcast_slot(
                    s, area, source, token, fragment
                )
            if cutlass.const_expr(load_own):
                own[p, None].store(
                    self._sanitize_sentinel(
                        load_global_u32x4_address(
                            self._row_address(partial, token, fragment)
                        )
                    )
                )
        rows = cute.make_rmem_tensor(
            cute.make_layout((packs * sources, 4), stride=(4, 1)), Uint32
        )
        self._receive(addresses, rows)
        for p in cutlass.range_constexpr(packs):
            branch[p, None].store(
                self._sum_bf16(
                    rows, p * sources, None if pushed else own[p, None].load()
                )
            )

    @cute.jit
    def _gather(
        self, s: _Slots, row_tidx, token, stage: Uint32, branch: cute.Tensor, owned
    ) -> None:
        """Two-shot: wait for peers' reduced slices into ``branch``; own slice from ``owned``."""
        shard = Uint32(self.shard_fragments)
        addresses = cute.make_rmem_tensor(cute.make_layout((self.packs,)), Int64)
        for p in cutlass.range_constexpr(self.packs):
            ufrag = Uint32(row_tidx + p * self.num_row_threads)
            owner = self._owner_of(ufrag)
            address = self._gather_slot(s, s.gather, owner, token, ufrag % shard, stage)
            if owner == Uint32(self.rank):
                address = Int64(0)  # already in registers
            addresses[p] = address
        self._receive(addresses, branch, sparse=True)
        for p in cutlass.range_constexpr(self.packs):
            if addresses[p] == Int64(0):
                branch[p, None].store(owned[p, None].load())

    @cute.jit
    def _owns_multicast(self, row_tidx) -> cutlass.Boolean:
        """Whether this thread issues any multicast store in the exchange."""
        if cutlass.const_expr(self.constants.one_shot):
            return cutlass.Boolean(True)
        owns = cutlass.Boolean(False)
        for p in cutlass.range_constexpr(self.packs):
            ufrag = Uint32(row_tidx + p * self.num_row_threads)
            owns = owns | (self._owner_of(ufrag) == Uint32(self.rank))
        return owns

    @cute.jit
    def _rearm_own(self, s: _Slots, row_tidx, token, stage: Uint32) -> None:
        """Plane: re-arm the slots this rank's multicast filled; other plane ops read
        them. Mailbox: they are never read. Callers must issue ``fence.proxy.alias``
        between this thread's multicast store and this unicast sentinel store."""
        rank, packs = self.rank, self.packs
        if cutlass.const_expr(self.constants.one_shot):
            area = s.local + self._broadcast_area(s, stage)
            for p in cutlass.range_constexpr(packs):
                fragment = row_tidx + p * self.num_row_threads
                self._store_sentinel(
                    self._broadcast_slot(s, area, rank, token, fragment)
                )
        else:
            shard = Uint32(self.shard_fragments)
            for p in cutlass.range_constexpr(packs):
                ufrag = Uint32(row_tidx + p * self.num_row_threads)
                if self._owner_of(ufrag) == Uint32(rank):
                    self._store_sentinel(
                        self._gather_slot(
                            s, s.gather, rank, token, ufrag % shard, stage
                        )
                    )

    @cute.jit
    def _advance(self, sync, participant, participants, token, stage: Uint32) -> None:
        """Mailbox: ``token``'s next generation. Plane: one epoch commit."""
        if cutlass.const_expr(self.exchange == MAILBOX):
            next_stage = Uint32(0)
            if stage != Uint32(LAMPORT_GENERATIONS - 1):
                next_stage = stage + Uint32(1)
            store_global_u32(sync.iterator + token, next_stage)
        else:
            commit_push_plane_epoch(sync, participant, participants)

    # -------------------------------------------------------------------------
    # Boundary
    # -------------------------------------------------------------------------
    @cute.jit
    def _warp_sum(self, value: Float32, width: cutlass.Constexpr[int]) -> Float32:
        for offset in tuple(width >> k for k in range(1, width.bit_length())):
            value = value + cute.arch.shuffle_sync_bfly(value, offset=offset)
        return value

    @cute.jit
    def _load_residual(self, row_tidx, residual, token, stream_values) -> None:
        for p in cutlass.range_constexpr(self.packs):
            element = (
                Int64(token) * self.hidden
                + Int64(row_tidx + p * self.num_row_threads) * VEC_BF16
            )
            stream_values[p, None].store(load_f32x8(residual, element))

    @cute.jit
    def _scale_residual(self, stream_values, alpha_values) -> None:
        """Scale ``stream_values`` in-place by ``alpha`` while NVLink packets are in flight."""
        if cutlass.const_expr(self.constants.gate != "none"):
            for p in cutlass.range_constexpr(self.packs):
                for e in cutlass.range_constexpr(VEC_BF16):
                    stream_values[p, e] = F.mul(alpha_values[p, e], stream_values[p, e])

    @cute.jit
    def _reduce_row_sum(
        self,
        value: Float32,
        reduction,
        partials,
        mbarrier,
        cluster_rank,
        wait_cluster: cutlass.Constexpr[bool],
    ) -> Float32:
        """Reduce one FP32 value per thread across the CTA (and cluster if C > 1)."""
        tidx, _, _ = cute.arch.thread_idx()
        total = self._warp_sum(value, WARP_SIZE)
        if cutlass.const_expr(self.warps > 1):
            lane = cute.arch.lane_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            with cute.arch.elect_one():
                cute.arch.store((reduction + warp).llvm_ptr, total)
            cute.arch.barrier()
            lane_val = Float32(0.0)
            if lane < self.warps:
                lane_val = cute.arch.load((reduction + lane).llvm_ptr, Float32)
            total = self._warp_sum(lane_val, WARP_SIZE)
        if cutlass.const_expr(self.cluster_size > 1):
            if cutlass.const_expr(wait_cluster):
                cute.arch.cluster_wait()
            if tidx < self.cluster_size and tidx != cluster_rank:
                buf = cute.make_rmem_tensor(cute.make_layout((1,)), Float32)
                buf[0] = total
                word = cute.recast_tensor(buf, Int32)[0]
                cute.arch.store_async_dsmem(
                    (partials + cluster_rank).align(4),
                    word,
                    mbarrier,
                    tidx,
                )
            mbarrier_wait_acquire_cluster(mbarrier, Int32(0))
            slot = tidx % self.cluster_size
            peer_sum = Float32(0.0)
            if slot != cluster_rank:
                peer_sum = cute.arch.load((partials + slot).llvm_ptr, Float32)
            total = total + self._warp_sum(peer_sum, self.cluster_size)
        return total

    @cute.jit
    def _run_one_token(
        self,
        s: _Slots,
        row_tidx,
        cluster_rank,
        warp,
        partial,
        residual,
        peer_bases,
        token,
        params,
        outputs,
        shared,
    ) -> None:
        """Single-token path (one cluster or one CTA per token): send onto NVLink,
        overlap residual load + alpha scaling with RTT, receive, boundary, re-arm, advance."""
        constants = self.constants
        _, _, alpha_values, _ = params
        packed_layout = cute.make_layout((self.packs, 4), stride=(4, 1))
        branch = cute.make_rmem_tensor(packed_layout, Uint32)
        stream_values = cute.make_rmem_tensor(
            cute.make_layout((self.packs, VEC_BF16), stride=(VEC_BF16, 1)), Float32
        )
        owned = (
            cute.make_rmem_tensor(packed_layout, Uint32)
            if not constants.one_shot
            else None
        )
        stage = self._load_stage(s, token)
        own = None
        # 1. Publish onto NVLink.
        if cutlass.const_expr(not constants.one_shot):
            # Two-shot: scatter non-owned slices to peers, then reduce & multicast own slice.
            self._scatter(s, row_tidx, partial, peer_bases, token, stage)
            self._reduce_slice(s, row_tidx, partial, token, stage, owned)
        elif cutlass.const_expr(not constants.pushed):
            # One-shot (published): multicast this rank's full partial (pushed calls skip this).
            own = cute.make_rmem_tensor(packed_layout, Uint32)
            self._broadcast(s, row_tidx, partial, token, stage, own)
        # 2. Overlap local residual load and alpha scaling with NVLink RTT before polling.
        self._load_residual(row_tidx, residual, token, stream_values)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        self._scale_residual(stream_values, alpha_values)
        # 3. Poll peers' packets into `branch` and re-arm the slots we read.
        if cutlass.const_expr(not constants.one_shot):
            self._gather(s, row_tidx, token, stage, branch, owned)
        else:
            self._reduce_rows(s, row_tidx, partial, token, stage, branch, own)
        # 4. Run post-norm, gated residual, and next RMSNorm on the reduced row in registers.
        self._boundary(
            row_tidx,
            cluster_rank,
            token,
            branch,
            stream_values,
            params,
            outputs,
            shared,
        )
        # 5. Re-arm this rank's own multicast slot on the shared push plane (never read back here).
        if cutlass.const_expr(self.exchange != MAILBOX and not constants.pushed):
            if self._owns_multicast(row_tidx):
                cute.arch.fence_proxy("alias")
                self._rearm_own(s, row_tidx, token, stage)
        # 6. Advance the Lamport generation (mailbox) or commit the push-plane epoch.
        if cutlass.const_expr(
            self.cluster_size == 1 and self.exchange == MAILBOX and self.warps == 1
        ):
            cute.arch.barrier()
        # Advance only after the norm reduction so every CTA/thread has read the generation.
        if cluster_rank == 0 and warp == 0:
            with cute.arch.elect_one():
                self._advance(s.sync, token, s.m, token, stage)

    @cute.jit
    def _boundary(
        self,
        row_tidx,
        cluster_rank,
        token,
        branch,
        stream_values,
        params,
        outputs,
        smem,
    ) -> None:
        """Post-norm, gated residual and next RMSNorm of ``token``'s reduced row.
        Expects ``stream_values`` pre-scaled by ``alpha`` (when gated) and updates
        it in-place with ``residual_out``. Exact two-pass row reductions:
        ``post_sum = sum(b**2)`` then ``next_sum = sum(residual_out**2)`` directly
        from the BF16-rounded residual update (no cancellation error)."""
        post_gamma, next_gamma, _, beta_values = params
        residual_output, norm_output, router_output = outputs
        reduction, partials, mbarrier = smem
        constants = self.constants
        packs = self.packs
        input_scale = constants.has_post_weight and constants.post_weight_is_input_scale
        post_scale = (
            constants.has_post_weight and not constants.post_weight_is_input_scale
        )
        layout = cute.make_layout((packs, VEC_BF16), stride=(VEC_BF16, 1))
        values = cute.make_rmem_tensor(layout, Float32)
        inv_hidden = Float32(1.0 / self.hidden)

        # 1. Post-norm sum of squares: sum(b**2).
        post_sq = Float32(0.0)
        for p in cutlass.range_constexpr(packs):
            values[p, None].store(
                packed_u32x4_to_bf16x8(branch[p, None].load()).to(Float32)
            )
            if cutlass.const_expr(input_scale):
                scaled = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
                for e in cutlass.range_constexpr(VEC_BF16):
                    scaled[e] = F.mul(values[p, e], post_gamma[p, e])
                values[p, None].store(scaled.load().to(BFloat16).to(Float32))
            for e in cutlass.range_constexpr(VEC_BF16):
                post_sq = F.fma(values[p, e], values[p, e], post_sq)

        post_sum = self._reduce_row_sum(
            post_sq,
            reduction,
            partials,
            mbarrier,
            cluster_rank,
            wait_cluster=True,
        )
        post_rstd = cute.math.rsqrt(
            F.fma(post_sum, inv_hidden, Float32(constants.post_eps)), approx=True
        )

        # 2. Gated residual from the BF16-rounded post-norm branch; fire STG.256
        #    for residual_output before the second reduction to overlap stores with it.
        next_sq = Float32(0.0)
        for p in cutlass.range_constexpr(packs):
            normed_buf = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
            for e in cutlass.range_constexpr(VEC_BF16):
                normed_buf[e] = F.mul(values[p, e], post_rstd)
                if cutlass.const_expr(post_scale):
                    normed_buf[e] = F.mul(normed_buf[e], post_gamma[p, e])
            normed = normed_buf.load().to(BFloat16).to(Float32)
            for e in cutlass.range_constexpr(VEC_BF16):
                if cutlass.const_expr(constants.gate == "none"):
                    res_val = F.add(stream_values[p, e], normed[e])
                else:
                    res_val = F.fma(beta_values[p, e], normed[e], stream_values[p, e])
                stream_values[p, e] = res_val
                next_sq = F.fma(res_val, res_val, next_sq)
            column = (
                Int64(token) * self.hidden
                + Int64(row_tidx + p * self.num_row_threads) * VEC_BF16
            )
            store_f32x8(residual_output, column, stream_values[p, None].load())

        # 3. Next-norm sum of squares directly from residual_out (separate SMEM bank & mbarrier).
        next_sum = self._reduce_row_sum(
            next_sq,
            reduction + self.warps,
            partials + self.cluster_size if self.cluster_size > 1 else None,
            mbarrier + 1 if self.cluster_size > 1 else None,
            cluster_rank,
            wait_cluster=False,
        )
        next_rstd = cute.math.rsqrt(
            F.fma(next_sum, inv_hidden, Float32(constants.next_eps)), approx=True
        )

        # 4. Write next-norm output (and optional FP32 router copy).
        for p in cutlass.range_constexpr(packs):
            column = (
                Int64(token) * self.hidden
                + Int64(row_tidx + p * self.num_row_threads) * VEC_BF16
            )
            normalized = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
            for e in cutlass.range_constexpr(VEC_BF16):
                normalized[e] = F.mul(stream_values[p, e], next_rstd)
                if cutlass.const_expr(constants.has_next_weight):
                    normalized[e] = F.mul(normalized[e], next_gamma[p, e])
            store_global_u32x4(
                Int64((norm_output.iterator + column).toint()),
                bf16x8_to_packed_u32x4(normalized.load().to(BFloat16)),
            )
            if cutlass.const_expr(constants.has_router):
                store_f32x8(router_output, column, normalized.load())

    # -------------------------------------------------------------------------
    # Kernel
    # -------------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        partial: cute.Tensor,
        residual: cute.Tensor,
        alpha: cute.Tensor | None,
        beta: cute.Tensor | None,
        post_weight: cute.Tensor | None,
        next_weight: cute.Tensor | None,
        residual_output: cute.Tensor,
        norm_output: cute.Tensor,
        router_output: cute.Tensor | None,
        buffer: cute.Tensor,
        peer_buffers: cute.Tensor | None,
        gather_buffer: cute.Tensor,
        multicast_address: Int64,
        sync: cute.Tensor,
        slot_bytes: Int64,
        m: Int32,
    ) -> None:
        # ---------------------------------------------------------------------
        # Special registers
        # ---------------------------------------------------------------------
        constants = self.constants
        cluster_size = self.cluster_size
        packs = self.packs
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        block, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        cluster_rank = Int32(0)
        if cutlass.const_expr(cluster_size > 1):
            cluster_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        # Pack p of this thread is fragment row_tidx + p * num_row_threads of a token.
        row_tidx = cluster_rank * self.num_threads + tidx

        # ---------------------------------------------------------------------
        # Shared storage and cluster mbarriers
        # ---------------------------------------------------------------------
        smem = cutlass.utils.SmemAllocator()
        partials = mbarrier = None
        if cutlass.const_expr(cluster_size > 1):
            partials = smem.allocate_array(Float32, 2 * cluster_size)  # (2, C)
            mbarrier = smem.allocate_array(Int64, 2)  # [0]=post-norm, [1]=next-norm
            # Expect (C - 1) peer FP32 partial sums on each mbarrier.
            if warp == 0:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(mbarrier + 0, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbarrier + 0, (cluster_size - 1) * 4
                    )
                    cute.arch.mbarrier_init(mbarrier + 1, 1)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbarrier + 1, (cluster_size - 1) * 4
                    )
                    cute.arch.mbarrier_init_fence()
            # The matching wait must come before the first remote store.
            cute.arch.cluster_arrive_relaxed()
        reduction = smem.allocate_array(Float32, 2 * self.warps)

        # ---------------------------------------------------------------------
        # Load static model weights, gates, and constant peer bases (before PDL wait)
        # ---------------------------------------------------------------------
        # `post_weight`, `next_weight`, `alpha`, and `beta` are declared `pdl_static`
        # on `@flashinfer_api` (static model parameters never written by the preceding
        # kernel), so hoisting their reads hides weight fetch latency behind the
        # upstream producer. Dynamic inputs (`partial`, `residual`) stay after wait.
        # Each is (P,8):(8,1).
        layout = cute.make_layout((packs, VEC_BF16), stride=(VEC_BF16, 1))
        packed_layout = cute.make_layout((packs, 4), stride=(4, 1))
        post_gamma = (
            cute.make_rmem_tensor(layout, Float32)
            if constants.has_post_weight
            else None
        )
        next_gamma = (
            cute.make_rmem_tensor(layout, Float32)
            if constants.has_next_weight
            else None
        )
        alpha_values = (
            cute.make_rmem_tensor(layout, Float32) if constants.gate != "none" else None
        )
        beta_values = (
            cute.make_rmem_tensor(layout, Float32) if constants.gate != "none" else None
        )
        for p in cutlass.range_constexpr(packs):
            column = Int64(row_tidx + p * self.num_row_threads) * VEC_BF16
            if cutlass.const_expr(constants.has_post_weight):
                post_gamma[p, None].store(load_bf16x8_as_f32(post_weight, column))
            if cutlass.const_expr(constants.has_next_weight):
                next_gamma[p, None].store(load_bf16x8_as_f32(next_weight, column))
            if cutlass.const_expr(constants.gate == "channel"):
                alpha_values[p, None].store(load_f32x8(alpha, column))
                beta_values[p, None].store(load_f32x8(beta, column))
            elif cutlass.const_expr(constants.gate == "scalar"):
                for e in cutlass.range_constexpr(VEC_BF16):
                    alpha_values[p, e] = alpha[0]
                    beta_values[p, e] = beta[0]
        peer_bases = None
        if cutlass.const_expr(not constants.one_shot):
            peer_bases = cute.make_rmem_tensor(cute.make_layout((packs,)), Int64)
            for p in cutlass.range_constexpr(packs):
                owner = self._owner_of(Uint32(row_tidx + p * self.num_row_threads))
                base = Int64(0)
                if owner != Uint32(self.rank):
                    base = cute.arch.load(
                        (peer_buffers.iterator + Int32(owner)).llvm_ptr, Int64
                    )
                peer_bases[p] = base
        # Plane, published: re-arm this rank's own multicast slots at the tail.
        rearm_own = self.exchange != MAILBOX and not constants.pushed
        params = (post_gamma, next_gamma, alpha_values, beta_values)
        outputs = (residual_output, norm_output, router_output)
        shared = (reduction, partials, mbarrier)

        # ---------------------------------------------------------------------
        # PDL wait and exchange slots
        # ---------------------------------------------------------------------
        # Wait for the upstream partial (or plane) and residual.
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        phase = Int64(0)
        if cutlass.const_expr(self.exchange != MAILBOX):
            phase = Int64(push_plane_phase(sync)) * self.tp * slot_bytes
        s = _Slots(
            Int64(buffer.iterator.toint()),
            Int64(gather_buffer.iterator.toint()),
            multicast_address,
            sync,
            phase,
            slot_bytes,
            m,
        )

        # ---------------------------------------------------------------------
        # Exchange and boundary
        # ---------------------------------------------------------------------
        if cutlass.const_expr(cluster_size > 1):
            # One cluster per token.
            self._run_one_token(
                s,
                row_tidx,
                cluster_rank,
                warp,
                partial,
                residual,
                peer_bases,
                block,
                params,
                outputs,
                shared,
            )
        else:
            if m <= ctas:
                # One CTA per token.
                self._run_one_token(
                    s,
                    row_tidx,
                    cluster_rank,
                    warp,
                    partial,
                    residual,
                    peer_bases,
                    block,
                    params,
                    outputs,
                    shared,
                )
            else:
                # Persistent CTAs over tokens block + k * ctas (pipelined across tokens).
                branch = cute.make_rmem_tensor(packed_layout, Uint32)
                stream_values = cute.make_rmem_tensor(layout, Float32)
                owned = upcoming = None
                # 1. Publish all assigned tokens onto NVLink upfront to hide RTT.
                if cutlass.const_expr(not constants.one_shot):
                    owned = cute.make_rmem_tensor(packed_layout, Uint32)
                    upcoming = cute.make_rmem_tensor(packed_layout, Uint32)
                    # Two-shot: scatter every token's slices, then reduce & multicast token 0's own slice.
                    for token in cutlass.range(block, m, ctas):
                        stage = self._load_stage(s, token)
                        self._scatter(s, row_tidx, partial, peer_bases, token, stage)
                    first_stage = self._load_stage(s, block)
                    self._reduce_slice(s, row_tidx, partial, block, first_stage, owned)
                elif cutlass.const_expr(not constants.pushed):
                    # One-shot (published): multicast every token's full row (pushed calls skip this).
                    for token in cutlass.range(block, m, ctas):
                        stage = self._load_stage(s, token)
                        self._broadcast(s, row_tidx, partial, token, stage)
                if cutlass.const_expr(self.enable_pdl):
                    cute.arch.griddepcontrol_launch_dependents()

                # 2. Pipelined receive + norm boundary per token.
                #    Pass 1 and Pass 2 use separate SMEM banks with a barrier each, so
                #    consecutive tokens safely reuse the same two banks without ping-pong.
                for token in cutlass.range(block, m, ctas):
                    stage = self._load_stage(s, token)
                    self._load_residual(row_tidx, residual, token, stream_values)
                    if cutlass.const_expr(not constants.one_shot):
                        # Two-shot: launch the next token's 2nd hop before scaling & polling this token.
                        if token + ctas < m:
                            next_stage = self._load_stage(s, token + ctas)
                            self._reduce_slice(
                                s, row_tidx, partial, token + ctas, next_stage, upcoming
                            )
                        self._scale_residual(stream_values, alpha_values)
                        self._gather(s, row_tidx, token, stage, branch, owned)
                        owned.store(upcoming.load())
                    else:
                        self._scale_residual(stream_values, alpha_values)
                        # One-shot: poll and sum every rank's row into `branch`.
                        self._reduce_rows(s, row_tidx, partial, token, stage, branch)
                    self._boundary(
                        row_tidx,
                        cluster_rank,
                        token,
                        branch,
                        stream_values,
                        params,
                        outputs,
                        shared,
                    )
                    if cutlass.const_expr(self.exchange == MAILBOX):
                        # Advance this token's generation once every thread has finished reading it.
                        if cutlass.const_expr(self.warps == 1):
                            cute.arch.barrier()
                        if warp == 0:
                            with cute.arch.elect_one():
                                self._advance(sync, token, m, token, stage)
                # 3. Re-arm this rank's own multicast slots once after one alias fence.
                if cutlass.const_expr(rearm_own):
                    if self._owns_multicast(row_tidx):
                        cute.arch.fence_proxy("alias")
                        for token in cutlass.range(block, m, ctas):
                            self._rearm_own(s, row_tidx, token, Uint32(0))
                # 4. Commit the push-plane epoch once per CTA (works for uneven per-CTA token counts).
                if cutlass.const_expr(self.exchange != MAILBOX):
                    if warp == 0:
                        with cute.arch.elect_one():
                            self._advance(sync, block, ctas, block, Uint32(0))


class LLAllReduceDualNorm:
    """Mailbox (or push plane) and compiled kernels of one TP group.

    Construction is collective over ``group``. Calls on all ranks must use the
    same ``m`` and must not overlap one another.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        tp_size: int,
        rank: int,
        capacity_m: int,
        group: dist.ProcessGroup,
        enable_pdl: bool,
        push_plane: PushPlane | None = None,
    ) -> None:
        if (
            hidden_size <= 0
            or hidden_size % (WARP_SIZE * VEC_BF16)
            or hidden_size % (tp_size * VEC_BF16)
        ):
            raise ValueError(
                "hidden_size must be a positive multiple of 256 and 8 * tp_size"
            )
        if dist.get_world_size(group) != tp_size or dist.get_rank(group) != rank:
            raise ValueError("ProcessGroup size or rank does not match tp_size or rank")
        self.hidden_size, self.tp_size, self.rank = hidden_size, tp_size, rank
        self.capacity_m, self.enable_pdl = capacity_m, enable_pdl
        self.push_plane = push_plane
        device = torch.device("cuda", torch.cuda.current_device())
        # Mailbox one-shot holds at most min(capacity_m, 128 // tp) tokens
        # (the plane's slot bounds its own).
        self.one_shot_rows = min(
            capacity_m, max(1, ONE_SHOT_MAX_TOKENS_X_TP // tp_size)
        )
        if push_plane is None:
            # [3, tp, capacity_m, H / tp] scatter mailbox; [3, capacity_m, H] gather
            # then [3, tp, one_shot_rows, H] one-shot mailboxes, multicast.
            shard = (LAMPORT_GENERATIONS, tp_size, capacity_m, hidden_size // tp_size)
            self._scatter = SymmetricBuffer.allocate(
                shard, torch.bfloat16, device, group, materialize_peer_addresses=True
            )
            rows = capacity_m + tp_size * self.one_shot_rows
            self._gather = SymmetricBuffer.allocate(
                (LAMPORT_GENERATIONS * rows, hidden_size),
                torch.bfloat16,
                device,
                group,
                require_multicast=True,
            )
            buffer = self._scatter.tensor.flatten()
            gather = self._gather.tensor.flatten()
            for mailbox in (buffer, gather):
                mailbox.view(torch.int16).fill_(-32768)
            peers = self._scatter.peer_addresses
            multicast = self._gather.multicast_address
            # One Lamport generation per token.
            sync = torch.zeros((capacity_m,), dtype=torch.int32, device=device)
            slot_bytes = 0
        else:
            plane = push_plane.buffer.view(torch.uint8).flatten()
            buffer = gather = plane[: 2 * push_plane.half_bytes].view(torch.bfloat16)
            peers = push_plane.peer_addresses
            multicast = push_plane.multicast_address
            sync = push_plane.epoch.view(torch.int32)
            slot_bytes = push_plane.half_bytes // tp_size
        self._buffer_elements, self._gather_elements = buffer.numel(), gather.numel()
        self._sync_words = sync.numel()
        self._buffer, self._gather_buffer = to_cute(buffer, 16), to_cute(gather, 16)
        self._peer_buffers = to_cute(peers, 8) if peers is not None else None
        self._multicast = Int64(multicast)
        self._sync = to_cute(sync, 4)
        self._sync_tensor = sync  # keeps the generations alive
        self._slot_bytes = Int64(slot_bytes)
        self._sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        self._compiled: dict[_DualNormConstants, Any] = {}
        torch.cuda.synchronize()
        dist.barrier(group)

    def compiled(self, constants: _DualNormConstants) -> Any:
        """The kernel for one constant set; compile it before graph capture."""
        kernel = self._compiled.get(constants)
        if kernel is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Compile LLAllReduceDualNorm before CUDA graph capture"
                )
            kernel = self._compiled[constants] = self._compile(constants)
        return kernel

    def _compile(self, constants: _DualNormConstants) -> Any:
        hidden = self.hidden_size
        device_kernel = _AllReduceDualNormDeviceKernel(
            hidden=hidden,
            tp=self.tp_size,
            rank=self.rank,
            capacity_m=self.capacity_m,
            one_shot_rows=self.one_shot_rows,
            constants=constants,
            exchange=MAILBOX if self.push_plane is None else PLANE,
            atom_bytes=2 if self.push_plane is None else self.push_plane.atom_bytes,
            enable_pdl=self.enable_pdl,
        )
        rows_bf16 = make_fake_dynamic_compact_tensor(
            BFloat16, alignment=16, divisibility=hidden
        )
        rows_f32 = make_fake_dynamic_compact_tensor(
            Float32, alignment=32, divisibility=hidden
        )
        gate_len = 1 if constants.gate == "scalar" else hidden
        gate = make_fake_compact_tensor(
            Float32, (gate_len,), assumed_align=32 if gate_len > 1 else 4
        )
        gate = gate if constants.gate != "none" else None
        weight = make_fake_compact_tensor(BFloat16, (hidden,), assumed_align=16)
        flat = lambda n: make_fake_compact_tensor(BFloat16, (n,), assumed_align=16)  # noqa: E731
        return cute.compile(
            device_kernel,
            rows_bf16,
            rows_f32,
            gate,
            gate,
            weight if constants.has_post_weight else None,
            weight if constants.has_next_weight else None,
            rows_f32,
            rows_bf16,
            rows_f32 if constants.has_router else None,
            flat(self._buffer_elements),
            make_fake_compact_tensor(Int64, (self.tp_size,), assumed_align=8)
            if not constants.one_shot
            else None,
            flat(self._gather_elements),
            Int64(0),
            make_fake_compact_tensor(Int32, (self._sync_words,), assumed_align=4),
            Int64(0),
            Int32(self.capacity_m),
            Int32(self.capacity_m),
            current_cu_stream(),
        )

    def __call__(
        self,
        partial: torch.Tensor | None,
        residual: torch.Tensor,
        residual_output: torch.Tensor,
        norm_output: torch.Tensor,
        router_output: torch.Tensor | None,
        *,
        constants: _DualNormConstants,
        alpha: torch.Tensor | None,
        beta: torch.Tensor | None,
        post_weight: torch.Tensor | None,
        next_weight: torch.Tensor | None,
    ) -> None:
        """``partial`` None: the rows are already in the push plane (consumer only)."""
        m = residual.shape[0]
        # Persistent CTAs must all be resident: at most one per SM.
        ctas = m if constants.tuning.cluster_size > 1 else min(m, self._sm_count)
        rows = lambda t, a: to_cute_dynamic(
            t.flatten(), a, divisibility=self.hidden_size
        )  # noqa: E731
        vector = lambda t, a: to_cute(t, a) if t is not None else None  # noqa: E731
        gate_align = 32 if constants.gate == "channel" else 4
        self.compiled(constants)(
            rows(partial if partial is not None else norm_output, 16),
            rows(residual, 32),
            vector(alpha, gate_align),
            vector(beta, gate_align),
            vector(post_weight, 16),
            vector(next_weight, 16),
            rows(residual_output, 32),
            rows(norm_output, 16),
            rows(router_output, 32) if router_output is not None else None,
            self._buffer,
            self._peer_buffers if not constants.one_shot else None,
            self._gather_buffer,
            self._multicast,
            self._sync,
            self._slot_bytes,
            Int32(m),
            Int32(ctas),
            current_cu_stream(),
        )
