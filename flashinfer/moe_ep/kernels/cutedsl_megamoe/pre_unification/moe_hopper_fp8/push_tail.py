# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SM90 Hopper push-dispatch kernel tail: one arrival counter, one cross-rank barrier.

Ported from the Blackwell/Rubin ``GenphaseTail`` protocol to ``pre_unification``
Hopper workspaces:

  1. Every CTA of the main kernel arrives once on a local counter and exits;
     no grid-wide ``software_grid_sync`` is needed, so PDL-launched main CTAs
     never deadlock when sharing the GPU with comm CTAs.
  2. The CTA whose arrival completes the count resets the contiguous tail-reset
     prefix in both local and shared workspaces using all of its threads.
  3. That single CTA then advances the local per-call ``epoch`` and broadcasts
     a sense-reversing signal across all ranks using two alternating Int32
     slots (counting up on phases 0/1 and down on phases 2/3), so the cross-rank
     signal counters never need resetting.
"""

import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64

from ..comm.ptx_helpers import red_add_relaxed_sys_s32_raw


class HopperPushTail:
    """Sense-reversing tail barrier and single-CTA reset helper for SM90."""

    def __init__(self, *, world_size: int) -> None:
        self.world_size = int(world_size)

    @cute.jit
    def read_epoch(self, epoch_tensor: cute.Tensor) -> Int32:
        """Read this call's epoch (only the last arriving CTA advances it)."""
        return cute.arch.load(
            epoch_tensor.iterator, Int32, sem="relaxed", scope="gpu"
        )

    @cute.jit
    def arrive(self, done_counter: cute.Tensor, cta_count: Int32) -> cutlass.Boolean:
        """One thread per CTA. Returns True on the last CTA to arrive."""
        old = cute.arch.atomic_add(
            done_counter.iterator, Int32(1), sem="acq_rel", scope="gpu"
        )
        return old == cta_count - Int32(1)

    @cute.jit
    def reset_prefix_zero(
        self,
        local_zero_prefix: cute.Tensor,
        shared_zero_prefix: cute.Tensor,
        tidx: Int32,
        block_dim: Int32,
    ) -> None:
        """Zero the contiguous Int32 tail-reset prefixes using all threads of one CTA."""
        local_count = Int32(cute.size(local_zero_prefix))
        idx = tidx
        while idx < local_count:
            local_zero_prefix[idx] = Int32(0)
            idx = idx + block_dim

        shared_count = Int32(cute.size(shared_zero_prefix))
        idx = tidx
        while idx < shared_count:
            shared_zero_prefix[idx] = Int32(0)
            idx = idx + block_dim

    @cute.jit
    def cross_rank_barrier(
        self,
        epoch_tensor: cute.Tensor,
        signal_tensor: cute.Tensor,
        peer_rank_ptr_mapper,
        epoch: Int32,
    ) -> None:
        """Single thread: release all rank-local work, signal every rank, wait for every rank."""
        status = epoch & Int32(3)
        signal_phase = status & Int32(1)
        signal_delta = Int32(1)
        signal_target = Int32(self.world_size)
        if (status >> Int32(1)) != Int32(0):
            signal_delta = Int32(-1)
            signal_target = Int32(0)
        cute.arch.fence_acq_rel_sys()
        signal_addr = signal_tensor.iterator.toint()
        for dst_rank in cutlass.range_constexpr(self.world_size):
            peer_addr = peer_rank_ptr_mapper.map(
                signal_addr, Int32(dst_rank), Int64(signal_phase * Int32(4))
            )
            red_add_relaxed_sys_s32_raw(peer_addr, signal_delta)
        cute.arch.store(
            epoch_tensor.iterator, epoch + Int32(1), sem="relaxed", scope="gpu"
        )
        local_sig_ptr = signal_tensor.iterator + signal_phase
        while (
            cute.arch.load(local_sig_ptr, Int32, sem="acquire", scope="sys")
            != signal_target
        ):
            pass

    @cute.jit
    def signal_done(
        self,
        epoch_tensor: cute.Tensor,
        signal_tensor: cute.Tensor,
        peer_rank_ptr_mapper,
        epoch: Int32,
    ) -> None:
        """Single thread: arrival half only (next call waits in ``wait_previous_done``)."""
        status = epoch & Int32(3)
        signal_phase = status & Int32(1)
        signal_delta = Int32(1)
        if (status >> Int32(1)) != Int32(0):
            signal_delta = Int32(-1)
        cute.arch.fence_acq_rel_gpu()
        cute.arch.store(
            epoch_tensor.iterator, epoch + Int32(1), sem="relaxed", scope="gpu"
        )
        cute.arch.fence_acq_rel_sys()
        signal_addr = signal_tensor.iterator.toint()
        for dst_rank in cutlass.range_constexpr(self.world_size):
            peer_addr = peer_rank_ptr_mapper.map(
                signal_addr, Int32(dst_rank), Int64(signal_phase * Int32(4))
            )
            red_add_relaxed_sys_s32_raw(peer_addr, signal_delta)

    @cute.jit
    def previous_done_observation(
        self,
        epoch_tensor: cute.Tensor,
        signal_tensor: cute.Tensor,
    ) -> Int32:
        """Early acquire read of the previous call's signal slot."""
        previous = self.read_epoch(epoch_tensor) - Int32(1)
        signal_phase = previous & Int32(1)
        return cute.arch.load(
            signal_tensor.iterator + signal_phase,
            Int32,
            sem="acquire",
            scope="sys",
        )

    @cute.jit
    def wait_previous_done(
        self,
        epoch_tensor: cute.Tensor,
        signal_tensor: cute.Tensor,
        observed: Int32,
    ) -> None:
        """Spin until every rank has signaled completion of ``epoch - 1``.

        At epoch 0, ``previous = -1`` -> ``status = 3`` -> phase 1, target 0,
        which is satisfied immediately by the zero-initialized signal slot.
        """
        epoch = self.read_epoch(epoch_tensor)
        previous = epoch - Int32(1)
        status = previous & Int32(3)
        signal_phase = status & Int32(1)
        signal_target = Int32(self.world_size)
        if (status >> Int32(1)) != Int32(0):
            signal_target = Int32(0)
        local_sig_ptr = signal_tensor.iterator + signal_phase
        cur = observed
        while cur != signal_target:
            cur = cute.arch.load(local_sig_ptr, Int32, sem="acquire", scope="sys")
