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

"""Small shared device helpers of the PrimsTS attention-score kernels."""

import os
import re

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass.cute.arch import WARP_SIZE
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import ScheduleStage

from flashinfer.prims_ts.utils import prims_ts_debug_checks_enabled
from .attn_score_math import i32_bits_to_fp32


@cute.jit
def _warp_ballot_rank(mask):
    """Rank and size of an append, with warp-uniform empty/full fast paths."""
    rank, count = Int32(0), Int32(0)
    if mask != 0:
        if mask == cutlass.Uint32((1 << WARP_SIZE) - 1):
            rank = Int32(cute.arch.lane_idx())
            count = Int32(WARP_SIZE)
        else:
            rank = Int32(cute.arch.popc(mask & cute.arch.lanemask_lt()))
            count = Int32(cute.arch.popc(mask))
    return rank, count


@cute.jit
def _lds_v4_f32(address, *, acquire: Constexpr[bool] = False):
    """Load four contiguous FP32 values with one 16-byte shared-memory load."""
    # Load b32 bits before reinterpretation: a typed f32 load changes the
    # predicate encoding and scheduling of the store task's compare and append.
    bits = prims.load_ext(
        cute.make_ptr(
            Int32, Int32(address), cutlass.AddressSpace.smem, assumed_align=16
        ),
        dtype=Int32,
        count=4,
        order=prims.MemOrder.ACQUIRE if acquire else None,
        scope=prims.MemScope.CTA if acquire else None,
    )
    return (
        i32_bits_to_fp32(bits[0]),
        i32_bits_to_fp32(bits[1]),
        i32_bits_to_fp32(bits[2]),
        i32_bits_to_fp32(bits[3]),
    )


@cute.jit
def _qi_row() -> Int32:
    """First of this math thread's four KV rows under the 16x256b drain:
    rows ``row + 8k`` of its warp's quarter, ``k = 0..3``."""
    warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % Int32(4)
    return warp * Int32(WARP_SIZE) + cute.arch.lane_idx() // Int32(4)


@cute.jit
def _store_u64_if(predicate, address, value) -> None:
    """One candidate append: a 64-bit global store when ``predicate``.

    The branch predicates the store and keeps the address descriptor reusable.
    """
    if predicate:
        prims.store_ext(
            cutlass.Uint64(value),
            cute.make_ptr(
                cutlass.Uint64, address, cutlass.AddressSpace.gmem, assumed_align=8
            ),
        )


@cute.jit
def _store_pair_if(predicate, address, lo, hi) -> None:
    """One candidate append as two 32-bit words, ``lo`` at ``address`` and
    ``hi`` above it (st.global.v2.b32): the same bytes as the 64-bit
    ``(hi << 32) | lo`` store of :func:`_store_u64_if` on this little-endian
    target, without composing a 64-bit value."""
    if predicate:
        prims.store_ext(
            cutlass.Vector.from_elements(
                (cutlass.Int32(lo), cutlass.Int32(hi)), cutlass.Int32
            ),
            cute.make_ptr(
                cutlass.Int32, address, cutlass.AddressSpace.gmem, assumed_align=8
            ),
        )


@cute.jit
def _smem_stage(stage_info, alloc, stage_bytes: Constexpr[int], dtype: Constexpr):
    return cutlass.Array(
        stage_info.context.smem_base.data_ptr()
        + alloc.offset
        + stage_info.stage_idx * stage_bytes,
        dtype=dtype,
        shape=(stage_bytes * 8 // dtype.width,),
        addrspace=3,
    )


def smem_tensor(block, allocation, dtype, layout, swizzle=None):
    """Typed tensor at a framework SMEM allocation's offset from ``block``.

    ``block`` is a CuTe pointer to the task-scheduling SmemAllocator block. The
    pointer and layout match cutlass.memory allocate_tensor's, optionally swizzled.
    """
    pointer = cute.recast_ptr(block + allocation.offset, swizzle, dtype=dtype)
    return cute.make_tensor(pointer, layout)


@cute.jit
def _raster_stripe(
    stage_info,
    stripe,
    cfg,
    unrolled: Constexpr[int] = 0,
    block: Constexpr[int] = 0,
):
    """Map a writer's logical 32-key box to the same keys for TMA and publication.

    ``unrolled`` is the stage within an unrolled iteration and ``block`` the
    MMA block within a ``tile_kv`` stage.
    """
    start = Int32(stage_info.work_tile.tile_idx[1])
    stage = (start & 0xFFFF) + Int32(stage_info.loop_offset) + unrolled
    live = start >> 16
    # SASS spills across the shuffle's conditional branches. For either
    # parity of live the second half starts at the first odd stage.
    last = live - 1
    odd = last | 1
    for _ in cutlass.range_constexpr(2):
        stage *= 2
        stage -= ((last - stage) >> 31) & odd
    return stage * cfg.tile_kv + (block * cfg.mma_m + stripe * WARP_SIZE)


@cute.jit
def _epi_wg_q(cfg: Constexpr) -> Int32:
    """Q slice of this math warp's epilogue warpgroup. Warpgroups are
    numbered KV-minor: wg = warp_idx // 4, wg_kv = wg % epi_wg_kv (its
    accumulator stream), wg_q = wg // epi_wg_kv (its queries_per_epi_wg query
    rows, cols_per_epi_wg columns of every accumulator stage)."""
    wg = cute.arch.make_warp_uniform(cute.arch.warp_idx() // 4)
    if cutlass.const_expr(cfg.epi_wg_kv > 1):
        wg = wg // Int32(cfg.epi_wg_kv)
    return wg


def _task_manager_verify_enabled() -> bool:
    return prims_ts_debug_checks_enabled()


def iket_compiler_opt() -> str:
    """Compiler options in every cache identity, separating traced cubins."""
    return os.environ.get("CUTE_DSL_COMPILER_OPT", "")


def iket_profiling() -> dict:
    """Trace blocking waits when the CuTe compiler enables the IKET token.

    Each (resource, stage) pair takes one of IKET's 31 event slots. Trace
    acquire/wait stages only; gaps between a role's waits show its work.
    """
    if not re.search(
        r"(?:^|[\s,])(?:--)?iket(?:=?\{[^}]*\}|=[^\s,]*)?(?=[\s,]|$)",
        iket_compiler_opt(),
    ):
        return {}
    return dict(
        iket_enable_profiling=True,
        iket_profiling_stages=frozenset(
            {ScheduleStage.ProducerAcquire, ScheduleStage.ConsumerWait}
        ),
    )


@cute.jit
def _load_page_scales(
    stage,
    cfg: Constexpr,
    tma_desc,
    pages,
    first: Constexpr[int],
    mbar,
    expect_bytes: Constexpr = None,
) -> None:
    """A block's scales from pages smaller than the block: one TMA of
    ``page_size`` scales per page ``pages[first + j]``, at float offset
    ``j * page_size`` of the block's ``stage``; ``expect_bytes`` also arms
    ``mbar``. One elected lane issues all of it; separate elections keep the
    barrier address live and increase producer register pressure."""
    page_size = cfg.page_size
    if prims.elect_sync():
        if cutlass.const_expr(expect_bytes is not None):
            prims.mbarrier_expect_tx(mbar, expect_bytes)
        for j in cutlass.range_constexpr(cfg.pages_per_block):
            prims.cp_async_bulk_tensor_shared_cta_global(
                cutlass.Array(
                    stage.data_ptr(j * page_size),
                    dtype=Float32,
                    shape=(page_size,),
                    addrspace=3,
                ),
                tma_desc,
                (Int32(0), pages[first + j]),
                mbar,
            )
