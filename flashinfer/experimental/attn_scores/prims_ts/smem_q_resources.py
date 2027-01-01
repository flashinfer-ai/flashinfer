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

"""Q tile in SMEM (UMMA operand B)."""

from dataclasses import dataclass
from typing import Any, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects._nvvm_enum_gen import SharedSpace
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.memory import SmemAllocation
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    StageInfo,
    TaskLocalVariable,
    consumer_work,
    producer_work,
)

from ..kernels.selective_topk.prefill.native_lowp_math import FP16_REBALANCE_INV
from .attn_score_config import AttnScoreConfig
from .attn_score_math import make_warp_uniform_i64
from .attn_score_utils import _smem_stage


@dataclass(kw_only=True, init=False)
class SmemQResource(MemoryResource):
    """Padded Q tile ``[padded_mma_n, head_dim]`` (UMMA operand B)."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Shared-memory allocation backing the query stage ring.
    _alloc: Constexpr[Optional[SmemAllocation]] = None
    # Compile-time scorer topology.
    cfg: Constexpr[AttnScoreConfig] = None
    # Task-local UMMA descriptor for the active query stage.
    desc: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Bytes occupied by one shared-memory query stage.
    stage_bytes: Constexpr[int] = 0
    # TMA descriptor that loads query tiles into shared memory.
    tma_desc: Any = None

    def __init__(self, cfg, tma_desc, stage_bytes, alignment, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cfg = cfg
        self.tma_desc = tma_desc
        # TMA writes each stage at a 128-byte aligned (1024 for SW128) address,
        # so small stages are padded to the required alignment.
        self.stage_bytes = (stage_bytes + alignment - 1) // alignment * alignment
        self._alloc = SmemAllocation(
            f"{self.name}_data",
            size_bytes=self.stage_bytes * self.pipeline_config.num_stages,
            alignment=alignment,
        )
        self.desc = TaskLocalVariable(
            dtype=Int64,
            default_factory=lambda: cutlass.vector.full([cfg.head_dim // 32], 0, Int64),
        )

    def get_smem_requirements(self) -> list:
        return [self._alloc]

    @cute.jit
    def _stage(self, stage_info: StageInfo, dtype: Constexpr = cutlass.Uint8):
        return _smem_stage(stage_info, self._alloc, self.stage_bytes, dtype)

    @cute.jit
    def _tma(self, stage_info: StageInfo, coords) -> None:
        if prims.elect_sync():
            prims.cp_async_bulk_tensor_shared_cta_global(
                self._stage(stage_info),
                self.tma_desc,
                coords,
                stage_info.barrier,
            )

    @consumer_work(returns=(desc,))
    @cute.jit
    def mma_desc(self, stage_info: StageInfo) -> Any:
        # K-major SW128 FP8 operand with head_dim 128: every row is one
        # 128-byte swizzle row, so 8-row core matrices are 1024 bytes apart.
        base = Int64(
            prims.Tcgen05SmemDesc.build(
                self._stage(stage_info),
                leading_byte_offset=16,
                stride_byte_offset=1024,
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            )
        )
        # SASS keeps all K32 query descriptors live across the stage loop.
        return cutlass.Vector.from_elements(
            tuple(
                make_warp_uniform_i64(base + Int64(2 * k))
                for k in range(self.cfg.head_dim // 32)
            ),
            Int64,
        )

    @producer_work
    @cute.jit
    def load_q(self, stage_info: StageInfo, *, query_start: Int32) -> None:
        if cutlass.const_expr(self.cfg.tile_q == 1):
            self._tma(stage_info, (Int32(0), Int32(0), query_start))
        elif cutlass.const_expr(self.cfg.epi_qi):
            # Each SW128 atom holds two heads of four queries. A 32-column
            # group assigns whole queries to each lane's eight columns.
            head_pairs = self.cfg.num_heads // 2
            query_rows = 32 // self.cfg.num_heads
            dst = Int32(
                (stage_info.context.smem_base.data_ptr() + self._alloc.offset).toint()
            ) + stage_info.stage_idx * Int32(self.stage_bytes)
            # The runtime loop bounds the specialized group's register pressure.
            if prims.elect_sync():
                for i in cutlass.range(self.cfg.mma_n // 8, unroll=1):
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        cute.make_ptr(
                            cutlass.Uint8,
                            dst + i * Int32(1024),
                            cutlass.AddressSpace.smem,
                            assumed_align=1024,
                        ),
                        self.tma_desc,
                        (
                            Int32(0),
                            (i & Int32(head_pairs - 1)) * Int32(2),
                            query_start
                            + (i >> Int32(2)) * Int32(query_rows)
                            + ((i & Int32(3)) // Int32(head_pairs)) * Int32(4),
                        ),
                        stage_info.barrier,
                    )
        elif cutlass.const_expr(self.cfg.epi_stream_q > 1):
            cfg = self.cfg
            stage = self._stage(stage_info)
            if prims.elect_sync():
                for i in cutlass.range_constexpr(cfg.mma_n // cfg.instruction_n):
                    col = i * cfg.instruction_n
                    if cutlass.const_expr(cfg.paired_raster):
                        coords = (
                            Int32(0),
                            Int32(0),
                            Int32(0),
                            query_start // cfg.queries_per_epi_wg + i,
                        )
                    else:
                        coords = (Int32(0), query_start * cfg.num_heads + col)
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        stage.data_ptr(col * cfg.head_dim),
                        self.tma_desc,
                        coords,
                        stage_info.barrier,
                    )
        else:
            self._tma(stage_info, (Int32(0), query_start * Int32(self.cfg.num_heads)))


@dataclass(kw_only=True)
class RescaledQResource(MemoryResource):
    # Borrow Q's physical stages; UMMA still owns the final read and release.
    allocation: Constexpr[SmemAllocation] = None
    # Size of one swizzled stage in bytes.
    stage_bytes: Constexpr[int] = 0
    # Math threads in the first stream.
    threads: Constexpr[int] = 0

    @producer_work
    @cute.jit
    def rescale(self, stage_info: StageInfo) -> None:
        stage = _smem_stage(stage_info, self.allocation, self.stage_bytes, Int32)
        tidx = cute.arch.thread_idx()[0]
        # Every byte is transformed independently, so the swizzle is immaterial.
        for i in cutlass.range(tidx, self.stage_bytes // 16, self.threads, unroll=1):
            ptr = stage.data_ptr(i * 4)
            words = prims.load_ext(ptr, dtype=Int32, count=4)
            values = words.bitcast(cutlass.Float8E4M3FN).to(cutlass.Float16)
            scaled = values * cutlass.vector.full(
                [16], FP16_REBALANCE_INV, cutlass.Float16
            )
            prims.store_ext(scaled.to(cutlass.Float8E4M3FN).bitcast(Int32), ptr)
        prims.fence_proxy(kind=prims.Proxy.ASYNC_SHARED, space=SharedSpace.shared_cta)
