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

"""Per-token FP32 K scale factors in SMEM."""

from dataclasses import dataclass
from typing import Any, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass.cute.arch import WARP_SIZE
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

from .attn_score_config import AttnScoreConfig
from .attn_score_utils import (
    _load_page_scales,
    _qi_row,
    _raster_stripe,
)


@dataclass(kw_only=True)
class SmemSfKResource(MemoryResource):
    """Per-token FP32 KV scales of one KV block (one page, several smaller
    pages, or contiguous KV), owned by the corresponding accumulator stage or
    an independent TMA-async ring.

    Even with ``cfg.cluster_q > 1``, K scales stay CTA-local (loaded per CTA
    into the MMA-owned accumulator stage under ``k_scale_load_role='mma'``) so
    only K tiles pay cluster multicast/empty-barrier synchronization.
    """

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Shared-memory allocation backing the KV-scale stage ring.
    _alloc: Constexpr[Optional[SmemAllocation]] = None
    # Compile-time scorer topology.
    cfg: Constexpr[AttnScoreConfig] = None
    # Source KV-scale storage for contiguous or paged loads.
    kv_pool: Any = None
    # Per-lane scales read before releasing an independent scale slot.
    scale: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Bytes occupied by one shared-memory KV-scale stage.
    stage_bytes: Constexpr[int] = 0
    # TMA descriptor that loads KV scales into shared memory.
    tma_desc: Any = None

    def __init__(
        self, cfg, tma_desc, stage_bytes, alignment, kv_pool: Any = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.cfg = cfg
        self.tma_desc = tma_desc
        # TMA writes each stage at a 128-byte aligned (1024 for SW128) address,
        # so small stages are padded to the required alignment.
        self.stage_bytes = (stage_bytes + alignment - 1) // alignment * alignment
        self._alloc = SmemAllocation(
            f"{self.name}_data",
            size_bytes=self.stage_bytes
            * (
                cfg.scale_stages_per_bank
                if cfg.uses_separate_scale_pipeline
                else cfg.accumulator_stages_per_bank
            ),
            alignment=alignment,
        )
        self.kv_pool = kv_pool
        self.scale = (
            TaskLocalVariable(
                dtype=Float32,
                default_factory=lambda: cutlass.vector.full([4], 0.0, Float32),
            )
            if cfg.epi_qi
            else TaskLocalVariable(dtype=Float32, default=Float32(0.0))
        )

    def get_smem_requirements(self) -> list:
        return [self._alloc]

    @cute.jit
    def _stage(
        self,
        stage_info: StageInfo,
        dtype: Constexpr = cutlass.Uint8,
        block: Constexpr[int] = 0,
    ):
        return cutlass.Array(
            stage_info.context.smem_base.data_ptr()
            + self._alloc.offset
            + stage_info.stage_idx * self.stage_bytes
            + block * self.cfg.mma_m * 4,
            dtype=dtype,
            shape=(self.cfg.mma_m * 32 // dtype.width,),
            addrspace=3,
        )

    @cute.jit
    def _tma(
        self,
        stage_info: StageInfo,
        coords,
        block: Constexpr[int],
        expect: Constexpr[bool] = True,
    ) -> None:
        if prims.elect_sync():
            if cutlass.const_expr(block == 0 and expect):
                prims.mbarrier_expect_tx(stage_info.barrier, self.cfg.scale_stage_bytes)
            prims.cp_async_bulk_tensor_shared_cta_global(
                self._stage(stage_info, block=block),
                self.tma_desc,
                coords,
                stage_info.barrier,
            )

    @cute.jit
    def load_scale(
        self,
        stage_info: StageInfo,
        *,
        page,
        block: Constexpr[int] = 0,
        expect: Constexpr[bool] = True,
        stage: Constexpr[int] = 0,
    ) -> None:
        cfg = self.cfg
        if cutlass.const_expr(cfg.banked_raster):
            scales = self._stage(stage_info, Float32, block)
            if prims.elect_sync():
                # The first block expects every block's scales of the stage.
                if cutlass.const_expr(block == 0 and expect):
                    prims.mbarrier_expect_tx(stage_info.barrier, cfg.scale_stage_bytes)
                boxes = cfg.mma_m // cfg.kv_page_rows
                stripes_per_box = cfg.kv_page_rows // WARP_SIZE
                for box in cutlass.range_constexpr(boxes):
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        scales.data_ptr(box * cfg.kv_page_rows),
                        self.tma_desc,
                        (
                            _raster_stripe(
                                stage_info,
                                box * stripes_per_box,
                                cfg,
                                stage,
                                block,
                            ),
                            Int32(0),
                        ),
                        stage_info.barrier,
                    )
        elif cutlass.const_expr(self.cfg.contiguous_kv):
            self._tma(stage_info, (page, Int32(0)), block, expect)
        elif cutlass.const_expr(self.cfg.pages_per_block > 1):
            _load_page_scales(
                self._stage(stage_info, Float32, block),
                self.cfg,
                self.tma_desc,
                page,
                0,
                stage_info.barrier,
                expect_bytes=self.cfg.scale_stage_bytes
                if block == 0 and expect
                else None,
            )
        else:
            self._tma(stage_info, (Int32(0), page), block, expect)

    @producer_work
    @cute.jit
    def load(self, stage_info: StageInfo, *, page, block: Constexpr[int] = 0) -> None:
        self.load_scale(stage_info, page=page, block=block, expect=False)

    @consumer_work(returns=(scale,))
    @cute.jit
    def read(self, stage_info: StageInfo, *, block: Constexpr[int] = 0):
        return self.read_scale(stage_info, block=block, acquire=True)

    @cute.jit
    def read_scale(
        self,
        stage_info: StageInfo,
        *,
        block: Constexpr[int] = 0,
        acquire: Constexpr[bool] = False,
    ) -> Float32:
        # The empty arrive is release; SASS consumes scale before it. An earlier
        # acc.release() requires acquire loads or moving the scale use before release.
        if cutlass.const_expr(self.cfg.epi_qi):
            stage = self._stage(stage_info, Float32, block)
            row = _qi_row()
            values = tuple(
                prims.load_ext(
                    stage.data_ptr(row + Int32(8 * k)),
                    dtype=Float32,
                    order=prims.MemOrder.ACQUIRE if acquire else prims.MemOrder.RELAXED,
                    scope=prims.MemScope.CTA,
                )
                for k in range(4)
            )
            return cutlass.Vector.from_elements(values, Float32)
        row = (cute.arch.warp_idx() % 4) * WARP_SIZE + cute.arch.lane_idx()
        scale = prims.load_ext(
            self._stage(stage_info, Float32, block).data_ptr(row),
            dtype=Float32,
            order=prims.MemOrder.ACQUIRE if acquire else prims.MemOrder.RELAXED,
            scope=prims.MemScope.CTA,
        )
        return scale
