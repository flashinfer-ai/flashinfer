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

"""K pages in SMEM (UMMA operand A)."""

from dataclasses import dataclass
from typing import Any, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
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
from .attn_score_utils import _raster_stripe, _smem_stage
from .ts_cluster import RuntimeClusterPipelineMixin


@dataclass(kw_only=True, init=False)
class SmemKResource(RuntimeClusterPipelineMixin, MemoryResource):
    """One full ``[tile_kv, head_dim]`` stage, addressed in M128 slices.

    With ``cfg.cluster_q > 1`` (2x1, or preferred 4x1/8x1 with coexisting 2x1
    fallback), the KV pipeline is built via TS ``create_pipeline`` from
    ``create_tma_umma_pipeline_cfg`` with ``cta_layout_vmnk=(1, 1, cfg.cluster_q, 1)``,
    ``mcast_mode_mn=(1, 0)``, ``consumer_group=CooperativeGroup(Thread, cfg.cluster_q)``,
    and ``runtime_cluster=cfg.fallback_cluster is not None``. Each CTA arms and
    waits on its own local full barrier in ``kv.acquire()`` / ``kv.wait()``.
    Only cluster rank 0 issues the cluster TMA multicast with the pipeline's
    multicast mask (derived from runtime ``cute.arch.cluster_size()`` when
    fallback is active), delivering data and ``complete_tx`` to every CTA in
    the cluster. The cluster-scoped empty barrier ensures no CTA refills a
    stage until every CTA in the cluster has released it.
    """

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Shared-memory allocation backing the KV stage ring.
    _alloc: Constexpr[Optional[SmemAllocation]] = None
    # Compile-time scorer topology.
    cfg: Constexpr[AttnScoreConfig] = None
    # Task-local UMMA descriptor for the active KV stage.
    desc: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Source KV storage for contiguous or paged loads.
    kv_pool: Any = None
    # Bytes occupied by one shared-memory KV stage.
    stage_bytes: Constexpr[int] = 0
    # TMA descriptor that loads KV blocks into shared memory.
    tma_desc: Any = None

    def __init__(
        self, cfg, tma_desc, stage_bytes, alignment, kv_pool=None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.cfg = cfg
        self.tma_desc = tma_desc
        self.kv_pool = kv_pool
        # TMA writes each stage at a 128-byte aligned (1024 for SW128) address,
        # so small stages are padded to the required alignment.
        self.stage_bytes = (stage_bytes + alignment - 1) // alignment * alignment
        self._alloc = SmemAllocation(
            f"{self.name}_data",
            size_bytes=self.stage_bytes * self.pipeline_config.num_stages,
            alignment=alignment,
        )
        self.desc = TaskLocalVariable(dtype=Int64, default=Int64(0))

    def get_smem_requirements(self) -> list:
        return [self._alloc]

    @cute.jit
    def _stage(self, stage_info: StageInfo, dtype: Constexpr = cutlass.Uint8):
        return _smem_stage(stage_info, self._alloc, self.stage_bytes, dtype)

    @cute.jit
    def _tma(self, stage_info: StageInfo, coords, block: Constexpr[int] = 0) -> None:
        if prims.elect_sync():
            if cutlass.const_expr(self.cfg.cluster_q > 1):
                if cute.arch.block_idx_in_cluster() == 0:
                    prims.cp_async_bulk_tensor_shared_cluster_global(
                        self._box(stage_info, block * self.cfg.pages_per_block),
                        self.tma_desc,
                        coords,
                        stage_info.barrier,
                        [],
                        multicast_mask=cutlass.Int16(self.pipeline.consumer_mask),
                    )
            else:
                prims.cp_async_bulk_tensor_shared_cta_global(
                    self._box(stage_info, block * self.cfg.pages_per_block),
                    self.tma_desc,
                    coords,
                    stage_info.barrier,
                )

    @consumer_work(returns=(desc,))
    @cute.jit
    def mma_desc(self, stage_info: StageInfo, *, block: Constexpr[int] = 0) -> Int64:
        # K-major SW128 FP8 operand with head_dim 128: every row is one
        # 128-byte swizzle row, so 8-row core matrices are 1024 bytes apart.
        return Int64(
            prims.Tcgen05SmemDesc.build(
                self._box(stage_info, block * self._boxes_per_block()),
                leading_byte_offset=16,
                stride_byte_offset=1024,
                layout=prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
            )
        )

    def _boxes_per_block(self) -> int:
        """TMA boxes of one MMA block: its pages, or 32-key raster stripes."""
        if self.cfg.banked_raster:
            return self.cfg.mma_m // self.cfg.kv_page_rows
        return self.cfg.pages_per_block

    @cute.jit
    def _box(self, stage_info: StageInfo, box: Constexpr[int]):
        """The stage's ``box``-th KV TMA box: ``kv_page_rows`` key rows on.

        Boxes start at multiples of 32 rows (4 KiB), so every box is whole
        1024-byte SW128 atoms and the stage keeps the layout of one
        128-token box.
        """
        box_bytes = self.cfg.kv_page_rows * self.cfg.head_dim
        return cutlass.Array(
            stage_info.context.smem_base.data_ptr()
            + self._alloc.offset
            + stage_info.stage_idx * self.stage_bytes
            + box * box_bytes,
            dtype=cutlass.Uint8,
            shape=(box_bytes,),
            addrspace=3,
        )

    @cute.jit
    def _load_block(
        self, stage_info: StageInfo, pages, first: Constexpr[int], block: Constexpr[int]
    ) -> None:
        """Pages smaller than the block, or contiguous KV: the block's pages
        are ``pages[first .. first + pages_per_block)`` (its first token for
        contiguous KV). One TMA per page, at row offsets of the stage."""
        cfg = self.cfg
        if cutlass.const_expr(cfg.contiguous_kv):
            self._tma(stage_info, (Int32(0), pages[first]), block)
        else:
            for t in cutlass.range_constexpr(cfg.pages_per_block):
                if prims.elect_sync():
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        self._box(stage_info, block * cfg.pages_per_block + t),
                        self.tma_desc,
                        (Int32(0), Int32(0), pages[first + t]),
                        stage_info.barrier,
                    )

    @producer_work
    @cute.jit
    def load_kv(
        self,
        stage_info: StageInfo,
        *,
        page,
        block: Constexpr[int] = 0,
        stage: Constexpr[int] = 0,
    ) -> None:
        cfg = self.cfg
        if cutlass.const_expr(cfg.banked_raster):
            if prims.elect_sync():
                boxes = self._boxes_per_block()
                stripes_per_box = cfg.kv_page_rows // WARP_SIZE
                for box in cutlass.range_constexpr(boxes):
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        self._box(stage_info, block * boxes + box),
                        self.tma_desc,
                        (
                            Int32(0),
                            _raster_stripe(
                                stage_info,
                                box * stripes_per_box,
                                cfg,
                                stage,
                                block,
                            ),
                        ),
                        stage_info.barrier,
                    )
        elif cutlass.const_expr(self.cfg.contiguous_kv):
            self._load_block(stage_info, (page,), 0, block)
        elif cutlass.const_expr(self.cfg.pages_per_block > 1):
            self._load_block(stage_info, page, 0, block)
        else:
            self._tma(stage_info, (Int32(0), Int32(0), page), block)
