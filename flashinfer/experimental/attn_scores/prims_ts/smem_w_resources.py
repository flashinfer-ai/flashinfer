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

"""Per-query-head weights in SMEM."""

from dataclasses import dataclass
from typing import Any, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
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

from ..kernels.selective_topk.prefill.native_lowp_math import FP16_REBALANCE_SCALE
from .attn_score_config import AttnScoreConfig
from .attn_score_math import (
    fp32_to_i32_bits,
    i32_bits_to_fp32,
    relu_alu_head,
)
from .attn_score_utils import _epi_wg_q, _smem_stage
from .gmem_meta_resources import decode_item_query_coords


def _strict_query_group_halved(cfg) -> bool:
    """The W resource appends the exact-halving flag for strict row reductions."""
    return (
        cfg.epi_wg_q > 1
        and not cfg.has_store_wg
        and cfg.queries_per_epi_wg == 1
        and cfg.math_mode == "relu_strict"
    )


@cute.jit
def _double_half_weight(value: Float32) -> Float32:
    """Double a rounded half-weight in the uniform register file."""
    bits = fp32_to_i32_bits(value)
    magnitude = bits & Int32(0x7FFFFFFF)
    # Halving has already rounded subnormals and quieted NaNs.
    if magnitude < Int32(0x00800000):
        bits = (bits & Int32(-2147483648)) | (magnitude << 1)
    elif magnitude < Int32(0x7F800000):
        bits += Int32(0x00800000)
    return i32_bits_to_fp32(bits)


@dataclass(kw_only=True)
class SmemWResource(MemoryResource):
    """Per-query-head weights ``[tile_q, num_heads]`` in FP16 or FP32."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Shared-memory allocation backing the head-weight stage ring.
    _alloc: Constexpr[Optional[SmemAllocation]] = None
    # Warp-wide unit-weight predicate for the current query slice.
    all_unit: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Compile-time scorer topology.
    cfg: Constexpr[AttnScoreConfig] = None
    # Bytes occupied by one shared-memory head-weight stage.
    stage_bytes: Constexpr[int] = 0
    # Mark identical weight loads as warp uniform for the accumulator drain.
    prove_weight_uniform: Constexpr[bool] = True
    # TMA descriptor that loads per-query head weights.
    tma_desc: Any = None
    # Task-local per-query head weights used by the math epilogue.
    weights: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Task-local shared-memory address of the active head weights.
    weights_addr: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()

    def __init__(
        self,
        cfg,
        tma_desc,
        stage_bytes,
        alignment,
        *,
        prove_weight_uniform=True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.all_unit = TaskLocalVariable(
            dtype=cutlass.Boolean, default=cutlass.Boolean(False)
        )
        self.cfg = cfg
        self.tma_desc = tma_desc
        self.prove_weight_uniform = prove_weight_uniform
        # TMA writes each stage at a 128-byte aligned (1024 for SW128) address,
        # so small stages are padded to the required alignment.
        self.stage_bytes = (stage_bytes + alignment - 1) // alignment * alignment
        if cutlass.const_expr(cfg.uniform_query_weight):
            self._alloc = None
            n = 1
        else:
            self._alloc = SmemAllocation(
                f"{self.name}_data",
                size_bytes=self.stage_bytes * self.pipeline_config.num_stages,
                alignment=alignment,
            )
            n = cfg.cols_per_epi_wg
            if cutlass.const_expr(cfg.rescale_q):
                n = 2 if cfg.banked_raster else n // 2
            if cutlass.const_expr(cfg.epi_qi):
                n //= 4
            elif cutlass.const_expr(_strict_query_group_halved(cfg)):
                n += 1
            if cutlass.const_expr(cfg.relu_alu_slot_period):
                n += sum(relu_alu_head(cfg, i) for i in range(n))
        self.weights_addr = TaskLocalVariable(dtype=Int32, default=Int32(0))
        self.weights = TaskLocalVariable(
            dtype=Float32,
            default_factory=lambda: cutlass.vector.full([n], 0.0, Float32),
        )

    def get_smem_requirements(self) -> list:
        return [] if self._alloc is None else [self._alloc]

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

    @producer_work
    @cute.jit
    def load_w(self, stage_info: StageInfo, *, query_start: Int32) -> None:
        if cutlass.const_expr(
            self.cfg.rescale_q
            and self.cfg.num_heads == 4
            and not self.cfg.uniform_query_weight
        ):
            width = min(256, self.cfg.w_stage_bytes // 2)
            stage = self._stage(stage_info, cutlass.Float16)
            if cutlass.const_expr(self.cfg.odd_flat_w):
                # Start at the aligned row; readers skip _row_shift halves.
                query_start = query_start & Int32(-2)
            if prims.elect_sync():
                for j in cutlass.range_constexpr(0, self.cfg.w_stage_bytes // 2, width):
                    prims.cp_async_bulk_tensor_shared_cta_global(
                        cutlass.Array(
                            stage.data_ptr(j),
                            dtype=cutlass.Float16,
                            shape=(width,),
                            addrspace=3,
                        ),
                        self.tma_desc,
                        (query_start * Int32(4) + Int32(j),),
                        stage_info.barrier,
                    )
        elif cutlass.const_expr(not self.cfg.uniform_query_weight):
            self._tma(stage_info, (Int32(0), query_start))

    @cute.jit
    def _row_shift(self, stage_info: StageInfo) -> Int32:
        """FP16 halves before the item's first row in an ``odd_flat_w`` stage."""
        row, _ = decode_item_query_coords(
            self.cfg, Int32(stage_info.work_tile.tile_idx[0])
        )
        return (row & Int32(1)) * Int32(self.cfg.num_heads)

    @consumer_work(returns=(weights_addr,))
    @cute.jit
    def stage_address(self, stage_info: StageInfo) -> Int32:
        """Shared address of the waited W stage (``cfg.smem_weights``)."""
        if cutlass.const_expr(self.cfg.uniform_query_weight):
            return Int32(0)
        address = Int32(
            (stage_info.context.smem_base.data_ptr() + self._alloc.offset).toint()
        ) + stage_info.stage_idx * Int32(self.stage_bytes)
        if cutlass.const_expr(self.cfg.epi_wg_q > 1):
            address += _epi_wg_q(self.cfg) * Int32(self.cfg.cols_per_epi_wg * 4)
        return address

    @consumer_work(returns=(all_unit,))
    @cute.jit
    def checked_unit(self, stage_info: StageInfo):
        if cutlass.const_expr(self.cfg.uniform_query_weight):
            return cutlass.Boolean(False)
        stage = self._stage(stage_info, Float32)
        offset = (
            _epi_wg_q(self.cfg) * self.cfg.cols_per_epi_wg + cute.arch.lane_idx() * 4
        )
        # An empty piece skips the drain's proxy fence before TMA reuses W.
        unit = cutlass.Boolean(False)
        if stage_info.work_tile.tile_idx[1] < stage_info.work_tile.tile_idx[2]:
            values = prims.load_ext(stage.data_ptr(offset), dtype=Float32, count=4)
            ok = cutlass.Boolean(True)
            for h in cutlass.range_constexpr(4):
                ok = ok & (fp32_to_i32_bits(values[h]) == Int32(0x3F800000))
            unit = cute.arch.vote_ballot_sync(ok) == cutlass.Uint32(0xFFFFFFFF)
        return unit

    @cute.jit
    def _weight(self, stage, index):
        value = Float32(stage[index])
        if cutlass.const_expr(self.cfg.math_mode == "relu_fast"):
            value = value * Float32(0.5)
        return value

    @cute.jit
    def _uniform_weight(self, value: Float32):
        """Mark a weight shared by all lanes as warp uniform."""
        if cutlass.const_expr(self.prove_weight_uniform):
            bits = fp32_to_i32_bits(value)
            weight_regs = (
                self.cfg.cols_per_epi_wg // 2
                if self.cfg.rescale_q
                else self.cfg.queries_per_epi_wg * self.cfg.num_heads
            )
            if cutlass.const_expr(
                not self.cfg.rescale_q
                and (
                    self.cfg.clc_queue
                    or (
                        self.cfg.sched_mode == "grid_stride"
                        and self.cfg.banked_candidates
                        and self.cfg.kv_splits > 1
                    )
                )
                and self.cfg.queries_per_epi_wg > 1
                and self.cfg.cols_per_epi_wg + weight_regs
                > (self.cfg.math_registers or 96)
            ):
                # CLC and static split SASS can demote weights to vector registers.
                # Every lane has identical bits; OR preserves them and proves uniformity.
                bits = cute.arch.warp_redux_sync(bits, "or")
            value = i32_bits_to_fp32(cute.arch.make_warp_uniform(bits))
        return value

    @consumer_work(returns=(weights,))
    @cute.jit
    def load_weights(self, stage_info: StageInfo):
        if cutlass.const_expr(self.cfg.uniform_query_weight):
            return cutlass.vector.full([1], 0.0, Float32)
        if cutlass.const_expr(self.cfg.rescale_q):
            # load.ext accepts integer halfwords, not floating-point halves.
            w = self._stage(stage_info, cutlass.Int16)
            base = _epi_wg_q(self.cfg) * Int32(self.cfg.cols_per_epi_wg)
            if cutlass.const_expr(self.cfg.odd_flat_w):
                base += self._row_shift(stage_info)
            if cutlass.const_expr(self.cfg.banked_raster):
                # Each lane owns four columns and broadcasts two pairs in the drain.
                base += cute.arch.lane_idx() * 4
                values = prims.load_ext(
                    w.data_ptr(base), dtype=cutlass.Int16, count=4
                ).bitcast(cutlass.Float16)
                return (
                    values
                    * cutlass.vector.full([4], FP16_REBALANCE_SCALE, cutlass.Float16)
                ).bitcast(Float32)
            pairs = []
            for h in cutlass.range_constexpr(0, self.cfg.cols_per_epi_wg, 2):
                values = prims.load_ext(
                    w.data_ptr(base + h), dtype=cutlass.Int16, count=2
                ).bitcast(cutlass.Float16)
                pair = values * cutlass.vector.full(
                    [2], FP16_REBALANCE_SCALE, cutlass.Float16
                )
                pairs.append(self._uniform_weight(pair.bitcast(Float32)[0]))
            return cutlass.Vector.from_elements(tuple(pairs), Float32)
        w = self._stage(stage_info, Float32)
        uniform_lanes = (
            self.cfg.epi_wg_q > 1 or self.cfg.has_store_wg
        ) and not self.cfg.epi_qi
        if cutlass.const_expr(uniform_lanes):
            # Every lane reads the same query-row weights; mark them uniform
            # so ptxas keeps them in uniform registers and FFMA2 reads each
            # weight pair as a uniform operand with fewer vector registers.
            base = _epi_wg_q(self.cfg) * Int32(self.cfg.cols_per_epi_wg)
            values = tuple(
                self._uniform_weight(self._weight(w, base + h))
                for h in range(self.cfg.cols_per_epi_wg)
            )
            if cutlass.const_expr(_strict_query_group_halved(self.cfg)):
                # relu_strict: if every weight halves exactly, the reduction
                # runs (x + |x|) * (w / 2) (see _drain_rows); element
                # num_heads flags the row (1.0) and the weights are halved.
                # (w / 2) * 2 == w is the exactness test (false for NaN, for
                # subnormal halves that round, and under any flush). Each
                # lane checks up to two in-range weights; inactive lanes vote
                # true so one ballot combines the whole row's flags.
                lane2 = cute.arch.lane_idx() * Int32(2)
                ok = cutlass.Boolean(True)
                if lane2 < Int32(self.cfg.num_heads):
                    a = Float32(w[base + lane2])
                    ok = (a * Float32(0.5)) * Float32(2.0) == a
                if lane2 + Int32(1) < Int32(self.cfg.num_heads):
                    b = Float32(w[base + lane2 + Int32(1)])
                    ok = ok & ((b * Float32(0.5)) * Float32(2.0) == b)
                exact = Int32(
                    cute.arch.vote_ballot_sync(ok) == cutlass.Uint32(0xFFFFFFFF)
                )
                factor = Float32(1.0) - Float32(0.5) * Float32(exact)
                values = tuple(v * factor for v in values) + (Float32(exact),)
        elif cutlass.const_expr(self.cfg.epi_qi):
            # Each lane owns 8 / num_heads queries in a 32-column group.
            j8 = (cute.arch.lane_idx() % Int32(4)) * Int32(self.cfg.num_heads)
            base = Int32(0)
            if cutlass.const_expr(self.cfg.epi_wg_q > 1):
                base = _epi_wg_q(self.cfg) * Int32(self.cfg.cols_per_epi_wg)
            values = tuple(
                self._weight(
                    w, base + Int32(32 * g + 4 * u * self.cfg.num_heads + h) + j8
                )
                for g in range(self.cfg.cols_per_epi_wg // 32)
                for u in range(8 // self.cfg.num_heads)
                for h in range(self.cfg.num_heads)
            )
        else:
            values = tuple(self._weight(w, i) for i in range(self.cfg.mma_n))
        if cutlass.const_expr(self.cfg.relu_alu_slot_period):
            # The packed path consumes the rounded half directly. Keep the
            # compensated form in the same weight stage for the ALU slots.
            values += tuple(
                value
                for column in range(0, len(values), 2)
                if relu_alu_head(self.cfg, column)
                for value in self._compensate_pair(values, column, uniform_lanes)
            )
        elif cutlass.const_expr(self.cfg.relu_alu_count):
            values = sum(
                tuple(
                    self._compensate_pair(values, i, uniform_lanes)
                    for i in range(0, len(values), 2)
                ),
                (),
            )
        return cutlass.Vector.from_elements(values, Float32)

    @cute.jit
    def _compensate_pair(
        self, values, column: Constexpr[int], uniform: Constexpr[bool]
    ):
        """Double the staged half-weights for an adjacent ALU head pair."""
        pair = values[column], values[column + 1]
        if cutlass.const_expr(relu_alu_head(self.cfg, column)):
            if cutlass.const_expr(
                uniform and self.prove_weight_uniform and self.cfg.relu_alu_slot_period
            ):
                # Integer exponent adjustment keeps the staged pairs uniform in SASS.
                return tuple(_double_half_weight(v) for v in pair)
            pair = cute.arch.add_packed_f32x2(pair, pair)
            if cutlass.const_expr(uniform):
                pair = tuple(self._uniform_weight(v) for v in pair)
        return pair
