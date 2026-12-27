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

"""TMEM accumulators and their drains (head reduction, score map)."""

from dataclasses import dataclass, replace
from typing import Any, Optional

import cutlass
from cutlass._mlir.dialects import llvm
from cutlass._mlir.dialects._nvvm_enum_gen import SharedSpace
import cutlass.cute as cute
from cutlass import Float16, Float32, Int32, Int64, Uint32
from cutlass.cute.arch import WARP_SIZE
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.memory import TmemAllocation
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    StageInfo,
    TaskLocalVariable,
    consumer_work,
    producer_work,
)

from .attn_score_config import AttnScoreConfig
from .attn_score_math import (
    abs_f32,
    fp32_to_i32_bits,
    i32_bits_to_fp32,
    make_warp_uniform_i64,
    relu_alu_head,
    relu_alu_weight_index,
    relu_f32,
    selective_score_f32,
)
from .attn_score_utils import (
    _epi_wg_q,
    _lds_v4_f32,
)


def _fma_f32x2(a, b, c, rnd="rn"):
    """Packed FP32 a * b + c, round-to-nearest-even by default (the hand-
    scheduled reduction's rounding; the selective contract is bit-exact)."""
    return cute.arch.fma_packed_f32x2(a, b, c, rnd=rnd)


def _reuse_q_collectors(cfg):
    # SM100-family WS FP8 supports M128 with N64/N128/N256.
    return cfg.q_collector_reuse_eligible and cfg.padded_mma_n in (64, 128, 256)


@cute.jit
def _relu_pair(v0: Float32, v1: Float32, doubled: Constexpr[bool]):
    """Apply a NaN-propagating ReLU to one packed head pair."""
    if cutlass.const_expr(doubled):
        a0, a1 = cute.arch.add_packed_f32x2((v0, v1), (abs_f32(v0), abs_f32(v1)))
    else:
        a0, a1 = relu_f32(v0), relu_f32(v1)
    return a0, a1


@cute.jit
def _uniform_relu_pair(v0, v1, fast: Constexpr[bool], alu: Constexpr[bool]):
    """Keep all fast-mode terms doubled until the final scale."""
    pair = _relu_pair(v0, v1, fast and not alu)
    if cutlass.const_expr(fast and alu):
        pair = cute.arch.add_packed_f32x2(pair, pair)
    return pair


def _uniform_weight_scale(cfg, uniform_weight=None):
    """Fold the fast ReLU's factor of two into the constant head weight."""
    half = 0.5 if cfg.math_mode == "relu_fast" else 1.0
    if cutlass.const_expr(uniform_weight is None):
        return Float32(half)
    if cutlass.const_expr(half == 1.0):
        return Float32(uniform_weight)
    return Float32(uniform_weight) * Float32(half)


@cute.jit
def _accumulate_heads(
    cfg: Constexpr,
    acc,
    j: Constexpr[int],
    weights,
    n: Constexpr[int],
    sums,
    doubled: Constexpr[bool] = False,
    half_weights: Constexpr[bool] = False,
    alu_slot: Constexpr[bool] = True,
):
    """Four-head step of ``_FP8MQAEngineMixin._accumulate_fp32_heads``.

    ``doubled``: the ReLU is ``x + |x|`` (packed adds) whatever the mode."""
    alu_first = alu_slot and relu_alu_head(cfg, n)
    alu_second = alu_slot and relu_alu_head(cfg, n + 2)
    fast = cfg.math_mode == "relu_fast"
    if cutlass.const_expr(cfg.uniform_query_weight or weights is None):
        first = _uniform_relu_pair(
            Float32(acc[j]), Float32(acc[j + 1]), fast, alu_first
        )
        second = _uniform_relu_pair(
            Float32(acc[j + 2]), Float32(acc[j + 3]), fast, alu_second
        )
        heads = getattr(cfg, "num_heads", getattr(cfg, "heads", 0))
        if cutlass.const_expr(n % heads == 0):
            # ReLU gives positive zero for either input zero sign.
            # Seeding the chains here avoids packed adds with RZ in SASS.
            return first[0], first[1], second[0], second[1]
        s0x, s0y = cute.arch.add_packed_f32x2(first, (sums[0], sums[1]))
        s1x, s1y = cute.arch.add_packed_f32x2(second, (sums[2], sums[3]))
        return s0x, s0y, s1x, s1y
    a0, a1 = _relu_pair(
        Float32(acc[j]), Float32(acc[j + 1]), doubled or (fast and not alu_first)
    )
    a2, a3 = _relu_pair(
        Float32(acc[j + 2]), Float32(acc[j + 3]), doubled or (fast and not alu_second)
    )
    if cutlass.const_expr(getattr(cfg, "smem_weights", False)):
        # ``weights`` is the W stage's shared address: one broadcast load.
        w0, w1, w2, w3 = _lds_v4_f32(Int32(weights) + Int32(n * 4))
    else:
        w0, w1, w2, w3 = (
            weights[relu_alu_weight_index(cfg, n + i, alu_slot)] for i in range(4)
        )
    if cutlass.const_expr(
        half_weights or (fast and getattr(cfg, "smem_weights", False))
    ):
        w0, w1, w2, w3 = (w0 * 0.5, w1 * 0.5, w2 * 0.5, w3 * 0.5)
    s0x, s0y = _fma_f32x2((a0, a1), (w0, w1), (sums[0], sums[1]))
    s1x, s1y = _fma_f32x2((a2, a3), (w2, w3), (sums[2], sums[3]))
    return s0x, s0y, s1x, s1y


@dataclass(kw_only=True)
class TmemAccResource(MemoryResource):
    """M128 accumulator slices for one stream's complete tile_kv stage."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Tensor-memory allocation backing the accumulator stage ring.
    _alloc: Constexpr[Optional[TmemAllocation]] = None
    # Compile-time scorer topology.
    cfg: Constexpr[AttnScoreConfig] = None
    # UMMA instruction descriptor for the configured accumulator tile.
    idesc: Any = None
    # Task-local accumulator lanes loaded for the math epilogue.
    lanes: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Independently committed group of query columns.
    q_stream: Constexpr[int] = 0
    # Task-local KV scales loaded before their stage is released.
    scale: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Task-local reduced scores, or the whole stage for an eager drain.
    fragment: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Eager drain: MMA-owned per-block KV scales read before release.
    stage_scales: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # KV-scale resource sharing the accumulator stage lifetime.
    sf_k: Any = None
    # Base address of the tensor-memory accumulator allocation.
    tmem_base: Any = None
    # Scalar multiplier when the accumulator drain produces final scores.
    uniform_weight: Any = None

    def __init__(
        self, cfg: AttnScoreConfig, sf_k, q_stream=0, uniform_weight=None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.cfg = cfg
        self.q_stream = q_stream
        self.uniform_weight = uniform_weight
        self.sf_k = sf_k
        self._alloc = TmemAllocation(
            f"{self.name}_acc",
            num_columns=cfg.tmem_stage_cols
            * cfg.accumulator_stages_per_bank
            // cfg.epi_stream_q,
        )
        # Dynamic fields keep one structure across every task branch.
        self.tmem_base = Int32(0)
        self.idesc = prims.Tcgen05InstrDesc.build(
            a_dtype=cutlass.Float8E4M3FN,
            b_dtype=cutlass.Float8E4M3FN,
            c_dtype=Float16 if cfg.math_mode == "native_fp16" else Float32,
            n_dim=cfg.instruction_n,
            m_dim=cfg.mma_m,
        )
        self.lanes = TaskLocalVariable(dtype=Int32, default=Int32(0))
        if cfg.epi_qi:
            self.scale = TaskLocalVariable(
                dtype=Float32,
                default_factory=lambda: cutlass.vector.full([4], 0.0, Float32),
            )
        else:
            self.scale = TaskLocalVariable(dtype=Float32, default=Float32(0.0))
        self.fragment = TaskLocalVariable(
            dtype=Float32,
            default_factory=lambda: cutlass.vector.full(
                [
                    cfg.raster_words
                    if cfg.uses_raster_exchange or getattr(cfg, "rescale_q", False)
                    else max(1, cfg.eager_fragment_values)
                ],
                0.0,
                Float32,
            ),
        )
        self.stage_scales = TaskLocalVariable(
            dtype=Float32,
            default_factory=lambda: cutlass.vector.full(
                [cfg.blocks_per_epi_wg * cfg.eager_scales_per_block], 0.0, Float32
            ),
        )

    @staticmethod
    @cute.jit
    def reduce_sample_fragment(cfg: Constexpr, fragment, weights):
        """Reduce a sampled key with the accumulator's packed FP32 operation."""
        sums = cute.make_rmem_tensor((4,), Float32)
        sums.fill(0)
        row = None
        if cutlass.const_expr(not cfg.uniform_query_weight):
            row = cute.slice_(weights, (None, 0))
        for group in cutlass.range_constexpr(cfg.heads // 4):
            sums[0], sums[1], sums[2], sums[3] = _accumulate_heads(
                cfg,
                fragment,
                group * 4,
                row,
                group * 4,
                sums,
                half_weights=cfg.math_mode == "relu_fast" and not cfg.relu_alu_count,
            )
        if cutlass.const_expr(cfg.uniform_query_weight):
            return (sums[0] + sums[2]) + (sums[1] + sums[3])
        return sums[0] + sums[1] + sums[2] + sums[3]

    def get_smem_requirements(self) -> list:
        # MMA-owned scales share accumulator full/empty barriers.
        if self.cfg.uses_separate_scale_pipeline or (
            self.cfg.math_mode == "native_fp16"
            and not getattr(self.cfg, "rescale_q", False)
        ):
            return []
        return self.sf_k.get_smem_requirements()

    def get_tmem_requirements(self) -> list:
        return [self._alloc]

    @cute.jit
    def _init(self, stage_info: StageInfo) -> None:
        self.tmem_base = stage_info.context.tmem_ptr_i32.load() + Int32(
            self._alloc.offset
        )

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_mma_state(self, stage_info: StageInfo) -> None:
        self._init(stage_info)

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_math_state(self, stage_info: StageInfo) -> None:
        self._init(stage_info)

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def fence_reads(self, stage_info: StageInfo) -> None:
        # Keep this directly before release; auxiliary steps are not order-checked.
        # Chunk drains already completed their prefetched loads before reduction;
        # an eager load_stage waited before packing its fragment.
        if cutlass.const_expr(
            (self.cfg.epi_qi or self.cfg.tmem_ld_wait == "stage")
            and self.cfg.tmem_ld_wait != "eager"
        ):
            prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
        # Only an embedded K scale crosses SMEM proxies on the raster exchange.
        # SASS otherwise puts MEMBAR.ALL.CTA on the TMEM-only release path.
        if cutlass.const_expr(
            self.cfg.uses_raster_exchange
            and (
                self.cfg.math_mode != "native_fp16"
                or getattr(self.cfg, "rescale_q", False)
            )
        ):
            prims.fence_proxy(
                kind=prims.Proxy.ASYNC_SHARED, space=SharedSpace.shared_cta
            )
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)

    @producer_work
    @cute.jit
    def mma(
        self,
        stage_info: StageInfo,
        *,
        q_desc: Any,
        kv_desc: Int64,
        collector_op: Constexpr = None,
        skip_first: Constexpr[bool] = False,
        skip_last: Constexpr[bool] = False,
        block: Constexpr[int] = 0,
        stage: Constexpr[int] = 0,
        manage_collector: Constexpr[bool] = False,
        first_block: Constexpr[bool] = False,
        last_block: Constexpr[bool] = False,
    ) -> None:
        if cutlass.const_expr(collector_op is not None):
            # SASS spills descriptor pairs across endpoint branches without
            # uniformity information; every MMA lane has identical descriptor bits.
            kv_desc = make_warp_uniform_i64(kv_desc)
        if cutlass.const_expr(manage_collector):
            is_first = cutlass.const_expr(first_block) and (stage_info.loop_offset == 0)
            is_last = cutlass.const_expr(last_block) and (
                stage_info.loop_offset + stage + 1
                >= stage_info.work_tile.tile_idx[2] - stage_info.work_tile.tile_idx[1]
            )
            if is_first:
                if is_last:
                    self._mma(
                        stage_info,
                        q_desc,
                        kv_desc,
                        collector_op=prims.Tcgen05MMACollectorOp.DISCARD,
                        block=block,
                    )
                else:
                    self._mma(
                        stage_info,
                        q_desc,
                        kv_desc,
                        collector_op=prims.Tcgen05MMACollectorOp.FILL,
                        block=block,
                    )
            elif is_last:
                self._mma(
                    stage_info,
                    q_desc,
                    kv_desc,
                    collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                    block=block,
                )
            else:
                self._mma(
                    stage_info,
                    q_desc,
                    kv_desc,
                    collector_op=prims.Tcgen05MMACollectorOp.USE,
                    block=block,
                )
            return
        if cutlass.const_expr(skip_first):
            if stage_info.loop_offset > 0:
                self._mma(
                    stage_info, q_desc, kv_desc, collector_op=collector_op, block=block
                )
        elif cutlass.const_expr(skip_last):
            if (
                stage_info.loop_offset + self.cfg.stage_unroll
                < stage_info.work_tile.tile_idx[2] - stage_info.work_tile.tile_idx[1]
            ):
                self._mma(
                    stage_info, q_desc, kv_desc, collector_op=collector_op, block=block
                )
        else:
            self._mma(
                stage_info, q_desc, kv_desc, collector_op=collector_op, block=block
            )

    @producer_work
    @cute.jit
    def load_scale(
        self,
        stage_info: StageInfo,
        *,
        page,
        block: Constexpr[int] = 0,
        stage: Constexpr[int] = 0,
    ) -> None:
        # SASS shows four redundant scale TMAs per stream on the accumulator
        # barrier. Unit-scale filtering needs neither the copies nor their byte count.
        if cutlass.const_expr(
            self.cfg.math_mode == "native_fp16"
            and not getattr(self.cfg, "rescale_q", False)
        ):
            return
        # Raster scales address the unrolled stage's keys; others use the page.
        unrolled = dict(stage=stage) if self.cfg.banked_raster else {}
        # TMA bytes and the UMMA arrival complete the same full barrier.
        if cutlass.const_expr(_reuse_q_collectors(self.cfg)):
            barrier_addr = cute.arch.make_warp_uniform(
                Int32(stage_info.barrier.data_ptr().toint())
            )
            barrier = cute.make_ptr(
                cutlass.Int64, barrier_addr, cutlass.AddressSpace.smem, assumed_align=8
            )
            uniform_info = replace(
                stage_info,
                stage_idx=cute.arch.make_warp_uniform(stage_info.stage_idx),
                barrier=cutlass.Array(
                    barrier, dtype=cutlass.Int64, shape=(1,), addrspace=3
                ),
            )
            stage_info = uniform_info
        self.sf_k.load_scale(stage_info, page=page, block=block, **unrolled)

    @consumer_work(returns=(scale,))
    @cute.jit
    def read_scale(self, stage_info: StageInfo, *, block: Constexpr[int] = 0):
        if cutlass.const_expr(
            self.cfg.math_mode == "native_fp16"
            and not getattr(self.cfg, "rescale_q", False)
        ):
            return Float32(1.0)
        return self.sf_k.read_scale(stage_info, block=block)

    @cute.jit
    def _mma(
        self,
        stage_info: StageInfo,
        q_desc: Any,
        kv_desc: Int64,
        *,
        collector_op: Constexpr = None,
        block: Constexpr[int] = 0,
    ) -> None:
        # Order the acquired empty stage before asynchronous accumulator writes.
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        acc = prims.make_tmem_ptr(
            self.tmem_base
            + stage_info.stage_idx * Int32(self.cfg.tmem_stage_cols)
            + Int32(block * self.cfg.tmem_slice_cols),
            Float16 if self.cfg.math_mode == "native_fp16" else Float32,
        )
        if cutlass.const_expr(self.cfg.epi_stream_q > 1):
            # Complete every slice before the schedule commits acc and releases K.
            # Q descriptors encode 16-byte units; TMEM offsets count 32-bit words.
            cfg = self.cfg
            for kb in cutlass.range_constexpr(cfg.head_dim // 32):
                for s in cutlass.range_constexpr(cfg.mma_slices_per_stream):
                    col = self.q_stream * cfg.stream_n + s * cfg.instruction_n
                    target = prims.make_tmem_ptr(
                        self.tmem_base
                        + stage_info.stage_idx
                        * Int32(cfg.tmem_stage_cols // cfg.epi_stream_q)
                        + Int32(
                            block * (cfg.tmem_slice_cols // cfg.epi_stream_q)
                            + s * cfg.instruction_n
                        ),
                        Float16 if cfg.math_mode == "native_fp16" else Float32,
                    )
                    op = (
                        prims.Tcgen05MMACollectorOp.FILL
                        if cutlass.const_expr(s == 0)
                        else prims.Tcgen05MMACollectorOp.LASTUSE
                        if cutlass.const_expr(s == cfg.mma_slices_per_stream - 1)
                        else prims.Tcgen05MMACollectorOp.USE
                    )
                    if prims.elect_sync():
                        prims.tcgen05_mma(
                            prims.Tcgen05MMAKind.F8F6F4,
                            prims.CTAGroup.CTA_1,
                            target,
                            kv_desc + Int64(2 * kb),
                            q_desc[kb] + Int64(col * cfg.head_dim // 16),
                            self.idesc,
                            cutlass.Boolean(kb != 0),
                            collector_op=op,
                        )
        elif cutlass.const_expr(collector_op is not None):
            self._mma_ws_group(acc, kv_desc, q_desc, collector_op)
        else:
            for k_block in cutlass.range_constexpr(self.cfg.head_dim // 32):
                if prims.elect_sync():
                    prims.tcgen05_mma(
                        prims.Tcgen05MMAKind.F8F6F4,
                        prims.CTAGroup.CTA_1,
                        acc,
                        kv_desc + Int64(2 * k_block),
                        q_desc[k_block],
                        self.idesc,
                        cutlass.Boolean(k_block != 0),
                    )

    @cute.jit
    def _mma_ws_group(self, acc, kv_desc: Int64, q_desc: Any, op: Constexpr):
        if prims.elect_sync():
            for k_block in cutlass.range_constexpr(self.cfg.head_dim // 32):
                self._mma_ws_step(
                    acc,
                    kv_desc + Int64(2 * k_block),
                    q_desc[k_block],
                    k_block,
                    op,
                )

    @cute.jit
    def _mma_ws_step(
        self, acc, a: Int64, b: Int64, k_block: Constexpr[int], op: Constexpr
    ) -> None:
        buffer = (
            prims.Tcgen05MMACollectorBBuffer.B0,
            prims.Tcgen05MMACollectorBBuffer.B1,
            prims.Tcgen05MMACollectorBBuffer.B2,
            prims.Tcgen05MMACollectorBBuffer.B3,
        )[k_block]
        prims.tcgen05_mma_ws(
            prims.Tcgen05MMAKind.F8F6F4,
            acc,
            a,
            b,
            self.idesc,
            cutlass.Boolean(k_block != 0),
            collector_b_buffer=buffer,
            collector_op=op,
        )

    @consumer_work(returns=(lanes,))
    @cute.jit
    def acc_lanes(self, stage_info: StageInfo, *, block: Constexpr[int] = 0) -> Int32:
        """TMEM address of this warp's 32 accumulator lanes in the waited stage.

        The query-group layout addresses its warpgroup's query row.
        """
        # Order the full-stage wait before asynchronous TMEM reads.
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        return self._lanes(stage_info, block)

    @cute.jit
    def _lanes(self, stage_info: StageInfo, block: Constexpr[int]) -> Int32:
        # Each Q stream owns its share of every stage and block.
        streams = self.cfg.epi_stream_q
        col = self.tmem_base + stage_info.stage_idx * Int32(
            self.cfg.tmem_stage_cols // streams
        )
        col += Int32(block * (self.cfg.tmem_slice_cols // streams))
        if cutlass.const_expr(self.cfg.epi_wg_q > 1):
            group = _epi_wg_q(self.cfg)
            if cutlass.const_expr(self.cfg.epi_stream_q > 1):
                group = group % Int32(self.cfg.epi_wg_q // self.cfg.epi_stream_q)
            col = col + group * Int32(self.cfg.cols_per_epi_wg)
        # TMEM address = (lane << 16) | column.
        return col + ((cute.arch.warp_idx() % 4) * Int32(WARP_SIZE) << 16)

    @cute.jit
    def _load_stage_scales(self, stage_info: StageInfo):
        cfg = self.cfg
        per_block = cfg.eager_scales_per_block
        if cutlass.const_expr(cfg.uses_separate_scale_pipeline):
            return cutlass.vector.full(
                [cfg.blocks_per_epi_wg * per_block], 0.0, Float32
            )
        values = []
        for block in cutlass.range_constexpr(cfg.blocks_per_epi_wg):
            scale = self.sf_k.read_scale(stage_info, block=block, acquire=True)
            if cutlass.const_expr(per_block == 1):
                values.append(scale)
            else:
                values.extend(Float32(scale[k]) for k in range(per_block))
        return cutlass.Vector.from_elements(tuple(values), Float32)

    @consumer_work(returns=(fragment,))
    @cute.jit
    def drain_direct(
        self, stage_info: StageInfo, *, weights, block: Constexpr[int] = 0
    ):
        return self._drain_scores(
            stage_info, weights, None, self.cfg.queries_per_epi_wg > 1, block=block
        )

    @consumer_work(returns=(fragment,))
    @cute.jit
    def drain_scores(
        self, stage_info: StageInfo, *, weights, unit, block: Constexpr[int] = 0
    ):
        return self._drain_scores(stage_info, weights, unit, False, block=block)

    @cute.jit
    def _drain_scores(
        self,
        stage_info,
        weights,
        unit,
        direct_pair: Constexpr[bool],
        *,
        block: Constexpr[int] = 0,
    ):
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        scale = None
        if cutlass.const_expr(
            self.cfg.math_mode != "native_fp16" or getattr(self.cfg, "rescale_q", False)
        ):
            scale = self.sf_k.read_scale(stage_info, block=block, acquire=True)
        values = cute.make_rmem_tensor(self.cfg.raster_words, Float32)

        def collect(row, score):
            values[row] = score

        if cutlass.const_expr(getattr(self.cfg, "rescale_q", False)):
            _drain_scaled_scores(
                self.cfg,
                self._lanes(stage_info, block),
                weights,
                self.uniform_weight,
                scale,
                collect,
                defer_round=direct_pair,
                split_rows=direct_pair,
            )
        elif cutlass.const_expr(self.cfg.math_mode == "native_fp16"):
            _drain_packed_scores(
                self.cfg, self._lanes(stage_info, block), self.uniform_weight, values
            )
        elif cutlass.const_expr(self.cfg.uniform_query_weight):
            _drain_row_chunks(
                self.cfg, self._lanes(stage_info, block), None, None, collect, False
            )
            # All queries in this lane share one key and the fast ReLU correction.
            scale_eff = Float32(scale) * _uniform_weight_scale(
                self.cfg, self.uniform_weight
            )
            for i in cutlass.range_constexpr(self.cfg.queries_per_epi_wg):
                values[i] = Float32(values[i]) * scale_eff
        elif unit:
            # Checked unit tensors still halve the sum to preserve tiny key scales.
            _drain_row_chunks(
                self.cfg,
                self._lanes(stage_info, block),
                scale,
                None,
                collect,
                False,
                uniform_weight=1.0,
            )
        else:
            _drain_row_chunks(
                self.cfg, self._lanes(stage_info, block), scale, weights, collect, False
            )
        return cutlass.Vector.from_elements(
            tuple(values[j] for j in range(self.cfg.raster_words)), Float32
        )

    @consumer_work(returns=(fragment, stage_scales))
    @cute.jit
    def load_stage(self, stage_info: StageInfo):
        """Eager drain: snapshot MMA-owned scales and every block's accumulator
        values into registers so the accumulator can release before head math.

        Called after waiting on the accumulator full barrier. Block-major,
        ``cfg.eager_block_values`` values per block: the row-wise drain's
        columns, or the query-interleaved drain's top and bottom 16-value loads
        per 32-column group. When ``blocks_per_epi_wg == 1`` and
        ``queries_per_epi_wg > 1``, MMA-owned scales are read first with CTA
        acquire order before ``tcgen05.ld``: in SASS, issuing the scale ``LDS``
        after ``tcgen05.wait::ld`` collides with live multi-query fragment
        registers and delays ``SYNCS.ARRIVE`` past head reduction, whereas
        multi-block stages would serialize two acquire loads before the first
        TMEM load. All TMEM loads issue back to back and complete under one
        ``tcgen05.wait::ld`` before packing; the caller must follow with
        ``fence_reads()`` (``tcgen05.fence::before_thread_sync``) and
        ``release()`` on the accumulator empty barrier.
        """
        cfg = self.cfg
        snapshot_scales_first = cutlass.const_expr(
            cfg.blocks_per_epi_wg == 1 and cfg.queries_per_epi_wg > 1
        )
        if cutlass.const_expr(snapshot_scales_first):
            scales = self._load_stage_scales(stage_info)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        chunks = []
        for block in cutlass.range_constexpr(cfg.blocks_per_epi_wg):
            lanes = self._lanes(stage_info, block)
            if cutlass.const_expr(cfg.epi_qi):
                for g in cutlass.range_constexpr(
                    cfg.queries_per_epi_wg // (32 // cfg.num_heads)
                ):
                    for half in cutlass.range_constexpr(2):
                        # A 16x256b x4 load gives each thread 16 values.
                        chunks.append((16, _load_qi_half(cfg, lanes, g, half)))
            else:
                for first in cutlass.range_constexpr(
                    0, cfg.cols_per_epi_wg, cfg.tmem_ld_width
                ):
                    chunks.append(
                        (
                            min(cfg.tmem_ld_width, cfg.cols_per_epi_wg - first),
                            _load_row_chunk(cfg, lanes + Int32(first), first),
                        )
                    )
        prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
        fragment = cutlass.Vector.from_elements(
            tuple(Float32(acc[i]) for used, acc in chunks for i in range(used)), Float32
        )
        if cutlass.const_expr(not snapshot_scales_first):
            scales = self._load_stage_scales(stage_info)
        return fragment, scales


def _packed_load_cols(cfg):
    # Packed TMEM loads require a power-of-two register count. A partial
    # query tile can contain an odd number of whole head groups.
    columns = cfg.cols_per_epi_wg
    return min(2 * cfg.tmem_ld_width, columns & -columns)


def _drain_scaled_scores(
    cfg,
    lanes,
    weights,
    uniform_weight,
    scale,
    emit,
    defer_round=False,
    split_rows=False,
):
    width = _packed_load_cols(cfg)
    if split_rows:
        # Keep packed loads within one row, even for non-power-of-two head counts.
        width = min(width, cfg.num_heads & -cfg.num_heads)
    zero = cutlass.vector.full([2], 0.0, Float16)
    if cfg.uniform_query_weight:
        w = Float16(Float32(uniform_weight) * Float32(512.0))
        factors = cutlass.Vector.from_elements((w, w), Float16)
    else:
        factors = weights.bitcast(Float16)

    def accumulate(pair, factor, total):
        # SASS: with three resident CTAs, the multi-row HMNMX2.NAN drain
        # spills four registers. HFMA2.RELU keeps the clamp in registers.
        if cfg.ctas_per_sm == 3 and cfg.tile_q > 1:
            one = cutlass.vector.full([2], 1.0, Float16)
            pos = cutlass.Vector(
                llvm.call_intrinsic(
                    zero.type, "llvm.nvvm.fma.rn.relu.f16x2", [pair, one, zero], [], []
                ),
                dtype=Float16,
            )
        else:
            # Keep the clamp off the signed weight's HFMA2 pipe.
            pos = cutlass.Vector(
                llvm.call_intrinsic(
                    zero.type, "llvm.nvvm.fmax.nan.f16x2", [pair, zero], [], []
                ),
                dtype=Float16,
            )
        return cutlass.Vector(
            llvm.call_intrinsic(
                zero.type, "llvm.fma.v2f16", [pos, factor, total], [], []
            ),
            dtype=Float16,
        )

    for first in range(0, cfg.cols_per_epi_wg, width):
        dots = prims.tcgen05_ld(
            prims.Tcgen05LdStShape.SHAPE_32X32B,
            prims.make_tmem_ptr(lanes + Int32(first), Float16),
            num=width // 2,
            pack=True,
        )
        for j in range(0, width, 4):
            n = first + j
            if n % cfg.num_heads == 0:
                even, odd = zero, zero
            if cfg.banked_raster and not cfg.uniform_query_weight:
                # NCU: two broadcasts per quartet avoid the spilled weight reloads.
                va = cute.arch.shuffle_sync(Float32(weights[0]), n // 4)
                vb = cute.arch.shuffle_sync(Float32(weights[1]), n // 4)
                pair = cutlass.Vector.from_elements((va, vb), Float32).bitcast(Float16)
                a, b = pair[0:2], pair[2:4]
            else:
                a = factors if cfg.uniform_query_weight else factors[n : n + 2]
                b = factors if cfg.uniform_query_weight else factors[n + 2 : n + 4]
            even = accumulate(dots[j : j + 2], a, even)
            odd = accumulate(dots[j + 2 : j + 4], b, odd)
            if (n + 4) % cfg.num_heads == 0:
                sums = even + odd
                score = Float32(Float16(sums[0] + sums[1])) * Float32(scale)
                emit(
                    n // cfg.num_heads,
                    score if defer_round else Float32(Float16(score)),
                )


def _drain_packed_scores(cfg, lanes, weight, values):
    # SASS: x32.PACK16BIT splits the slice around the first reductions.
    # Each 32-bit destination word can drain two accumulator columns.
    width = _packed_load_cols(cfg)
    zero = cutlass.vector.full([2], 0.0, Float16)
    w = Float16(abs_f32(Float32(weight)))
    sign = fp32_to_i32_bits(Float32(weight)) & Int32(-2147483648)
    factor = cutlass.Vector.from_elements((w, w), Float16)
    if cfg.paired_raster:
        sign = sign | Int32(Uint32(sign) >> 16)

    def weighted(pair):
        # With a positive weight the packed ReLU FMA avoids the HSETP2/SEL/PRMT
        # sequence seen in SASS for a vector maximum. K scales are checked units.
        return cutlass.Vector(
            llvm.call_intrinsic(
                zero.type, "llvm.nvvm.fma.rn.relu.f16x2", [pair, factor, zero], [], []
            ),
            dtype=Float16,
        )

    for first in range(0, cfg.cols_per_epi_wg, width):
        # SASS shows two columns per register; only the load count is halved.
        dots = prims.tcgen05_ld(
            prims.Tcgen05LdStShape.SHAPE_32X32B,
            prims.make_tmem_ptr(lanes + Int32(first), Float16),
            num=width // 2,
            pack=True,
        )
        if cfg.paired_raster:
            # Each half now follows one query through the same reduction tree.
            for j in range(0, width, 2 * cfg.num_heads):
                even = weighted(dots[j : j + 2]) + weighted(dots[j + 4 : j + 6])
                odd = weighted(dots[j + 2 : j + 4]) + weighted(dots[j + 6 : j + 8])
                bits = (even + odd).bitcast(Int32)[0]
                values[(first + j) // (2 * cfg.num_heads)] = i32_bits_to_fp32(
                    bits ^ sign
                )
        else:
            for j in range(0, width, cfg.num_heads):
                pair = weighted(dots[j : j + 2]) + weighted(dots[j + 2 : j + 4])
                values[(first + j) // cfg.num_heads] = i32_bits_to_fp32(
                    fp32_to_i32_bits(Float32(Float16(pair[0] + pair[1]))) ^ sign
                )


def _load_row_chunk(cfg, address, first):
    return prims.tcgen05_ld(
        prims.Tcgen05LdStShape.SHAPE_32X32B,
        prims.make_tmem_ptr(address, Float32),
        num=cfg.tmem_chunk_cols(first),
    )


def _load_qi_half(cfg, lanes, group, half):
    return prims.tcgen05_ld(
        _tmem_load_shape(cfg),
        prims.make_tmem_ptr(lanes + Int32((half * 16 << 16) + 32 * group), Float32),
        num=4,
    )


def _tmem_load_shape(cfg):
    if cfg.epi_ldtm_layout == "16x256b":
        return prims.Tcgen05LdStShape.SHAPE_16X256B
    return prims.Tcgen05LdStShape.SHAPE_32X32B


@cute.jit
def relu_kv_block_base(cfg: Constexpr, stage_info: StageInfo):
    """Compute the first stream block only for masks spanning KV iterations."""
    period = max(1, cfg.relu_alu_slot_period)
    if cutlass.const_expr(cfg.unroll_blocks_per_epi_wg % period):
        first_stage = Int32(stage_info.work_tile.tile_idx[1]) + stage_info.loop_offset
        return Uint32(first_stage) * cfg.blocks_per_unit // cfg.epi_wg_kv
    return None


@cute.jit
def _with_relu_slot(
    cfg: Constexpr, key_slot: Constexpr[int], block_base, drain: Constexpr
) -> None:
    """Choose a uniform reduction body for the block's activation mode."""
    period = max(1, cfg.relu_alu_slot_period)
    if cutlass.const_expr(block_base is None):
        drain(key_slot % period == 0)
    else:
        if (block_base + key_slot) % period == 0:
            drain(True)
        else:
            drain(False)


@cute.jit
def _drain_rows(
    cfg: Constexpr,
    lanes,
    scale,
    weights,
    emit: Constexpr,
    fragment=None,
    base: Constexpr[int] = 0,
    defer_emit: Constexpr[bool] = False,
    key_slot: Constexpr[int] = 0,
    relu_block_base=None,
    uniform_weight=None,
    defer_round: Constexpr[bool] = False,
):
    """Reduce query-major columns and hand each finished row to its output sink.

    The strict single-row path retains the W resource's exactly-halvable flag:
    fma(x + abs(x), w / 2, acc) has the same bits as fma(max.NaN(x, 0), w, acc)
    for these FP8 dot products. The uniform branch covers the complete drain.
    """
    if cutlass.const_expr(getattr(cfg, "rescale_q", False)):
        _drain_scaled_scores(
            cfg, lanes, weights, uniform_weight, scale, emit, defer_round
        )
        return
    if cutlass.const_expr(cfg.math_mode == "native_fp16"):
        values = cute.make_rmem_tensor(cfg.queries_per_epi_wg, Float32)
        _drain_packed_scores(cfg, lanes, uniform_weight, values)
        for i in cutlass.range_constexpr(cfg.queries_per_epi_wg):
            emit(i, values[i])
        return
    if cutlass.const_expr(
        cfg.epi_wg_q > 1
        and not cfg.has_store_wg
        and cfg.queries_per_epi_wg == 1
        and cfg.math_mode == "relu_strict"
        and not cfg.uniform_query_weight
    ):
        if cutlass.const_expr(cfg.global_pooled or defer_emit):
            score = Float32(0.0)
            if weights[cfg.cols_per_epi_wg] != Float32(0.0):
                score = _drain_row_chunks(
                    cfg, lanes, scale, weights, None, True, fragment, base
                )
            else:
                score = _drain_row_chunks(
                    cfg, lanes, scale, weights, None, False, fragment, base
                )
            emit(0, score)
        else:
            if weights[cfg.cols_per_epi_wg] != Float32(0.0):
                _drain_row_chunks(
                    cfg, lanes, scale, weights, emit, True, fragment, base
                )
            else:
                _drain_row_chunks(
                    cfg, lanes, scale, weights, emit, False, fragment, base
                )
    else:
        sink = emit
        if cutlass.const_expr(relu_block_base is not None):
            scores = cute.make_rmem_tensor(cfg.queries_per_epi_wg, Float32)

            def collect(query, score):
                scores[query] = score

            sink = collect

        def reduce_slot(alu_slot):
            _drain_row_chunks(
                cfg,
                lanes,
                scale,
                weights,
                sink,
                False,
                fragment,
                base,
                alu_slot,
                uniform_weight=uniform_weight,
            )

        _with_relu_slot(cfg, key_slot, relu_block_base, reduce_slot)
        if cutlass.const_expr(relu_block_base is not None):
            for query in cutlass.range_constexpr(cfg.queries_per_epi_wg):
                emit(query, scores[query])


def _drain_row_chunks(
    cfg,
    lanes,
    scale,
    weights,
    emit,
    doubled,
    fragment=None,
    base=0,
    alu_slot=True,
    uniform_weight=None,
):
    """Drain fixed-width TMEM chunks; register dependencies order their uses.

    With scale=None the caller applies both the uniform weight and key scale.
    Four partial sums survive chunk boundaries, retaining ascending head order.
    SASS overlaps the prefetched load with completed-row stores in chunk mode;
    stage mode defers completion until the accumulator stage's final fence.
    """
    columns = cfg.cols_per_epi_wg
    if cutlass.const_expr(scale is not None and cfg.uniform_query_weight):
        # Match the balanced drain: one FMUL per key in SASS, then one per sum.
        scale = Float32(scale) * _uniform_weight_scale(cfg, uniform_weight)
    if cutlass.const_expr(fragment is not None):
        width = columns
        next_acc = fragment
    else:
        width = cfg.tmem_ld_width
        next_acc = _load_row_chunk(cfg, lanes, 0)
        if cutlass.const_expr(cfg.tmem_ld_wait == "chunk"):
            prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
    sums = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    score = Float32(0.0)
    for first in range(0, columns, width):
        acc = next_acc
        if cutlass.const_expr(first + width < columns):
            next_acc = _load_row_chunk(cfg, lanes + Int32(first + width), first + width)
        for j in range(0, min(width, columns - first), 4):
            n = first + j
            if cutlass.const_expr(n % cfg.num_heads == 0):
                sums = (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
            offset = base + j if cutlass.const_expr(fragment is not None) else j
            sums = _accumulate_heads(
                cfg, acc, offset, weights, n, sums, doubled, alu_slot=alu_slot
            )
            if cutlass.const_expr((n + 4) % cfg.num_heads == 0):
                s0, s1, s2, s3 = sums
                x, y = cute.arch.add_packed_f32x2((s0, s1), (s2, s3))
                score = Float32(x + y)
                if cutlass.const_expr(scale is not None):
                    if cutlass.const_expr(
                        not cfg.uniform_query_weight and uniform_weight is not None
                    ):
                        # The checked unit tensor still corrects the sum, not the scale.
                        score *= _uniform_weight_scale(cfg, uniform_weight)
                    score *= Float32(scale)
                if cutlass.const_expr(emit is not None):
                    emit(n // cfg.num_heads, score)
        if cutlass.const_expr(cfg.tmem_ld_wait == "chunk" and first + width < columns):
            prims.tcgen05_wait(kind=prims.Tcgen05Wait.LOAD)
    if cutlass.const_expr(emit is None):
        return score


def _reduce_rows_qi(
    cfg,
    lanes,
    scales,
    weights,
    plane,
    row,
    row_stride=None,
    fragment=None,
    base=0,
    alu_slot=True,
    uniform_weight=None,
) -> None:
    """Drain the query-interleaved accumulator (``cfg.epi_qi``).

    A group holds 32 / num_heads queries. Each lane's eight columns contain
    whole queries, so head reduction needs no shuffles. The two loads give
    four KV rows, ``row + 8k``; all queries owned by a lane share their scales.
    Four independent head chains retain ascending head order. The next
    group's loads overlap this group's math; an eager ``fragment`` already
    holds every group's two loads from ``base``. Traced inline.
    """
    row_stride = cfg.mma_m if row_stride is None else row_stride
    num_heads = cfg.num_heads
    rows_per_group = 32 // num_heads
    queries_per_lane = 8 // num_heads
    head_pairs = num_heads // 2
    groups = cfg.queries_per_epi_wg // rows_per_group
    if cutlass.const_expr(cfg.uniform_query_weight):
        weight = _uniform_weight_scale(cfg, uniform_weight)
        scales = tuple(Float32(scales[k]) * weight for k in range(4))

    def load(g):
        if cutlass.const_expr(fragment is not None):
            first = base + 32 * g
            return (
                tuple(fragment[first + i] for i in range(16)),
                tuple(fragment[first + 16 + i] for i in range(16)),
            )
        return _load_qi_half(cfg, lanes, g, 0), _load_qi_half(cfg, lanes, g, 1)

    zero = (Float32(0.0), Float32(0.0))
    nxt = load(0)
    for g in range(groups):
        top, bottom = nxt
        if cutlass.const_expr(g + 1 < groups):
            nxt = load(g + 1)
        for half, frag in enumerate((top, bottom)):
            for u in range(queries_per_lane):
                chains = [zero, zero, zero, zero]
                for c in range(head_pairs):
                    # The packed values here are two keys for the same head.
                    # Give both heads in the query pair the same activation.
                    fast = cfg.math_mode == "relu_fast"
                    alu = alu_slot and relu_alu_head(cfg, 2 * c)
                    column = 4 * (u * head_pairs + c)
                    for e in range(2):
                        h = 2 * c + e
                        v0 = Float32(frag[column + e])
                        v1 = Float32(frag[column + 2 + e])
                        if cutlass.const_expr(cfg.uniform_query_weight):
                            pair = _uniform_relu_pair(v0, v1, fast, alu)
                            if cutlass.const_expr(h < 4):
                                chains[h] = pair
                            else:
                                chains[h % 4] = cute.arch.add_packed_f32x2(
                                    pair, chains[h % 4]
                                )
                        else:
                            a0, a1 = _relu_pair(v0, v1, fast and not alu)
                            index = (g * queries_per_lane + u) * num_heads + h
                            w = weights[relu_alu_weight_index(cfg, index, alu_slot)]
                            chains[h % 4] = _fma_f32x2((a0, a1), (w, w), chains[h % 4])
                sum_x = cute.arch.add_packed_f32x2(chains[0], chains[2])
                sum_y = cute.arch.add_packed_f32x2(chains[1], chains[3])
                total = cute.arch.add_packed_f32x2(sum_x, sum_y)
                for r in range(2):
                    k = 2 * half + r
                    score = selective_score_f32(Float32(total[r]) * Float32(scales[k]))
                    plane[
                        row + Int32((rows_per_group * g + 4 * u) * row_stride + 8 * k)
                    ] = score


def _reduce_rows(
    cfg,
    lanes,
    scale,
    weights,
    plane,
    row,
    row_stride=None,
    fragment=None,
    base=0,
    key_slot=0,
    relu_block_base=None,
    uniform_weight=None,
) -> None:
    """Score this thread's KV row against each query row of the tile.

    Row ``t``'s score is stored to ``plane[t * row_stride + row]``.

    Per query row: two packed FP32 sums over head groups of four in ascending
    head order, one packed add, one add, the KV scale and the NaN-as-``-inf``
    rank map -- the hand-scheduled kernels' exact order. Each row is handed to
    the plane as soon as its last head is reduced, so finished rows hold no
    registers. Traced inline from the calling work method.
    """
    row_stride = cfg.mma_m if row_stride is None else row_stride
    if cutlass.const_expr(cfg.epi_qi):

        def reduce_slot(alu_slot):
            _reduce_rows_qi(
                cfg,
                lanes,
                scale,
                weights,
                plane,
                row,
                row_stride,
                fragment,
                base,
                alu_slot,
                uniform_weight=uniform_weight,
            )

        _with_relu_slot(cfg, key_slot, relu_block_base, reduce_slot)
        return

    def emit(query, score):
        plane[query * row_stride + row] = selective_score_f32(score)

    _drain_rows(
        cfg,
        lanes,
        scale,
        weights,
        emit,
        fragment,
        base,
        key_slot=key_slot,
        relu_block_base=relu_block_base,
        uniform_weight=uniform_weight,
    )
