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

"""Shared score planes for warp-local transpose and math-to-store handoff."""

from dataclasses import dataclass
from typing import Any, Optional

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Float16, Float32, Int32, Int64, Uint16, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import arith, llvm, vector
from cutlass._mlir.dialects._nvvm_enum_gen import SharedSpace
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from cutlass.cute.nvgpu import warp as nvwarp
from cutlass.cutlass_dsl import Constexpr, dsl_user_op
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import WorkAttr
from cutlass.experimental.task_scheduling.memory import SmemAllocation, SmemAllocator
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    StageInfo,
    TaskLocalVariable,
    consumer_work,
    producer_work,
)

from .attn_score_config import AttnScoreConfig, TacticRejected
from .attn_score_utils import (
    _epi_wg_q,
    _lds_v4_f32,
    _qi_row,
    _smem_stage,
    _warp_ballot_rank,
)
from .tmem_acc_resources import _reduce_rows, relu_kv_block_base


@dsl_user_op
def _f16x2_oge(a, b, *, loc=None, ip=None):
    v2f16 = ir.VectorType.get([2], Float16.mlir_type)
    va = llvm.bitcast(v2f16, Uint32(a).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    vb = llvm.bitcast(v2f16, Uint32(b).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    cmp = arith.cmpf(arith.CmpFPredicate.OGE, va, vb, loc=loc, ip=ip)
    return (
        cutlass.Boolean(vector.extract(cmp, [], [0], loc=loc, ip=ip)),
        cutlass.Boolean(vector.extract(cmp, [], [1], loc=loc, ip=ip)),
    )


@dataclass(kw_only=True)
class SmemScoreTransposeResource(MemoryResource):
    """Warp-private tiles of FP32 scores or packed FP16 score pairs.

    The same warp writes and reads each tile, so two warp syncs suffice
    for visibility and reuse. No stage ring or cross-warp handoff is needed.
    """

    # One 32-key stripe per warp, after head reduction.
    _alloc: Constexpr[SmemAllocation] = None
    # Owner of the aligned warp-private storage.
    _allocator: Constexpr[SmemAllocator] = None
    # Each 32-bit word holds two FP16 scores for the same key.
    packed: Constexpr[bool] = False
    # Rows of 32-bit words in each stripe.
    rows: Constexpr[int] = 0
    # Number of consecutive math warps assigned to this stream.
    warps: Constexpr[int] = 0

    def __init__(self, cfg: AttnScoreConfig, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.packed = cfg.paired_raster
        self.rows = cfg.raster_words
        self.warps = cfg.num_epi_wg * WARPS_PER_WARPGROUP // cfg.epi_stream_q
        self._alloc = SmemAllocation(
            self.name,
            dtype=Float32,
            count=cfg.transpose_floats // cfg.epi_stream_q,
            alignment=128,
        )

    def get_smem_requirements(self) -> list:
        return [self._alloc]

    def bind(self, allocator: SmemAllocator) -> None:
        self._allocator = allocator
        allocator.add_resource(self)

    @cute.jit
    def _tile(self):
        storage = self._allocator.get(self._alloc)
        return cute.make_tensor(
            cute.make_ptr(
                Float32,
                storage.data_ptr(),
                cutlass.AddressSpace.smem,
                assumed_align=128,
            ),
            cute.make_layout((4, 8, self.rows, self.warps)),
        )

    @producer_work
    @cute.jit
    def transpose(self, stage_info: StageInfo, *, scores):
        tile = self._tile()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx() % self.warps
        rows = self.rows
        # Word (q, k) lives at 32*q + (k ^ (4*(q % 8))). Each 128-byte
        # row permutes aligned float4 groups and preserves their key order.
        # Lane 8*m+r supplies the STSM address for row j+m, keys 4*r..4*r+3.
        matrix = lane >> Int32(3)
        atom = cute.make_copy_atom(nvwarp.StMatrix8x8x16bOp(False, 4), Uint16)
        for j in cutlass.range_constexpr(0, rows, 4):
            src = cute.make_rmem_tensor((4,), Float32)
            for m in cutlass.range_constexpr(4):
                src[m] = Float32(scores[j + m])
            row = matrix + j
            dst = tile[None, (lane ^ row) & 7, row, warp]
            cute.copy(
                atom, cute.recast_tensor(src, Uint16), cute.recast_tensor(dst, Uint16)
            )
        cute.arch.sync_warp()

    @cute.jit
    def load_quad(self, stage_info, group, row):
        warp = cute.arch.warp_idx() % self.warps
        tile = self._tile()
        return prims.load_ext(
            tile[None, group, row, warp].iterator, dtype=Float32, count=4
        )

    @cute.jit
    def load_packed_mask(self, stage_info, threshold):
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx() % self.warps
        tile = self._tile()
        # Round threshold up to the smallest half c >= threshold so ordered
        # half compare (h >= c) matches Float32(h) >= threshold for all signs,
        # signed zeros, infinities, and NaNs.
        rounded = Float16(threshold)
        thr = Uint32(rounded.bitcast(Uint16))
        if Float32(rounded) < threshold:
            if thr >= Uint32(0x8000):
                thr = thr - Uint32(1)
            else:
                thr = thr + Uint32(1)
        peer = cute.arch.shuffle_sync_bfly(thr, 16)
        both = thr | (peer << 16)
        if lane >= 16:
            both = peer | (thr << 16)
        words = cute.recast_tensor(tile, Uint32)
        group = (lane & 7) ^ ((lane >> 4) * 4)
        lo = Uint32(0)
        hi = Uint32(0)
        for j in cutlass.range_constexpr(0, 16, 4):
            quad = prims.load_ext(
                words[None, group ^ (j // 4), lane & 15, warp].iterator,
                dtype=Uint32,
                count=4,
            )
            for r in cutlass.range_constexpr(4):
                p0, p1 = _f16x2_oge(Uint32(quad[r]), both)
                if p0:
                    lo = lo | Uint32(1 << (j + r))
                if p1:
                    hi = hi | Uint32(1 << (16 + j + r))
        bits = lo | hi
        # Each half-warp reads sixteen keys for both rows; restore one row per lane.
        other = cute.arch.shuffle_sync_bfly(bits, 16)
        mask = (bits & Uint32(0xFFFF)) | (other << 16)
        if lane >= 16:
            mask = (bits & Uint32(0xFFFF0000)) | (other >> 16)
        return mask

    @cute.jit
    def load_score(self, stage_info, group, row, k):
        # The XOR swizzle leaves the two low key bits intact.
        words = cute.make_tensor(
            self._tile().iterator,
            cute.make_layout((WARP_SIZE, self.rows, self.warps)),
        )
        warp = cute.arch.warp_idx() % self.warps
        if cutlass.const_expr(self.packed):
            halves = cute.recast_tensor(words, Float16)
            return Float32(halves[2 * ((group * 4) ^ k) + (row >> 4), row & 15, warp])
        return words[(group * 4) ^ k, row, warp]

    @consumer_work
    @cute.jit
    def finish_reads(self, stage_info: StageInfo):
        # Wait for lanes with longer candidate lists before overwriting the tile.
        cute.arch.sync_warp()


@dataclass(kw_only=True)
class SmemOutResource(MemoryResource):
    """Reduced FP32 score stages handed from math to store."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Shared-memory allocation backing the score stage ring.
    _alloc: Constexpr[Optional[SmemAllocation]] = None
    # Compile-time scorer topology.
    cfg: Constexpr[AttnScoreConfig] = None
    # Task-local score plane for the even KV block.
    even: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # Task-local score plane for the odd KV block.
    odd: Constexpr[TaskLocalVariable] = TaskLocalVariable.uninitialized()
    # The scalar bypasses the W ring and scales the reduced sum.
    uniform_weight: Any = None

    def __init__(
        self, cfg: AttnScoreConfig, uniform_weight: Any = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.uniform_weight = uniform_weight
        self.cfg = cfg
        self._alloc = SmemAllocation(
            f"{self.name}_data",
            size_bytes=cfg.score_stage_floats * 4 * self.pipeline_config.num_stages,
            alignment=128,
        )
        n = 4
        self.even = TaskLocalVariable(
            dtype=Float32,
            default_factory=lambda: cutlass.vector.full([n], 0.0, Float32),
        )
        self.odd = TaskLocalVariable(
            dtype=Float32,
            default_factory=lambda: cutlass.vector.full([n], 0.0, Float32),
        )

    def get_smem_requirements(self) -> list:
        return [self._alloc]

    @cute.jit
    def _plane(self, stage_info: StageInfo):
        return _smem_stage(
            stage_info, self._alloc, self.cfg.score_stage_floats * 4, Float32
        )

    @producer_work
    @cute.jit
    def reduce_store(
        self,
        stage_info: StageInfo,
        *,
        acc_lanes: Int32,
        scale: Float32,
        weights,
        block: Constexpr[int] = 0,
    ) -> None:
        self._store_block(stage_info, acc_lanes, scale, weights, block, None, 0)

    @producer_work
    @cute.jit
    def reduce_store_fragment(
        self,
        stage_info: StageInfo,
        *,
        fragment,
        scales,
        weights,
        block: Constexpr[int] = 0,
        local: Constexpr[int] = 0,
    ) -> None:
        """Eager drain: plane block ``block`` from block ``local`` of the stage
        fragment. ``scales`` is the load ring's block scale, or the stage's
        MMA-owned scale vector."""
        cfg = self.cfg
        scale = scales
        if cutlass.const_expr(not cfg.uses_separate_scale_pipeline):
            per_block = cfg.eager_scales_per_block
            if cutlass.const_expr(per_block == 1):
                scale = scales[local]
            else:
                scale = cutlass.Vector.from_elements(
                    tuple(scales[local * per_block + k] for k in range(per_block)),
                    Float32,
                )
        self._store_block(
            stage_info,
            Int32(0),
            scale,
            weights,
            block,
            fragment,
            local * cfg.eager_block_values,
        )

    @cute.jit
    def _store_block(
        self,
        stage_info: StageInfo,
        acc_lanes,
        scale,
        weights,
        block: Constexpr[int],
        fragment,
        base: Constexpr[int],
    ) -> None:
        plane = self._plane(stage_info)
        stride = self.cfg.score_stage_floats // self.cfg.tile_q
        m = (cute.arch.warp_idx() % 4) * WARP_SIZE + cute.arch.lane_idx()
        if cutlass.const_expr(self.cfg.epi_qi):
            m = (cute.arch.lane_idx() % Int32(4)) * Int32(stride) + _qi_row()
        if cutlass.const_expr(self.cfg.epi_wg_q > 1):
            m += _epi_wg_q(self.cfg) * Int32(self.cfg.queries_per_epi_wg * stride)
        m += Int32(block * self.cfg.mma_m)
        _reduce_rows(
            self.cfg,
            acc_lanes,
            scale,
            weights,
            plane,
            m,
            stride,
            fragment=fragment,
            base=base,
            key_slot=block,
            relu_block_base=relu_kv_block_base(self.cfg, stage_info),
            uniform_weight=self.uniform_weight,
        )
        # PipelineAsync orders these generic stores before the store warps' LDS.

    @cute.jit
    def _read(
        self, stage_info: StageInfo, group: Constexpr[int], block: Constexpr[int] = 0
    ):
        stage_bytes = self.cfg.score_stage_floats * 4
        plane_addr = Int32(
            (stage_info.context.smem_base.data_ptr() + self._alloc.offset).toint()
        ) + stage_info.stage_idx * Int32(stage_bytes)
        store_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx() % 4)
        kv_base = cute.arch.lane_idx() * 4
        row = cutlass.min(
            store_warp + group * self.cfg.num_store_warps, Int32(self.cfg.tile_q - 1)
        )
        values = _lds_v4_f32(
            plane_addr
            + (
                row * Int32(self.cfg.score_stage_floats // self.cfg.tile_q)
                + block * self.cfg.mma_m
                + kv_base
            )
            * Int32(4),
            acquire=True,
        )
        return cutlass.Vector.from_elements(tuple(values), Float32)

    @consumer_work(returns=(even,))
    @cute.jit
    def read_even(
        self, stage_info: StageInfo, *, group: Constexpr[int], block: Constexpr[int] = 0
    ):
        return self._read(stage_info, group, block)

    @consumer_work(returns=(odd,))
    @cute.jit
    def read_odd(
        self, stage_info: StageInfo, *, group: Constexpr[int], block: Constexpr[int] = 0
    ):
        return self._read(stage_info, group, block)

    @consumer_work(returns=(even,))
    @cute.jit
    def read_chunk(
        self, stage_info: StageInfo, *, group: Constexpr[int], chunk: Constexpr[int]
    ):
        cfg = self.cfg
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx() % cfg.num_store_warps)
        row = min(
            warp // cfg.resolved_store_warps_kv + group * cfg.resolved_store_warps_q,
            Int32(cfg.tile_q - 1),
        )
        block = cfg.store_chunk_block(warp, chunk)
        base = Int32(
            (stage_info.context.smem_base.data_ptr() + self._alloc.offset).toint()
        )
        base += stage_info.stage_idx * Int32(cfg.score_stage_floats * 4)
        result = cutlass.vector.full([4], 0.0, Float32)
        owns_block = cutlass.Boolean(True)
        if cutlass.const_expr(
            cfg.store_query_group_has_padding(group)
            or cfg.blocks_per_unroll % cfg.resolved_store_warps_kv
        ):
            owns_block = cfg.store_owns_block(warp, block, group)
        if owns_block:
            values = _lds_v4_f32(
                base
                + (
                    row * cfg.stage_unroll * cfg.tile_kv
                    + block * cfg.mma_m
                    + cute.arch.lane_idx() * 4
                )
                * 4,
                acquire=True,
            )
            result = cutlass.Vector.from_elements(tuple(values), Float32)
        return result

    @consumer_work(returns=(even,))
    @cute.jit
    def read_stream(
        self,
        stage_info: StageInfo,
        *,
        group: Constexpr[int],
        stream: Constexpr[int],
        block: Constexpr[int] = 0,
    ) -> cutlass.Vector:
        cfg = self.cfg
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx() % cfg.num_store_warps)
        row = warp // cfg.resolved_store_warps_kv + group * cfg.resolved_store_warps_q
        active = row < cfg.tile_q
        if cutlass.const_expr(cfg.resolved_store_warps_kv > 1):
            active = active & (warp % cfg.resolved_store_warps_kv == stream)
        base = Int32(
            (stage_info.context.smem_base.data_ptr() + self._alloc.offset).toint()
        ) + stage_info.stage_idx * Int32(cfg.score_stage_floats * 4)
        result = cutlass.vector.full([4], 0.0, Float32)
        if active:
            values = _lds_v4_f32(
                base
                + (
                    row * (cfg.score_stage_floats // cfg.tile_q)
                    + block * cfg.mma_m
                    + cute.arch.lane_idx() * 4
                )
                * 4,
                acquire=True,
            )
            result = cutlass.Vector.from_elements(tuple(values), Float32)
        return result


class ThrowawayOutLayout:
    """Packed index/FP32 records; bulk transfers align the enclosing array."""

    alignment_bytes = 128 // 8
    word_bytes = Int32.width // 8
    payload_bytes = 2 * word_bytes
    record_bytes = payload_bytes
    record_words = record_bytes // word_bytes
    coalesced_store_max_records = 64
    coalesced_store_max_steps = 4

    @staticmethod
    def bounded_flush(buffer_capacity, warps_per_row, row_groups):
        """A bounded copy with an append rendezvous before offset-scratch reuse."""
        return (
            row_groups == 1
            and buffer_capacity
            <= ThrowawayOutLayout.coalesced_store_max_steps * warps_per_row * WARP_SIZE
        )


@cute.jit
def copy_candidate_records(source, destination, offset, count, issuer):
    """Copy an exact dense prefix, with aligned bulk middle and 8-byte edges.

    Each source buffer owns an extra 16 bytes. For an odd destination offset,
    shift its records backwards by one slot before issuing the aligned middle.
    Warp-wide loads precede stores so the overlapping shift preserves records.
    """
    lane = cute.arch.lane_idx()
    head = min(count, offset & Int32(1))
    middle = ((count - head) // 2) * 2
    shift = Int32(0)
    if (head != 0) & (middle > 0):
        shift = Int32(1)
        for block in cutlass.range(0, (count + 31) // 32):
            index = count - 1 - block * 32 - lane
            value = cutlass.Int64(0)
            if index >= 0:
                value = (cute.recast_ptr(source, dtype=cutlass.Int64) + index).load()
            cute.arch.sync_warp()
            if index >= 0:
                (cute.recast_ptr(source, dtype=cutlass.Int64) + index + 1).store(value)
            cute.arch.sync_warp()
    # Every generic SMEM store is visible before the elected async issuer.
    prims.fence_proxy(kind=prims.Proxy.ASYNC_SHARED, space=SharedSpace.shared_cta)
    cute.arch.sync_warp()
    if issuer:
        records = cute.recast_ptr(source, dtype=cutlass.Int64)
        if head != 0:
            (destination + offset).store((records + shift).load())
        if middle > 0:
            prims.cp_async_bulk_global_shared_cta(
                (destination + offset + head).align(16),
                (source + (shift + head) * ThrowawayOutLayout.record_words).align(16),
                middle * ThrowawayOutLayout.record_bytes,
            )
            prims.cp_async_bulk_commit_group()
        if count - head - middle != 0:
            (destination + offset + head + middle).store(
                (records + shift + head + middle).load()
            )
    return middle > 0


@dataclass(kw_only=True)
class SmemThrowawayOutResource(MemoryResource):
    """Candidate-record stages handed from epilogues to a separate publication task.

    SmemOutResource instead hands reduced FP32 score stages from math to the
    store warpgroup.

    Math warps commit each KV block, including zero-hit blocks. The store warp
    compacts these handoffs into its own row buffers and flushes only at capacity
    or row end. Three buffers allow an active fill, a deferred reservation, and
    an older async copy to coexist without reusing a source before its read ends.
    """

    _alloc: Constexpr[Any] = None
    _buffer_alloc: Constexpr[Any] = None
    buffer_bytes: Constexpr[int] = 0
    buffer_capacity: Constexpr[int] = 0
    buffer_slots: Constexpr[int] = 3
    capacity: Any = None
    cfg: Constexpr[Any] = None
    context_lens: Any = None
    index_counts: Any = None
    header_bytes: Constexpr[int] = 32
    payload_bytes: Constexpr[int] = 0
    policy_values: Any = None
    publish_warp: Constexpr[int] = 0
    records_per_writer: Constexpr[int] = 0
    row_bytes: Constexpr[int] = 0
    row_info: Any = None
    row_threshold: Any = None
    store_state: Any = None
    store_rows: Any = None
    store_issuer: Any = None
    stage_bytes: Constexpr[int] = 0
    tile_meta: Any = None
    uniform_weight: Any = None
    values: Any = None
    writers: Constexpr[int] = 0

    def __init__(
        self,
        cfg,
        publish_warp,
        capacity,
        context_lens,
        index_counts,
        policy_values,
        tile_meta,
        values,
        uniform_weight=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.uniform_weight = uniform_weight
        self.cfg = cfg
        self.publish_warp = publish_warp
        self.capacity = capacity
        self.context_lens = context_lens
        self.index_counts = index_counts
        self.policy_values = policy_values
        self.tile_meta = tile_meta
        self.values = values
        self.writers = 1 if cfg.has_store_wg else WARPS_PER_WARPGROUP
        self.records_per_writer = (
            cfg.kv_pair_tokens if cfg.has_store_wg else cfg.mma_m // self.writers
        )
        self.row_bytes = (
            self.writers * self.records_per_writer * ThrowawayOutLayout.record_bytes
        )
        self.buffer_bytes = max(cfg.publish_buffer_bytes, self.row_bytes)
        self.buffer_capacity = self.buffer_bytes // ThrowawayOutLayout.record_bytes
        self.buffer_slots = 3
        self.payload_bytes = cfg.tile_q * self.row_bytes
        # One row index and four independent int32 sizes, padded to 16 bytes.
        self.header_bytes = 32
        self.stage_bytes = self.payload_bytes + cfg.tile_q * self.header_bytes
        self._alloc = SmemAllocation(
            f"{self.name}_records_and_sizes",
            dtype=Int32,
            count=self.stage_bytes * self.pipeline_config.num_stages // 4,
            alignment=16,
        )

        self._buffer_alloc = SmemAllocation(
            f"{self.name}_row_buffers",
            dtype=Int32,
            count=cfg.tile_q * self.buffer_slots * (self.buffer_bytes + 16) // 4,
            alignment=16,
        )
        groups = cfg.num_q_groups if cfg.has_store_wg else cfg.queries_per_epi_wg
        rmem = cutlass.AddressSpace.rmem
        self.row_info = cutlass.Array(Int32, 4 * groups, space=rmem)
        self.row_threshold = cutlass.Array(Float32, groups, space=rmem)
        self.store_state = cutlass.Array(Int32, 5 * cfg.queries_per_epi_wg, space=rmem)
        self.store_rows = cutlass.Array(Int32, cfg.queries_per_epi_wg, space=rmem)
        self.store_issuer = cutlass.Array(cutlass.Boolean, 1, space=rmem)

    def get_smem_requirements(self):
        return [self._alloc, self._buffer_alloc]

    @cute.jit
    def _stage(self, stage_info: StageInfo):
        address = (stage_info.context.smem_base.data_ptr() + self._alloc.offset).toint()
        return cute.make_ptr(
            Int32,
            address + stage_info.stage_idx * self.stage_bytes,
            cutlass.AddressSpace.smem,
            assumed_align=16,
        )

    @cute.jit
    def _row(self, stage_info, local_row):
        from .attn_score_math import i32_bits_to_fp32

        cfg = self.cfg
        q = Int32(stage_info.work_tile.tile_idx[0])
        if cutlass.const_expr(
            cfg.contiguous_kv and cute.rank(self.tile_meta.shape) == 1
        ):
            row = q * cfg.tile_q + local_row
            active = row < self.tile_meta.shape[0]
            start, end = Int32(0), Int32(0)
            if active:
                start, end = Int32(self.tile_meta[row]), Int32(self.context_lens[row])
        else:
            row = Int32(self.tile_meta[q, 0]) + local_row
            active = local_row < Int32(self.tile_meta[q, 2])
            start = Int32(self.tile_meta[q, 4 + local_row])
            end = Int32(self.tile_meta[q, 4 + cfg.tile_q + local_row])
        threshold = cutlass.Float32(float("inf"))
        if active:
            if cutlass.const_expr(cfg.banked_candidates):
                threshold = cutlass.Float32(self.policy_values[row])
            else:
                threshold = i32_bits_to_fp32(self.policy_values[row])
        return row, active, start, end, threshold

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def begin_producer_tile(self, stage_info: StageInfo):
        from .attn_score_utils import _epi_wg_q

        cfg = self.cfg
        groups = cfg.num_q_groups if cfg.has_store_wg else cfg.queries_per_epi_wg
        for group in cutlass.range_constexpr(groups):
            if cutlass.const_expr(cfg.has_store_wg):
                local_row = (
                    cute.arch.make_warp_uniform(
                        cute.arch.warp_idx() % WARPS_PER_WARPGROUP
                    )
                    + group * cfg.num_store_warps
                )
            else:
                local_row = _epi_wg_q(cfg) * cfg.queries_per_epi_wg + group
            row, active, start, end = (
                Int32(-1),
                cutlass.Boolean(False),
                Int32(0),
                Int32(0),
            )
            threshold = Float32(float("inf"))
            if local_row < cfg.tile_q:
                row, active, start, end, threshold = self._row(stage_info, local_row)
            self.row_info[4 * group] = row
            self.row_info[4 * group + 1] = Int32(active)
            self.row_info[4 * group + 2] = start
            self.row_info[4 * group + 3] = end
            self.row_threshold[group] = threshold

    @cute.jit
    def _cached_row(self, group: Constexpr[int]):
        return (
            self.row_info[4 * group],
            self.row_info[4 * group + 1] != 0,
            self.row_info[4 * group + 2],
            self.row_info[4 * group + 3],
            self.row_threshold[group],
        )

    @staticmethod
    def _record_atom():
        return cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=64
        )

    @cute.jit
    def _append(self, base, local_row, writer, cursor, hit, index, score):
        from .attn_score_math import fp32_to_i32_bits

        mask = cute.arch.vote_ballot_sync(hit)
        result = cursor
        if cutlass.const_expr(not self.cfg.skip_popc) or mask != 0:
            if cutlass.const_expr(self.cfg.skip_popc):
                rank, count = _warp_ballot_rank(mask)
            else:
                rank = cute.arch.popc(mask & cute.arch.lanemask_lt())
            if hit:
                record = writer * self.records_per_writer + cursor + Int32(rank)
                pointer = (
                    base
                    + local_row * (self.row_bytes // 4)
                    + record * ThrowawayOutLayout.record_words
                )
                record = cute.make_rmem_tensor(
                    (ThrowawayOutLayout.record_words,), Int32
                )
                record[0] = index
                record[1] = fp32_to_i32_bits(score)
                destination = cute.make_tensor(
                    pointer.align(8),
                    cute.make_layout((ThrowawayOutLayout.record_words,)),
                )
                cute.copy(self._record_atom(), record, destination)
            if cutlass.const_expr(self.cfg.skip_popc):
                result = cursor + count
            else:
                result = cursor + Int32(cute.arch.popc(mask))
        return result

    @cute.jit
    def _size(self, base, local_row, writer, row, active, size):
        header = base + self.payload_bytes // 4 + local_row * (self.header_bytes // 4)
        if cute.arch.lane_idx() == 0:
            if writer == 0:
                header.store(row if active else Int32(-1))
            (header + 1 + writer).store(size)

    @producer_work
    @cute.jit
    def reduce_store(
        self,
        stage_info: StageInfo,
        *,
        acc_lanes,
        scale,
        weights,
        sub: Constexpr[int] = 0,
    ):
        self._reduce_block(stage_info, acc_lanes, scale, weights, sub, None, 0)

    @producer_work
    @cute.jit
    def reduce_store_fragment(
        self,
        stage_info: StageInfo,
        *,
        fragment,
        scales,
        weights,
        sub: Constexpr[int] = 0,
        local: Constexpr[int] = 0,
    ):
        """Eager drain: block ``sub`` from block ``local`` of the stage fragment.
        ``scales`` is the load ring's block scale, or the stage's MMA-owned
        scale vector."""
        scale = scales
        if cutlass.const_expr(not self.cfg.uses_separate_scale_pipeline):
            scale = scales[local]
        self._reduce_block(
            stage_info,
            Int32(0),
            scale,
            weights,
            sub,
            fragment,
            local * self.cfg.eager_block_values,
        )

    @cute.jit
    def _reduce_block(
        self,
        stage_info: StageInfo,
        acc_lanes,
        scale,
        weights,
        sub: Constexpr[int],
        fragment,
        base: Constexpr[int],
    ):
        from .attn_score_math import selective_score_f32
        from .attn_score_utils import _epi_wg_q
        from .tmem_acc_resources import _drain_rows

        cfg = self.cfg
        stage = self._stage(stage_info)
        writer = cute.arch.make_warp_uniform(cute.arch.warp_idx() % WARPS_PER_WARPGROUP)
        kv = (
            (
                cfg.blocks_per_unit
                * (Int32(stage_info.work_tile.tile_idx[1]) + stage_info.loop_offset)
                + sub
            )
            * cfg.mma_m
            + writer * 32
            + cute.arch.lane_idx()
        )

        def emit(query, score):
            local_row = _epi_wg_q(cfg) * cfg.queries_per_epi_wg + query
            row, active, start, end, threshold = self._cached_row(query)
            if cutlass.const_expr(not cfg.banked_candidates):
                score = selective_score_f32(score)
            hit = active & (kv >= start) & (kv < end) & (score >= threshold)
            size = self._append(stage, local_row, writer, Int32(0), hit, kv, score)
            self._size(stage, local_row, writer, row, active, size)

        _drain_rows(
            cfg,
            acc_lanes,
            scale,
            weights,
            emit,
            fragment,
            base,
            key_slot=sub // cfg.epi_wg_kv,
            relu_block_base=relu_kv_block_base(cfg, stage_info),
            uniform_weight=self.uniform_weight,
        )
        prims.fence_proxy(kind=prims.Proxy.ASYNC_SHARED, space=SharedSpace.shared_cta)

    @producer_work
    @cute.jit
    def pack_group(
        self,
        stage_info: StageInfo,
        *,
        group: Constexpr[int],
        even,
        odd,
        block: Constexpr[int] = 0,
    ):
        cfg = self.cfg
        local_row = (
            cute.arch.make_warp_uniform(cute.arch.warp_idx() % WARPS_PER_WARPGROUP)
            + group * cfg.num_store_warps
        )
        if local_row < cfg.tile_q:
            base = self._stage(stage_info)
            row, active, start, end, threshold = self._cached_row(group)
            pair = Int32(stage_info.work_tile.tile_idx[1]) + stage_info.loop_offset
            first = (
                pair * cfg.blocks_per_unit + block * cfg.epi_wg_kv
            ) * cfg.mma_m + cute.arch.lane_idx() * 4
            cursor = Int32(0)
            for v in cutlass.range_constexpr(4):
                for second in cutlass.range_constexpr(2):
                    score = odd[v] if second else even[v]
                    index = first + v + second * cfg.mma_m
                    hit = (
                        active & (index >= start) & (index < end) & (score >= threshold)
                    )
                    cursor = self._append(
                        base, local_row, Int32(0), cursor, hit, index, score
                    )
            self._size(base, local_row, Int32(0), row, active, cursor)
        prims.fence_proxy(kind=prims.Proxy.ASYNC_SHARED, space=SharedSpace.shared_cta)

    @cute.jit
    def _buffer(self, stage_info, local_row, slot):
        address = (
            stage_info.context.smem_base.data_ptr() + self._buffer_alloc.offset
        ).toint()
        address += (local_row * self.buffer_slots + slot) * (self.buffer_bytes + 16)
        return cute.make_ptr(
            Int32, address, cutlass.AddressSpace.smem, assumed_align=16
        )

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def begin_consumer_tile(self, stage_info: StageInfo):
        self.store_issuer[0] = prims.elect_sync()
        for query in cutlass.range_constexpr(self.cfg.queries_per_epi_wg):
            self.store_rows[query] = Int32(-1)
            for field in cutlass.range_constexpr(5):
                self.store_state[5 * query + field] = Int32(0)

    @cute.jit
    def _issue_pending(self, stage_info, query: Constexpr[int], local_row):
        count = self.store_state[5 * query + 2]
        issued = cutlass.Boolean(False)
        if count > 0:
            row = self.store_rows[query]
            offset = self.store_state[5 * query + 4]
            offset = cute.arch.shuffle_sync(
                offset,
                31 - cute.arch.clz(cute.arch.vote_ballot_sync(self.store_issuer[0])),
            )
            valid = min(count, max(Int32(0), self.capacity - offset))
            if valid > 0:
                destination = self.values.iterator + row * self.values.stride[0] + 8
                source = self._buffer(
                    stage_info, local_row, self.store_state[5 * query + 3]
                )
                issued = copy_candidate_records(
                    source, destination, offset, valid, self.store_issuer[0]
                )
        return cute.arch.vote_any_sync(issued)

    @cute.jit
    def _flush_buffer(self, stage_info, query: Constexpr[int], local_row):
        cursor = self.store_state[5 * query]
        slot = self.store_state[5 * query + 1]
        issued = self._issue_pending(stage_info, query, local_row)
        offset = Int32(0)
        if self.store_issuer[0]:
            offset = cute.arch.atomic_add(
                (self.index_counts.iterator + self.store_rows[query] * 2 + 1).llvm_ptr,
                cursor,
                sem="relaxed",
                scope="gpu",
            )
        # Keep the newest source in flight; only older sources may be reused.
        # If no new copy was issued (including overflow), the old source can
        # be the newest outstanding group and must be drained instead.
        if issued:
            prims.cp_async_bulk_wait_group(1, read=True)
        else:
            prims.cp_async_bulk_wait_group(0, read=True)
        cute.arch.sync_warp()
        self.store_state[5 * query] = Int32(0)
        self.store_state[5 * query + 1] = (slot + Int32(1)) % self.buffer_slots
        self.store_state[5 * query + 2] = cursor
        self.store_state[5 * query + 3] = slot
        # Rmem keeps the returned offset live until the next flush, allowing
        # the next buffer fill to run before this reservation is consumed.
        self.store_state[5 * query + 4] = offset

    @consumer_work
    @cute.jit
    def copy_to_global(self, stage_info: StageInfo):
        cfg = self.cfg
        base = self._stage(stage_info)
        group = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - self.publish_warp
        for query in cutlass.range_constexpr(cfg.queries_per_epi_wg):
            local_row = group * cfg.queries_per_epi_wg + query
            header = (
                base + self.payload_bytes // 4 + local_row * (self.header_bytes // 4)
            )
            row = header.load()
            size = Int32(0)
            for writer in cutlass.range_constexpr(self.writers):
                size += (header + 1 + writer).load()
            self.store_rows[query] = row
            if size > 0:
                cursor = self.store_state[5 * query]
                if cursor + size > self.buffer_capacity:
                    self._flush_buffer(stage_info, query, local_row)
                    cursor = Int32(0)
                destination = self._buffer(
                    stage_info, local_row, self.store_state[5 * query + 1]
                )
                for index in cutlass.range(cute.arch.lane_idx(), size, 32):
                    prefix, source_record = Int32(0), Int32(0)
                    for writer in cutlass.range_constexpr(self.writers):
                        count = (header + 1 + writer).load()
                        if (index >= prefix) & (index < prefix + count):
                            source_record = (
                                writer * self.records_per_writer + index - prefix
                            )
                        prefix += count
                    pointer = (
                        base
                        + local_row * (self.row_bytes // 4)
                        + source_record * ThrowawayOutLayout.record_words
                    )
                    source = cute.make_tensor(
                        pointer.align(8),
                        cute.make_layout((ThrowawayOutLayout.record_words,)),
                    )
                    target = cute.make_tensor(
                        (
                            destination
                            + (cursor + index) * ThrowawayOutLayout.record_words
                        ).align(8),
                        cute.make_layout((ThrowawayOutLayout.record_words,)),
                    )
                    record = cute.make_rmem_tensor(
                        (ThrowawayOutLayout.record_words,), Int32
                    )
                    cute.copy(self._record_atom(), source, record)
                    cute.copy(self._record_atom(), record, target)
                self.store_state[5 * query] = cursor + size
        # Handoff storage can be reused now; async copies read separate buffers.
        cute.arch.sync_warp()

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def end_consumer_tile(self, stage_info: StageInfo):
        group = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - self.publish_warp
        for query in cutlass.range_constexpr(self.cfg.queries_per_epi_wg):
            local_row = group * self.cfg.queries_per_epi_wg + query
            if self.store_state[5 * query] > 0:
                self._flush_buffer(stage_info, query, local_row)
            issued = self._issue_pending(stage_info, query, local_row)
            if issued:
                prims.cp_async_bulk_wait_group(1, read=True)
        # Complete global writes before the next work tile or K3 consumes them.
        prims.cp_async_bulk_wait_group(0)
        cute.arch.sync_warp()

    @consumer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def finish_copies(self, stage_info: StageInfo):
        prims.cp_async_bulk_wait_group(0)


class WarpStagingBuffers:
    """A store warp's row staging halves, with deferred publication offsets."""

    def __init__(self, cfg, allocation: SmemAllocation):
        self.cfg = cfg
        self._alloc = allocation
        self.capacity = cfg.publish_buffer_bytes // ThrowawayOutLayout.record_bytes
        if (
            self.capacity < 1
            or cfg.publish_buffer_bytes % ThrowawayOutLayout.alignment_bytes
        ):
            raise TacticRejected("global staging requires an aligned record buffer")

    @cute.jit
    def _slice(self, stage_info, local_row, half):
        offset = (local_row * 2 + half) * Int32(
            self.cfg.publish_buffer_bytes + ThrowawayOutLayout.alignment_bytes
        )
        address = (stage_info.context.smem_base.data_ptr() + self._alloc.offset).toint()
        return cute.make_ptr(
            Int32, address + offset, cutlass.AddressSpace.smem, assumed_align=16
        )

    @cute.jit
    def _store_pending(
        self, stage_info, values, counts, row, local_row, cap, issuer, count, half, off
    ):
        if count > 0:
            off = cute.arch.shuffle_sync(
                off, 31 - cute.arch.clz(cute.arch.vote_ballot_sync(issuer))
            )
            valid = min(count, max(Int32(0), cap - off))
            if valid > 0:
                destination = values.iterator + row * values.stride[0] + 8
                copy_candidate_records(
                    self._slice(stage_info, local_row, half),
                    destination,
                    off,
                    valid,
                    issuer,
                )

    @cute.jit
    def _flush(
        self,
        stage_info,
        values,
        counts,
        row,
        local_row,
        cap,
        issuer,
        cursor,
        half,
        pending_count,
        pending_half,
        pending_offset,
    ):
        self._store_pending(
            stage_info,
            values,
            counts,
            row,
            local_row,
            cap,
            issuer,
            pending_count,
            pending_half,
            pending_offset,
        )
        offset = Int32(0)
        if issuer:
            offset = cute.arch.atomic_add(
                (counts.iterator + row * 2 + 1).llvm_ptr,
                cursor,
                sem="relaxed",
                scope="gpu",
            )
        prims.cp_async_bulk_wait_group(0, read=True)
        cute.arch.sync_warp()
        return Int32(0), half ^ Int32(1), cursor, half, offset

    @cute.jit
    def finish(
        self,
        stage_info,
        values,
        counts,
        row,
        local_row,
        cap,
        issuer,
        cursor,
        half,
        pending_count,
        pending_half,
        pending_offset,
    ):
        if cursor > 0:
            cursor, half, pending_count, pending_half, pending_offset = self._flush(
                stage_info,
                values,
                counts,
                row,
                local_row,
                cap,
                issuer,
                cursor,
                half,
                pending_count,
                pending_half,
                pending_offset,
            )
        self._store_pending(
            stage_info,
            values,
            counts,
            row,
            local_row,
            cap,
            issuer,
            pending_count,
            pending_half,
            pending_offset,
        )
        prims.cp_async_bulk_wait_group(0)
        cute.arch.sync_warp()


@dataclass(kw_only=True)
class SmemBufferedThrowawayOutResource(MemoryResource):
    """Store-warpgroup-owned candidate buffers, with no descriptor handoff.

    The score-stage SmemOutResource hands reduced FP32 scores from math to store. This
    resource compacts those scores into two record buffers per row, and the
    same store warpgroup publishes them. With two KV streams, adjacent store
    warps append disjoint stream ranges after one shared row prefix, sharing
    the row cursor and one global reservation per flush. SmemThrowawayOutResource
    instead hands candidate-record stages to a separate publication task.
    """

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Shared candidate buffers, two halves per query row.
    _alloc: Constexpr[Any] = None
    # Store-warp counts, cursors and reservation offsets shared across warps.
    _prefix: Constexpr[Any] = None
    # Key base of each store-warp chunk in the current work unit.
    admission_base: Any = None
    # Warp validity masks, prepared before the score wait.
    admission_valid: Any = None
    # Named barrier used only by the store warpgroup.
    barrier_id: Constexpr[int] = 0
    # Predicated synchronous copy replaces the bulk path for bounded row buffers.
    bounded_flush: Constexpr[bool] = False
    # Records in each row buffer; fits one complete input chunk.
    buffer_capacity: Constexpr[int] = 0
    # Maximum records in the global row arena.
    capacity: Any = None
    # Compile-time scorer topology.
    cfg: Constexpr[Any] = None
    # Live request lengths for row bounds.
    context_lens: Any = None
    # Global row counts and reservation cursors.
    index_counts: Any = None
    # Lane that owns the pending reservation until the flush exchange.
    pending_issuer: Any = None
    # Exact last-append reservation, consumed only by the final flush.
    pending_offset: Any = None
    # Whether the row group already reserved its final buffered count.
    pending_ready: Any = None
    # Active output row, valid flag, start and end per row group.
    row_info: Any = None
    # Admission threshold per row group.
    row_threshold: Any = None
    # Active record cursor and filling half per row group.
    state: Any = None
    # Score fragment selected by this store warp from the current stream group.
    stream_scores: Any = None
    # Sampler thresholds.
    thresholds: Any = None
    # Query-tile metadata, including per-query bounds.
    tile_meta: Any = None
    # Global packed candidate arena.
    values: Any = None
    # One publishing warp owns all records and the cursor for its row.
    warp_local: Constexpr[bool] = False

    def __init__(
        self,
        cfg,
        *,
        values,
        index_counts,
        tile_meta,
        thresholds,
        context_lens,
        capacity,
        barrier_id,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.values = values
        self.index_counts = index_counts
        self.tile_meta = tile_meta
        self.thresholds = thresholds
        self.context_lens = context_lens
        self.capacity = capacity
        self.barrier_id = barrier_id
        self.buffer_capacity = max(
            cfg.publish_buffer_bytes // 8, cfg.mma_m * cfg.resolved_store_warps_kv
        )
        self.bounded_flush = ThrowawayOutLayout.bounded_flush(
            self.buffer_capacity, cfg.resolved_store_warps_kv, cfg.store_q_groups
        )
        self.warp_local = cfg.warp_local_store
        self._alloc = SmemAllocation(
            f"{self.name}_records",
            dtype=Int64,
            count=cfg.tile_q
            * 2
            * (self.buffer_capacity + (2 if cfg.epi_wg_kv > 1 else 0)),
            alignment=16,
        )
        self._prefix = SmemAllocation(
            f"{self.name}_prefix",
            dtype=Int32,
            count=3 * cfg.num_store_warps,
            alignment=16,
        )
        rmem = cutlass.AddressSpace.rmem
        self.pending_issuer = cutlass.Array(Int32, cfg.store_q_groups, space=rmem)
        self.pending_offset = cutlass.Array(Int32, cfg.store_q_groups, space=rmem)
        self.pending_ready = cutlass.Array(Int32, cfg.store_q_groups, space=rmem)
        if cfg.precompute_store_bounds:
            chunks = (
                cfg.blocks_per_unroll + cfg.resolved_store_warps_kv - 1
            ) // cfg.resolved_store_warps_kv
            self.admission_base = cutlass.Array(Int32, chunks, space=rmem)
            self.admission_valid = cutlass.Array(
                cutlass.Uint32, 4 * chunks * cfg.store_q_groups, space=rmem
            )
        self.state = cutlass.Array(Int32, 2 * cfg.store_q_groups, space=rmem)
        self.row_info = cutlass.Array(Int32, 4 * cfg.store_q_groups, space=rmem)
        self.row_threshold = cutlass.Array(Float32, cfg.store_q_groups, space=rmem)
        self.stream_scores = cutlass.Array(Float32, 4, space=rmem)

    def get_smem_requirements(self):
        return [self._alloc, self._prefix]

    @cute.jit
    def _sync(self):
        pipeline.NamedBarrier(
            barrier_id=self.barrier_id, num_threads=128
        ).arrive_and_wait()

    @cute.jit
    def _scratch(self, stage_info):
        return cutlass.Array(
            stage_info.context.smem_base.data_ptr() + self._prefix.offset,
            dtype=Int32,
            shape=(3 * self.cfg.num_store_warps,),
            addrspace=3,
        )

    @cute.jit
    def _records(self, stage_info, row, half):
        base = stage_info.context.smem_base.data_ptr() + self._alloc.offset
        records = self.buffer_capacity
        if cutlass.const_expr(self.cfg.epi_wg_kv > 1):
            records += 2
        offset = (row * 2 + half) * Int32(records * 8)
        return cute.make_ptr(
            Int64, base.toint() + offset, cutlass.AddressSpace.smem, assumed_align=16
        )

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def init_store_state(self, stage_info: StageInfo) -> None:
        for group in cutlass.range_constexpr(self.cfg.store_q_groups):
            self.state[2 * group] = Int32(0)
            self.state[2 * group + 1] = Int32(0)

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def begin_item(self, stage_info: StageInfo) -> None:
        from .attn_score_math import i32_bits_to_fp32

        cfg = self.cfg
        q = Int32(stage_info.work_tile.tile_idx[0])
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx() % cfg.num_store_warps)
        for group in cutlass.range_constexpr(cfg.store_q_groups):
            local_row = (
                warp // cfg.resolved_store_warps_kv + group * cfg.resolved_store_warps_q
            )
            row, valid, start, end = Int32(0), Int32(0), Int32(0), Int32(0)
            if cutlass.const_expr(
                cfg.contiguous_kv and cute.rank(self.tile_meta.shape) == 1
            ):
                row = q * cfg.tile_q + local_row
                valid = Int32(
                    (local_row < cfg.tile_q) & (row < self.tile_meta.shape[0])
                )
                if valid != 0:
                    start = Int32(self.tile_meta[row])
                    end = Int32(self.context_lens[row])
            else:
                row = Int32(self.tile_meta[q, 0]) + local_row
                valid = Int32(
                    (local_row < cfg.tile_q) & (local_row < self.tile_meta[q, 2])
                )
                if valid != 0:
                    if cutlass.const_expr(cfg.causal_bounds):
                        start = Int32(0)
                        end = Int32(self.tile_meta[q, 3]) + local_row + 1
                    else:
                        start = Int32(self.tile_meta[q, 4 + local_row])
                        end = Int32(self.tile_meta[q, 4 + cfg.tile_q + local_row])
            self.row_info[4 * group] = row
            self.row_info[4 * group + 1] = valid
            self.row_info[4 * group + 2] = start
            self.row_info[4 * group + 3] = end
            threshold = Float32(0.0)
            if cutlass.const_expr(self.thresholds is not None):
                if valid != 0:
                    if cutlass.const_expr(cfg.banked_candidates):
                        threshold = Float32(self.thresholds[row])
                    else:
                        threshold = i32_bits_to_fp32(self.thresholds[row])
            self.row_threshold[group] = threshold
            self.state[2 * group] = Int32(0)
            if cutlass.const_expr(cfg.early_store_reservation):
                self.pending_ready[group] = Int32(0)
                self.pending_issuer[group] = Int32(0)
                self.pending_offset[group] = Int32(0)

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def prepare_admission(self, stage_info: StageInfo) -> None:
        # SASS keeps validity VOTEs before score PHASECHK and LDS.128.
        cfg = self.cfg
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx() % cfg.num_store_warps)
        unit = Int32(stage_info.work_tile.tile_idx[1]) + Int32(stage_info.loop_offset)
        for chunk in cutlass.range_constexpr(
            (cfg.blocks_per_unroll + cfg.resolved_store_warps_kv - 1)
            // cfg.resolved_store_warps_kv
        ):
            block = cfg.store_chunk_block(warp, chunk)
            base = unit * cfg.tile_kv + block * cfg.mma_m + cute.arch.lane_idx() * 4
            self.admission_base[chunk] = base
            for group in cutlass.range_constexpr(cfg.store_q_groups):
                active = (self.row_info[4 * group + 1] != 0) & (
                    cfg.store_owns_block(warp, block, group)
                )
                start, end = self.row_info[4 * group + 2], self.row_info[4 * group + 3]
                for v in cutlass.range_constexpr(4):
                    self.admission_valid[
                        (chunk * cfg.store_q_groups + group) * 4 + v
                    ] = cute.arch.vote_ballot_sync(
                        active & (base + v >= start) & (base + v < end)
                    )

    @cute.jit
    def _copy_coalesced(self, destination, source, offset, count, first_record):
        stride = self.cfg.resolved_store_warps_kv * WARP_SIZE
        # SASS otherwise includes the large-loop and remainder dispatch for small copies.
        records = (
            self.buffer_capacity
            if self.bounded_flush
            else ThrowawayOutLayout.coalesced_store_max_records
        )
        for step in cutlass.range_constexpr((records + stride - 1) // stride):
            record = first_record + step * stride
            if record < count:
                (destination + offset + record).store((source + record).load())

    @cute.jit
    def _flush_warp(self, stage_info, group: Constexpr[int], count, reservations=None):
        warp = cute.arch.make_warp_uniform(
            cute.arch.warp_idx() % self.cfg.num_store_warps
        )
        lane = cute.arch.lane_idx()
        row = self.row_info[4 * group]
        half = self.state[2 * group + 1]
        count = cute.arch.make_warp_uniform(count)
        if count > 0:
            if cutlass.const_expr(reservations is not None):
                offset = cute.arch.shuffle_sync(reservations, group)
            else:
                offset = Int32(0)
                if lane == 0:
                    offset = cute.arch.atomic_add(
                        (self.index_counts.iterator + row * 2 + 1).llvm_ptr,
                        count,
                        sem="relaxed",
                        scope="gpu",
                    )
                offset = cute.arch.shuffle_sync(offset, 0)
            valid = min(count, max(Int32(0), self.capacity - offset))
            kv_warps = self.cfg.resolved_store_warps_kv
            local_row = warp // kv_warps + group * self.cfg.resolved_store_warps_q
            source = self._records(stage_info, local_row, half)
            if cutlass.const_expr(kv_warps > 1):
                source = source + (warp % kv_warps) * (self.buffer_capacity // kv_warps)
            destination = self.values.iterator + row * self.values.stride[0] + 8
            for record in cutlass.range(lane, valid, WARP_SIZE):
                (destination + offset + record).store((source + record).load())
            # All lanes finish reading this half before reusing it.
            cute.arch.sync_warp()
            half ^= Int32(1)
        return self.state[2 * group] * Int32(count == 0), half

    @cute.jit
    def _flush(self, stage_info, group: Constexpr[int], count):
        cfg = self.cfg
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx() % cfg.num_store_warps)
        lane = cute.arch.lane_idx()
        row_group = warp // cfg.resolved_store_warps_kv
        row_warp = warp % cfg.resolved_store_warps_kv
        local_row = row_group + group * cfg.resolved_store_warps_q
        row = self.row_info[4 * group]
        half = self.state[2 * group + 1]
        issuer = (row_warp == 0) & (lane == 0)
        scratch = self._scratch(stage_info)
        offset = Int32(0)
        if cutlass.const_expr(cfg.early_store_reservation):
            if self.pending_ready[group] != 0:
                if self.pending_issuer[group] != 0:
                    scratch[2 * cfg.num_store_warps + row_group] = self.pending_offset[
                        group
                    ]
            elif issuer:
                if count > 0:
                    offset = cute.arch.atomic_add(
                        (self.index_counts.iterator + row * 2 + 1).llvm_ptr,
                        count,
                        sem="relaxed",
                        scope="gpu",
                    )
                scratch[2 * cfg.num_store_warps + row_group] = offset
            self.pending_ready[group] = Int32(0)
        else:
            if issuer:
                if count > 0:
                    offset = cute.arch.atomic_add(
                        (self.index_counts.iterator + row * 2 + 1).llvm_ptr,
                        count,
                        sem="relaxed",
                        scope="gpu",
                    )
                scratch[2 * cfg.num_store_warps + row_group] = offset
        if cutlass.const_expr(not self.bounded_flush):
            prims.fence_proxy(
                kind=prims.Proxy.ASYNC_SHARED, space=SharedSpace.shared_cta
            )
        self._sync()
        offset = scratch[2 * cfg.num_store_warps + row_group]
        valid = min(count, max(Int32(0), self.capacity - offset))
        source = self._records(stage_info, min(local_row, Int32(cfg.tile_q - 1)), half)
        destination = self.values.iterator + row * self.values.stride[0] + 8
        if cutlass.const_expr(self.bounded_flush):
            self._copy_coalesced(
                destination, source, offset, valid, row_warp * WARP_SIZE + lane
            )
            # The old half is reused only after the next flush rendezvous.
        else:
            if cutlass.const_expr(cfg.epi_wg_kv > 1):
                if valid <= ThrowawayOutLayout.coalesced_store_max_records:
                    self._copy_coalesced(
                        destination, source, offset, valid, row_warp * WARP_SIZE + lane
                    )
                else:
                    if row_warp == 0:
                        copy_candidate_records(
                            cute.recast_ptr(source, dtype=Int32),
                            destination,
                            offset,
                            valid,
                            issuer,
                        )
            else:
                if valid <= ThrowawayOutLayout.coalesced_store_max_records:
                    self._copy_coalesced(
                        destination, source, offset, valid, row_warp * WARP_SIZE + lane
                    )
                elif (offset & Int32(1)) != 0:
                    # An odd record offset cannot align both bulk-copy endpoints.
                    for record in cutlass.range(
                        row_warp * WARP_SIZE + lane,
                        valid,
                        cfg.resolved_store_warps_kv * WARP_SIZE,
                    ):
                        (destination + offset + record).store((source + record).load())
                else:
                    if issuer:
                        middle = valid // 2 * 2
                        prims.cp_async_bulk_global_shared_cta(
                            (destination + offset).align(16),
                            source.align(16),
                            middle * 8,
                        )
                        if valid != middle:
                            (destination + offset + middle).store(
                                (source + middle).load()
                            )
            if issuer:
                if count > 0:
                    # Empty groups keep the same two-buffer age after a small copy.
                    if cutlass.const_expr(cfg.epi_wg_kv > 1):
                        if valid <= ThrowawayOutLayout.coalesced_store_max_records:
                            prims.cp_async_bulk_commit_group()
                    else:
                        prims.cp_async_bulk_commit_group()
                    prims.cp_async_bulk_wait_group(1, read=True)
            self._sync()
        cursor = self.state[2 * group]
        if count > 0:
            cursor = Int32(0)
            half = half ^ Int32(1)
        return cursor, half

    @producer_work
    @cute.jit
    def append(
        self,
        stage_info: StageInfo,
        *,
        group: Constexpr[int],
        chunk: Constexpr[int],
        scores: cutlass.Vector,
        full_bounds: Constexpr[bool] = False,
    ) -> None:
        self._append(
            stage_info, group=group, chunk=chunk, scores=scores, full_bounds=full_bounds
        )

    @producer_work
    @cute.jit
    def append_pair(
        self,
        stage_info: StageInfo,
        *,
        group: Constexpr[int],
        chunk: Constexpr[int],
        pair: Constexpr[int],
        even: cutlass.Vector,
        odd: cutlass.Vector,
        full_bounds: Constexpr[bool] = False,
    ) -> None:
        warp = cute.arch.make_warp_uniform(
            cute.arch.warp_idx() % self.cfg.num_store_warps
        )
        scores = even
        if cutlass.const_expr(self.cfg.epi_wg_kv // 2 == 1):
            if warp % self.cfg.resolved_store_warps_kv != 0:
                scores = odd
            self._append(
                stage_info,
                group=group,
                chunk=chunk,
                scores=scores,
                full_bounds=full_bounds,
            )
        else:
            row_warp = warp % self.cfg.resolved_store_warps_kv
            if row_warp % 2 != 0:
                scores = odd
            if cutlass.const_expr(pair == 0):
                for v in cutlass.range_constexpr(4):
                    self.stream_scores[v] = scores[v]
            else:
                if row_warp // 2 == pair:
                    for v in cutlass.range_constexpr(4):
                        self.stream_scores[v] = scores[v]
            if cutlass.const_expr((pair + 1) * 2 == self.cfg.epi_wg_kv):
                selected = cutlass.Vector.from_elements(
                    tuple(self.stream_scores[v] for v in range(4)), Float32
                )
                self._append(
                    stage_info,
                    group=group,
                    chunk=chunk,
                    scores=selected,
                    full_bounds=full_bounds,
                )

    @cute.jit
    def _append(
        self,
        stage_info: StageInfo,
        *,
        group: Constexpr[int],
        chunk: Constexpr[int],
        scores: cutlass.Vector,
        full_bounds: Constexpr[bool] = False,
    ) -> None:
        cfg = self.cfg
        if cutlass.const_expr(
            self.warp_local and cfg.store_query_group_has_padding(group)
        ):
            # Only warp-private flushes can omit a padded warp. Collective
            # flushes still need it at the scratch exchange.
            warp = cute.arch.make_warp_uniform(
                cute.arch.warp_idx() % cfg.num_store_warps
            )
            if cfg.store_owns_block(warp, cfg.store_chunk_block(warp, chunk), group):
                self._append_records(
                    stage_info,
                    group=group,
                    chunk=chunk,
                    scores=scores,
                    full_bounds=full_bounds,
                )
        else:
            self._append_records(
                stage_info,
                group=group,
                chunk=chunk,
                scores=scores,
                full_bounds=full_bounds,
            )

    @cute.jit
    def _append_records(
        self,
        stage_info: StageInfo,
        *,
        group: Constexpr[int],
        chunk: Constexpr[int],
        scores: cutlass.Vector,
        full_bounds: Constexpr[bool] = False,
    ) -> None:
        from .attn_score_math import fp32_to_i32_bits

        cfg = self.cfg
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx() % cfg.num_store_warps)
        row_warp = warp % cfg.resolved_store_warps_kv
        lane = cute.arch.lane_idx()
        block = cfg.store_chunk_block(warp, chunk)
        unit = Int32(stage_info.work_tile.tile_idx[1]) + Int32(stage_info.loop_offset)
        base = unit * cfg.tile_kv + block * cfg.mma_m + lane * 4
        if cutlass.const_expr(cfg.precompute_store_bounds):
            base = self.admission_base[chunk]
        active = cutlass.Boolean(True)
        if cutlass.const_expr(
            not full_bounds
            or cfg.store_query_group_has_padding(group)
            or cfg.blocks_per_unroll % cfg.resolved_store_warps_kv
        ):
            active = cfg.store_owns_block(warp, block, group)
        threshold = self.row_threshold[group]
        if cutlass.const_expr(not full_bounds):
            active = active & (self.row_info[4 * group + 1] != 0)
            start, end = self.row_info[4 * group + 2], self.row_info[4 * group + 3]
        ranks = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.rmem)
        hits = cutlass.Array(cutlass.Boolean, 4, space=cutlass.AddressSpace.rmem)
        total = Int32(0)
        for v in cutlass.range_constexpr(4):
            if cutlass.const_expr(cfg.precompute_store_bounds):
                mask = self.admission_valid[
                    (chunk * cfg.store_q_groups + group) * 4 + v
                ]
                if cutlass.const_expr(self.thresholds is not None):
                    mask = cute.arch.vote_ballot_sync(scores[v] >= threshold) & mask
                hit = (mask & (cutlass.Uint32(1) << lane)) != 0
            elif cutlass.const_expr(full_bounds):
                hit = active
                if cutlass.const_expr(self.thresholds is not None):
                    hit = hit & (scores[v] >= threshold)
                mask = cute.arch.vote_ballot_sync(hit)
            else:
                # One vote for bounds and threshold avoids the pre-wait VOTEs
                # and the per-lane mask reconstruction in the store drain.
                hit = active & (base + v >= start) & (base + v < end)
                if cutlass.const_expr(self.thresholds is not None):
                    hit = hit & (scores[v] >= threshold)
                mask = cute.arch.vote_ballot_sync(hit)
            hits[v] = hit
            if cutlass.const_expr(cfg.skip_popc):
                ranks[v] = total
                if mask != 0:
                    rank, count = _warp_ballot_rank(mask)
                    ranks[v] += rank
                    total += count
            else:
                ranks[v] = total + Int32(cute.arch.popc(mask & cute.arch.lanemask_lt()))
                total += Int32(cute.arch.popc(mask))
        cursor = self.state[2 * group]
        half = self.state[2 * group + 1]
        prefix = Int32(0)
        row_total = total
        if cutlass.const_expr(self.warp_local):
            # A warp-owned slice replaces the BAR.SYNC scratch exchange.
            # Reservations still use the row's counter and full capacity.
            if cursor + total > self.buffer_capacity // cfg.resolved_store_warps_kv:
                cursor, half = self._flush_warp(stage_info, group, cursor)
        else:
            scratch = self._scratch(stage_info)
            if lane == 0:
                scratch[warp] = total
                scratch[cfg.num_store_warps + warp] = cursor
            self._sync()
            prefix, row_total = Int32(0), Int32(0)
            any_flush = cutlass.Boolean(False)
            for first in cutlass.range_constexpr(
                0, cfg.num_store_warps, cfg.resolved_store_warps_kv
            ):
                n = Int32(0)
                for w in cutlass.range_constexpr(cfg.resolved_store_warps_kv):
                    value = scratch[first + w]
                    n += value
                    if (
                        warp // cfg.resolved_store_warps_kv
                        == first // cfg.resolved_store_warps_kv
                    ) & (w < row_warp):
                        prefix += value
                if (
                    warp // cfg.resolved_store_warps_kv
                    == first // cfg.resolved_store_warps_kv
                ):
                    row_total = n
                any_flush = any_flush | (
                    scratch[cfg.num_store_warps + first] + n > self.buffer_capacity
                )
            if any_flush:
                flush_count = Int32(0)
                if cursor + row_total > self.buffer_capacity:
                    flush_count = cursor
                cursor, half = self._flush(stage_info, group, flush_count)
            if cutlass.const_expr(
                cfg.early_store_reservation
                and chunk + 1
                == (cfg.blocks_per_unroll + cfg.resolved_store_warps_kv - 1)
                // cfg.resolved_store_warps_kv
            ):
                if unit + cfg.stage_unroll >= Int32(stage_info.work_tile.tile_idx[2]):
                    if row_warp == 0:
                        with cute.arch.elect_one():
                            offset = Int32(0)
                            count = cursor + row_total
                            if count > 0:
                                row = self.row_info[4 * group]
                                offset = cute.arch.atomic_add(
                                    (self.index_counts.iterator + row * 2 + 1).llvm_ptr,
                                    count,
                                    sem="relaxed",
                                    scope="gpu",
                                )
                            self.pending_offset[group] = offset
                            self.pending_issuer[group] = Int32(1)
                    # Only the elected lane consumes the return at the flush exchange.
                    self.pending_ready[group] = Int32(1)
        local_row = (
            warp // cfg.resolved_store_warps_kv + group * cfg.resolved_store_warps_q
        )
        source = self._records(stage_info, min(local_row, Int32(cfg.tile_q - 1)), half)
        if cutlass.const_expr(self.warp_local and cfg.resolved_store_warps_kv > 1):
            source = source + row_warp * (
                self.buffer_capacity // cfg.resolved_store_warps_kv
            )
        for v in cutlass.range_constexpr(4):
            if hits[v]:
                packed = (
                    cutlass.Uint64(cutlass.Uint32(fp32_to_i32_bits(scores[v]))) << 32
                ) | cutlass.Uint64(cutlass.Uint32(base + v))
                (source + cursor + prefix + ranks[v]).store(Int64(packed))
        self.state[2 * group] = cursor + row_total
        self.state[2 * group + 1] = half
        if cutlass.const_expr(self.warp_local):
            cute.arch.sync_warp()
        else:
            self._sync()

    @producer_work
    @cute.jit
    def publish_counts(self, stage_info: StageInfo) -> None:
        cfg = self.cfg
        reservations = None
        if cutlass.const_expr(
            self.warp_local
            and cfg.early_store_reservation
            and cfg.store_q_groups <= WARP_SIZE
            # SASS: lane selection adds SEL and IMAD.WIDE even for warps
            # with just one row. Batch only with two full groups to drain.
            and not cfg.store_query_group_has_padding(1)
        ):
            # SASS: serial ATOMG/SHFL pairs delay the final CTA barrier.
            # Reserve all nonempty rows together, one per lane. Overflow
            # flushes still reserve independently as each slice fills.
            lane = cute.arch.lane_idx()
            row, count = Int32(0), Int32(0)
            for group in cutlass.range_constexpr(cfg.store_q_groups):
                if lane == group:
                    row = self.row_info[4 * group]
                    count = self.state[2 * group]
            reservations = Int32(0)
            if count > 0:
                reservations = cute.arch.atomic_add(
                    (self.index_counts.iterator + row * 2 + 1).llvm_ptr,
                    count,
                    sem="relaxed",
                    scope="gpu",
                )
        for group in cutlass.range_constexpr(self.cfg.store_q_groups):
            if cutlass.const_expr(self.warp_local):
                cursor, half = self._flush_warp(
                    stage_info, group, self.state[2 * group], reservations
                )
            else:
                cursor, half = self._flush(stage_info, group, self.state[2 * group])
            self.state[2 * group] = cursor
            self.state[2 * group + 1] = half

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    @cute.jit
    def finish_copies(self, stage_info: StageInfo) -> None:
        if cutlass.const_expr(not self.bounded_flush and not self.warp_local):
            prims.cp_async_bulk_wait_group(0)
