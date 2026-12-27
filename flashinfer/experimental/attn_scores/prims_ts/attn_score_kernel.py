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

"""PrimsTS (task-scheduled) selective-logits candidate scorers.

Every scorer writes packed ``(float_bits << 32) | logical_index`` records and
per-segment (or per-row) counts. ``epi_wg_q x epi_wg_kv`` math warpgroups score
a work item: ``epi_wg_q`` query warpgroups by ``epi_wg_kv`` KV streams, with
KV blocks dealt to the streams round robin. Publication is one of:

- direct: math warpgroups write their warp-ranked or banked segments, or
  pooled rows, to GMEM;
- store warpgroup: math writes SmemScore and a StoreTask publishes
  lane-local, striped or pooled segments;
- publication pipeline: math (or the store warpgroup) fills SmemOut and
  GlobalPoolStoreTask copies the records to GMEM.

Dataflow (resources are TS ``MemoryResource`` objects; tasks own warps)::

    Q, weights --LoadTask(TMA)--> SmemQ, SmemW         (QWFork unless split)
    KV pages   --LoadTask(TMA)--> SmemKV               (kv_banks rings)
    KV scales  --MmaTask(TMA)  or LoadSfKTask(TMA)--> SmemSfK
                 (k_scale_load_role mma or load)
    SmemQ + SmemKV --MmaTask(tcgen05)--> TmemAcc       (accumulator_banks)
    TmemAcc + SmemSfK + SmemW --math--> GMEM | SmemScore | SmemOut
    SmemScore --StoreTask--> GMEM | SmemOut
    SmemOut   --GlobalPoolStoreTask--> GMEM

KV and per-token scales use separate TMA rings. Load-owned scales have their
own producer warp and ring (``resolved_num_scale_stages``), so scale lookahead
does not acquire KV slots; MMA-owned scales are loaded by the MMA warp per
accumulator stage. The MMA releases its KV stage when UMMA completes, and math
tasks release the scale stages. Each work item reloads its query and weights.
The work queue hands out items by the selected schedule: grid-strided query
tiles, CLC claims, a BALANCE-prepared schedule or metadata ranges.
"""

from dataclasses import replace
from typing import Optional, Union

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as ts_cuda
import cutlass.pipeline as pipeline
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32
from cutlass.cute.arch import WARP_SIZE
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import PipelineGroupMode
from cutlass.experimental.task_scheduling.memory import (
    SmemAllocation,
    SmemAllocator,
    TmemAllocator,
)
from cutlass.experimental.task_scheduling.pipeline_group import PipelineGroup
from cutlass.experimental.task_scheduling.resources import (
    PipelineConfig,
)
from cutlass.experimental.task_scheduling.task_manager import TaskManager

from flashinfer.experimental.attn_scores._named_barriers import NamedBarrierPool
from flashinfer.experimental.attn_scores._selective_math_policy import (
    _validate_math_mode,
)

from flashinfer.prims_ts.pdl_resources import (
    PdlWaitBarrier,
    launch_dependents,
    wait_for_predecessor,
)
from .attn_score_config import (
    AttnScoreArch,
    AttnScoreArchitectures,
    AttnScoreConfig,
    TacticRejected,
    WorkloadKey,
    candidate_epi_wg,
    candidate_role_registers,
)
from .attn_score_math import (
    ATTN_SCORE_TILING,
    QUERY_GROUP_CANDIDATE_TILING,
    AttnScoreTiling,
)
from .attn_score_tactics import AttnScoreTactic
from .attn_score_tasks import _assign_task_warps, _create_tasks
from .attn_score_utils import _task_manager_verify_enabled, iket_profiling
from .gmem_meta_resources import GmemMetaResource
from .gmem_out_resources import GmemThrowawayOutResource
from .smem_k_resources import SmemKResource
from .smem_misc_resources import AttnScoreWorkQueue
from .smem_out_resources import (
    SmemBufferedThrowawayOutResource,
    SmemOutResource,
    SmemScoreTransposeResource,
    SmemThrowawayOutResource,
    ThrowawayOutLayout,
)
from .smem_q_resources import RescaledQResource, SmemQResource
from .smem_sf_k_resources import SmemSfKResource
from .smem_w_resources import SmemWResource
from .tmem_acc_resources import TmemAccResource
from .ts_cluster import (
    create_clc_fetch_async_pipeline_cfg,
    create_tma_umma_pipeline_cfg,
)

# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

# NOTE: Do NOT add global constants here.


class _ProductionTaskManager(TaskManager):
    """Skip schedule simulation, as the batched-GEMM PrimsTS kernels do.

    The simulator substitutes a domain of one for dynamic per-item domains,
    which breaks the even/odd KV-block interleave and reports false blocks.
    Set ``FLASHINFER_PRIMS_TS_DEBUG_CHECKS=1`` to run it anyway.
    """

    def print_and_verify(self) -> None:
        return None


class _PrimsTSCandidateKernelBase:
    """Shared host launch and kernel body of the PrimsTS attention scorers."""

    cfg: AttnScoreConfig
    num_sms: int
    launch_smem_bytes: int | None = None
    metadata_resource_type = GmemMetaResource
    task_factory = staticmethod(_create_tasks)
    setup_before_dependency_wait = False
    single_tile_accumulator = False
    symbolic_layouts = False
    single_request_schedule = False
    prove_weight_uniform = True

    def _input_resource_kwargs(self, metadata, capacity):
        return {}

    @cute.jit
    def prepare_dependents(self, parameters):
        pass

    @cute.jit
    def prepare_inline_sample_inputs(self, policy_values):
        pass

    @cute.jit
    def _prepare_pdl_dependents(self, policy_values):
        cfg = self.cfg
        if cutlass.const_expr(cfg.pdl and self.wait_before_trigger):
            # K2 may read its inputs before waiting for K1. Release that
            # launch only after the sampler has waited for metadata.
            wait_for_predecessor()
            self.prepare_dependents(policy_values)
            if cutlass.const_expr(not cfg.global_pooled):
                launch_dependents()

    @cute.jit
    def _initialize_empty_headers(
        self, gmem_out, wq, num_tiles, warp_idx, acquire: cutlass.Constexpr[bool]
    ):
        # Tile owners clear skipped segments, disjoint from live publishers.
        # The bulk-acquire fence orders these writes after the predecessor's reset.
        if warp_idx == 0:
            if cutlass.const_expr(acquire):
                wait_for_predecessor()
            for q in cutlass.range(
                cute.arch.block_idx()[0], num_tiles, cute.arch.grid_dim()[0]
            ):
                gmem_out.initialize_empty_headers(q, wq._num_units(q))

    @cute.jit
    def _prepare_balanced_first_item(
        self, wq, gmem_meta, warp_idx, prefetch_first_pages
    ):
        cfg = self.cfg
        if warp_idx == self.task_warps.load.warp_idx:
            if cutlass.const_expr(
                wq.schedule_meta is None and cfg.prepared_sample_ranges
            ):
                wq.resolve_inline_first_item()
            elif cutlass.const_expr(cfg.inline_balanced):
                # K1 acquires these inputs before releasing K2. Thresholds
                # and reservations still wait on K1 after CTA initialization.
                item, context = wq.resolve_inline_first_item()
                if cutlass.const_expr(prefetch_first_pages):
                    gmem_meta.prefetch_first_item(item, context)
                elif cutlass.const_expr(gmem_meta.prefetches_item_pages()):
                    gmem_meta.clear_first_item_prefetch()
            else:
                # SASS otherwise repeats the same boundary/context read chain per role.
                # The existing initialization fence publishes the one-shot SMEM item.
                first_item = wq.resolve_first_item()
                if cutlass.const_expr(prefetch_first_pages):
                    if cutlass.const_expr(cfg.next_n is not None):
                        # BALANCE publishes this input end with the first item.
                        # Page-table reads obey the upstream-input PDL contract.
                        gmem_meta.prefetch_first_item(
                            first_item,
                            Int32(
                                wq.schedule_meta[(Int32(cute.arch.block_idx()[0]), 3)]
                            ),
                        )
                    else:
                        gmem_meta.prefetch_first_item(first_item)
                elif cutlass.const_expr(gmem_meta.prefetches_item_pages()):
                    # A raster lane can skip to a later request. The load task
                    # reads that request's context when it enters the item.
                    gmem_meta.clear_first_item_prefetch()

    @cute.jit
    def finalize_output(self, output, allocator):
        pass

    def _validate_store_layout(self, *, allow_serial_accumulator=False):
        if not (
            allow_serial_accumulator
            or getattr(self, "allow_serial_accumulator", False)
            or (
                self.single_tile_accumulator
                and self.cfg.unroll_tokens == self.cfg.tile_kv
                and self.cfg.num_q_stages == 1
            )
        ):
            self.cfg.require_accumulator_overlap()
        if (
            not self.cfg.has_store_wg
            and self.cfg.epi_wg_kv > 1
            and not self.cfg.banked_candidates
        ):
            raise TacticRejected(
                "this store-warpgroup topology has no candidate task schedule"
            )
        if self.cfg.has_store_wg and self.cfg.count_segment_span not in (
            1,
            WARP_SIZE,
            4 * WARP_SIZE,
        ):
            raise TacticRejected(
                "store publication supports lane-local, striped or pooled cursors"
            )

    def _init_named_barriers(self):
        pool = NamedBarrierPool()
        self.tmem_dealloc_barrier = pool.reserve(1)
        self.store_buffer_barrier = pool.reserve(1)
        self._init_resource_barriers(pool)

    def _init_resource_barriers(self, pool):
        pass

    @property
    def wait_before_trigger(self):
        return False

    def _key_scales(self, auxiliary):
        return auxiliary

    def _launch_policy(self, policy_values, auxiliary):
        return policy_values

    def _thresholds(self, policy_values):
        return policy_values

    def _launch_ctas(self, auxiliary):
        return self.num_sms

    def _schedule_ctas(self, schedule_meta):
        return self.num_sms

    def _kv_pipeline_config(self, consumer, layout):
        """TMA->UMMA KV ring; with ``cluster_q > 1`` uses cluster-scoped empty arrives."""
        cfg = self.cfg
        cluster = {}
        if cutlass.const_expr(cfg.cluster_q > 1):
            consumer = pipeline.CooperativeGroup(pipeline.Agent.Thread, cfg.cluster_q)
            layout = (1, 1, cfg.cluster_q, 1)
            cluster = dict(
                mcast_mode_mn=(1, 0), runtime_cluster=cfg.fallback_cluster is not None
            )
        return create_tma_umma_pipeline_cfg(
            num_stages=cfg.num_kv_ring_stages // cfg.kv_banks,
            num_bytes=cfg.kv_stage_bytes // cfg.kv_producer_warps,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, cfg.kv_producer_warps
            ),
            consumer_group=consumer,
            cta_layout_vmnk=layout,
            **cluster,
        )

    def _acc_pipeline_config(self, producer, stream_threads, layout):
        """UMMA->math accumulator ring; MMA-owned scales may add producer arrivals."""
        return PipelineConfig.create_umma_async_pipeline_cfg(
            num_stages=self.cfg.accumulator_stages_per_bank,
            producer_group=producer,
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, stream_threads
            ),
            cta_layout_vmnk=layout,
        )

    def _scale_pipeline_config(self, stream_threads, layout):
        """CTA-local TMA->async K-scale ring (used when ``k_scale_load_role='load'``)."""
        cfg = self.cfg
        return PipelineConfig.create_tma_async_pipeline_cfg(
            num_stages=cfg.scale_stages_per_bank,
            num_bytes=cfg.scale_stage_bytes,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, stream_threads // WARP_SIZE
            ),
            cta_layout_vmnk=layout,
        )

    def _make_work_queue(self, policy_values, *args, **kwargs):
        return AttnScoreWorkQueue(*args, **kwargs)

    def _make_kv_resource(self, policy_values, kv_pool, **kwargs):
        return SmemKResource(kv_pool=None, **kwargs)

    def _make_scale_resource(self, policy_values, **kwargs):
        return SmemSfKResource(**kwargs)

    def _make_output_resource(self, auxiliary, **kwargs):
        return GmemThrowawayOutResource(**kwargs)

    def _register_output_smem(self, allocator, output):
        if cutlass.const_expr(output.exchange is not None):
            output.exchange.bind(allocator)

    @property
    def static_register_cap(self) -> Optional[int]:
        """Use one launch pool when every role's ceiling fits simultaneously."""
        cfg = self.cfg
        if not cfg.static_register_pool:
            return None
        roles = [cfg.math_registers, cfg.specialized_registers]
        if cfg.has_store_wg:
            roles.append(cfg.store_registers)
        if cfg.publish_pipeline:
            # The publication tasks request max(64, specialized_registers).
            roles.append(
                None
                if cfg.specialized_registers is None
                else max(64, cfg.specialized_registers)
            )
        if all(value is not None for value in roles):
            cap = max(roles)
            if cap * self.threads <= 65536:
                return cap
        return None

    @property
    def min_blocks_per_mp(self) -> int:
        return self.cfg.ctas_per_sm or 1

    @property
    def preferred_smem_carveout(self) -> Optional[int]:
        blocks = self.min_blocks_per_mp
        if blocks == 1:
            return None
        if self.cfg.cta_shards is None:
            # NCU: the default carveout fits only one direct CTA despite the register bound.
            return 100
        # Size the carveout for the resident shards using the target budget.
        # An explicit hint avoids a CuTe device query during offline builds.
        capacity = self.cfg.smem_capacity
        resident_bytes = blocks * self.cfg.smem_bytes
        return (100 * resident_bytes + capacity - 1) // capacity

    @property
    def launch_thread_bound(self):
        if self.static_register_cap is not None or self.min_blocks_per_mp > 1:
            return (self.threads, 1, 1)
        cfg = self.cfg
        budget = 96
        warpgroup = 4 * WARP_SIZE
        bound = (65536 // (budget * warpgroup)) * warpgroup
        roles = (cfg.math_registers, cfg.store_registers, cfg.specialized_registers)
        publish_registers = (
            (self.task_warps.publish_warps // 4)
            * max(64, cfg.specialized_registers or budget)
            if cfg.publish_pipeline
            else 0
        )
        if (
            cfg.has_store_wg
            and self.threads <= bound
            and all(value is not None for value in roles)
            and warpgroup
            * (cfg.num_epi_wg * roles[0] + roles[1] + roles[2] + publish_registers)
            <= budget * self.threads
        ):
            # SASS needs the launch bound as well as the task budgets to reserve
            # a 96-register CTA pool; the four-warp allocation granularity applies.
            return (bound, 1, 1)
        return (0, 0, 0)

    @property
    def ptxas_max_registers(self) -> Optional[int]:
        """Launch register cap before the tasks redistribute the CTA pool."""
        if self.static_register_cap is not None:
            return self.static_register_cap
        if self.min_blocks_per_mp > 1:
            # SASS: 80 launch registers fund the 104/32 math/producer split.
            return (65536 // self.min_blocks_per_mp // self.threads) // 8 * 8
        if self.cfg.publish_pipeline or (
            self.cfg.has_store_wg and self.cfg.num_epi_wg > 2
        ):
            # Include the publication warpgroup in the rounded launch pool.
            cap = (65536 // self.threads) // 8 * 8
            return min(96, cap) if self.cfg.publish_pipeline else cap
        return 96 if not self.cfg.has_store_wg else None

    @classmethod
    def from_config(
        cls, cfg: AttnScoreConfig, num_sms: int, *, allow_serial_accumulator=False
    ):
        """The kernel of an already validated config (AOT builds): a kernel is
        its class, its config and its grid size."""
        kernel = cls.__new__(cls)
        kernel.cfg = cfg
        kernel._assign_tasks()
        kernel._validate_store_layout(allow_serial_accumulator=allow_serial_accumulator)
        kernel._init_named_barriers()
        kernel.num_sms = num_sms
        return kernel

    def _assign_tasks(self):
        cfg = self.cfg
        self.task_warps = _assign_task_warps(
            cfg.epi_wg_q,
            cfg.epi_wg_kv,
            cfg.has_store_wg,
            cfg.publish_pipeline,
            load_sfk=cfg.uses_separate_scale_pipeline,
            q_streams=cfg.epi_stream_q,
        )
        self.threads = self.task_warps.threads

    @cute.jit
    def __call__(
        self,
        kv_fused: cute.Tensor,
        q: cute.Tensor,
        weights,
        values: cute.Tensor,
        block_table: cute.Tensor,
        index_counts: cute.Tensor,
        context_lens: cute.Tensor,
        schedule_meta: cute.Tensor,
        tile_meta,
        policy_values,
        key_scales,
        num_phys_blocks: cutlass.Int32,
        num_tiles: cutlass.Int32,
        capacity: cutlass.Int32,
        segment_capacity: cutlass.Int32,
        kv_per_work_item: Optional[cutlass.Int32],
        stream: cuda_driver.CUstream,
    ):
        """Launch the scorer on ``stream``.

        Args:
            kv_fused: Fused KV pages as uint8 ``[num_phys_blocks, page_size *
                            (head_dim + 4)]`` (with one FP32 scale per key); contiguous KV (``page_size`` 0): FP8 key rows as
                            uint8 ``[tokens, head_dim]``.
            q: FP8 E4M3 queries as uint8 ``[rows * num_heads, head_dim, 1]``.
            weights: Head weights ``[rows, num_heads]`` (FP16 for native_fp16, otherwise FP32).
            values: CANDIDATE: int64 ``[rows, capacity]`` packed candidates (FP32
                            score bits in the high word, request-local key index in
                            the low word), fixed segments at ``s * segment_capacity``;
                            global publication instead uses eight header words
                            followed by a dense prefix of 8-byte records. Its
                            base and even row stride must be 16-byte aligned.
            block_table: int32 ``[batches, max_pages_per_request]``: physical page
                            of each request's logical page; contiguous KV: ``[batches,
                            1]``, the token offset of each request's first key (a
                            multiple of 4). The single-request banked raster needs
                            no page lookup and takes per-tile payload boundaries here.
            index_counts: int32 ``[rows, 1 + num_count_segments]``: column
                            ``1 + s`` receives segment s's candidate count (CANDIDATE).
                            Global publication requires contiguous ``[rows, 2]``;
                            column 1 must be zero before launch (the paged K1
                            resets it). Reservations count real records exactly.
            context_lens: int32 ``[num_tiles]``: KV tokens each query tile scans.
            schedule_meta: int32 request lengths for inline balanced.
                Otherwise int32 ``[num_sms + 1, 2 or 8]``: each CTA's (tile, KV pair)
                            range start; row ``num_sms`` holds the end of the planned
                            (non-empty) tile prefix.
            tile_meta: int32 ``[num_tiles, 4 + 2 * tile_q]``: per tile its output
                            row, request, valid query rows and causal base, then each
                            row's KV start and end (tokens).
            policy_values: float32 ``[rows]`` for banked publication; otherwise
                            int32 ``[rows]`` containing each FP32 threshold as bits.
                            None admits every visible key with buffered pooled publication.
            key_scales: The launch ABI's auxiliary slot: the FP32
                            key scales as a ``[1, tokens]`` view; otherwise None.
            num_phys_blocks: Physical KV pages, or key rows for contiguous KV.
            num_tiles: Query tiles of the prepared schedule (including padding).
            capacity: Positions per output row (a launch argument: kernels that
                            differ only in capacity are one binary).
            segment_capacity: Positions per count segment, ``capacity //
                            num_count_segments``, precomputed on the host.
            kv_per_work_item: Runtime scheduler quantum in keys. Samplers keep
                            their fixed draw geometry and pass None.
            stream: CUDA stream of the launch.
        """
        cfg = self.cfg
        auxiliary = key_scales
        key_scales = self._key_scales(auxiliary)
        # Keep layout checks short: CuTe DSL BoolOp preprocessing grows
        # exponentially with the number of `or` terms, even in inactive branches.
        if cutlass.const_expr(cfg.global_pooled):
            pooled_layout_error = (
                "global pooled publication requires aligned int64 rows with "
                "eight header words and contiguous int32 counts[rows, 2]"
            )
            if cutlass.const_expr(
                values.element_type != cutlass.Int64
                or cute.rank(values.shape) != 2
                or values.layout.stride[1] != 1
            ):
                raise TacticRejected(pooled_layout_error)
            if cutlass.const_expr(
                index_counts.element_type != cutlass.Int32
                or cute.rank(index_counts.shape) != 2
                or index_counts.shape[1] != 2
                or index_counts.layout.stride != (2, 1)
            ):
                raise TacticRejected(pooled_layout_error)
            if cutlass.const_expr(not self.symbolic_layouts):
                if cutlass.const_expr(
                    values.shape[1] < 8
                    or values.layout.stride[0] % 2 != 0
                    or index_counts.shape[0] != values.shape[0]
                ):
                    raise TacticRejected(
                        "global pooled publication has invalid row geometry"
                    )
        if cutlass.const_expr(policy_values is None):
            raise TacticRejected("candidate scoring requires sampler thresholds")
        elif cutlass.const_expr(
            policy_values.element_type
            != (cutlass.Float32 if cfg.float_thresholds else cutlass.Int32)
        ):
            raise TacticRejected(
                "threshold dtype must be float32 for banked publication "
                "or int32 FP32 bits for pooled publication"
            )
        if cutlass.const_expr(cfg.banked_raster):
            stream_layout_error = (
                "the banked raster requires segment boundaries "
                "and contiguous row totals"
            )
            if cutlass.const_expr(
                schedule_meta is None
                or cute.rank(schedule_meta.shape) != 2
                # Each CTA row lists two or more four-word pieces.
                or schedule_meta.shape[1] not in range(8, 1 << 16, 4)
                or schedule_meta.element_type != Int32
            ):
                raise TacticRejected(stream_layout_error)
            if cutlass.const_expr(
                cute.rank(block_table.shape) != 2
                or block_table.shape[1] != cfg.num_count_segments + 1
                or block_table.element_type != Int32
            ):
                raise TacticRejected(stream_layout_error)
            if cutlass.const_expr(
                values.element_type != cutlass.Int64 or values.layout.stride[1] != 1
            ):
                raise TacticRejected(stream_layout_error)
            if cutlass.const_expr(
                index_counts.element_type != Int32 or cute.rank(index_counts.shape) != 1
            ):
                raise TacticRejected(stream_layout_error)
        raster_columns = 8
        if cutlass.const_expr(cfg.next_n is not None and cfg.sched == "balanced"):
            tiles_per_request = (cfg.next_n + cfg.tile_q - 1) // cfg.tile_q
            if cutlass.const_expr(tiles_per_request > 1):
                raster_columns = 10 + tiles_per_request
        inline_shard_bounds = cutlass.const_expr(
            cfg.cta_shards is not None and isinstance(tile_meta, tuple)
        )
        if cutlass.const_expr(inline_shard_bounds):
            if cutlass.const_expr(
                schedule_meta is None
                or cute.rank(schedule_meta.shape) != 1
                or schedule_meta.element_type != cutlass.Int32
            ):
                raise TacticRejected("inline sharded work needs int32 request lengths")
        elif cutlass.const_expr(
            cfg.schedule_has_sentinel
            and schedule_meta is not None
            and not cfg.inline_balanced
        ):
            if cutlass.const_expr(
                cute.rank(schedule_meta.shape) != 2
                or (
                    isinstance(schedule_meta.shape[0], int)
                    and (
                        not (2 <= schedule_meta.shape[0] <= self.num_sms + 1)
                        if cfg.banked_raster
                        else schedule_meta.shape[0] != self.num_sms + 1
                    )
                )
                or (
                    schedule_meta.shape[1] not in (2, 8, raster_columns)
                    and not cfg.banked_raster
                )
            ):
                raise TacticRejected(
                    "initialized schedule requires ordinary or paired-query boundary columns"
                )
        if cutlass.const_expr(
            cfg.next_n is not None
            and cfg.sched == "balanced"
            and schedule_meta is not None
            and not cfg.inline_balanced
        ):
            if cutlass.const_expr(schedule_meta.shape[1] not in (8, raster_columns)):
                raise TacticRejected(
                    "affine paged metadata requires prepared first-item columns"
                )
        kv_fp8 = cute.recast_tensor(kv_fused, cutlass.Float8E4M3FN)
        # Paged: the byte stride of a page; contiguous: of a key row.
        page_stride = kv_fused.layout.stride[0]
        q_fp8 = cute.recast_tensor(q, cutlass.Float8E4M3FN)
        q_view = cute.make_tensor(
            q_fp8.iterator,
            cute.make_layout((cfg.head_dim, q.shape[0]), stride=(1, cfg.head_dim)),
        )
        if cutlass.const_expr(cfg.paired_raster):
            # Put the same head of two rows half a warp apart in adjacent
            # columns; otherwise scores are widened and repacked before SMEM store.
            cols = cfg.instruction_n
            pairs = cute.make_tensor(
                q_fp8.iterator,
                cute.make_layout(
                    (cfg.head_dim, 2, cols // 2, q.shape[0] // cols),
                    stride=(
                        1,
                        cfg.head_dim * (cols // 2),
                        cfg.head_dim,
                        cfg.head_dim * cols,
                    ),
                ),
            )
            tma_q = ts_cuda.create_tensor_map_tiled_from_view(
                pairs,
                box_dims=(cfg.head_dim, 2, cols // 2, 1),
                stride_order=(0, 1, 2, 3),
                swizzle=ts_cuda.TensorMapSwizzle.s128b,
            )
        elif cutlass.const_expr(cfg.epi_qi or cfg.tile_q == 1):
            q_heads = cute.make_tensor(
                q_fp8.iterator,
                cute.make_layout(
                    (cfg.head_dim, cfg.num_heads, q.shape[0] // cfg.num_heads),
                    stride=(1, cfg.head_dim, cfg.head_dim * cfg.num_heads),
                ),
            )
            if cutlass.const_expr(cfg.tile_q == 1):
                # Heads are a separate TMA dimension, so padded heads zero-fill
                # instead of reading the next query's head rows.
                tma_q = ts_cuda.create_tensor_map_tiled_from_view(
                    q_heads,
                    box_dims=(cfg.head_dim, cfg.padded_mma_n, 1),
                    stride_order=(0, 1, 2),
                    swizzle=ts_cuda.TensorMapSwizzle.s128b,
                )
            else:
                tma_q = ts_cuda.create_tensor_map_tiled_from_view(
                    q_heads,
                    box_dims=(cfg.head_dim, 2, 4),
                    stride_order=(0, 1, 2),
                    swizzle=ts_cuda.TensorMapSwizzle.s128b,
                )
        else:
            tma_q = ts_cuda.create_tensor_map_tiled_from_view(
                q_view,
                box_dims=(cfg.head_dim, cfg.instruction_n),
                stride_order=(0, 1),
                swizzle=ts_cuda.TensorMapSwizzle.s128b,
            )
        if cutlass.const_expr(cfg.contiguous_kv):
            # Contiguous KV: kv_fused holds [tokens, head_dim] FP8 key rows
            # and the aux slot their FP32 scales (a [1, tokens] view); a
            # block is addressed by its first token (block_table[request, 0]
            # + 128 b). 2-CTA: each CTA of the pair loads its 64-token half.
            kv_rows = cute.make_tensor(
                kv_fp8.iterator,
                cute.make_layout(
                    (cfg.head_dim, num_phys_blocks), stride=(1, page_stride)
                ),
            )
            tma_kv = ts_cuda.create_tensor_map_tiled_from_view(
                kv_rows,
                box_dims=(cfg.head_dim, cfg.kv_page_rows),
                stride_order=(0, 1),
                swizzle=ts_cuda.TensorMapSwizzle.s128b,
            )
            # [tokens, 1], as the paged scale view (the unit mode's stride is
            # never stepped; a 16-byte multiple keeps the descriptor legal).
            # A box starts at its block's first token on the innermost mode,
            # which TMA requires 16-byte aligned: the contract's token offsets
            # are multiples of 4 (an unaligned start is an illegal
            # instruction, not an error the encoder reports).
            scale_rows = cute.make_tensor(
                key_scales.iterator,
                cute.make_layout(
                    (num_phys_blocks, 1),
                    stride=(1, (num_phys_blocks + Int32(3)) // Int32(4) * Int32(4)),
                ),
            )
            tma_scale = ts_cuda.create_tensor_map_tiled_from_view(
                scale_rows,
                box_dims=(cfg.scale_page_rows, 1),
                stride_order=(0, 1),
            )
        else:
            # Each page holds page_size key rows, then their FP32 scales; a
            # block reads pages_per_block pages, one TMA box each (2-CTA: a
            # CTA's half block of a 128-key page).
            kv_view = cute.make_tensor(
                kv_fp8.iterator,
                cute.make_layout(
                    (cfg.head_dim, cfg.page_size, num_phys_blocks),
                    stride=(1, cfg.head_dim, page_stride),
                ),
            )
            fused_pages = cute.make_tensor(
                kv_fp8.iterator,
                cute.make_layout(
                    (
                        cfg.page_size * (cfg.head_dim + (Float32.width // 8)),
                        num_phys_blocks,
                    ),
                    stride=(1, page_stride),
                ),
            )
            scale_bytes = cute.domain_offset(
                (cfg.page_size * cfg.head_dim, 0), fused_pages
            )
            scale_view = cute.recast_tensor(
                cute.make_tensor(
                    scale_bytes.iterator,
                    cute.make_layout(
                        (cfg.page_size * (Float32.width // 8), num_phys_blocks),
                        stride=(1, page_stride),
                    ),
                ),
                Float32,
            )
            tma_kv = ts_cuda.create_tensor_map_tiled_from_view(
                kv_view,
                box_dims=(cfg.head_dim, cfg.kv_page_rows, 1),
                stride_order=(0, 1, 2),
                swizzle=ts_cuda.TensorMapSwizzle.s128b,
            )
            tma_scale = ts_cuda.create_tensor_map_tiled_from_view(
                scale_view, box_dims=(cfg.scale_page_rows, 1), stride_order=(0, 1)
            )
        tma_w = None
        uniform_weight = None
        if cutlass.const_expr(cfg.uniform_query_weight):
            uniform_weight = weights
        elif cutlass.const_expr(cfg.rescale_q and cfg.num_heads == 4):
            # A 4-head half row has only 8 bytes; its row stride is not TMA aligned.
            w_view = cute.make_tensor(
                weights.iterator,
                cute.make_layout((weights.shape[0] * cfg.num_heads,)),
            )
            tma_w = ts_cuda.create_tensor_map_tiled_from_view(
                w_view, box_dims=(min(256, cfg.w_stage_bytes // 2),), stride_order=(0,)
            )
        else:
            w_view = cute.make_tensor(
                weights.iterator,
                cute.make_layout(
                    (cfg.num_heads, weights.shape[0]),
                    stride=(1, weights.layout.stride[0]),
                ),
            )
            tma_w = ts_cuda.create_tensor_map_tiled_from_view(
                w_view, box_dims=(cfg.num_heads, cfg.tile_q), stride_order=(0, 1)
            )
        grid = (self._launch_ctas(auxiliary), 1, 1)
        tile_sched_params = None
        if cutlass.const_expr(cfg.banked_raster):
            grid = (Int32(schedule_meta.shape[0]) - Int32(1), 1, 1)
        elif cutlass.const_expr(cfg.cta_shards is not None):
            grid = (num_tiles * Int32(cfg.cta_shards), 1, 1)
        elif cutlass.const_expr(cfg.clc_queue):
            tile_sched_params = cutlass_utils.ClcDynamicPersistentTileSchedulerParams(
                (num_tiles * Int32(cfg.kv_splits), 1, 1),
                cfg.preferred_cluster,
                fallback_cluster_shape_mnk=cfg.fallback_cluster,
            )
            grid = tile_sched_params.get_grid_shape()
        elif cutlass.const_expr(
            cfg.sched == "grid_stride" and not cfg.prepared_sample_ranges
        ):
            # The resident CTAs walk unit ids with the grid stride; never a
            # pending CTA (one in the grid costs the walk its L2 request
            # merge). Generic units: (tile, split pair), at most T * S.
            if cutlass.const_expr(cfg.cluster_q > 1):
                cluster_count = (num_tiles + Int32(cfg.cluster_q - 1)) // Int32(
                    cfg.cluster_q
                )
                cluster_slots = max(1, self.num_sms // cfg.cluster_q)
                grid = (
                    cutlass.min(cluster_count, Int32(cluster_slots))
                    * Int32(cfg.cluster_q),
                    1,
                    1,
                )
            elif cutlass.const_expr(
                cfg.epi_wg_kv == 1
                and not (
                    (cfg.banked_candidates or cfg.has_store_wg) and cfg.kv_splits > 1
                )
            ):
                grid = (cutlass.min(num_tiles, Int32(self.num_sms)), 1, 1)
            else:
                grid = (
                    cutlass.min(num_tiles * Int32(cfg.kv_splits), Int32(self.num_sms)),
                    1,
                    1,
                )
        policy_values = self._launch_policy(policy_values, auxiliary)
        split_work_unit = None
        if cutlass.const_expr(kv_per_work_item is not None and cfg.kv_splits > 1):
            # Split scheduling and publication share the launch's KV divisor.
            split_work_unit = cute.fast_divmod_create_divisor_v2(
                kv_per_work_item // cfg.tile_kv
            )
        if cutlass.const_expr(self.single_request_schedule):
            # Keep BALANCE's original one-request extent for the linear and
            # raster schedules. Nsight shows extra address setup on B1 MTP.
            schedule_shape = cutlass.const_expr(
                (1,) if cute.rank(schedule_meta.shape) == 1 else (1, 1)
            )
            schedule_meta = cute.make_tensor(
                schedule_meta.iterator, cute.make_layout(schedule_shape)
            )
        self.primsts(
            tma_q,
            tma_kv,
            tma_scale,
            tma_w,
            kv_fused,
            values,
            block_table,
            index_counts,
            context_lens,
            schedule_meta,
            tile_meta,
            policy_values,
            num_tiles,
            capacity,
            segment_capacity,
            kv_per_work_item,
            split_work_unit,
            tile_sched_params,
            uniform_weight,
        ).launch(
            grid=grid,
            block=[self.threads, 1, 1],
            cluster=cfg.preferred_cluster,
            fallback_cluster=cfg.fallback_cluster,
            # PTX .maxntid and .minnctapersm bound the register allocation for
            # the selected residency, including any setmaxnreg redistribution.
            min_blocks_per_mp=self.min_blocks_per_mp,
            max_number_threads=self.launch_thread_bound,
            preferred_smem_carveout=self.preferred_smem_carveout,
            smem=self.launch_smem_bytes,
            use_pdl=cfg.pdl,
            stream=stream,
        )

    @cute.kernel
    def primsts(
        self,
        tma_q: cutlass.GridConstant[ts_cuda.TensorMap],
        tma_kv: cutlass.GridConstant[ts_cuda.TensorMap],
        tma_scale: cutlass.GridConstant[ts_cuda.TensorMap],
        tma_w: cutlass.GridConstant[ts_cuda.TensorMap],
        kv_pool: cute.Tensor,
        values: cute.Tensor,
        block_table: cute.Tensor,
        index_counts: cute.Tensor,
        context_lens: cute.Tensor,
        schedule_meta: cute.Tensor,
        tile_meta,
        policy_values,
        num_tiles: cutlass.Int32,
        capacity: cutlass.Int32,
        segment_capacity: cutlass.Int32,
        kv_per_work_item: Optional[cutlass.Int32],
        split_work_unit: Optional[cute.FastDivmodDivisorV2],
        tile_sched_params: Optional[
            cutlass_utils.ClcDynamicPersistentTileSchedulerParams
        ] = None,
        uniform_weight: Optional[cutlass.Float32] = None,
    ):
        cfg = self.cfg
        # K1 publishes this CTA's sample ranges when no METADATA schedule exists.
        inline_schedule = cutlass.const_expr(schedule_meta is None)
        cache_first_item = cutlass.const_expr(
            (cfg.sched == "balanced" and not cfg.banked_raster)
            or cfg.inline_balanced
            or inline_schedule
        )
        sampler_owns_bounds = cutlass.const_expr(isinstance(tile_meta, tuple))
        inline_shard_bounds = cutlass.const_expr(
            sampler_owns_bounds and cfg.cta_shards is not None
        )
        local_input_bounds = cutlass.const_expr(
            (cfg.inline_balanced or inline_shard_bounds) and cfg.next_n is not None
        )
        wait_for_sampler_bounds = cutlass.const_expr(
            sampler_owns_bounds and not (local_input_bounds and cfg.has_store_wg)
        )
        if cutlass.const_expr(sampler_owns_bounds):
            tile_meta = tile_meta[0]
            # Inline paged input roles derive the partition from step lengths.
            # Output tasks acquire the sampler-owned row bounds.
            if cutlass.const_expr(cfg.pdl and wait_for_sampler_bounds):
                wait_for_predecessor()
        # Raster pieces publish even when clipped to zero stages. A second
        # tile owner clearing these headers would race the piece owners.
        skip_empty_headers = cutlass.const_expr(
            cfg.banked_raster
            or (cfg.pdl and cfg.global_pooled and cfg.sched == "balanced")
        )
        if cutlass.const_expr(not self.setup_before_dependency_wait):
            self._prepare_pdl_dependents(policy_values)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        q_ptr = tma_q.get_ptr()
        kv_ptr = tma_kv.get_ptr()
        scale_ptr = tma_scale.get_ptr()
        w_ptr = None
        if cutlass.const_expr(not cfg.uniform_query_weight):
            w_ptr = tma_w.get_ptr()
        if warp_idx == self.task_warps.load.warp_idx:
            prims.prefetch_tensormap(q_ptr)
            prims.prefetch_tensormap(kv_ptr)
            prims.prefetch_tensormap(scale_ptr)
            if cutlass.const_expr(not cfg.uniform_query_weight):
                prims.prefetch_tensormap(w_ptr)

        single_thread_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        math_threads = WARP_SIZE * self.task_warps.math_warps
        # Each stream's accumulator/scale stage is read by its consumers:
        # one math warpgroup or all four (one row each).
        stream_threads = 128 * cfg.epi_wg_q // cfg.epi_stream_q
        # TMA-async consumers release once per warp (CUTLASS default signaling).
        vmnk = (1, 1, 1, 1)
        q_cfg = PipelineConfig.create_tma_umma_pipeline_cfg(
            num_stages=cfg.num_q_stages,
            num_bytes=cfg.q_stage_bytes,
            producer_group=single_thread_group,
            consumer_group=single_thread_group,
            cta_layout_vmnk=vmnk,
        )
        w_consumer_warps = math_threads // WARP_SIZE
        if cutlass.const_expr(cfg.clc_queue and cfg.has_store_wg):
            w_consumer_warps += self.task_warps.store.num_warps
        if cutlass.const_expr(cfg.publish_pipeline):
            w_consumer_warps += self.task_warps.publish.num_warps
        # W also orders the next-item CLC ring when there is no weight payload.
        w_args = dict(
            num_stages=cfg.resolved_num_w_stages,
            producer_group=single_thread_group,
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, w_consumer_warps
            ),
            cta_layout_vmnk=vmnk,
        )
        if cutlass.const_expr(cfg.uniform_query_weight and cfg.split_qw_pipelines):
            w_cfg = PipelineConfig.create_async_async_pipeline_cfg(**w_args)
        else:
            w_cfg = PipelineConfig.create_tma_async_pipeline_cfg(
                num_bytes=cfg.w_stage_bytes, **w_args
            )
        kv_cfg = self._kv_pipeline_config(single_thread_group, vmnk)

        wq_kwargs = {}
        if cutlass.const_expr(cfg.clc_queue):
            # The next-item ring: the load warp produces one entry per item,
            # every ring-reading thread consumes it through the work-queue
            # tail; flush, padding and publication padding warps are excluded.
            # The claim slot is a one-stage CLC pipeline whose producer and
            # consumer are the load warp. The framework creates both pipelines.
            wq_kwargs["ring_config"] = PipelineConfig.create_async_async_pipeline_cfg(
                num_stages=cfg.clc_stages,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, WARP_SIZE
                ),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    self.task_warps.queue_threads,
                ),
                cta_layout_vmnk=vmnk,
            )
            wq_kwargs["claim_config"] = create_clc_fetch_async_pipeline_cfg(
                num_stages=1,
                num_bytes=16,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, WARP_SIZE * cfg.cluster_q
                ),
                cta_layout_vmnk=(1, 1, cfg.cluster_q, 1),
                runtime_cluster=cfg.fallback_cluster is not None,
            )
        wq = self._make_work_queue(
            policy_values,
            cfg,
            schedule_meta,
            context_lens,
            num_tiles,
            schedule_ctas=self._schedule_ctas(schedule_meta),
            kv_per_work_item=kv_per_work_item,
            split_work_unit=split_work_unit,
            name="WorkQueue",
            **wq_kwargs,
        )
        gmem_meta = self.metadata_resource_type(
            cfg=cfg,
            tile_meta=tile_meta,
            block_table=block_table,
            context_lens=context_lens,
            kv_pool=kv_pool,
            name="GmemIn",
        )
        if cutlass.const_expr(local_input_bounds):
            gmem_meta.request_lengths = schedule_meta
        if cutlass.const_expr(inline_shard_bounds):
            wq.request_lengths = schedule_meta
        if cutlass.const_expr(cfg.inline_balanced and cfg.contiguous_kv):
            wq.row_starts = block_table
        if cutlass.const_expr(cfg.packed_kv_origin or cfg.cluster_q > 1):
            if cutlass.const_expr(cute.rank(tile_meta.shape) != 1):
                if cutlass.const_expr(cfg.packed_kv_origin):
                    raise TacticRejected("packed KV origin needs rank-one row starts")
                raise TacticRejected(
                    "cluster_q > 1 requires rank-one contiguous row starts"
                )
        if cutlass.const_expr(cfg.packed_kv_origin):
            wq.kv_starts = tile_meta
        smem_q = SmemQResource(
            cfg=cfg,
            tma_desc=q_ptr,
            stage_bytes=cfg.q_stage_bytes,
            alignment=1024,
            pipeline_config=q_cfg,
            name="SmemQ",
        )
        q_ready = None
        if cutlass.const_expr(cfg.rescale_q):
            threads = self.task_warps.math[0].num_warps * WARP_SIZE
            q_ready = RescaledQResource(
                name="RescaledQ",
                allocation=smem_q._alloc,
                stage_bytes=smem_q.stage_bytes,
                threads=threads,
                pipeline_config=PipelineConfig.create_async_async_pipeline_cfg(
                    num_stages=cfg.num_q_stages,
                    producer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, threads
                    ),
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, WARP_SIZE
                    ),
                    cta_layout_vmnk=vmnk,
                ),
            )
        smem_w = SmemWResource(
            cfg=cfg,
            tma_desc=w_ptr,
            stage_bytes=cfg.w_stage_bytes,
            alignment=128,
            pipeline_config=w_cfg,
            prove_weight_uniform=self.prove_weight_uniform,
            name="SmemW",
        )
        smem_kv = []
        for bank in cutlass.range_constexpr(cfg.kv_banks):
            smem_kv.append(
                self._make_kv_resource(
                    policy_values,
                    kv_pool,
                    **self._input_resource_kwargs(gmem_meta, values.shape[1]),
                    cfg=cfg,
                    tma_desc=kv_ptr,
                    stage_bytes=cfg.kv_stage_bytes,
                    alignment=1024,
                    pipeline_config=kv_cfg,
                    name=f"SmemKV{bank}",
                )
            )
        sf_k = []
        accs = []
        scores = []
        for bank in cutlass.range_constexpr(cfg.accumulator_banks):
            for stream in cutlass.range_constexpr(cfg.accumulator_streams):
                acc_cfg = self._acc_pipeline_config(
                    single_thread_group, stream_threads, vmnk
                )
                sf_k.append(
                    self._make_scale_resource(
                        policy_values,
                        **self._input_resource_kwargs(gmem_meta, values.shape[1]),
                        cfg=cfg,
                        tma_desc=scale_ptr,
                        stage_bytes=cfg.scale_stage_bytes,
                        alignment=128,
                        kv_pool=kv_pool,
                        **(
                            {
                                "pipeline_config": (
                                    self._scale_pipeline_config(stream_threads, vmnk)
                                )
                            }
                            if cutlass.const_expr(cfg.uses_separate_scale_pipeline)
                            else {}
                        ),
                        name=f"sf_k{bank}_{stream}",
                    )
                )
                accs.append(
                    TmemAccResource(
                        cfg=cfg,
                        q_stream=stream % cfg.epi_stream_q,
                        uniform_weight=uniform_weight
                        if cutlass.const_expr(cfg.banked_raster)
                        else None,
                        sf_k=sf_k[-1],
                        pipeline_config=acc_cfg,
                        name=f"TmemAcc{bank}_{stream}",
                    )
                )
        for stream in cutlass.range_constexpr(cfg.epi_wg_kv):
            if cutlass.const_expr(cfg.has_store_wg):
                score_cfg = PipelineConfig.create_async_async_pipeline_cfg(
                    num_stages=cfg.num_score_ring_stages,
                    producer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, stream_threads
                    ),
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, 128
                    ),
                    cta_layout_vmnk=vmnk,
                )
                scores.append(
                    SmemOutResource(
                        cfg=cfg,
                        uniform_weight=uniform_weight,
                        pipeline_config=score_cfg,
                        name=f"SmemScore{stream}",
                    )
                )
        publish_alloc = None
        smem_outputs = []
        if cutlass.const_expr(cfg.publish_pipeline):
            for stream in cutlass.range_constexpr(
                1 if cfg.has_store_wg else cfg.epi_wg_kv
            ):
                smem_outputs.append(
                    SmemThrowawayOutResource(
                        cfg=cfg,
                        publish_warp=self.task_warps.publish.warp_idx,
                        capacity=capacity,
                        context_lens=context_lens,
                        index_counts=index_counts,
                        policy_values=policy_values,
                        tile_meta=tile_meta,
                        values=values,
                        uniform_weight=uniform_weight,
                        name=f"SmemOut{stream}",
                        pipeline_config=PipelineConfig.create_async_async_pipeline_cfg(
                            num_stages=2,
                            producer_group=pipeline.CooperativeGroup(
                                pipeline.Agent.Thread,
                                128 if cfg.has_store_wg else 128 * cfg.epi_wg_q,
                            ),
                            consumer_group=pipeline.CooperativeGroup(
                                pipeline.Agent.Thread, WARP_SIZE * cfg.epi_wg_q
                            ),
                            cta_layout_vmnk=vmnk,
                        ),
                    )
                )
        elif cutlass.const_expr(cfg.global_pooled and not cfg.buffered_store):
            publish_alloc = SmemAllocation(
                "candidate_staging",
                dtype=Int32,
                count=cfg.tile_q
                * 2
                * (cfg.publish_buffer_bytes + ThrowawayOutLayout.alignment_bytes)
                // 4,
                alignment=16,
            )
        gmem_out = self._make_output_resource(
            policy_values,
            cfg=cfg,
            values=values,
            index_counts=index_counts,
            tile_meta=tile_meta,
            policy_values=self._thresholds(policy_values),
            context_lens=context_lens,
            capacity=capacity,
            seg_cap=segment_capacity,
            publish_allocation=publish_alloc,
            uniform_weight=uniform_weight,
            name="GmemOut",
        )
        gmem_out.split_work_unit = split_work_unit
        buffered_out = None
        if cutlass.const_expr(cfg.buffered_store):
            buffered_out = SmemBufferedThrowawayOutResource(
                cfg,
                values=values,
                index_counts=index_counts,
                tile_meta=tile_meta,
                thresholds=policy_values,
                context_lens=context_lens,
                capacity=capacity,
                barrier_id=self.store_buffer_barrier,
                name="SmemBufferedOut",
            )
        stream_outputs = None
        # Banked raster attaches its exchange scratch to each stream, even a single one.
        if cutlass.const_expr(
            (cfg.accumulator_streams > 1 or cfg.banked_raster) and not cfg.has_store_wg
        ):
            stream_outputs = [gmem_out]
            for stream in cutlass.range_constexpr(1, cfg.accumulator_streams):
                stream_outputs.append(
                    GmemThrowawayOutResource(
                        cfg=cfg,
                        values=values,
                        index_counts=index_counts,
                        tile_meta=tile_meta,
                        policy_values=policy_values,
                        context_lens=context_lens,
                        capacity=capacity,
                        seg_cap=segment_capacity,
                        publish_allocation=publish_alloc,
                        uniform_weight=uniform_weight,
                        name=f"GmemOut{stream}",
                        split_work_unit=split_work_unit,
                    )
                )

        if cutlass.const_expr(cfg.banked_raster):
            for stream in cutlass.range_constexpr(cfg.epi_stream_q):
                if cutlass.const_expr(cfg.uses_raster_exchange):
                    stream_outputs[stream].exchange = SmemScoreTransposeResource(
                        cfg, name=f"Transpose{stream}"
                    )
                stream_outputs[stream].raster = schedule_meta
                stream_outputs[stream].segment_offsets = block_table

        qw_fork = None
        if cutlass.const_expr(not cfg.split_qw_pipelines):
            # Balanced SASS: both math tasks PHASECHK the same full barrier
            # with their own parity and ARRIVE on W's empty barrier. CUTLASS
            # 4.8's checker can count two waits from one task for one commit.
            qw_fork = PipelineGroup(
                name="QWFork",
                members=[smem_q, smem_w],
                mode=PipelineGroupMode.Fork,
                pipeline_config=PipelineConfig.create_tma_async_pipeline_cfg(
                    num_stages=cfg.num_q_stages,
                    num_bytes=cfg.q_stage_bytes + cfg.w_stage_bytes,
                    producer_group=single_thread_group,
                    consumer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, 1 + math_threads // WARP_SIZE
                    ),
                    cta_layout_vmnk=vmnk,
                ),
            )
        smem_allocator = SmemAllocator()
        if cutlass.const_expr(q_ready is not None):
            smem_allocator.add_resource(q_ready)
        if cutlass.const_expr(cfg.uses_raster_exchange):
            for output in stream_outputs:
                self._register_output_smem(smem_allocator, output)
        else:
            self._register_output_smem(smem_allocator, gmem_out)
        if cutlass.const_expr(buffered_out is not None):
            smem_allocator.add_resource(buffered_out)
        if cutlass.const_expr(cfg.publish_pipeline):
            for output in smem_outputs:
                smem_allocator.add_resource(output)
        elif cutlass.const_expr(cfg.global_pooled and buffered_out is None):
            smem_allocator.add(publish_alloc)
        if cutlass.const_expr(not cfg.split_qw_pipelines):
            smem_allocator.add_pipeline_group(qw_fork)
        for resource in (
            *smem_kv,
            smem_q,
            *scores,
            smem_w,
            *accs,
            *(sf_k if cutlass.const_expr(cfg.uses_separate_scale_pipeline) else []),
        ):
            smem_allocator.add_resource(resource)
        clc_slot_alloc = clc_ring_alloc = None
        if cutlass.const_expr(cfg.clc_queue):
            smem_allocator.add_resource(wq)
            gmem_meta.work_queue = wq
            # One claim response slot (one claim in flight) and the
            # next-item ring of cfg.clc_stages entries (q, begin, end, ok).
            clc_slot_alloc = smem_allocator.add(
                SmemAllocation(
                    "clc_response", dtype=cutlass.Int128, count=1, alignment=16
                )
            )
            clc_ring_alloc = smem_allocator.add(
                SmemAllocation(
                    "clc_ring", dtype=Int32, count=4 * cfg.clc_stages, alignment=16
                )
            )
        if cutlass.const_expr(cache_first_item):
            clc_ring_alloc = smem_allocator.add(
                SmemAllocation("initial_item", dtype=Int32, count=8, alignment=16)
            )
        tmem_ptr_alloc = smem_allocator.add_tmem_ptr(
            SmemAllocation(
                "tmem_ptr_i32", size_bytes=8, dtype=Int32, count=1, alignment=8
            )
        )
        smem_allocator.compute_layout()
        if cutlass.const_expr(cfg.global_pooled):
            # Include pipeline barriers as well as data rings/staging. CLC's
            # claim and item-ring barriers are allocated outside this arena.
            external_barriers = 0
            if cutlass.const_expr(cfg.clc_queue):
                external_barriers = (
                    2
                    * (cutlass.Int64.width // 8)
                    * (wq.claim_config.num_stages + wq.ring_config.num_stages)
                )
            shared_bytes = (
                (smem_allocator.total_smem_bytes + 7) // 8 * 8
                + smem_allocator.barrier_smem_bytes
                + external_barriers
            )
            if cutlass.const_expr(shared_bytes > cfg.smem_capacity):
                raise TacticRejected(
                    f"global staging and pipeline rings need {shared_bytes} shared "
                    f"bytes, exceeding the {cfg.smem_capacity}-byte budget"
                )
        if cutlass.const_expr(cfg.clc_queue):
            # Bind the load warp's claim exchange before the task manager
            # creates the queue.
            smem_allocator.allocate()
            wq.clc_slot = cute.make_ptr(
                cutlass.Int128,
                smem_allocator.get(clc_slot_alloc).data_ptr(),
                mem_space=cutlass.AddressSpace.smem,
                assumed_align=16,
            )
            wq.clc_ring = cute.make_tensor(
                cute.make_ptr(
                    Int32,
                    smem_allocator.get(clc_ring_alloc).data_ptr(),
                    mem_space=cutlass.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout(4 * cfg.clc_stages),
            )
        if cutlass.const_expr(cache_first_item):
            smem_allocator.allocate()
            wq.clc_ring = cute.make_tensor(
                cute.make_ptr(
                    Int32,
                    smem_allocator.get(clc_ring_alloc).data_ptr(),
                    mem_space=cutlass.AddressSpace.smem,
                    assumed_align=16,
                ),
                cute.make_layout(8),
            )
        tmem_allocator = TmemAllocator()
        for acc in accs:
            tmem_allocator.add_resource(acc)
        tmem_allocator.compute_layout()
        if cutlass.const_expr(tmem_allocator.total_tmem_columns > cfg.num_tmem_cols):
            # The kernel allocates cfg.num_tmem_cols (a power of two, the
            # accumulator ring); a resource layout past it would address
            # unallocated columns. Checked at trace time, so the cubin is
            # unchanged.
            raise TacticRejected(
                f"TMEM layout needs {tmem_allocator.total_tmem_columns} columns, "
                f"more than the {cfg.num_tmem_cols} the kernel allocates"
            )

        # Separate score and store tasks can fill the score ring before admission.
        # Direct publishers acquire in the prologue so row bounds and thresholds
        # can load while W becomes ready.
        pdl_output = cutlass.const_expr(
            cfg.pdl
            and cfg.has_store_wg
            and not self.wait_before_trigger
            and not wait_for_sampler_bounds
        )
        task_options = {}
        if cutlass.const_expr(q_ready is not None):
            task_options["q_ready"] = q_ready
        if cutlass.const_expr(pdl_output):
            task_options["pdl_wait"] = PdlWaitBarrier(
                name="PdlWait",
                waited=cutlass.Array(
                    cutlass.Boolean, 1, space=cutlass.AddressSpace.rmem
                ),
            )
        tasks, graph = self.task_factory(
            cfg,
            self.task_warps,
            wq,
            gmem_meta,
            smem_q,
            smem_w,
            smem_kv,
            accs,
            scores,
            buffered_out if buffered_out is not None else gmem_out,
            qw_fork,
            stream_outputs,
            smem_outputs,
            **task_options,
        )
        prefetch_pages = gmem_meta.prefetches_item_pages()
        prefetch_first_pages = prefetch_pages and wq._balanced_query_stride() == 1
        if cutlass.const_expr(cache_first_item and not inline_schedule):
            self._prepare_balanced_first_item(
                wq, gmem_meta, warp_idx, prefetch_first_pages
            )

        task_manager_cls = (
            TaskManager if _task_manager_verify_enabled() else _ProductionTaskManager
        )
        task_manager = task_manager_cls(
            tasks=tasks,
            resource_dependency_graph=graph,
            smem_allocator=smem_allocator,
            tmem_allocator=tmem_allocator,
            smem_capacity_bytes=cfg.smem_capacity,
            tmem_capacity_columns=cfg.tmem_columns,
            verbose=False,
            **iket_profiling(),
        )
        smem_allocator.allocate()
        tmem_ptr_smem = cute.make_ptr(
            Int32,
            smem_allocator.get(tmem_ptr_alloc).data_ptr(),
            cutlass.AddressSpace.smem,
        )
        # SASS serializes SYNCS.EXCH and UTCATOMSWS when warp 0 owns both.
        # A padding warp allocates independently; the init BAR publishes its pointer.
        if warp_idx == self.task_warps.padding.warp_idx:
            cute.arch.alloc_tmem(cfg.num_tmem_cols, tmem_ptr_smem)
            cute.arch.relinquish_tmem_alloc_permit()

        task_manager.setup_resources_and_tasks()
        if cutlass.const_expr(self.static_register_cap is not None):
            # SASS otherwise executes a decrease/increase at each role entry.
            # A CTA-wide pool needs neither operation when all role ceilings fit.
            for task in tasks:
                task.num_registers = None
        elif cutlass.const_expr(self.launch_thread_bound[0] != 0):
            # PTXAS requires each register action to start from the launch pool,
            # rather than the scheduler's unconstrained 64K-per-CTA estimate.
            for task in tasks:
                task.default_num_registers = (
                    self.ptxas_max_registers if self.min_blocks_per_mp > 1 else 96
                )

        if cutlass.const_expr(inline_schedule):
            # Read bounds after their producer and publish this CTA's range at
            # the same initialization fence used by the prepared-range path.
            self._prepare_pdl_dependents(policy_values)
            self.prepare_inline_sample_inputs(policy_values)
            self._prepare_balanced_first_item(
                wq, gmem_meta, warp_idx, prefetch_first_pages
            )

        init_cluster = cute.make_layout((1, 1, cfg.cluster_q, 1))
        pipeline.pipeline_init_arrive(init_cluster, is_relaxed=True)
        pipeline.pipeline_init_wait(init_cluster)

        if cutlass.const_expr(
            self.setup_before_dependency_wait and not inline_schedule
        ):
            self._prepare_pdl_dependents(policy_values)

        if cutlass.const_expr(
            cfg.pdl
            and not self.wait_before_trigger
            and not pdl_output
            and not wait_for_sampler_bounds
        ):
            # K1 acquires METADATA before triggering K2. Load and MMA can
            # use those inputs before the bulk-acquire fence orders admission and publication.
            if cutlass.const_expr(cfg.uses_separate_scale_pipeline):
                if (
                    warp_idx != self.task_warps.load.warp_idx
                    and warp_idx != self.task_warps.mma.warp_idx
                    and warp_idx != self.task_warps.load_sfk.warp_idx
                ):
                    wait_for_predecessor()
            else:
                if (
                    warp_idx != self.task_warps.load.warp_idx
                    and warp_idx != self.task_warps.mma.warp_idx
                ):
                    wait_for_predecessor()
                    if cutlass.const_expr(
                        cfg.cta_shards is None and cfg.ctas_per_sm == 2
                    ):
                        # SASS: trigger after the acquire so K3 can launch as CLC drains.
                        launch_dependents()

        clear_headers = cutlass.const_expr(
            not skip_empty_headers
            and (
                cfg.has_store_wg
                or cfg.queries_per_epi_wg != 1
                or cfg.kv_splits != 1
                or cfg.prepared_sample_ranges
                or cfg.inline_balanced
            )
        )
        if cutlass.const_expr(clear_headers and not pdl_output):
            self._initialize_empty_headers(gmem_out, wq, num_tiles, warp_idx, False)

        if cutlass.const_expr(prefetch_first_pages):
            if warp_idx == self.task_warps.load.warp_idx:
                gmem_meta.consume_first_item(Int32(wq.clc_ring[0]))

        # SASS: only the unit-scale half selector has boundary scoring to
        # set up. Otherwise an early PREEXIT leaves K3 waiting on K2's stores.
        early_selector = cutlass.const_expr(
            pdl_output
            and cfg.inline_balanced
            and cfg.warp_local_store
            and cfg.math_mode == "native_fp16"
            and not cfg.rescale_q
        )
        if cutlass.const_expr(early_selector):
            # SASS: move PREEXIT off the final CTA barrier. The padding warp
            # acquires K1 even on empty tiles; K3 still acquires K2 before reads.
            if warp_idx == self.task_warps.padding.warp_idx:
                wait_for_predecessor()
                launch_dependents()

        task_manager.run()
        if cutlass.const_expr(clear_headers and pdl_output and not cfg.global_pooled):
            self._initialize_empty_headers(gmem_out, wq, num_tiles, warp_idx, True)

        # The math warpgroups are the last TMEM readers.
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        if (warp_idx < self.task_warps.math_warps) | (
            warp_idx == self.task_warps.padding.warp_idx
        ):
            prims.barrier_cta_sync(
                barrier_id=self.tmem_dealloc_barrier,
                thread_count=math_threads + WARP_SIZE,
            )
            if warp_idx == self.task_warps.padding.warp_idx:
                tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_ptr_smem)
                cute.arch.dealloc_tmem(tmem_ptr, cfg.num_tmem_cols)

        if cutlass.const_expr(cfg.cluster_q > 1):
            # Peer CTAs may still complete DSMEM empty-barrier arrives into this CTA's SMEM.
            prims.barrier_cluster_arrive()
            prims.barrier_cluster_wait()

        self.finalize_output(gmem_out, smem_allocator)

        if cutlass.const_expr(cfg.global_pooled and cfg.pdl and not early_selector):
            cute.arch.barrier()
            launch_dependents()


class PrimsTSFP8MQASelectiveLogitsKernel(_PrimsTSCandidateKernelBase):
    """Segmented candidate scorer with lane-local, pooled or warp-ranked
    publication on 32/64/128-key pages or contiguous KV. The tile and
    publication contract select the epilogue layout; each query-row
    warpgroup publishes to its warp-ranked segments.
    """

    @property
    def static_register_cap(self) -> Optional[int]:
        cap = super().static_register_cap
        cfg = self.cfg
        if (
            cap is None
            or type(self) is not PrimsTSFP8MQASelectiveLogitsKernel
            or not cfg.page_size
            or cfg.next_n is None
            or not cfg.pdl
            or cfg.tile_kv <= cfg.mma_m
        ):
            return cap

        from cutlass.cute.arch import WARPS_PER_WARPGROUP

        from .sample.attn_score_sample_max_ctas_kernel import (
            _WIDE_REFERENCE_PROPOSAL_REGISTER_CAP,
        )

        # Leave room for one two-warpgroup proposal CTA beside the scorer.
        proposal_threads = 2 * WARPS_PER_WARPGROUP * WARP_SIZE
        reserved = proposal_threads * _WIDE_REFERENCE_PROPOSAL_REGISTER_CAP
        resident_cap = (
            AttnScoreArchitectures.default.registers_per_sm - reserved
        ) // self.threads
        granularity = AttnScoreArchitectures.default.register_granularity
        return min(cap, resident_cap // granularity * granularity)

    @property
    def ptxas_override_directives(self) -> bool:
        return self.static_register_cap != super().static_register_cap

    def __repr__(self):
        # CuTe includes the callable representation in its compiled symbol.
        return self.cfg.variant_name

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        phys_block_kv: int,
        num_sms: int,
        capacity: int,
        split_kv: Union[int, str],
        num_count_segments: Optional[int] = None,
        count_segment_span: Optional[int] = None,
        candidate_uses_causal_bounds: bool = True,
        math_mode: str = "relu_strict",
        uniform_query_weight: bool = False,
        tiling: AttnScoreTiling = ATTN_SCORE_TILING,
        math_registers: Optional[int] = None,
        store_registers: Optional[int] = None,
        specialized_registers: Optional[int] = None,
        sched_mode: Optional[str] = None,
        sched_reverse_q: Optional[bool] = None,
        store_warpgroup: Optional[bool] = None,
        tactic: Optional[AttnScoreTactic] = None,
        arch: Optional[AttnScoreArch] = None,
        query_group_multiquery: bool = False,
        banked_candidates: bool = False,
        global_pooled: bool = False,
        schedule_has_sentinel: bool = False,
        next_n: Optional[int] = None,
        pdl: bool = False,
    ):
        arch = arch or AttnScoreArchitectures.default
        # The balanced schedule splits rows itself; its static split count is 1.
        kv_splits = 1 if split_kv == "auto" else split_kv
        if tactic is not None:
            tiling = tactic.apply_to_tiling(tiling)
        count_segment_span, num_count_segments = AttnScoreConfig.resolve_count_layout(
            global_pooled, count_segment_span, num_count_segments
        )
        layout = candidate_epi_wg(
            num_heads,
            head_dim,
            tiling.tile_q,
            kv_splits,
            num_count_segments,
            count_segment_span,
            query_group_multiquery=query_group_multiquery or banked_candidates,
            global_pooled=global_pooled,
            query_warpgroups=tactic.query_warpgroups() if tactic is not None else None,
            kv_streams=tactic.epi_wg_kv if tactic is not None else None,
        )
        if layout is None:
            # One cursor per writer: one segment per lane and split
            # (lane-local), per row and split (pooled), or per warp of the
            # query row's warpgroup.
            raise TacticRejected(
                "PrimsTS candidate scorer publishes 32 lane-local segments or "
                "one pooled segment per split, or four warp segments of a "
                "query row per split"
            )
        epi_wg_kv, epi_wg_q = layout
        requested_store = (
            tactic.store_warpgroup
            if tactic is not None and tactic.store_warpgroup is not None
            else store_warpgroup
        )
        workload = WorkloadKey(
            scorer="candidate",
            num_heads=num_heads,
            head_dim=head_dim,
            tile_q=tiling.tile_q,
            epi_wg_kv=epi_wg_kv,
            epi_wg_q=epi_wg_q,
            split_kv=kv_splits,
            num_count_segments=num_count_segments,
            count_segment_span=count_segment_span,
        )
        direct = epi_wg_kv == 1 or requested_store is False
        if direct:
            if epi_wg_kv == 1 and tiling.tile_q == epi_wg_q and epi_wg_q > 1:
                tiling = replace(QUERY_GROUP_CANDIDATE_TILING, tile_q=tiling.tile_q)
            # 640 threads launch at the 96-register cap (ptxas_max_registers).
            # setmaxnreg moves registers within that CTA pool from the
            # producer group to the four math warp groups: (4 * 112 + 32) *
            # 128 = 640 * 96. No store warpgroup.
            default_registers = (112, None, 32)
            causal_bounds = False
        else:
            # The hand-scheduled store-warp kernel's budgets.
            default_registers = AttnScoreConfig.CANDIDATE_REGISTERS
            if epi_wg_q > 1 or epi_wg_kv > 1:
                default_registers = candidate_role_registers(
                    workload,
                    store_warpgroup=True,
                    blocks_per_epi_wg=(
                        tactic.stage_unroll
                        * (tactic.tile_kv or tiling.mma_m)
                        // (epi_wg_kv * tiling.mma_m)
                        if tactic is not None and tactic.stage_unroll is not None
                        else 1
                    ),
                )
            causal_bounds = candidate_uses_causal_bounds
        if requested_store is True and epi_wg_kv == 1:
            default_registers = candidate_role_registers(
                workload,
                store_warpgroup=True,
                # Explicit False remains False after config resolution; None
                # preserves the prepared register split of default routes.
                buffered_store=tactic.buffered_store if tactic is not None else None,
                tmem_ld_width=tiling.tmem_ld_width,
            )
        if tactic is not None:
            if math_registers is None and tactic.math_registers is not None:
                math_registers = tactic.math_registers
            if (
                specialized_registers is None
                and tactic.specialized_registers is not None
            ):
                specialized_registers = tactic.specialized_registers
        if math_registers is None:
            math_registers = default_registers[0]
            if global_pooled and direct and requested_store is not True:
                # SASS keeps cached weights and record-publication phase state in registers.
                publication_registers = 64
                warps = _assign_task_warps(epi_wg_q, epi_wg_kv, False, True)
                math_groups = warps.math_warps // 4
                consumer_groups = warps.publish_warps // 4
                producer_registers = (
                    default_registers[2]
                    if specialized_registers is None
                    else specialized_registers
                )
                launch_groups = warps.threads // 128
                launch_registers = min(96, (65536 // (128 * launch_groups)) // 8 * 8)
                pool_limit = (
                    (
                        min(launch_registers * launch_groups, 65536 // 128)
                        - producer_registers
                        - max(64, producer_registers) * consumer_groups
                    )
                    // math_groups
                    // 8
                    * 8
                )
                math_registers = min(math_registers + publication_registers, pool_limit)
        if store_registers is None:
            store_registers = default_registers[1]
        if specialized_registers is None:
            specialized_registers = default_registers[2]
        if tactic is not None:
            tiling = tactic.apply_to_tiling(tiling)
            if tactic.sched_mode is not None:
                sched_mode = tactic.sched_mode
            if tactic.sched_reverse_q is not None:
                sched_reverse_q = tactic.sched_reverse_q
        if (
            phys_block_kv not in (0, 32, 64, 128)
            or tiling.mma_m != AttnScoreConfig.mma_m
            or head_dim != 128
        ):
            raise TacticRejected(
                "PrimsTS candidate scorer requires 32/64/128-key pages or "
                "contiguous KV (page size 0), and head_dim 128"
            )
        if kv_splits not in (1, 2, 4, 8, 16, 32, 64):
            raise TacticRejected(
                "candidate split_kv must be 1, 2, 4, 8, 16, 32, 64 or 'auto'"
            )
        if not global_pooled and capacity % num_count_segments:
            raise TacticRejected("capacity must be divisible by the segment count")
        if tiling.tmem_ld_width not in (16, 32, 64):
            raise TacticRejected("tmem_ld_width must be 16, 32 or 64 FP32 columns")
        tile_kv = (tactic.tile_kv if tactic is not None else None) or tiling.mma_m
        unroll_blocks = max(epi_wg_kv, 2)
        if banked_candidates and epi_wg_kv == 1 and tiling.tile_q == epi_wg_q:
            # Cycle the full KV ring for dedicated query-row epilogues.
            unroll_blocks = max(
                unroll_blocks, 1 << (tiling.num_kv_stages.bit_length() - 1)
            )
        weight_in_smem = tactic.weight_in_smem if tactic is not None else None
        if weight_in_smem is None and requested_store is True and epi_wg_kv == 1:
            weight_in_smem = (
                tiling.tile_q * num_heads // epi_wg_q + num_heads >= math_registers
            )
        self.num_sms = num_sms
        overrides = {
            name: value
            for name in (
                "cluster_q",
                "early_store_reservation",
                "inline_balanced",
                "interleave_mma_scales",
                "k_scale_load_role",
                "pad_q_collectors",
                "precompute_store_bounds",
                "publish_buffer_bytes",
                "publish_pipeline",
                "scale_before_kv_wait",
                "skip_popc",
                "split_qw_pipelines",
                "static_register_pool",
                "warp_local_store",
            )
            if (value := getattr(tactic, name, None)) is not None
        }
        self.cfg = AttnScoreConfig(
            **overrides,
            uniform_query_weight=uniform_query_weight,
            epi_wg_kv=epi_wg_kv,
            epi_wg_q=epi_wg_q,
            num_heads=num_heads,
            head_dim=head_dim,
            tile_q=tiling.tile_q,
            tmem_ld_wait=tiling.tmem_ld_wait,
            tmem_ld_width=tiling.tmem_ld_width,
            num_q_stages=tiling.num_q_stages,
            num_w_stages=tactic.num_w_stages if tactic is not None else None,
            num_kv_stages=tiling.num_kv_stages,
            num_umma_stages=tiling.num_umma_stages,
            count_segment_span=count_segment_span,
            banked_candidates=banked_candidates,
            buffered_store=tactic.buffered_store if tactic is not None else None,
            store_warps_kv=tactic.store_warps_kv if tactic is not None else None,
            store_warps_q=tactic.store_warps_q if tactic is not None else None,
            global_pooled=global_pooled,
            schedule_has_sentinel=schedule_has_sentinel,
            next_n=next_n,
            pdl=pdl,
            split_kv=split_kv,
            causal_bounds=causal_bounds,
            math_mode=_validate_math_mode(math_mode),
            # Checked above against AttnScoreConfig.mma_m (the selective
            # tiling keeps its own constant; the two must agree).
            mma_m=tiling.mma_m,
            smem_capacity=arch.smem_capacity,
            tmem_columns=arch.tmem_columns,
            math_registers=math_registers,
            store_registers=store_registers,
            specialized_registers=specialized_registers,
            tile_kv=tile_kv,
            stage_unroll=(
                tactic.stage_unroll
                if tactic is not None and tactic.stage_unroll is not None
                # Visit every stream and give a single 128-key stream its paired
                # score blocks. The scheduler's item length is a launch argument.
                else max(1, unroll_blocks * tiling.mma_m // tile_kv)
            ),
            sched_mode=sched_mode,
            sched_reverse_q=sched_reverse_q,
            page_size=phys_block_kv,
            query_interleaved=(
                tactic.query_interleaved if tactic is not None else None
            ),
            relu_alu_count=(tactic.relu_alu_count or 0) if tactic is not None else 0,
            relu_alu_period=(tactic.relu_alu_period or 0) if tactic is not None else 0,
            relu_alu_slot_period=(
                (tactic.relu_alu_slot_period or 0) if tactic is not None else 0
            ),
            num_scale_stages=(tactic.num_scale_stages if tactic is not None else None),
            weight_in_smem=weight_in_smem,
            store_warpgroup=requested_store,
        )
        if self.cfg.num_count_segments != num_count_segments:
            # The caller's counts buffer fixes the count; the chosen topology
            # must derive the same one.
            raise TacticRejected(
                f"the {self.cfg.num_count_segments} count segments of the chosen "
                f"topology differ from the caller's {num_count_segments}"
            )
        if self.cfg.epi_wg_kv > 2 and (
            tactic is None or tactic.num_umma_stages is None
        ):
            self.cfg = replace(
                self.cfg, num_umma_stages=self.cfg.budgeted_umma_stages()
            )
        self._assign_tasks()
        self._validate_store_layout()
        self._init_named_barriers()
