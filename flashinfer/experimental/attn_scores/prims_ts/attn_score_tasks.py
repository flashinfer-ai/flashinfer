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

"""Task and schedule construction."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.pipeline_group import PipelineGroup
from cutlass.experimental.task_scheduling.resources import MemoryResource
from cutlass.experimental.task_scheduling.schedule_builder import (
    Schedule,
    domain_loop,
    schedule,
    when_false,
    when_true,
    work_tile_loop,
)
from cutlass.experimental.task_scheduling.task import Task

from flashinfer.prims_ts.pdl_resources import PdlWaitBarrier
from .attn_score_config import AttnScoreConfig, TacticRejected
from .gmem_meta_resources import GmemMetaResource
from .gmem_out_resources import GmemThrowawayOutResource
from .smem_k_resources import SmemKResource
from .smem_misc_resources import AttnScoreWorkQueue
from .smem_out_resources import (
    SmemBufferedThrowawayOutResource,
    SmemOutResource,
    SmemThrowawayOutResource,
)
from .smem_q_resources import SmemQResource
from .smem_w_resources import SmemWResource
from .tmem_acc_resources import TmemAccResource, _reuse_q_collectors


@dataclass(frozen=True)
class _TaskWarpAssignment:
    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Consecutive warps the task occupies.
    num_warps: int
    # First warp of the task.
    warp_idx: int


@dataclass(frozen=True)
class _TaskWarpAssignments:
    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Q, W and K load warp.
    load: _TaskWarpAssignment
    # K-scale load warp; None when the MMA warp loads the scales.
    load_sfk: _TaskWarpAssignment | None
    # Score math warpgroups: one entry per group, or one entry spanning them all.
    math: tuple[_TaskWarpAssignment, ...]
    # UMMA issue warp.
    mma: _TaskWarpAssignment
    # Idle warps that complete the load warpgroup.
    padding: _TaskWarpAssignment
    # Publish-pipeline warps; None without a publish pipeline.
    publish: _TaskWarpAssignment | None
    # Idle warps that complete the publish warpgroup; None when it is full.
    publish_padding: _TaskWarpAssignment | None
    # Store warpgroup; None without one.
    store: _TaskWarpAssignment | None

    @property
    def threads(self) -> int:
        assignments = (
            *self.math,
            self.load,
            self.mma,
            self.padding,
            self.load_sfk,
            self.store,
            self.publish,
            self.publish_padding,
        )
        assignments = tuple(task for task in assignments if task is not None)
        # Tasks occupy disjoint contiguous slots; launches allocate whole warpgroups.
        end = 0
        for task in assignments:
            if task.warp_idx != end or task.num_warps <= 0:
                raise TacticRejected(
                    "task warp assignments must cover consecutive warps"
                )
            end += task.num_warps
        return (
            ((end + WARPS_PER_WARPGROUP - 1) // WARPS_PER_WARPGROUP)
            * WARPS_PER_WARPGROUP
            * WARP_SIZE
        )

    @property
    def math_warps(self) -> int:
        return sum(task.num_warps for task in self.math)

    @property
    def queue_threads(self) -> int:
        # Padding tasks never advance the CLC work queue.
        return WARP_SIZE * sum(
            task.num_warps
            for task in (
                *self.math,
                self.load,
                self.mma,
                self.load_sfk,
                self.store,
                self.publish,
            )
            if task is not None
        )

    @property
    def publish_warps(self) -> int:
        return sum(
            task.num_warps
            for task in (self.publish, self.publish_padding)
            if task is not None
        )


def _assign_task_warps(
    epi_wg_q: int,
    epi_wg_kv: int,
    has_store_wg: bool,
    publish_pipeline: bool,
    load_sfk: bool = False,
) -> _TaskWarpAssignments:
    math_groups = epi_wg_q * epi_wg_kv
    if epi_wg_kv > 1:
        math = tuple(
            _TaskWarpAssignment(
                warp_idx=WARPS_PER_WARPGROUP * group, num_warps=WARPS_PER_WARPGROUP
            )
            for group in range(math_groups)
        )
    else:
        math = (
            _TaskWarpAssignment(
                warp_idx=0, num_warps=WARPS_PER_WARPGROUP * math_groups
            ),
        )
    load = WARPS_PER_WARPGROUP * math_groups
    publish = load + WARPS_PER_WARPGROUP + WARPS_PER_WARPGROUP * int(has_store_wg)
    publish_padding = (-epi_wg_q) % WARPS_PER_WARPGROUP
    return _TaskWarpAssignments(
        math=math,
        load=_TaskWarpAssignment(warp_idx=load, num_warps=1),
        mma=_TaskWarpAssignment(warp_idx=load + 1, num_warps=1),
        padding=_TaskWarpAssignment(warp_idx=load + 2, num_warps=1 if load_sfk else 2),
        load_sfk=_TaskWarpAssignment(warp_idx=load + 3, num_warps=1)
        if load_sfk
        else None,
        store=_TaskWarpAssignment(
            warp_idx=load + WARPS_PER_WARPGROUP, num_warps=WARPS_PER_WARPGROUP
        )
        if has_store_wg
        else None,
        publish=_TaskWarpAssignment(warp_idx=publish, num_warps=epi_wg_q)
        if publish_pipeline
        else None,
        publish_padding=_TaskWarpAssignment(
            warp_idx=publish + epi_wg_q, num_warps=publish_padding
        )
        if publish_pipeline and publish_padding
        else None,
    )


class _ItemDomainTask(Task):
    """Iterate the KV stages in the work item."""

    def get_domain(self, tile_coord: cute.Coord) -> Int32:
        return Int32(tile_coord[2]) - Int32(tile_coord[1])


# NOTE: annotate the types of all arguments and return value

# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


def _work_queue_tail(wq: AttnScoreWorkQueue) -> None:
    wq.wait()
    wq.get_and_advance_work_tile()
    wq.release()


def _create_tasks(
    cfg: AttnScoreConfig,
    warps: _TaskWarpAssignments,
    wq: AttnScoreWorkQueue,
    gmem_meta: GmemMetaResource,
    smem_q: SmemQResource,
    smem_w: SmemWResource,
    smem_kv: list[SmemKResource],
    accs: list[TmemAccResource],
    scores: list[SmemOutResource],
    gmem_out: GmemThrowawayOutResource | SmemBufferedThrowawayOutResource,
    qw_fork: Optional[PipelineGroup] = None,
    stream_outputs: Optional[list[GmemThrowawayOutResource]] = None,
    smem_outputs: Optional[list[SmemThrowawayOutResource]] = None,
    pdl_wait: Optional[PdlWaitBarrier] = None,
) -> tuple[list[Task], dict[MemoryResource, list[MemoryResource]]]:
    """Build the task list; ``accs``/``scores`` hold one resource per stream."""

    def stage_scope(queue: AttnScoreWorkQueue, stage: int):
        if not cfg.skips_work_item_tail or stage == 0:
            return nullcontext()
        return when_true(queue.stage_is_live(stage=stage))

    streams = cfg.epi_wg_kv
    banks = cfg.accumulator_banks

    def stream_accs(stream: int) -> list[TmemAccResource]:
        return [accs[bank * streams + stream] for bank in range(banks)]

    load_scales = cfg.k_scale_load_role == "load"
    interleave_scales = (
        cfg.interleave_mma_scales
        and streams == 1
        and cfg.blocks_per_unit > 1
        and not load_scales
    )
    scale_rings = [acc.sf_k for acc in accs] if load_scales else []

    def stream_math_resources(stream: int) -> list[MemoryResource]:
        accumulators = stream_accs(stream)
        return accumulators + (
            [acc.sf_k for acc in accumulators] if load_scales else []
        )

    prefetch_pages = gmem_meta.prefetches_item_pages()
    q_ref, w_ref = smem_q, smem_w
    if cutlass.const_expr(not cfg.split_qw_pipelines):
        q_ref, w_ref = getattr(qw_fork, smem_q.name), getattr(qw_fork, smem_w.name)
    # CLC: the generic store task also waits on W per item (None keeps the
    # off-state schedules unchanged; a schedule argument may not be None).
    store_w = w_ref if cfg.clc_queue else None
    output_dependency = [pdl_wait] if pdl_wait is not None else []

    def output_wait(resources: tuple[MemoryResource, ...]) -> PdlWaitBarrier | None:
        if pdl_wait is not None:
            wait = resources[-1]
            wait.init_wait_state()
            return wait
        return None

    def acquire_output(wait: Optional[PdlWaitBarrier]) -> None:
        if wait is not None:
            wait.wait_griddep()

    def acquire_before_completion(wait: Optional[PdlWaitBarrier]) -> None:
        # An empty CTA still orders K1 before the K2 completion seen by K3.
        # The task's acquire flag lets CTAs that published skip this wait.
        if cfg.global_pooled:
            acquire_output(wait)

    @schedule
    def load_schedule(
        gmem_meta: GmemMetaResource,
        *resources: MemoryResource,
    ) -> None:
        q, w, queue = resources[:3]
        kvs = resources[3 : 3 + cfg.kv_banks]
        with work_tile_loop(queue):
            if cfg.clc_queue:
                # An item without a KV unit claims the next item here.
                gmem_meta.clc_claim_empty()
            query_start = gmem_meta.item_query_start()
            if cutlass.const_expr(cfg.split_qw_pipelines):
                q.acquire()
                q.load_q(query_start=query_start)
                q.commit()
                w.acquire()
                w.load_w(query_start=query_start)
                w.commit()
            else:
                qw = resources[3 + cfg.kv_banks]
                q.acquire()
                w.acquire()
                q.load_q(query_start=query_start)
                w.load_w(query_start=query_start)
                qw.commit()
            if cutlass.const_expr(prefetch_pages):
                # SASS groups Q-row and KV metadata LDGs on one scoreboard.
                # Issue Q/W TMA before the page gather can delay its R2UR.
                gmem_meta.prefetch_item_pages()
            with domain_loop(
                0,
                _ItemDomainTask.get_domain,
                cfg.stage_unroll,
                unroll=None if cfg.skips_work_item_tail else cfg.num_kv_stages,
            ) as dl:
                if cfg.clc_queue:
                    # Claim the next item in the item's last KV iteration
                    # only: the framework peels that iteration, so the
                    # steady-state loop carries no CLC code. The issue
                    # precedes the iteration's KV loads, the harvest (below)
                    # follows them.
                    with dl.last_iter():
                        gmem_meta.clc_issue()
                for stage in range(cfg.stage_unroll):
                    with stage_scope(queue, stage):
                        kv = kvs[stage % cfg.kv_banks]
                        kv.acquire()
                        for block in range(cfg.blocks_per_unit):
                            page = gmem_meta.block_page(
                                stream=stage * cfg.blocks_per_unit + block,
                                prefetched=prefetch_pages,
                            )
                            kv.load_kv(page=page, block=block)
                        kv.commit()
                if cfg.clc_queue:
                    with dl.last_iter():
                        gmem_meta.clc_harvest()
            _work_queue_tail(queue)

    @schedule
    def load_sfk_schedule(
        gmem_meta: GmemMetaResource,
        queue: AttnScoreWorkQueue,
        *scales: MemoryResource,
    ) -> None:
        with work_tile_loop(queue):
            with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                for stage in range(cfg.stage_unroll):
                    with stage_scope(queue, stage):
                        for stream in range(streams):
                            if cfg.stage_has_stream(stage, stream):
                                scales[
                                    cfg.stage_accumulator_bank(stage) * streams + stream
                                ].acquire()
                        for block in range(cfg.blocks_per_unit):
                            page = gmem_meta.block_page(
                                stream=stage * cfg.blocks_per_unit + block
                            )
                            stream = (stage * cfg.blocks_per_unit + block) % streams
                            scales[
                                cfg.stage_accumulator_bank(stage) * streams + stream
                            ].load(page=page, block=block // streams)
                        for stream in range(streams):
                            if cfg.stage_has_stream(stage, stream):
                                scales[
                                    cfg.stage_accumulator_bank(stage) * streams + stream
                                ].commit()
            _work_queue_tail(queue)

    @schedule
    def mma_schedule(
        gmem_meta: GmemMetaResource,
        q: SmemQResource,
        *rest: MemoryResource,
    ) -> None:
        kvs = rest[: cfg.kv_banks]
        acc = rest[cfg.kv_banks : cfg.kv_banks + streams * banks]
        queue = rest[cfg.kv_banks + streams * banks]
        for bank in range(banks):
            for stream in range(streams):
                acc[bank * streams + stream].init_mma_state()
        with work_tile_loop(queue):
            q.wait()
            q_desc = q.mma_desc()
            with domain_loop(
                0, _ItemDomainTask.get_domain, cfg.stage_unroll
            ) as mma_domain:
                for stage in range(cfg.stage_unroll):
                    with stage_scope(queue, stage):
                        kv = kvs[stage % cfg.kv_banks]
                        kv.try_wait()
                        for stream in range(streams):
                            if cfg.stage_has_stream(stage, stream):
                                acc[
                                    cfg.stage_accumulator_bank(stage) * streams + stream
                                ].try_acquire()
                        if not cfg.scale_before_kv_wait:
                            kv.wait()
                        for block in range(cfg.blocks_per_unit):
                            stream = (stage * cfg.blocks_per_unit + block) % streams
                            if not load_scales and (
                                not interleave_scales or block < streams
                            ):
                                page = gmem_meta.block_page(
                                    stream=stage * cfg.blocks_per_unit + block
                                )
                            if block < streams:
                                acc[
                                    cfg.stage_accumulator_bank(stage) * streams + stream
                                ].acquire()
                            if not load_scales and (
                                not interleave_scales or block < streams
                            ):
                                acc[
                                    cfg.stage_accumulator_bank(stage) * streams + stream
                                ].load_scale(page=page, block=block // streams)
                        if cfg.scale_before_kv_wait:
                            kv.wait()
                        for block in range(cfg.blocks_per_unit):
                            stream = (stage * cfg.blocks_per_unit + block) % streams
                            if interleave_scales and block >= streams:
                                page = gmem_meta.block_page(
                                    stream=stage * cfg.blocks_per_unit + block
                                )
                                acc[
                                    cfg.stage_accumulator_bank(stage) * streams + stream
                                ].load_scale(page=page, block=block // streams)
                            kv_desc = kv.mma_desc(block=block)
                            if (
                                _reuse_q_collectors(cfg)
                                and not cfg.skips_work_item_tail
                            ):
                                target = acc[stream]
                                if stage == 0 and block == 0:
                                    with mma_domain.first_iter():
                                        target.mma(
                                            q_desc=q_desc,
                                            kv_desc=kv_desc,
                                            block=block // streams,
                                            collector_op=prims.Tcgen05MMACollectorOp.FILL,
                                        )
                                    target.mma(
                                        q_desc=q_desc,
                                        kv_desc=kv_desc,
                                        block=block // streams,
                                        collector_op=prims.Tcgen05MMACollectorOp.USE,
                                        skip_first=True,
                                    )
                                elif (
                                    stage + 1 == cfg.stage_unroll
                                    and block + 1 == cfg.blocks_per_unit
                                ):
                                    with mma_domain.last_iter():
                                        target.mma(
                                            q_desc=q_desc,
                                            kv_desc=kv_desc,
                                            block=block // streams,
                                            collector_op=prims.Tcgen05MMACollectorOp.LASTUSE,
                                        )
                                    target.mma(
                                        q_desc=q_desc,
                                        kv_desc=kv_desc,
                                        block=block // streams,
                                        collector_op=prims.Tcgen05MMACollectorOp.USE,
                                        skip_last=True,
                                    )
                                else:
                                    target.mma(
                                        q_desc=q_desc,
                                        kv_desc=kv_desc,
                                        block=block // streams,
                                        collector_op=prims.Tcgen05MMACollectorOp.USE,
                                    )
                            elif _reuse_q_collectors(cfg):
                                acc[
                                    cfg.stage_accumulator_bank(stage) * streams + stream
                                ].mma(
                                    q_desc=q_desc,
                                    block=block // streams,
                                    kv_desc=kv_desc,
                                    stage=stage,
                                    collector_op=prims.Tcgen05MMACollectorOp.USE,
                                    manage_collector=True,
                                    first_block=stage == 0 and block == 0,
                                    last_block=block + 1 == cfg.blocks_per_unit,
                                )
                            else:
                                acc[
                                    cfg.stage_accumulator_bank(stage) * streams + stream
                                ].mma(
                                    q_desc=q_desc,
                                    block=block // streams,
                                    kv_desc=kv_desc,
                                )
                        for stream in range(streams):
                            if cfg.stage_has_stream(stage, stream):
                                acc[
                                    cfg.stage_accumulator_bank(stage) * streams + stream
                                ].commit()
                        kv.release()
            q.release()
            _work_queue_tail(queue)

    def generic_math_schedule(stream: int):
        @schedule
        def stream_math_schedule(
            w: SmemWResource,
            score: SmemOutResource,
            queue: AttnScoreWorkQueue,
            *resources: MemoryResource,
        ) -> None:
            acc = resources[:banks]
            scales = resources[banks:]
            for bank in range(banks):
                acc[bank].init_math_state()
            with work_tile_loop(queue):
                w.wait()
                # Keep W until its last reduction use completes before slot refill.
                if cfg.smem_weights:
                    # Shared weights are read per head group.
                    weights = w.stage_address()
                else:
                    weights = w.load_weights()
                with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                    score.acquire()
                    for stage in range(cfg.stage_unroll):
                        if cfg.stage_has_stream(stage, stream):
                            with stage_scope(queue, stage):
                                bank = cfg.stage_accumulator_bank(stage)
                                acc[bank].wait()
                                if load_scales:
                                    scales[bank].wait()
                                if cfg.tmem_ld_wait == "eager":
                                    # Free the accumulator before any math.
                                    fragment, stage_scales = acc[bank].load_stage()
                                    acc[bank].fence_reads()
                                    acc[bank].release()
                                    for block in range(cfg.blocks_per_epi_wg):
                                        if load_scales:
                                            stage_scales = scales[bank].read(
                                                block=block
                                            )
                                        score.reduce_store_fragment(
                                            fragment=fragment,
                                            scales=stage_scales,
                                            weights=weights,
                                            block=stage * cfg.blocks_per_unit // streams
                                            + block,
                                            local=block,
                                        )
                                    if load_scales:
                                        scales[bank].release()
                                    continue
                                for block in range(cfg.blocks_per_epi_wg):
                                    if load_scales:
                                        scale = scales[bank].read(block=block)
                                    else:
                                        scale = acc[bank].read_scale(block=block)
                                    lanes = acc[bank].acc_lanes(block=block)
                                    score.reduce_store(
                                        acc_lanes=lanes,
                                        scale=scale,
                                        weights=weights,
                                        block=stage * cfg.blocks_per_unit // streams
                                        + block,
                                    )
                                if load_scales:
                                    scales[bank].release()
                                acc[bank].fence_reads()
                                acc[bank].release()
                    score.commit()
                w.release()
                _work_queue_tail(queue)

        return stream_math_schedule

    @schedule
    def single_stream_math_schedule(
        w: SmemWResource,
        score: SmemOutResource,
        queue: AttnScoreWorkQueue,
        *resources: MemoryResource,
    ) -> None:
        acc = resources[:banks]
        scales = resources[banks:]
        for bank in range(banks):
            acc[bank].init_math_state()
        with work_tile_loop(queue):
            w.wait()
            if cfg.smem_weights:
                weights = w.stage_address()
            else:
                weights = w.load_weights()
            with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                score.acquire()
                for stage in range(cfg.stage_unroll):
                    with stage_scope(queue, stage):
                        bank = cfg.stage_accumulator_bank(stage)
                        acc[bank].wait()
                        if load_scales:
                            scales[bank].wait()
                        if cfg.tmem_ld_wait == "eager":
                            # Free the accumulator before any math.
                            fragment, stage_scales = acc[bank].load_stage()
                            acc[bank].fence_reads()
                            acc[bank].release()
                            for block in range(cfg.blocks_per_epi_wg):
                                if load_scales:
                                    stage_scales = scales[bank].read(block=block)
                                score.reduce_store_fragment(
                                    fragment=fragment,
                                    scales=stage_scales,
                                    weights=weights,
                                    block=stage * cfg.blocks_per_epi_wg + block,
                                    local=block,
                                )
                            if load_scales:
                                scales[bank].release()
                            continue
                        for block in range(cfg.blocks_per_epi_wg):
                            if load_scales:
                                scale = scales[bank].read(block=block)
                            else:
                                scale = acc[bank].read_scale(block=block)
                            lanes = acc[bank].acc_lanes(block=block)
                            score.reduce_store(
                                acc_lanes=lanes,
                                scale=scale,
                                weights=weights,
                                block=stage * cfg.blocks_per_epi_wg + block,
                            )
                        if load_scales:
                            scales[bank].release()
                        acc[bank].fence_reads()
                        acc[bank].release()
                score.commit()
            w.release()
            _work_queue_tail(queue)

    peel_store_bounds = (
        isinstance(gmem_out, SmemBufferedThrowawayOutResource)
        and not cfg.precompute_store_bounds
    )

    def append_buffered_chunks(out, score, *, full_bounds=False):
        chunks = (
            cfg.blocks_per_unroll + cfg.resolved_store_warps_kv - 1
        ) // cfg.resolved_store_warps_kv
        for chunk in range(chunks):
            for group in range(cfg.store_q_groups):
                values = score.read_chunk(group=group, chunk=chunk)
                if chunk + 1 == chunks and group + 1 == cfg.store_q_groups:
                    score.release()
                if full_bounds:
                    out.append(
                        group=group, chunk=chunk, scores=values, full_bounds=True
                    )
                else:
                    out.append(group=group, chunk=chunk, scores=values)

    @schedule
    def single_stream_store_schedule(
        score: SmemOutResource,
        out: GmemThrowawayOutResource | SmemBufferedThrowawayOutResource,
        queue: AttnScoreWorkQueue,
        w: SmemWResource,
        meta: GmemMetaResource,
        *dependency: PdlWaitBarrier,
    ) -> None:
        out.init_store_state()
        wait = output_wait(dependency)
        with work_tile_loop(queue):
            if wait is None:
                out.begin_item()
            if cfg.clc_queue:
                w.wait()
                w.release()
            if wait is not None:
                acquire_output(wait)
                out.begin_item()
            if peel_store_bounds:
                meta.prepare_store_limits()
            with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                if cfg.buffered_store and (
                    cfg.precompute_store_bounds or peel_store_bounds
                ):
                    score.try_wait()
                if cfg.buffered_store and cfg.precompute_store_bounds:
                    out.prepare_admission()
                if peel_store_bounds:
                    full = meta.full_store_item()
                score.wait()
                if cfg.buffered_store:
                    if peel_store_bounds:
                        with when_true(full):
                            append_buffered_chunks(out, score, full_bounds=True)
                        with when_false(full):
                            append_buffered_chunks(out, score)
                    else:
                        append_buffered_chunks(out, score)
                else:
                    for pair in range((cfg.blocks_per_unroll + 1) // 2):
                        for group in range(cfg.num_q_groups):
                            even = score.read_even(group=group, block=2 * pair)
                            odd = even
                            if 2 * pair + 1 < cfg.blocks_per_unroll:
                                odd = score.read_odd(group=group, block=2 * pair + 1)
                            if (
                                pair + 1 == (cfg.blocks_per_unroll + 1) // 2
                                and group + 1 == cfg.num_q_groups
                            ):
                                score.release()
                            out.publish_single_pair(
                                group=group,
                                pair=pair,
                                even=even,
                                odd=odd,
                                has_odd=2 * pair + 1 < cfg.blocks_per_unroll,
                            )
            out.publish_counts()
            _work_queue_tail(queue)
        acquire_before_completion(wait)
        if cfg.buffered_store:
            out.finish_copies()

    def append_buffered_streams(out, planes, *, full_bounds):
        for block in range(cfg.unroll_blocks_per_epi_wg):
            # LDS.128 gives each warp one 128-key plane. Adjacent warps
            # take the streams, sharing one prefix and flush reservation.
            if cfg.resolved_store_warps_kv == streams:
                for group in range(cfg.store_q_groups):
                    for pair in range(streams // 2):
                        stream = 2 * pair
                        even = planes[stream].read_stream(
                            group=group, stream=stream, block=block
                        )
                        odd = planes[stream + 1].read_stream(
                            group=group, stream=stream + 1, block=block
                        )
                        out.append_pair(
                            group=group,
                            chunk=block,
                            pair=pair,
                            even=even,
                            odd=odd,
                            full_bounds=full_bounds,
                        )
            else:
                for stream in range(streams):
                    for group in range(cfg.store_q_groups):
                        values = planes[stream].read_stream(
                            group=group, stream=stream, block=block
                        )
                        out.append(
                            group=group,
                            chunk=block * streams + stream,
                            scores=values,
                            full_bounds=full_bounds,
                        )

    @schedule
    def buffered_stream_store_schedule(*resources: MemoryResource) -> None:
        planes = resources[:streams]
        out, queue, w, meta = resources[streams : streams + 4]
        out.init_store_state()
        wait = output_wait(resources[streams + 4 :])
        with work_tile_loop(queue):
            if wait is None:
                out.begin_item()
            if cfg.clc_queue:
                w.wait()
                w.release()
            if wait is not None:
                acquire_output(wait)
                out.begin_item()
            if peel_store_bounds:
                meta.prepare_store_limits()
            with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                for stream in range(streams):
                    planes[stream].try_wait()
                if cfg.precompute_store_bounds:
                    out.prepare_admission()
                if peel_store_bounds:
                    full = meta.full_store_item()
                for stream in range(streams):
                    planes[stream].wait()
                if peel_store_bounds:
                    with when_true(full):
                        append_buffered_streams(out, planes, full_bounds=True)
                    with when_false(full):
                        append_buffered_streams(out, planes, full_bounds=False)
                else:
                    append_buffered_streams(out, planes, full_bounds=False)
                for stream in range(streams):
                    planes[stream].release()
            out.publish_counts()
            _work_queue_tail(queue)
        acquire_before_completion(wait)
        out.finish_copies()

    @schedule
    def query_group_math_schedule(
        w: SmemWResource,
        out: GmemThrowawayOutResource,
        queue: AttnScoreWorkQueue,
        *resources: MemoryResource,
    ) -> None:
        acc = resources[:banks]
        scales = resources[banks:]
        for bank in range(banks):
            acc[bank].init_math_state()
        out.init_store_state()
        with work_tile_loop(queue):
            out.begin_row()
            w.wait()
            if cfg.tmem_ld_wait == "eager" and cfg.smem_weights:
                weights = w.stage_address()
            else:
                weights = w.load_weights()
            with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                for stage in range(cfg.stage_unroll):
                    with stage_scope(queue, stage):
                        bank = cfg.stage_accumulator_bank(stage)
                        acc[bank].wait()
                        if load_scales:
                            scales[bank].wait()
                        if cfg.tmem_ld_wait == "eager":
                            # Free the accumulator before any math.
                            fragment, stage_scales = acc[bank].load_stage()
                            acc[bank].fence_reads()
                            acc[bank].release()
                            for g in range(cfg.blocks_per_unit):
                                if load_scales:
                                    stage_scales = scales[bank].read(block=g)
                                out.reduce_publish_fragment(
                                    fragment=fragment,
                                    scales=stage_scales,
                                    weights=weights,
                                    sub=stage * cfg.blocks_per_unit + g,
                                    local=g,
                                )
                            if load_scales:
                                scales[bank].release()
                            continue
                        for g in range(cfg.blocks_per_unit):
                            if load_scales:
                                scale = scales[bank].read(block=g)
                            else:
                                scale = acc[bank].read_scale(block=g)
                            lanes = acc[bank].acc_lanes(block=g)
                            out.reduce_publish(
                                acc_lanes=lanes,
                                scale=scale,
                                weights=weights,
                                sub=stage * cfg.blocks_per_unit + g,
                            )
                        if load_scales:
                            scales[bank].release()
                        acc[bank].fence_reads()
                        acc[bank].release()
            w.release()
            out.publish_row_count()
            _work_queue_tail(queue)

    def direct_stream_schedule(stream: int) -> Callable[..., Schedule]:
        @schedule
        def direct_stream_math_schedule(
            w: SmemWResource,
            out: GmemThrowawayOutResource,
            queue: AttnScoreWorkQueue,
            *resources: MemoryResource,
        ) -> None:
            acc = resources[:banks]
            scales = resources[banks:]
            for bank in range(banks):
                acc[bank].init_math_state()
            out.init_store_state()
            with work_tile_loop(queue):
                out.begin_row()
                w.wait()
                if cfg.tmem_ld_wait == "eager" and cfg.smem_weights:
                    weights = w.stage_address()
                else:
                    weights = w.load_weights()
                with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                    for stage in range(cfg.stage_unroll):
                        if cfg.stage_has_stream(stage, stream):
                            with stage_scope(queue, stage):
                                bank = cfg.stage_accumulator_bank(stage)
                                acc[bank].wait()
                                if load_scales:
                                    scales[bank].wait()
                                if cfg.tmem_ld_wait == "eager":
                                    # Free the accumulator before any math.
                                    fragment, stage_scales = acc[bank].load_stage()
                                    acc[bank].fence_reads()
                                    acc[bank].release()
                                    for block in range(cfg.blocks_per_epi_wg):
                                        if load_scales:
                                            stage_scales = scales[bank].read(
                                                block=block
                                            )
                                        out.reduce_publish_fragment(
                                            fragment=fragment,
                                            scales=stage_scales,
                                            weights=weights,
                                            sub=(
                                                stage * cfg.blocks_per_unit // streams
                                                + block
                                            )
                                            * streams
                                            + stream,
                                            local=block,
                                        )
                                    if load_scales:
                                        scales[bank].release()
                                    continue
                                for block in range(cfg.blocks_per_epi_wg):
                                    if load_scales:
                                        scale = scales[bank].read(block=block)
                                    else:
                                        scale = acc[bank].read_scale(block=block)
                                    lanes = acc[bank].acc_lanes(block=block)
                                    out.reduce_publish(
                                        acc_lanes=lanes,
                                        scale=scale,
                                        weights=weights,
                                        sub=(
                                            stage * cfg.blocks_per_unit // streams
                                            + block
                                        )
                                        * streams
                                        + stream,
                                    )
                                if load_scales:
                                    scales[bank].release()
                                acc[bank].fence_reads()
                                acc[bank].release()
                w.release()
                out.publish_row_count()
                _work_queue_tail(queue)

        return direct_stream_math_schedule

    def _store_body(
        score0: SmemOutResource,
        score1: SmemOutResource,
        out: GmemThrowawayOutResource,
        queue: AttnScoreWorkQueue,
        w: Optional[SmemWResource],
        wait: Optional[PdlWaitBarrier],
    ) -> None:
        out.init_store_state()
        with work_tile_loop(queue):
            if wait is None:
                out.begin_item()
            if w is not None:
                # CLC: orders the load warp's next-item ring write (before its
                # Q/W acquire of this item) ahead of this task's advance.
                w.wait()
                w.release()
            if wait is not None:
                acquire_output(wait)
                out.begin_item()
            with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                score0.try_wait()
                score1.try_wait()
                score0.wait()
                score1.wait()
                for block in range(cfg.unroll_blocks_per_epi_wg):
                    for group in range(cfg.num_q_groups):
                        even = score0.read_even(group=group, block=block)
                        odd = score1.read_odd(group=group, block=block)
                        out.publish_group(group=group, even=even, odd=odd, block=block)
                score0.release()
                score1.release()
            out.publish_counts()
            _work_queue_tail(queue)
        acquire_before_completion(wait)

    @schedule
    def store_schedule(
        score0: SmemOutResource,
        score1: SmemOutResource,
        out: GmemThrowawayOutResource,
        queue: AttnScoreWorkQueue,
        *dependency: PdlWaitBarrier,
    ) -> None:
        _store_body(score0, score1, out, queue, None, output_wait(dependency))

    @schedule
    def store_schedule_w(
        score0: SmemOutResource,
        score1: SmemOutResource,
        out: GmemThrowawayOutResource,
        queue: AttnScoreWorkQueue,
        w: SmemWResource,
        *dependency: PdlWaitBarrier,
    ) -> None:
        # CLC: the store task also waits on W per item.
        _store_body(score0, score1, out, queue, w, output_wait(dependency))

    @schedule
    def idle_schedule() -> None:
        # CLC padding warps: an empty static domain, no items, no waits.
        with domain_loop(0, 0, 1, unroll=1):
            pass

    @schedule
    def padding_schedule(queue: AttnScoreWorkQueue) -> None:
        with work_tile_loop(queue):
            with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                pass
            _work_queue_tail(queue)

    def pipelined_math_schedule(
        stream: int, single_stream: bool
    ) -> Callable[..., Schedule]:
        @schedule
        def body(
            w: SmemWResource,
            out: SmemThrowawayOutResource,
            queue: AttnScoreWorkQueue,
            *resources: MemoryResource,
        ) -> None:
            acc = resources[:banks]
            scales = resources[banks:]
            for bank in range(banks):
                acc[bank].init_math_state()
            with work_tile_loop(queue):
                out.begin_producer_tile()
                w.wait()
                if cfg.tmem_ld_wait == "eager" and cfg.smem_weights:
                    weights = w.stage_address()
                else:
                    weights = w.load_weights()
                with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                    for stage in range(cfg.stage_unroll):
                        if cfg.stage_has_stream(stage, stream):
                            with stage_scope(queue, stage):
                                bank = cfg.stage_accumulator_bank(stage)
                                acc[bank].wait()
                                if load_scales:
                                    scales[bank].wait()
                                if cfg.tmem_ld_wait == "eager":
                                    # Free the accumulator before any math.
                                    fragment, stage_scales = acc[bank].load_stage()
                                    acc[bank].fence_reads()
                                    acc[bank].release()
                                    for block in range(cfg.blocks_per_epi_wg):
                                        if load_scales:
                                            stage_scales = scales[bank].read(
                                                block=block
                                            )
                                        out.acquire()
                                        out.reduce_store_fragment(
                                            fragment=fragment,
                                            scales=stage_scales,
                                            weights=weights,
                                            sub=(
                                                stage * cfg.blocks_per_unit // streams
                                                + block
                                            )
                                            * streams
                                            + stream,
                                            local=block,
                                        )
                                        out.commit()
                                    if load_scales:
                                        scales[bank].release()
                                    continue
                                for block in range(cfg.blocks_per_epi_wg):
                                    if load_scales:
                                        scale = scales[bank].read(block=block)
                                    else:
                                        scale = acc[bank].read_scale(block=block)
                                    lanes = acc[bank].acc_lanes(block=block)
                                    out.acquire()
                                    out.reduce_store(
                                        acc_lanes=lanes,
                                        scale=scale,
                                        weights=weights,
                                        sub=(
                                            stage * cfg.blocks_per_unit // streams
                                            + block
                                        )
                                        * streams
                                        + stream,
                                    )
                                    out.commit()
                                if load_scales:
                                    scales[bank].release()
                                acc[bank].fence_reads()
                                acc[bank].release()
                w.release()
                _work_queue_tail(queue)

        return body

    @schedule
    def pipelined_store_schedule(
        score0: SmemOutResource,
        score1: SmemOutResource,
        out: SmemThrowawayOutResource,
        queue: AttnScoreWorkQueue,
        w: SmemWResource,
        *dependency: PdlWaitBarrier,
    ) -> None:
        wait = output_wait(dependency)
        with work_tile_loop(queue):
            if cfg.clc_queue:
                w.wait()
                w.release()
            acquire_output(wait)
            out.begin_producer_tile()
            with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                score0.wait()
                score1.wait()
                for block in range(cfg.unroll_blocks_per_epi_wg):
                    out.acquire()
                    for group in range(cfg.num_q_groups):
                        even = score0.read_even(group=group, block=block)
                        odd = score1.read_odd(group=group, block=block)
                        out.pack_group(group=group, even=even, odd=odd, block=block)
                    out.commit()
                score0.release()
                score1.release()
            _work_queue_tail(queue)
        acquire_before_completion(wait)

    @schedule
    def global_pool_store_schedule(
        w: SmemWResource,
        queue: AttnScoreWorkQueue,
        *resources: MemoryResource,
    ) -> None:
        count = 1 if cfg.has_store_wg else streams
        outputs = resources[:count]
        wait = output_wait(resources)
        with work_tile_loop(queue):
            # Also orders the next-item CLC ring for empty work items.
            w.wait()
            w.release()
            for stream in range(count):
                outputs[stream].begin_consumer_tile()
            with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                if cfg.has_store_wg:
                    for _block in range(cfg.unroll_blocks_per_epi_wg):
                        outputs[0].wait()
                        acquire_output(wait)
                        outputs[0].copy_to_global()
                        outputs[0].release()
                else:
                    for stage in range(cfg.stage_unroll):
                        with stage_scope(queue, stage):
                            for stream in range(streams):
                                if cfg.stage_has_stream(stage, stream):
                                    for _block in range(cfg.blocks_per_epi_wg):
                                        outputs[stream].wait()
                                        acquire_output(wait)
                                        outputs[stream].copy_to_global()
                                        outputs[stream].release()
            acquire_output(wait)
            for stream in range(count):
                outputs[stream].end_consumer_tile()
            _work_queue_tail(queue)
        acquire_before_completion(wait)
        for stream in range(count):
            outputs[stream].finish_copies()

    spec_regs = cfg.specialized_registers
    tasks = []
    if cfg.publish_pipeline and not cfg.has_store_wg:
        groups = cfg.num_epi_wg if streams > 1 else 1
        for group in range(groups):
            stream = group % streams
            tasks.append(
                _ItemDomainTask(
                    src_resources=[smem_w, *stream_math_resources(stream), wq],
                    dst_resources=[smem_outputs[stream]],
                    warp_idx=warps.math[group].warp_idx,
                    num_warps=warps.math[group].num_warps,
                    schedule=pipelined_math_schedule(stream, streams == 1)(
                        w_ref, smem_outputs[stream], wq, *stream_math_resources(stream)
                    ),
                    num_registers=cfg.math_registers,
                    name=f"PipelineMath{group}Task",
                )
            )
    elif not cfg.has_store_wg and streams > 1:
        assert stream_outputs is not None and len(stream_outputs) == streams
        for group in range(cfg.num_epi_wg):
            stream = group % streams
            out = stream_outputs[stream]
            tasks.append(
                _ItemDomainTask(
                    src_resources=[smem_w, *stream_math_resources(stream), wq],
                    dst_resources=[out],
                    warp_idx=warps.math[group].warp_idx,
                    num_warps=warps.math[group].num_warps,
                    schedule=direct_stream_schedule(stream)(
                        w_ref, out, wq, *stream_math_resources(stream)
                    ),
                    num_registers=cfg.math_registers,
                    name=f"DirectMath{group}Task",
                )
            )
    elif not cfg.has_store_wg:
        # One task shares a loop body across the query warpgroups; each
        # warpgroup selects its query slot at run time.
        tasks.append(
            _ItemDomainTask(
                src_resources=[smem_w, *stream_math_resources(0), wq],
                dst_resources=[gmem_out],
                warp_idx=warps.math[0].warp_idx,
                num_warps=warps.math[0].num_warps,
                schedule=query_group_math_schedule(
                    w_ref, gmem_out, wq, *stream_math_resources(0)
                ),
                num_registers=cfg.math_registers,
                name="MathTask",
            )
        )
    elif streams == 1:
        tasks.append(
            _ItemDomainTask(
                src_resources=[smem_w, *stream_math_resources(0), wq],
                dst_resources=[scores[0]],
                warp_idx=warps.math[0].warp_idx,
                num_warps=warps.math[0].num_warps,
                schedule=single_stream_math_schedule(
                    w_ref, scores[0], wq, *stream_math_resources(0)
                ),
                num_registers=cfg.math_registers,
                name="MathTask",
            )
        )
    else:
        for group in range(cfg.num_epi_wg):
            stream = group % streams
            tasks.append(
                _ItemDomainTask(
                    src_resources=[smem_w, *stream_math_resources(stream), wq],
                    dst_resources=[scores[stream]],
                    warp_idx=warps.math[group].warp_idx,
                    num_warps=warps.math[group].num_warps,
                    schedule=generic_math_schedule(stream)(
                        w_ref, scores[stream], wq, *stream_math_resources(stream)
                    ),
                    num_registers=cfg.math_registers,
                    name=f"Math{group}Task",
                )
            )
    tasks += [
        _ItemDomainTask(
            src_resources=[gmem_meta, wq],
            dst_resources=[smem_q, smem_w, *smem_kv],
            warp_idx=warps.load.warp_idx,
            num_warps=warps.load.num_warps,
            schedule=load_schedule(
                gmem_meta,
                q_ref,
                w_ref,
                wq,
                *smem_kv,
                *([qw_fork] if not cfg.split_qw_pipelines else []),
            ),
            num_registers=spec_regs,
            name="LoadTask",
        ),
        _ItemDomainTask(
            src_resources=[gmem_meta, smem_q, *smem_kv, wq],
            dst_resources=list(accs),
            warp_idx=warps.mma.warp_idx,
            num_warps=warps.mma.num_warps,
            schedule=mma_schedule(gmem_meta, q_ref, *smem_kv, *accs, wq),
            num_registers=spec_regs,
            name="MmaTask",
        ),
    ]
    if load_scales:
        tasks.append(
            _ItemDomainTask(
                src_resources=[gmem_meta, wq],
                dst_resources=scale_rings,
                warp_idx=warps.load_sfk.warp_idx,
                num_warps=warps.load_sfk.num_warps,
                schedule=load_sfk_schedule(gmem_meta, wq, *scale_rings),
                num_registers=spec_regs,
                name="LoadSfKTask",
            )
        )
    if cfg.clc_queue:
        # The padding warps take no part in the claim pipeline (they are
        # outside its consumer group) and exit at once, as under static.
        tasks.append(
            _ItemDomainTask(
                src_resources=[],
                dst_resources=[],
                warp_idx=warps.padding.warp_idx,
                num_warps=warps.padding.num_warps,
                schedule=idle_schedule(),
                num_registers=spec_regs,
                name="PaddingTask",
            )
        )
    else:
        tasks.append(
            _ItemDomainTask(
                src_resources=[wq],
                dst_resources=[],
                warp_idx=warps.padding.warp_idx,
                num_warps=warps.padding.num_warps,
                schedule=padding_schedule(wq),
                num_registers=spec_regs,
                name="PaddingTask",
            )
        )
    graph = {smem_q: [gmem_meta, wq], smem_w: [gmem_meta, wq]}
    for kv in smem_kv:
        graph[kv] = [gmem_meta, wq]
    for scale_ring in scale_rings:
        graph[scale_ring] = [gmem_meta, wq]
    for accumulator in accs:
        graph[accumulator] = [gmem_meta, smem_q, *smem_kv, wq]
    if cfg.publish_pipeline:
        tasks.append(
            _ItemDomainTask(
                src_resources=[smem_w, wq, *smem_outputs, *output_dependency],
                dst_resources=[gmem_out],
                warp_idx=warps.publish.warp_idx,
                num_warps=warps.publish.num_warps,
                schedule=global_pool_store_schedule(
                    w_ref, wq, *smem_outputs, *output_dependency
                ),
                num_registers=max(64, spec_regs),
                name="GlobalPoolStoreTask",
            )
        )
        tasks.append(
            _ItemDomainTask(
                src_resources=[] if cfg.clc_queue else [wq],
                dst_resources=[],
                warp_idx=warps.publish_padding.warp_idx,
                num_warps=warps.publish_padding.num_warps,
                schedule=idle_schedule() if cfg.clc_queue else padding_schedule(wq),
                num_registers=max(64, spec_regs),
                name="GlobalPoolPaddingTask",
            )
        ) if warps.publish_padding is not None else None
        graph[gmem_out] = [smem_w, wq, *smem_outputs]
        if not cfg.has_store_wg:
            for stream in range(streams):
                graph[smem_outputs[stream]] = [
                    smem_w,
                    *stream_math_resources(stream),
                    wq,
                ]
    if cfg.publish_pipeline and not cfg.has_store_wg:
        pass
    elif not cfg.has_store_wg and streams > 1:
        for stream in range(streams):
            graph[stream_outputs[stream]] = [smem_w, *stream_math_resources(stream), wq]
    elif not cfg.has_store_wg:
        graph[gmem_out] = [smem_w, *stream_math_resources(0), wq]
    elif streams == 1:
        tasks.append(
            _ItemDomainTask(
                src_resources=[scores[0], wq]
                + ([smem_w] if cfg.clc_queue else [])
                + ([gmem_meta] if peel_store_bounds else [])
                + output_dependency,
                dst_resources=[gmem_out],
                warp_idx=warps.store.warp_idx,
                num_warps=warps.store.num_warps,
                schedule=single_stream_store_schedule(
                    scores[0], gmem_out, wq, w_ref, gmem_meta, *output_dependency
                ),
                num_registers=cfg.store_registers,
                name="StoreTask",
            )
        )
        graph[scores[0]] = [smem_w, *stream_math_resources(0), wq]
        graph[gmem_out] = [scores[0], wq] + ([smem_w] if cfg.clc_queue else [])
        if peel_store_bounds:
            graph[gmem_out].append(gmem_meta)
    elif cfg.buffered_store:
        tasks.append(
            _ItemDomainTask(
                src_resources=list(scores)
                + [wq]
                + ([smem_w] if cfg.clc_queue else [])
                + ([gmem_meta] if peel_store_bounds else [])
                + output_dependency,
                dst_resources=[gmem_out],
                warp_idx=warps.store.warp_idx,
                num_warps=warps.store.num_warps,
                schedule=buffered_stream_store_schedule(
                    *scores, gmem_out, wq, w_ref, gmem_meta, *output_dependency
                ),
                num_registers=cfg.store_registers,
                name="StoreTask",
            )
        )
        for stream in range(streams):
            graph[scores[stream]] = [smem_w, *stream_math_resources(stream), wq]
        graph[gmem_out] = list(scores) + [wq] + ([smem_w] if cfg.clc_queue else [])
        if peel_store_bounds:
            graph[gmem_out].append(gmem_meta)
    else:
        tasks.append(
            _ItemDomainTask(
                src_resources=list(scores)
                + [wq]
                + ([smem_w] if cfg.clc_queue else [])
                + output_dependency,
                dst_resources=[smem_outputs[0]] if cfg.publish_pipeline else [gmem_out],
                warp_idx=warps.store.warp_idx,
                num_warps=warps.store.num_warps,
                schedule=pipelined_store_schedule(
                    scores[0], scores[1], smem_outputs[0], wq, w_ref, *output_dependency
                )
                if cfg.publish_pipeline
                else (
                    store_schedule_w(
                        scores[0], scores[1], gmem_out, wq, store_w, *output_dependency
                    )
                    if store_w is not None
                    else store_schedule(
                        scores[0], scores[1], gmem_out, wq, *output_dependency
                    )
                ),
                num_registers=cfg.store_registers,
                name="StoreTask",
            )
        )
        for group in range(2):
            graph[scores[group]] = [smem_w, *stream_math_resources(group), wq]
        graph[smem_outputs[0] if cfg.publish_pipeline else gmem_out] = [
            scores[0],
            scores[1],
            wq,
        ] + ([smem_w] if cfg.clc_queue else [])
    if pdl_wait is not None:
        for out in (gmem_out, *(stream_outputs or ()), *(smem_outputs or ())):
            if out in graph:
                graph[out].append(pdl_wait)
    return tasks, graph
