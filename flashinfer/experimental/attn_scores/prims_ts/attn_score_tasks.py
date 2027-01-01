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
from functools import partial
from typing import Any, Callable, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from cutlass.experimental import primitives as prims
from cutlass.experimental.task_scheduling.enums import (
    LoopGuard,
    OpaqueCondition,
    ScheduleStage,
)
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
from .gmem_out_resources import (
    GmemThrowawayOutResource,
    _InteriorKvPublish,
    _defer_score_round,
    _peel_candidate_bounds,
)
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
    q_streams: int = 1,
) -> _TaskWarpAssignments:
    math_groups = epi_wg_q * epi_wg_kv
    groups = math_groups if epi_wg_kv > 1 else q_streams
    width = WARPS_PER_WARPGROUP * math_groups // groups
    math = tuple(
        _TaskWarpAssignment(warp_idx=i * width, num_warps=width) for i in range(groups)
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

    def __init__(self, *args, nonempty: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.nonempty = nonempty

    def get_domain(self, tile_coord: cute.Coord) -> Int32:
        stages = Int32(tile_coord[2]) - Int32(tile_coord[1])
        if cutlass.const_expr(self.nonempty):
            # The queue already excluded empty items; expose that bound to PTXAS.
            return cutlass.max(Int32(1), stages)
        return stages


class _DirectDrainTask(_ItemDomainTask):
    """Peel unchecked interior KV groups while sharing one checked prefix/tail body."""

    @staticmethod
    def _interior_entries(entries):
        return [
            (
                resource,
                stage,
                call_id,
                _InteriorKvPublish(label)
                if stage == ScheduleStage.ProducerWork
                and type(resource) is GmemThrowawayOutResource
                else label,
            )
            for resource, stage, call_id, label in entries
        ]

    @staticmethod
    def _is_unconditional_guard(guard):
        if guard == LoopGuard.Always:
            return True
        if not isinstance(guard, OpaqueCondition):
            raise TacticRejected("unsupported peeled KV loop guard")
        return False

    @cute.jit
    def _run_stage_group(
        self, stage, work_tile, resolved_domain, interior: cutlass.Constexpr
    ):
        for guard, entries in self._loop_exec_groups:
            if cutlass.const_expr(interior):
                entries = self._interior_entries(entries)
            if cutlass.const_expr(self._is_unconditional_guard(guard)):
                self._run_group_entries(entries, stage, work_tile, resolved_domain)
            else:
                self._run_opaque_group(
                    guard, entries, stage, work_tile, resolved_domain
                )

    @cute.jit
    def _run_loop_simple(self, resolved_domain, work_tile):
        out = self.dst_resources[0]
        uniform = cute.arch.make_warp_uniform
        row_start, row_end = out.interior_kv()
        row_start = uniform(Int32(row_start))
        row_end = uniform(Int32(row_end))
        keys_per_stage = out.cfg.blocks_per_unit * out.cfg.mma_m
        keys_per_group = keys_per_stage * self.step
        end = uniform(cutlass.max(Int32(resolved_domain), Int32(0)))
        start = Int32(self.domain_start)
        step = Int32(self.step)
        if cutlass.const_expr(out.cfg.banked_raster):
            raw_start = uniform(Int32(work_tile.tile_idx[1]))
            first = uniform(raw_start & Int32(0xFFFF))
            live = uniform(raw_start >> Int32(16))
            full_end = uniform(cutlass.max((end // self.step) * self.step, start))
            # Every physical raster stage p lies in [0, live). When row_start <= 0
            # and row_end >= live * keys_per_stage, all full groups are interior.
            # When row_end >= (live - 1) * keys_per_stage, only the unique logical
            # stage s_last mapping to physical stage live - 1 can cross row_end.
            all_interior = (
                (row_start <= Int32(0))
                & (row_end > Int32(0))
                & (live >= Int32(3))
                & (live * keys_per_stage <= row_end)
            )
            except_last = (
                (row_start <= Int32(0))
                & (row_end > Int32(0))
                & (live >= Int32(3))
                & ((live - Int32(1)) * keys_per_stage <= row_end)
            )
            s_last = live - Int32(1)
            if (live & Int32(1)) != Int32(0):
                if (live & Int32(3)) == Int32(1):
                    s_last = (live - Int32(1)) >> Int32(2)
                else:
                    s_last = (Int32(3) * live - Int32(1)) >> Int32(2)
            rel = uniform(s_last - first)
            idx = start
            checked_limit = end
            interior_end = start
            next_checked = end
            next_interior = start
            if all_interior:
                checked_limit = start
                interior_end = full_end
                next_checked = end
                next_interior = full_end
            elif except_last:
                if (rel < start) | (rel >= full_end):
                    checked_limit = start
                    interior_end = full_end
                    next_checked = end
                    next_interior = full_end
                else:
                    bad_group = uniform(
                        start + ((rel - start) // self.step) * self.step
                    )
                    checked_limit = start
                    interior_end = bad_group
                    next_checked = uniform(cutlass.min(bad_group + step, end))
                    next_interior = full_end
            while idx < end:
                while idx < checked_limit:
                    self._run_stage_group(idx, work_tile, end, False)
                    idx = idx + step
                    self.dummy = cutlass.Boolean(True)
                if idx < interior_end:
                    out.init_raster_kv_pos(first + idx, live)
                    while idx < interior_end:
                        self._run_stage_group(idx, work_tile, end, True)
                        idx = idx + step
                        self.dummy = cutlass.Boolean(True)
                checked_limit = next_checked
                interior_end = next_interior
                next_checked = end
            return
        first = uniform(Int32(work_tile.tile_idx[1]))
        base = first * keys_per_stage
        interior_end = (
            cutlass.min(
                cutlass.max(row_end - base, Int32(0)) // keys_per_group,
                end // self.step,
            )
            * self.step
        )
        interior_start = cutlass.min(
            cute.ceil_div(cutlass.max(row_start - base, Int32(0)), keys_per_group)
            * self.step,
            interior_end,
        )
        interior_start = cutlass.max(Int32(interior_start), start)
        interior_end = cutlass.max(Int32(interior_end), interior_start)
        out.init_kv_pos(first + start)
        idx = start
        checked_limit = interior_start
        while idx < end:
            while idx < checked_limit:
                self._run_stage_group(idx, work_tile, end, False)
                out.advance_kv_pos(self.step)
                idx = idx + step
                self.dummy = cutlass.Boolean(True)
            while idx < interior_end:
                self._run_stage_group(idx, work_tile, end, True)
                out.advance_kv_pos(self.step)
                idx = idx + step
                self.dummy = cutlass.Boolean(True)
            checked_limit = end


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
    proposal: Optional[MemoryResource] = None,
    q_ready: Optional[MemoryResource] = None,
) -> tuple[list[Task], dict[MemoryResource, list[MemoryResource]]]:
    """Build the task list; ``accs``/``scores`` hold one resource per stream."""

    nonempty_items = AttnScoreWorkQueue.guarantees_nonempty_items(cfg)

    domain_task = partial(_ItemDomainTask, nonempty=nonempty_items)

    def stage_scope(queue: AttnScoreWorkQueue, stage: int):
        if not cfg.skips_work_item_tail or stage == 0:
            return nullcontext()
        return when_true(queue.stage_is_live(stage=stage))

    streams = cfg.epi_wg_kv
    banks = cfg.accumulator_banks
    ready = [q_ready] if q_ready is not None else []

    def unrolled(stage: int) -> dict:
        """Raster loads address their unrolled stage; paged loads use the page."""
        return {"stage": stage} if cfg.banked_raster else {}

    def acc_index(stage: int, stream: int) -> int:
        """Position of a stage's accumulator for one stream, banks outermost."""
        return cfg.stage_accumulator_bank(stage) * cfg.accumulator_streams + stream

    def stream_accs(stream: int) -> list[TmemAccResource]:
        return [accs[bank * cfg.accumulator_streams + stream] for bank in range(banks)]

    load_scales = cfg.uses_separate_scale_pipeline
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
                            kv.load_kv(page=page, block=block, **unrolled(stage))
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
                                scales[acc_index(stage, stream)].acquire()
                        for block in range(cfg.blocks_per_unit):
                            page = gmem_meta.block_page(
                                stream=stage * cfg.blocks_per_unit + block
                            )
                            stream = (stage * cfg.blocks_per_unit + block) % streams
                            scales[acc_index(stage, stream)].load(
                                page=page, block=block // streams
                            )
                        for stream in range(streams):
                            if cfg.stage_has_stream(stage, stream):
                                scales[acc_index(stage, stream)].commit()
            _work_queue_tail(queue)

    @schedule
    def mma_schedule(
        gmem_meta: GmemMetaResource,
        q: SmemQResource,
        *rest: MemoryResource,
    ) -> None:
        kvs = rest[: cfg.kv_banks]
        acc = rest[cfg.kv_banks : -1 - len(ready)]
        queue = rest[-1]
        for index in range(cfg.accumulator_streams * banks):
            acc[index].init_mma_state()
        with work_tile_loop(queue):
            q.wait()
            if ready:
                token = rest[-2]
                token.wait()
                token.release()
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
                                acc[acc_index(stage, stream)].try_acquire()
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
                                acc[acc_index(stage, stream)].acquire()
                            if not load_scales and (
                                not interleave_scales or block < streams
                            ):
                                acc[acc_index(stage, stream)].load_scale(
                                    page=page,
                                    block=block // streams,
                                    **unrolled(stage),
                                )
                        if cfg.scale_before_kv_wait:
                            kv.wait()
                        for block in range(cfg.blocks_per_unit):
                            stream = (stage * cfg.blocks_per_unit + block) % streams
                            if interleave_scales and block >= streams:
                                page = gmem_meta.block_page(
                                    stream=stage * cfg.blocks_per_unit + block
                                )
                                acc[acc_index(stage, stream)].load_scale(
                                    page=page,
                                    block=block // streams,
                                    **unrolled(stage),
                                )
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
                                acc[acc_index(stage, stream)].mma(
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
                                acc[acc_index(stage, stream)].mma(
                                    q_desc=q_desc,
                                    block=block // streams,
                                    kv_desc=kv_desc,
                                )
                        for stream in range(streams):
                            if cfg.stage_has_stream(stage, stream):
                                acc[acc_index(stage, stream)].commit()
                        # Additional Q streams reuse this KV descriptor, but wait
                        # for and commit their own accumulator and scale stage.
                        for stream in range(1, cfg.epi_stream_q):
                            extra = acc[acc_index(stage, stream)]
                            extra.acquire()
                            for block in range(cfg.blocks_per_unit):
                                extra.load_scale(
                                    page=page, block=block, **unrolled(stage)
                                )
                            for block in range(cfg.blocks_per_unit):
                                extra.mma(
                                    q_desc=q_desc,
                                    kv_desc=kv.mma_desc(block=block),
                                    block=block,
                                )
                            extra.commit()
                        kv.release()
            q.release()
            _work_queue_tail(queue)

    direct = not cfg.has_store_wg and not cfg.publish_pipeline
    staged = not cfg.has_store_wg and cfg.publish_pipeline
    eager = cfg.tmem_ld_wait == "eager"
    use_address = cfg.smem_weights and not cfg.rescale_q
    prefetch_pair = (
        direct and not cfg.banked_raster and hasattr(gmem_out, "prefetch_row_pair")
    )

    def drain_stage(
        acc: TmemAccResource,
        scales: Optional[MemoryResource],
        out: MemoryResource,
        weights: Any,
        stage: int,
        stream: int,
    ) -> None:
        acc.wait()
        if cutlass.const_expr(
            not load_scales
            and cfg.blocks_per_unit == 1
            and (
                _defer_score_round(cfg)
                or (
                    cfg.rescale_q
                    and cfg.banked_candidates
                    and cfg.queries_per_epi_wg == 1
                    and _peel_candidate_bounds(cfg)
                )
            )
        ):
            # SASS: publishing before release holds the stage through the
            # ballot and store even after the last packed TMEM load.
            scores = acc.drain_direct(weights=weights)
            acc.fence_reads()
            acc.release()
            out.publish_reduced(scores=scores, sub=stage)
            return
        if cutlass.const_expr(load_scales):
            scales.wait()
        if cutlass.const_expr(eager):
            fragment, stage_scales = acc.load_stage()
            acc.fence_reads()
            acc.release()
        for local in range(cfg.blocks_per_epi_wg):
            block = stage * cfg.blocks_per_unit // streams + local
            sub = block * streams + stream
            if cutlass.const_expr(eager):
                if cutlass.const_expr(load_scales):
                    stage_scales = scales.read(block=local)
                inputs = dict(fragment=fragment, scales=stage_scales, weights=weights)
            else:
                scale = (
                    scales.read(block=local)
                    if cutlass.const_expr(load_scales)
                    else acc.read_scale(block=local)
                )
                inputs = dict(
                    acc_lanes=acc.acc_lanes(block=local), scale=scale, weights=weights
                )
            # A score plane spans the unroll; a publication slot holds one block.
            if cutlass.const_expr(staged):
                out.acquire()
            if cutlass.const_expr(direct):
                if cutlass.const_expr(eager):
                    out.reduce_publish_fragment(**inputs, sub=sub, local=local)
                else:
                    out.reduce_publish(**inputs, sub=sub)
            else:
                slot = (
                    dict(block=block)
                    if cutlass.const_expr(cfg.has_store_wg)
                    else dict(sub=sub)
                )
                if cutlass.const_expr(eager):
                    out.reduce_store_fragment(**inputs, **slot, local=local)
                else:
                    out.reduce_store(**inputs, **slot)
            if cutlass.const_expr(staged):
                out.commit()
        if cutlass.const_expr(load_scales):
            scales.release()
        if cutlass.const_expr(not eager):
            acc.fence_reads()
            acc.release()

    def math_schedule(stream: int, rescale: bool) -> Callable[..., Schedule]:
        @schedule
        def body(
            w: SmemWResource,
            out: MemoryResource,
            queue: AttnScoreWorkQueue,
            *resources: MemoryResource,
        ) -> None:
            acc = resources[:banks]
            scales = resources[banks:-1] if rescale else resources[banks:]
            for bank in range(banks):
                acc[bank].init_math_state()
            if cutlass.const_expr(direct and not cfg.uses_raster_exchange):
                out.init_store_state()
            with work_tile_loop(queue):
                if cutlass.const_expr(staged):
                    out.begin_producer_tile()
                if cutlass.const_expr(prefetch_pair):
                    out.prefetch_row_pair()
                if cutlass.const_expr(cfg.uses_raster_exchange):
                    out.begin_piece()
                w.wait()
                if rescale:
                    # The joint Q/W barrier orders the query TMA before the rewrite.
                    token = resources[-1]
                    token.acquire()
                    token.rescale()
                    token.commit()
                weights = (
                    w.stage_address()
                    if cutlass.const_expr(use_address)
                    else w.load_weights()
                )
                if cutlass.const_expr(cfg.uses_raster_exchange):
                    unit = w.checked_unit()
                elif cutlass.const_expr(direct):
                    if cutlass.const_expr(
                        isinstance(gmem_out, GmemThrowawayOutResource)
                    ):
                        out.begin_row(weights=weights)
                    else:
                        out.begin_row()
                with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                    if cutlass.const_expr(cfg.has_store_wg):
                        out.acquire()
                    if cutlass.const_expr(cfg.uses_raster_exchange):
                        exchange = resources[banks]
                        for stage in range(cfg.stage_unroll):
                            with stage_scope(queue, stage):
                                bank = acc[cfg.stage_accumulator_bank(stage)]
                                bank.wait()
                                for block in range(cfg.blocks_per_epi_wg):
                                    scores = bank.drain_scores(
                                        weights=weights, unit=unit, block=block
                                    )
                                    if block + 1 == cfg.blocks_per_epi_wg:
                                        bank.fence_reads()
                                        bank.release()
                                    exchange.transpose(scores=scores)
                                    out.publish_scores(stage=stage, block=block)
                                    exchange.finish_reads()
                    else:
                        kv_stream = 0 if cfg.epi_stream_q > 1 else stream
                        for stage in range(cfg.stage_unroll):
                            if cutlass.const_expr(
                                cfg.stage_has_stream(stage, kv_stream)
                            ):
                                with stage_scope(queue, stage):
                                    bank = cfg.stage_accumulator_bank(stage)
                                    drain_stage(
                                        acc[bank],
                                        scales[bank]
                                        if cutlass.const_expr(load_scales)
                                        else None,
                                        out,
                                        weights,
                                        stage,
                                        kv_stream,
                                    )
                    if cutlass.const_expr(cfg.has_store_wg):
                        out.commit()
                w.release()
                if cutlass.const_expr(cfg.uses_raster_exchange):
                    out.publish_piece_count()
                elif cutlass.const_expr(proposal is not None):
                    # K1 appends the optional Q-rescale token after the proposal.
                    resources[-2 if rescale else -1].finish_tile(output=gmem_out)
                elif cutlass.const_expr(direct):
                    out.publish_row_count()
                _work_queue_tail(queue)

        return body

    peel_store_bounds = (
        isinstance(gmem_out, SmemBufferedThrowawayOutResource)
        and not cfg.precompute_store_bounds
    )

    def begin_store_item(
        out: MemoryResource, w: Optional[SmemWResource], wait: Optional[PdlWaitBarrier]
    ) -> None:
        if cutlass.const_expr(wait is None):
            out.begin_item()
        if cutlass.const_expr(cfg.clc_queue):
            # W orders the load warp's next-item ring write before this task advances.
            w.wait()
            w.release()
        if cutlass.const_expr(wait is not None):
            acquire_output(wait)
            out.begin_item()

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
            begin_store_item(out, w, wait)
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
            begin_store_item(out, w, wait)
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
    def store_schedule(
        score0: SmemOutResource,
        score1: SmemOutResource,
        out: GmemThrowawayOutResource,
        queue: AttnScoreWorkQueue,
        *resources: MemoryResource,
    ) -> None:
        w = resources[0] if cutlass.const_expr(cfg.clc_queue) else None
        wait = output_wait(resources)
        out.init_store_state()
        with work_tile_loop(queue):
            begin_store_item(out, w, wait)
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
    math_task = domain_task
    if cfg.has_store_wg:
        math_outputs = scores
    elif staged:
        math_outputs = smem_outputs
    elif cfg.accumulator_streams > 1:
        assert (
            stream_outputs is not None
            and len(stream_outputs) == cfg.accumulator_streams
        )
        math_outputs = stream_outputs
    else:
        math_outputs = [gmem_out]
        if type(gmem_out) is GmemThrowawayOutResource and _peel_candidate_bounds(cfg):
            math_task = partial(_DirectDrainTask, nonempty=nonempty_items)

    for group, assignment in enumerate(warps.math):
        stream = group % cfg.accumulator_streams
        out = math_outputs[stream]
        resources = stream_math_resources(stream)
        produced = ready if group == 0 else []
        scratch = [out.exchange] if cfg.uses_raster_exchange else []
        # A fused K1 proposal reads the completed sample plane.
        reads = [out] if proposal is not None else []
        writes = [proposal] if proposal is not None else []
        if staged:
            name = f"PipelineMath{group}Task"
        elif cfg.accumulator_streams == 1:
            name = "MathTask"
        elif direct:
            name = f"DirectMath{group}Task"
        else:
            name = f"Math{group}Task"
        tasks.append(
            math_task(
                src_resources=[smem_w, *resources, wq, *scratch, *reads],
                dst_resources=[out, *scratch, *writes, *produced],
                warp_idx=assignment.warp_idx,
                num_warps=assignment.num_warps,
                schedule=math_schedule(stream, bool(produced))(
                    w_ref, out, wq, *resources, *scratch, *writes, *produced
                ),
                num_registers=cfg.math_registers,
                name=name,
            )
        )
    # Only the warp that loads key scales needs the page metadata.
    mma_inputs = [smem_q, *smem_kv, *ready, wq]
    if not load_scales:
        mma_inputs.insert(0, gmem_meta)
    tasks += [
        domain_task(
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
        domain_task(
            src_resources=mma_inputs,
            dst_resources=list(accs),
            warp_idx=warps.mma.warp_idx,
            num_warps=warps.mma.num_warps,
            schedule=mma_schedule(gmem_meta, q_ref, *smem_kv, *accs, *ready, wq),
            num_registers=spec_regs,
            name="MmaTask",
        ),
    ]
    if load_scales:
        tasks.append(
            domain_task(
                src_resources=[gmem_meta, wq],
                dst_resources=scale_rings,
                warp_idx=warps.load_sfk.warp_idx,
                num_warps=warps.load_sfk.num_warps,
                schedule=load_sfk_schedule(gmem_meta, wq, *scale_rings),
                num_registers=spec_regs,
                name="LoadSfKTask",
            )
        )

    def add_padding(assignment: _TaskWarpAssignment, registers: int, name: str) -> None:
        # Padding warps are outside the CLC consumer group.
        tasks.append(
            domain_task(
                src_resources=[] if cfg.clc_queue else [wq],
                dst_resources=[],
                warp_idx=assignment.warp_idx,
                num_warps=assignment.num_warps,
                schedule=idle_schedule() if cfg.clc_queue else padding_schedule(wq),
                num_registers=registers,
                name=name,
            )
        )

    add_padding(warps.padding, spec_regs, "PaddingTask")
    graph = {smem_q: [gmem_meta, wq], smem_w: [gmem_meta, wq]}
    for kv in smem_kv:
        graph[kv] = [gmem_meta, wq]
    for scale_ring in scale_rings:
        graph[scale_ring] = [gmem_meta, wq]
    if q_ready is not None:
        graph[q_ready] = [smem_w, wq]
    for accumulator in accs:
        graph[accumulator] = list(mma_inputs)
    if cfg.publish_pipeline:
        tasks.append(
            domain_task(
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
        if warps.publish_padding is not None:
            add_padding(
                warps.publish_padding, max(64, spec_regs), "GlobalPoolPaddingTask"
            )
        graph[gmem_out] = [smem_w, wq, *smem_outputs]
    if cfg.has_store_wg:
        store_inputs = [*scores, wq]
        if cfg.clc_queue:
            store_inputs.append(smem_w)
        if peel_store_bounds:
            store_inputs.append(gmem_meta)
        store_out = smem_outputs[0] if cfg.publish_pipeline else gmem_out
        if streams == 1 or cfg.buffered_store:
            store = (
                single_stream_store_schedule
                if streams == 1
                else buffered_stream_store_schedule
            )
            store_body = store(
                *scores, store_out, wq, w_ref, gmem_meta, *output_dependency
            )
        elif cfg.publish_pipeline:
            store_body = pipelined_store_schedule(
                *scores, store_out, wq, w_ref, *output_dependency
            )
        else:
            store_body = store_schedule(
                *scores,
                store_out,
                wq,
                *([w_ref] if cfg.clc_queue else []),
                *output_dependency,
            )
        tasks.append(
            domain_task(
                src_resources=store_inputs + output_dependency,
                dst_resources=[store_out],
                warp_idx=warps.store.warp_idx,
                num_warps=warps.store.num_warps,
                schedule=store_body,
                num_registers=cfg.store_registers,
                name="StoreTask",
            )
        )
    for stream, output in enumerate(math_outputs):
        inputs = [smem_w, *stream_math_resources(stream), wq]
        if cfg.uses_raster_exchange:
            graph[output.exchange] = inputs
            inputs = [*inputs, output.exchange]
        graph[output] = inputs
    if proposal is not None:
        graph[proposal] = [gmem_out]
    if cfg.has_store_wg:
        graph[store_out] = store_inputs
    if pdl_wait is not None:
        for out in (gmem_out, *(stream_outputs or ()), *(smem_outputs or ())):
            if out in graph:
                graph[out].append(pdl_wait)
    return tasks, graph
