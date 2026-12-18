# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Task schedules for gathered attention scores."""

import math

import cutlass
from cutlass.cute.arch import WARP_SIZE, WARPS_PER_WARPGROUP
from cutlass.experimental.task_scheduling.schedule_builder import (
    domain_loop,
    schedule,
    work_tile_loop,
)
from cutlass.experimental.task_scheduling.task import Task

from ..attn_score_tasks import _create_tasks, _ItemDomainTask, _work_queue_tail


def _add_proposal_node(tasks, graph, out):
    """Make the score plane's proposal a downstream node of the math tasks."""
    proposal = out.proposal
    if proposal is None:
        return
    for task in tasks:
        if any(resource is out for resource in task.dst_resources):
            # The math warps read the finished plane, then write the proposal.
            task.src_resources.append(out)
            task.dst_resources.append(proposal)
    graph[proposal] = [out]


def _replace_query_load_task(
    tasks, cfg, warps, metadata, queue, q, w, qw_fork, domain_step
):
    q_ref, w_ref = q, w
    if not cfg.split_qw_pipelines:
        q_ref, w_ref = getattr(qw_fork, q.name), getattr(qw_fork, w.name)

    @schedule
    def query_load(meta, q, w, queue, *fork):
        with work_tile_loop(queue):
            first = meta.item_query_start()
            q.acquire()
            w.acquire()
            q.load_q(query_start=first)
            w.load_w(query_start=first)
            if cutlass.const_expr(cfg.split_qw_pipelines):
                q.commit()
                w.commit()
            else:
                fork[0].commit()
            with domain_loop(0, _ItemDomainTask.get_domain, domain_step):
                pass
            _work_queue_tail(queue)

    for i, task in enumerate(tasks):
        if task.name == "LoadTask":
            tasks[i] = _ItemDomainTask(
                src_resources=[metadata, queue],
                dst_resources=[q, w],
                warp_idx=warps.load.warp_idx,
                num_warps=warps.load.num_warps,
                num_registers=cfg.specialized_registers,
                name="LoadTask",
                schedule=query_load(
                    metadata,
                    q_ref,
                    w_ref,
                    queue,
                    *([qw_fork] if not cfg.split_qw_pipelines else []),
                ),
            )


def create_prefill_sample_tasks(
    cfg,
    warps,
    queue,
    metadata,
    q,
    w,
    keys,
    accs,
    scores,
    out,
    qw_fork=None,
    stream_outputs=None,
    smem_outputs=None,
):
    tasks, graph = _create_tasks(
        cfg,
        warps,
        queue,
        metadata,
        q,
        w,
        keys,
        accs,
        scores,
        out,
        qw_fork,
        stream_outputs,
        smem_outputs,
    )

    @schedule
    def sample_load(meta, queue, key):
        with work_tile_loop(queue):
            key.prepare_prefetch()
            with domain_loop(0, _ItemDomainTask.get_domain, 1):
                key.acquire()
                key.arm_sample_keys()
                page = meta.block_page()
                key.load_kv(page=page)
                key.commit()
            _work_queue_tail(queue)

    _replace_query_load_task(tasks, cfg, warps, metadata, queue, q, w, qw_fork, 1)
    tasks.append(
        _ItemDomainTask(
            src_resources=[metadata, queue],
            dst_resources=list(keys),
            warp_idx=warps.threads // WARP_SIZE,
            num_warps=cfg.sample_copy_warps,
            num_registers=cfg.specialized_registers,
            name="SampleGatherTask",
            schedule=sample_load(metadata, queue, keys[0]),
        )
    )
    _add_proposal_node(tasks, graph, out)
    return tasks, graph


def sample_tasks(resource):
    @schedule
    def gather(state):
        with domain_loop(0, 1, 1):
            state.gather_score()

    @schedule
    def mma(state):
        with domain_loop(0, 1, 1):
            state.issue_mma()

    return [
        Task(
            src_resources=[resource],
            dst_resources=[],
            warp_idx=0,
            num_warps=WARPS_PER_WARPGROUP,
            name="SampleGatherScore",
            schedule=gather(resource),
        ),
        Task(
            src_resources=[resource],
            dst_resources=[],
            warp_idx=WARPS_PER_WARPGROUP,
            num_warps=1,
            name="SampleMma",
            schedule=mma(resource),
        ),
    ]


def proposal_tasks(resource, num_warps=WARPS_PER_WARPGROUP):
    @schedule
    def run(state):
        with domain_loop(0, 1, 1):
            state.propose()

    return [
        Task(
            src_resources=[resource],
            dst_resources=[],
            warp_idx=0,
            num_warps=num_warps,
            name="SampleProposal",
            schedule=run(resource),
        )
    ]


def create_sample_tasks(
    cfg,
    warps,
    queue,
    metadata,
    q,
    w,
    keys,
    accs,
    scores,
    out,
    qw_fork=None,
    stream_outputs=None,
    smem_outputs=None,
):
    metadata.sample_bounds_data = keys[0].tile_meta
    tasks, graph = _create_tasks(
        cfg,
        warps,
        queue,
        metadata,
        q,
        w,
        keys,
        accs,
        scores,
        out,
        qw_fork,
        stream_outputs,
        smem_outputs,
    )

    @schedule
    def sampled_load(meta, queue, *keys):
        with work_tile_loop(queue):
            bounds = meta.get_sample_bounds()
            with domain_loop(
                0,
                _ItemDomainTask.get_domain,
                cfg.stage_unroll,
                unroll=cfg.num_kv_stages
                // math.gcd(cfg.num_kv_stages, cfg.stage_unroll),
            ):
                for stage in range(cfg.stage_unroll):
                    key = keys[stage % cfg.kv_banks]
                    key.acquire()
                    for block in range(cfg.blocks_per_unit):
                        position = meta.block_page(
                            stream=stage * cfg.blocks_per_unit + block
                        )
                        key.load_sample_keys(page=position, bounds=bounds, block=block)
                    key.finish_sample_keys()
                    key.commit()
            _work_queue_tail(queue)

    @schedule
    def sampled_scale_load(meta, queue, *scales):
        with work_tile_loop(queue):
            bounds = meta.get_sample_bounds()
            with domain_loop(0, _ItemDomainTask.get_domain, cfg.stage_unroll):
                for stage in range(cfg.stage_unroll):
                    scale = scales[cfg.stage_accumulator_bank(stage)]
                    scale.acquire()
                    for block in range(cfg.blocks_per_unit):
                        position = meta.block_page(
                            stream=stage * cfg.blocks_per_unit + block
                        )
                        scale.load_sample_scales(
                            page=position, bounds=bounds, block=block
                        )
                    scale.commit()
            _work_queue_tail(queue)

    _replace_query_load_task(
        tasks, cfg, warps, metadata, queue, q, w, qw_fork, cfg.stage_unroll
    )
    for i, task in enumerate(tasks):
        if task.name == "LoadSfKTask":
            scales = [acc.sf_k for acc in accs]
            tasks[i] = _ItemDomainTask(
                src_resources=[metadata, queue],
                dst_resources=scales,
                warp_idx=warps.load_sfk.warp_idx,
                num_warps=warps.load_sfk.num_warps,
                num_registers=cfg.specialized_registers,
                name="LoadSfKTask",
                schedule=sampled_scale_load(metadata, queue, *scales),
            )
    tasks.append(
        _ItemDomainTask(
            src_resources=[metadata, queue],
            dst_resources=list(keys),
            warp_idx=warps.threads // WARP_SIZE,
            num_warps=cfg.sample_copy_warps,
            schedule=sampled_load(metadata, queue, *keys),
            num_registers=cfg.specialized_registers,
            name="SampleGatherTask",
        )
    )
    _add_proposal_node(tasks, graph, out)
    return tasks, graph
