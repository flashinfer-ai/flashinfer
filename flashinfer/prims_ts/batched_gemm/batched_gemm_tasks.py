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

"""Task factories for the BatchedGemm TS example.

Each factory captures the task schedule with ``@schedule`` and
returns a Task. Work bodies are in the resources; this file only wires
the schedule.
"""

from contextlib import contextmanager, nullcontext

import cutlass

from cutlass.experimental.task_scheduling.schedule_builder import (
    domain_loop,
    schedule,
    work_tile_loop,
)
from cutlass.experimental.task_scheduling.task import Task
from cutlass.experimental.task_scheduling.resources import MemoryResource, WorkQueue

from .batched_gemm_config import (
    BatchedGemmConfig,
    SfSmemToTmemCopy,
)
from .batched_gemm_cga import (
    operand_cga_policy,
    union_cga_policies,
    input_tma_group_control,
    CgaPolicy,
    has_multiple_umma_atoms,
    sfb_copy_uses_atom_leader,
)
from .mixed_cga_ts import _TS_LOWERS_STEPS, CgaTask, DenseTmaLoadTask, InputTmaTask
from .smem_misc_resources import (
    BatchedGemmWorkQueue,
    LocalityBatchedGemmWorkQueue,
    StaticBatchedGemmWorkQueue,
)

Constexpr = cutlass.Constexpr


def _is_persistent(cfg: BatchedGemmConfig) -> bool:
    return cfg.is_persistent


def _dense_split_k_unroll(cfg: BatchedGemmConfig) -> int:
    # Match the measured tile512 MMA unroll to an input ring. The six-stage
    # B ring improves the cooperative packed path; its loaders stay rolled.
    if cfg.dense_split_tma_pipeline and cfg.dense_m_repeats == 2:
        if cfg.num_stages_a == cfg.num_stages_b == 5:
            return 5
        if (
            cfg.dense_preload_epilogue
            and cfg.dense_epilogue_warps == 8
            and cfg.num_stages_a == 5
            and cfg.num_stages_b == 6
        ):
            return 6
    return 1


def _call_named_aux_if_present(resource, method_name: str, use_named: bool) -> None:
    if use_named:
        getattr(resource, method_name)()


def _producer_commit_prefetch_depth(resource) -> int:
    depth = getattr(resource, "producer_commit_prefetch_depth", 0)
    if depth <= 0:
        return 0
    pipeline_cfg = resource.pipeline_config
    if pipeline_cfg is None or not pipeline_cfg.advance_on_acquire:
        raise ValueError(
            f"{resource.name} sets producer_commit_prefetch_depth={depth}, "
            "but its pipeline does not use advance_on_acquire."
        )
    return depth


def _persistent_tail(work_queue) -> None:
    """Persistent WorkQueue consumer tail entries required on every task.

    ClcFetchAsync has no useful non-blocking consumer try-wait path.
    Emits only fetch_next_work(), which performs wait, response decode, and
    release, so keep the TS schedule to those semantic operations.
    """
    work_queue.wait()
    work_queue.get_and_advance_work_tile()
    work_queue.release()


def _persistent_work_tile_loop(cfg, work_queue):
    if cutlass.const_expr(cfg.use_early_exit):
        # CUDA-graph early exit over-launches token CTAs.  Use skip_if to
        # skip inactive persistent work-tile iterations while preserving the
        # WorkQueue tail that advances CLC to the next tile.  Schedule tracing
        # passes a resource proxy, so select the queue class from cfg.
        queue_cls = (
            LocalityBatchedGemmWorkQueue
            if cfg.uses_locality_split
            else BatchedGemmWorkQueue
        )
        return work_tile_loop(work_queue, skip_if=queue_cls.should_skip_work_tile)
    return work_tile_loop(work_queue)


def _persistent_skippable(cfg, wtwl):
    if cutlass.const_expr(cfg.use_early_exit):
        return wtwl.skippable()
    return nullcontext()


@contextmanager
def _work_tile_schedule_loop(cfg, work_queue, work_tile_preheader=None):
    """Wrap setup once per persistent work tile, or once for static schedules."""
    if _is_persistent(cfg):
        with _persistent_work_tile_loop(cfg, work_queue) as wtwl:
            if work_tile_preheader is not None:
                work_tile_preheader()
            with _persistent_skippable(cfg, wtwl):
                yield
            _persistent_tail(work_queue)
    else:
        if work_tile_preheader is not None:
            work_tile_preheader()
        yield


@contextmanager
def _k_tile_schedule_loop(cfg, work_queue, num_k_tiles: int, domain_start: int = 0):
    """Wrap a task body in either the persistent work-tile loop or static K loop."""
    # Keep these scopes nested: the task-scheduling DSL captures their structure.
    with _work_tile_schedule_loop(cfg, work_queue):  # noqa: SIM117
        with domain_loop(domain_start, num_k_tiles, 1):
            yield


def _call_schedule_with_optional_work_queue(
    schedule_fn, is_persistent: bool, work_queue, *resources
):
    if is_persistent:
        return schedule_fn(*resources, work_queue)
    return schedule_fn(*resources)


def _pdl_wait_resources(pdl_wait_resource):
    return [pdl_wait_resource] if pdl_wait_resource is not None else []


def _pdl_launch_resources(pdl_launch_resource):
    return [pdl_launch_resource] if pdl_launch_resource is not None else []


def _trigger_dependents_early(cfg: BatchedGemmConfig) -> bool:
    # Keep the trigger after the routing producer's wait: FC2 can read routing
    # metadata without waiting on FC1 under skip_early_exit_pdl.
    return cfg.uses_locality_split


def _make_task(
    cfg,
    *,
    cga_policy: CgaPolicy = CgaPolicy.ALL,
    legacy_run_only_on_cta_id=None,
    **kwargs,
):
    """Construct a topology-aware task only when its behavior requires one."""
    dst_resources = kwargs.get("dst_resources", ())
    input_resources = [r for r in dst_resources if getattr(r, "mixed_cga_kind", None)]
    task_cls = CgaTask
    if input_resources:
        # The DSL tracing rewriter crashes CPython 3.14 on star-unpacked generators.
        cga_policy = union_cga_policies(
            *[_resource_cga_policy(cfg, r) for r in input_resources]
        )
        # A combined task needs member gates even when its union selects ALL.
        if any(_resource_cga_policy(cfg, r) != cga_policy for r in input_resources):
            task_cls = InputTmaTask
    needs_global_cga_signaling = any(
        getattr(resource, "global_cga_producer_cta0", False)
        for resource in dst_resources
    )
    if (
        cga_policy != CgaPolicy.ALL
        or task_cls is InputTmaTask
        or needs_global_cga_signaling
        or legacy_run_only_on_cta_id is not None
    ):
        run_only_on_cta_id = (
            legacy_run_only_on_cta_id if cga_policy == CgaPolicy.ALL else None
        )
        return task_cls(
            cfg=cfg,
            cga_policy=cga_policy,
            run_only_on_cta_id=run_only_on_cta_id,
            **kwargs,
        )
    return Task(run_only_on_cta_id=legacy_run_only_on_cta_id, **kwargs)


def _schedule_resource(resource):
    group = getattr(resource, "pipeline_group", None)
    return getattr(group, resource.name) if group is not None else resource


def _resource_cga_policy(cfg, resource) -> CgaPolicy:
    kind = getattr(resource, "mixed_cga_kind", None)
    return CgaPolicy.ALL if kind is None else operand_cga_policy(cfg, kind)


# ---------------------------------------------------------------------------
# Load tasks
# ---------------------------------------------------------------------------


def create_load_a_task(
    cfg,
    gmem_a,
    smem_a,
    work_queue,
    num_k_tiles: int,
    work_throttle=None,
    pdl_wait_resource=None,
    pdl_launch_resource=None,
) -> Task:
    is_persistent = _is_persistent(cfg)
    has_work_throttle = is_persistent and work_throttle is not None
    has_pdl_wait = pdl_wait_resource is not None
    has_pdl_launch = pdl_launch_resource is not None
    has_prepare_gather_tile = hasattr(smem_a, "prepare_gather_tile")

    @schedule
    def load_a_schedule(gmem: MemoryResource, smem: MemoryResource, *extra) -> None:
        idx = 0
        throttle = extra[idx] if has_work_throttle else None
        idx += 1 if has_work_throttle else 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        pdl_launch = extra[idx] if has_pdl_launch else None
        idx += 1 if has_pdl_launch else 0
        wq = extra[idx] if is_persistent else None
        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        if pdl_launch is not None and _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()
        _ = gmem.init_coords_state()
        smem.init_load_state()
        with _work_tile_schedule_loop(cfg, wq):
            # The DSL captures these named outputs even though Python does not.
            coords = gmem.compute_a_coords_head()  # noqa: F841
            if cfg.weight_l2_evict_first:
                smem.prepare_weight_tile()
            _call_named_aux_if_present(
                smem, "prepare_gather_tile", has_prepare_gather_tile
            )
            if throttle is not None:
                throttle.try_acquire()
                throttle.acquire()
                throttle.commit()
            with domain_loop(0, num_k_tiles, 1):
                coord_a_k, coord_a_mn, coord_a_l, expert_idx, mn_limit = (
                    gmem.compute_a_coords_loop()
                )
                smem.try_acquire()
                smem.acquire()
                smem.load_a_tile(
                    coord_a_k=coord_a_k,
                    coord_a_mn=coord_a_mn,
                    coord_a_l=coord_a_l,
                    expert_idx=expert_idx,
                    mn_limit=mn_limit,
                )
                smem.commit()
        if pdl_launch is not None and not _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()

    extra_resources = []
    if has_work_throttle:
        extra_resources.append(work_throttle)
    if pdl_wait_resource is not None:
        extra_resources.append(pdl_wait_resource)
    if pdl_launch_resource is not None:
        extra_resources.append(pdl_launch_resource)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = load_a_schedule(
        gmem_a, _schedule_resource(smem_a), *extra_resources
    )
    return _make_task(
        cfg,
        cga_policy=_resource_cga_policy(cfg, smem_a),
        src_resources=(
            [gmem_a]
            + _pdl_wait_resources(pdl_wait_resource)
            + ([work_queue] if cfg.is_persistent else [])
        ),
        dst_resources=(
            [smem_a]
            + ([work_throttle] if has_work_throttle else [])
            + _pdl_launch_resources(pdl_launch_resource)
        ),
        warp_idx=cfg.warp_layout.load_a_warp_idx,
        num_warps=cfg.warp_layout.num_load_a_warps,
        schedule=captured_schedule,
        num_registers=cfg.load_a_task_regs,
        name="LoadATask",
    )


def create_load_b_task(
    cfg,
    gmem_b,
    smem_b,
    work_queue,
    num_k_tiles: int,
    work_throttle=None,
    pdl_wait_resource=None,
    pdl_launch_resource=None,
) -> Task:
    is_persistent = _is_persistent(cfg)
    has_work_throttle = is_persistent and work_throttle is not None
    has_pdl_wait = pdl_wait_resource is not None
    has_pdl_launch = pdl_launch_resource is not None
    has_prepare_gather_tile = hasattr(smem_b, "prepare_gather_tile")

    @schedule
    def load_b_schedule(gmem: MemoryResource, smem: MemoryResource, *extra) -> None:
        idx = 0
        throttle = extra[idx] if has_work_throttle else None
        idx += 1 if has_work_throttle else 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        pdl_launch = extra[idx] if has_pdl_launch else None
        idx += 1 if has_pdl_launch else 0
        wq = extra[idx] if is_persistent else None
        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        if pdl_launch is not None and _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()
        _ = gmem.init_coords_state()
        smem.init_load_state()
        with _work_tile_schedule_loop(cfg, wq):
            # The DSL captures these named outputs even though Python does not.
            coords = gmem.compute_b_coords_head()  # noqa: F841
            _call_named_aux_if_present(
                smem, "prepare_gather_tile", has_prepare_gather_tile
            )
            if throttle is not None:
                throttle.try_acquire()
                throttle.acquire()
                throttle.commit()
            with domain_loop(0, num_k_tiles, 1):
                coord_b_k, coord_b_mn, coord_b_l, mn_limit = (
                    gmem.compute_b_coords_loop()
                )
                smem.try_acquire()
                smem.acquire()
                smem.load_b_tile(
                    coord_b_k=coord_b_k,
                    coord_b_mn=coord_b_mn,
                    coord_b_l=coord_b_l,
                    mn_limit=mn_limit,
                )
                smem.commit()
        if pdl_launch is not None and not _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()

    extra_resources = []
    if has_work_throttle:
        extra_resources.append(work_throttle)
    if pdl_wait_resource is not None:
        extra_resources.append(pdl_wait_resource)
    if pdl_launch_resource is not None:
        extra_resources.append(pdl_launch_resource)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = load_b_schedule(
        gmem_b, _schedule_resource(smem_b), *extra_resources
    )
    return _make_task(
        cfg,
        cga_policy=_resource_cga_policy(cfg, smem_b),
        src_resources=(
            [gmem_b]
            + _pdl_wait_resources(pdl_wait_resource)
            + ([work_queue] if cfg.is_persistent else [])
        ),
        dst_resources=(
            [smem_b]
            + ([work_throttle] if has_work_throttle else [])
            + _pdl_launch_resources(pdl_launch_resource)
        ),
        warp_idx=cfg.warp_layout.load_b_warp_idx,
        num_warps=cfg.warp_layout.num_load_b_warps,
        schedule=captured_schedule,
        num_registers=cfg.load_b_task_regs,
        name="LoadBTask",
    )


def create_gather_task(
    cfg,
    gmem_act,
    smem_gather,
    work_queue,
    num_k_tiles: int,
    pdl_wait_resource=None,
    pdl_launch_resource=None,
) -> Task:
    """Gather task: LDGSTS load of routed activations into SMEM.

    Replaces LoadA (non-swapAB) or LoadB (swapAB) when activations need
    routing via route map.
    """
    is_persistent = _is_persistent(cfg)
    has_pdl_wait = pdl_wait_resource is not None
    has_pdl_launch = pdl_launch_resource is not None
    has_prepare_gather_tile = hasattr(smem_gather, "prepare_gather_tile")

    def _gather_gmem_consumer(gmem, *, head: bool):
        if head:
            if cfg.is_swap_ab:
                return gmem.compute_b_coords_head()
            return gmem.compute_a_coords_head()
        if cfg.is_swap_ab:
            return gmem.compute_b_coords_loop()
        return gmem.compute_a_coords_loop()

    def _gather_smem_producer(smem, coords):
        if cfg.is_swap_ab:
            coord_b_k, coord_b_mn, coord_b_l, mn_limit = coords
            smem.load_b_tile(
                coord_b_k=coord_b_k,
                coord_b_mn=coord_b_mn,
                coord_b_l=coord_b_l,
                mn_limit=mn_limit,
            )
        else:
            coord_a_k, coord_a_mn, coord_a_l, expert_idx, mn_limit = coords
            smem.load_a_tile(
                coord_a_k=coord_a_k,
                coord_a_mn=coord_a_mn,
                coord_a_l=coord_a_l,
                expert_idx=expert_idx,
                mn_limit=mn_limit,
            )

    @schedule
    def gather_schedule(gmem: MemoryResource, smem: MemoryResource, *extra) -> None:
        idx = 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        pdl_launch = extra[idx] if has_pdl_launch else None
        idx += 1 if has_pdl_launch else 0
        wq = extra[idx] if is_persistent else None
        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        if pdl_launch is not None and _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()
        _ = gmem.init_coords_state()
        smem.init_load_state()
        with _work_tile_schedule_loop(cfg, wq):
            coords = _gather_gmem_consumer(gmem, head=True)
            _call_named_aux_if_present(
                smem, "prepare_gather_tile", has_prepare_gather_tile
            )
            with domain_loop(0, num_k_tiles, 1):
                coords = _gather_gmem_consumer(gmem, head=False)
                smem.try_acquire()
                smem.acquire()
                _gather_smem_producer(smem, coords)
                smem.commit()
        if pdl_launch is not None and not _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()

    extra_resources = []
    if pdl_wait_resource is not None:
        extra_resources.append(pdl_wait_resource)
    if pdl_launch_resource is not None:
        extra_resources.append(pdl_launch_resource)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = gather_schedule(
        gmem_act, _schedule_resource(smem_gather), *extra_resources
    )
    return Task(
        src_resources=(
            [gmem_act]
            + _pdl_wait_resources(pdl_wait_resource)
            + ([work_queue] if cfg.is_persistent else [])
        ),
        dst_resources=[smem_gather] + _pdl_launch_resources(pdl_launch_resource),
        warp_idx=(
            cfg.warp_layout.load_b_warp_idx
            if cfg.is_swap_ab
            else cfg.warp_layout.load_a_warp_idx
        ),
        num_warps=(
            cfg.warp_layout.num_load_b_warps
            if cfg.is_swap_ab
            else cfg.warp_layout.num_load_a_warps
        ),
        schedule=captured_schedule,
        num_registers=(
            cfg.load_b_task_regs if cfg.is_swap_ab else cfg.load_a_task_regs
        ),
        name="GatherTask",
    )


def create_dense_tma_load_task(
    cfg,
    gmem_a,
    smem_a,
    gmem_b,
    smem_b,
    gmem_sfa,
    smem_sfa,
    gmem_sfb,
    smem_sfb,
    work_queue,
    num_k_tiles,
    work_throttle=None,
) -> Task:
    """One dense loader per CTA; resources elect their own multicast issuers.

    B's acquire waits once and arms the local atom's total transaction bytes.
    The other members share that stage and only advance their logical states.
    All CTAs participate in CLC, even when A/SFA or SFB is multicast to them.
    """
    is_persistent = _is_persistent(cfg)
    has_throttle = is_persistent and work_throttle is not None

    @schedule
    def load_schedule(
        ga: MemoryResource,
        a: MemoryResource,
        gb: MemoryResource,
        b: MemoryResource,
        gsa: MemoryResource,
        sa: MemoryResource,
        gsb: MemoryResource,
        sb: MemoryResource,
        *extra,
    ):
        throttle = extra[0] if has_throttle else None
        wq = extra[int(has_throttle)] if is_persistent else None
        _ = ga.init_coords_state()
        _ = gb.init_coords_state()
        _ = gsa.init_coords_state()
        _ = gsb.init_coords_state()
        a.init_load_state()
        b.init_load_state()
        sa.init_load_state()
        sb.init_load_state()
        with _work_tile_schedule_loop(cfg, wq):
            _ = ga.compute_a_coords_head()
            _ = gb.compute_b_coords_head()
            gsb.init_tile_state()
            if throttle is not None:
                throttle.try_acquire()
                throttle.acquire()
                throttle.commit()
            with domain_loop(0, num_k_tiles, 1, unroll=1):
                ak, amn, al, expert, alim = ga.compute_a_coords_loop()
                bk, bmn, bl, blim = gb.compute_b_coords_loop()
                sak, samn = gsa.compute_sfa_coords_loop()
                sbk, sbmn = gsb.compute_sfb_coords_loop()
                b.try_acquire()
                b.acquire()
                a.acquire()
                sa.acquire()
                sb.acquire()
                # Other X atoms depend on the first atom's B/SFB multicast.
                # Start those transfers before issuing its local A/SFA slices.
                if cfg.preferred_cluster_shape[0] > 2:
                    b.load_b_tile(
                        coord_b_k=bk, coord_b_mn=bmn, coord_b_l=bl, mn_limit=blim
                    )
                    sb.load_sfb_tile(coord_sfb_k=sbk, coord_sfb_mn=sbmn)
                    a.load_a_tile(
                        coord_a_k=ak,
                        coord_a_mn=amn,
                        coord_a_l=al,
                        expert_idx=expert,
                        mn_limit=alim,
                    )
                    sa.load_sfa_tile(coord_sfa_k=sak, coord_sfa_mn=samn)
                else:
                    a.load_a_tile(
                        coord_a_k=ak,
                        coord_a_mn=amn,
                        coord_a_l=al,
                        expert_idx=expert,
                        mn_limit=alim,
                    )
                    b.load_b_tile(
                        coord_b_k=bk, coord_b_mn=bmn, coord_b_l=bl, mn_limit=blim
                    )
                    sa.load_sfa_tile(coord_sfa_k=sak, coord_sfa_mn=samn)
                    sb.load_sfb_tile(coord_sfb_k=sbk, coord_sfb_mn=sbmn)
                a.commit()
                b.commit()
                sa.commit()
                sb.commit()

    extra = ([work_throttle] if has_throttle else []) + (
        [work_queue] if is_persistent else []
    )
    captured = load_schedule(
        gmem_a,
        _schedule_resource(smem_a),
        gmem_b,
        _schedule_resource(smem_b),
        gmem_sfa,
        _schedule_resource(smem_sfa),
        gmem_sfb,
        _schedule_resource(smem_sfb),
        *extra,
    )
    return DenseTmaLoadTask(
        cfg=cfg,
        cga_policy=input_tma_group_control(cfg).participants,
        src_resources=[gmem_a, gmem_b, gmem_sfa, gmem_sfb]
        + ([work_queue] if is_persistent else []),
        dst_resources=[smem_a, smem_b, smem_sfa, smem_sfb]
        + ([work_throttle] if has_throttle else []),
        warp_idx=cfg.warp_layout.load_a_warp_idx,
        num_warps=1,
        schedule=captured,
        num_registers=max(
            cfg.load_a_task_regs,
            cfg.load_b_task_regs,
            cfg.load_sfa_task_regs,
            cfg.load_sfb_task_regs,
        ),
        name="DenseTmaLoadTask",
    )


def create_dense_pair_tma_load_tasks(
    cfg, ga, a, gb, b, gsa, sa, gsb, sb, work_queue, num_k_tiles
):
    """Load activations and weights independently, retaining each pair's SF cursor."""

    # Eight-warp packed output benefits from compact loader loops. Keep the
    # MMA ring-sized unrolling independent, and preserve the four-warp path.
    k_loop_unroll = (
        1
        if cfg.dense_preload_epilogue and cfg.dense_epilogue_warps == 8
        else _dense_split_k_unroll(cfg)
    )

    def make_pair(g, operand, gs, sf, is_b):
        @schedule
        def load_pair(g, operand, gs, sf, wq):
            _ = g.init_coords_state()
            _ = gs.init_coords_state()
            operand.init_load_state()
            sf.init_load_state()
            with _work_tile_schedule_loop(cfg, wq):
                if is_b:
                    _ = g.compute_b_coords_head()
                    gs.init_tile_state()
                else:
                    _ = g.compute_a_coords_head()
                with domain_loop(0, num_k_tiles, 1, unroll=k_loop_unroll):
                    if is_b:
                        k, mn, l, limit = g.compute_b_coords_loop()
                        sk, smn = gs.compute_sfb_coords_loop()
                    else:
                        k, mn, l, expert, limit = g.compute_a_coords_loop()
                        sk, smn = gs.compute_sfa_coords_loop()
                    # No independent work separates a probe from this wait.
                    # Wait directly instead of carrying a probe-status token.
                    operand.acquire()
                    sf.acquire()
                    if is_b:
                        operand.load_b_tile(
                            coord_b_k=k, coord_b_mn=mn, coord_b_l=l, mn_limit=limit
                        )
                        sf.load_sfb_tile(coord_sfb_k=sk, coord_sfb_mn=smn)
                    else:
                        operand.load_a_tile(
                            coord_a_k=k,
                            coord_a_mn=mn,
                            coord_a_l=l,
                            expert_idx=expert,
                            mn_limit=limit,
                        )
                        sf.load_sfa_tile(coord_sfa_k=sk, coord_sfa_mn=smn)
                    operand.commit()
                    # Newer TS rejects an acquired member without a commit;
                    # DenseTmaLoadTask drops the shared-cursor alias's commit.
                    if not cfg.uses_routed_weight_pipeline or _TS_LOWERS_STEPS:
                        sf.commit()

        captured = load_pair(
            g, _schedule_resource(operand), gs, _schedule_resource(sf), work_queue
        )
        return DenseTmaLoadTask(
            cfg=cfg,
            cga_policy=input_tma_group_control(cfg, "b" if is_b else "a").participants,
            src_resources=[g, gs, work_queue],
            dst_resources=[operand, sf],
            warp_idx=cfg.warp_layout.load_b_warp_idx
            if is_b
            else cfg.warp_layout.load_a_warp_idx,
            num_warps=1,
            schedule=captured,
            num_registers=max(cfg.load_b_task_regs, cfg.load_sfb_task_regs)
            if is_b
            else max(cfg.load_a_task_regs, cfg.load_sfa_task_regs),
            name="DenseWeightLoad" if is_b else "DenseActivationLoad",
        )

    if cfg.uses_routed_weight_pipeline:
        return [make_pair(gb, b, gsb, sb, True)]
    return [make_pair(ga, a, gsa, sa, False), make_pair(gb, b, gsb, sb, True)]


def create_fused_load_a_sfa_task(
    cfg,
    gmem_a,
    smem_a,
    gmem_sfa,
    smem_sfa,
    work_queue,
    num_k_tiles: int,
    work_throttle=None,
    pdl_wait_resource=None,
) -> Task:
    """Load the weight operand and its scale factors on the same warp.

    This is the swap-AB high-throughput schedule used by TRT-LLM Gen: one warp
    issues both TMA streams before committing either pipeline.
    ``pdl_wait_resource`` orders the routing-metadata reads (``tile_idx``,
    ``mn_limit``) that select the expert's weights after the grid wait.
    """
    is_persistent = _is_persistent(cfg)
    has_work_throttle = is_persistent and work_throttle is not None
    has_pdl_wait = pdl_wait_resource is not None
    has_prepare_a_tile = hasattr(smem_a, "prepare_gather_tile")
    has_prepare_sfa_tile = hasattr(smem_sfa, "prepare_sfa_tile")

    @schedule
    def fused_load_a_sfa_schedule(
        gmem_a_res: MemoryResource,
        smem_a_res: MemoryResource,
        gmem_sfa_res: MemoryResource,
        smem_sfa_res: MemoryResource,
        *extra,
    ) -> None:
        idx = 0
        throttle = extra[idx] if has_work_throttle else None
        idx += 1 if has_work_throttle else 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        wq = extra[idx] if is_persistent else None

        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        _ = gmem_a_res.init_coords_state()
        _ = gmem_sfa_res.init_coords_state()
        smem_a_res.init_load_state()
        smem_sfa_res.init_load_state()
        with _work_tile_schedule_loop(cfg, wq):
            _ = gmem_a_res.compute_a_coords_head()
            if cfg.weight_l2_evict_first:
                smem_a_res.prepare_weight_tile()
            _call_named_aux_if_present(
                smem_a_res, "prepare_gather_tile", has_prepare_a_tile
            )
            _call_named_aux_if_present(
                smem_sfa_res, "prepare_sfa_tile", has_prepare_sfa_tile
            )
            if throttle is not None:
                throttle.try_acquire()
                throttle.acquire()
                throttle.commit()
            with domain_loop(0, num_k_tiles, 1):
                coord_a_k, coord_a_mn, coord_a_l, expert_idx, mn_limit = (
                    gmem_a_res.compute_a_coords_loop()
                )
                coord_sfa_k, coord_sfa_mn = gmem_sfa_res.compute_sfa_coords_loop()
                smem_a_res.try_acquire()
                smem_sfa_res.try_acquire()
                smem_a_res.acquire()
                smem_sfa_res.acquire()
                smem_a_res.load_a_tile(
                    coord_a_k=coord_a_k,
                    coord_a_mn=coord_a_mn,
                    coord_a_l=coord_a_l,
                    expert_idx=expert_idx,
                    mn_limit=mn_limit,
                )
                smem_sfa_res.load_sfa_tile(
                    coord_sfa_k=coord_sfa_k,
                    coord_sfa_mn=coord_sfa_mn,
                )
                smem_a_res.commit()
                smem_sfa_res.commit()

    extra_resources = []
    if has_work_throttle:
        extra_resources.append(work_throttle)
    if pdl_wait_resource is not None:
        extra_resources.append(pdl_wait_resource)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = fused_load_a_sfa_schedule(
        gmem_a,
        smem_a,
        gmem_sfa,
        smem_sfa,
        *extra_resources,
    )
    return _make_task(
        cfg,
        cga_policy=_resource_cga_policy(cfg, smem_a),
        src_resources=(
            [gmem_a, gmem_sfa]
            + _pdl_wait_resources(pdl_wait_resource)
            + ([work_queue] if cfg.is_persistent else [])
        ),
        dst_resources=[smem_a, smem_sfa]
        + ([work_throttle] if has_work_throttle else []),
        warp_idx=cfg.warp_layout.load_a_warp_idx,
        num_warps=cfg.warp_layout.num_load_a_warps,
        schedule=captured_schedule,
        num_registers=max(cfg.load_a_task_regs, cfg.load_sfa_task_regs),
        name="FusedLoadASfATask",
    )


def create_fused_gather_sfb_task(
    cfg,
    gmem_b,
    smem_b,
    gmem_sfb,
    smem_sfb,
    work_queue,
    num_k_tiles: int,
    pdl_wait_resource=None,
    pdl_launch_resource=None,
) -> Task:
    """Gather routed activations and their SFs with one LDGSTS warpgroup.

    Both resources advance their acquire cursor ahead of the commit cursor.
    The SFB copy closes the shared cp.async group, then its drain publishes
    both barriers together after the same two-stage prefetch window as Gen.
    """
    is_persistent = _is_persistent(cfg)
    has_pdl_wait = pdl_wait_resource is not None
    has_pdl_launch = pdl_launch_resource is not None
    has_prepare_gather_tile = hasattr(smem_b, "prepare_gather_tile")
    has_prepare_sfb_tile = hasattr(smem_sfb, "prepare_sfb_tile")
    prefetch_depth = _producer_commit_prefetch_depth(smem_sfb)

    @schedule
    def fused_gather_sfb_schedule(
        gmem_b_res: MemoryResource,
        smem_b_res: MemoryResource,
        gmem_sfb_res: MemoryResource,
        smem_sfb_res: MemoryResource,
        *extra,
    ) -> None:
        idx = 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        pdl_launch = extra[idx] if has_pdl_launch else None
        idx += 1 if has_pdl_launch else 0
        wq = extra[idx] if is_persistent else None
        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        if pdl_launch is not None and _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()

        _ = gmem_b_res.init_coords_state()
        _ = gmem_sfb_res.init_coords_state()
        smem_b_res.init_load_state()
        smem_sfb_res.init_load_state()
        with _work_tile_schedule_loop(cfg, wq):
            _ = gmem_b_res.compute_b_coords_head()
            _ = gmem_sfb_res.init_tile_state()
            _call_named_aux_if_present(
                smem_b_res, "prepare_gather_tile", has_prepare_gather_tile
            )
            _call_named_aux_if_present(
                smem_sfb_res, "prepare_sfb_tile", has_prepare_sfb_tile
            )
            if prefetch_depth > 0:
                for prefetch_idx in range(prefetch_depth):
                    coord_b_k, coord_b_mn, coord_b_l, mn_limit = (
                        gmem_b_res.compute_b_coords_prefetch(prefetch_idx=prefetch_idx)
                    )
                    coord_sfb_k, coord_sfb_mn = gmem_sfb_res.compute_sfb_coords_head(
                        prefetch_idx=prefetch_idx + 1
                    )
                    smem_b_res.try_acquire()
                    smem_sfb_res.try_acquire()
                    smem_b_res.acquire()
                    smem_sfb_res.acquire()
                    smem_b_res.load_b_tile(
                        coord_b_k=coord_b_k,
                        coord_b_mn=coord_b_mn,
                        coord_b_l=coord_b_l,
                        mn_limit=mn_limit,
                    )
                    smem_sfb_res.load_sfb_tile(
                        coord_sfb_k=coord_sfb_k,
                        coord_sfb_mn=coord_sfb_mn,
                    )
                with domain_loop(prefetch_depth, num_k_tiles, 1):
                    smem_sfb_res.drain_loop()
                    smem_b_res.commit()
                    smem_sfb_res.commit()
                    coord_b_k, coord_b_mn, coord_b_l, mn_limit = (
                        gmem_b_res.compute_b_coords_loop()
                    )
                    coord_sfb_k, coord_sfb_mn = gmem_sfb_res.compute_sfb_coords_loop()
                    smem_b_res.try_acquire()
                    smem_sfb_res.try_acquire()
                    smem_b_res.acquire()
                    smem_sfb_res.acquire()
                    smem_b_res.load_b_tile(
                        coord_b_k=coord_b_k,
                        coord_b_mn=coord_b_mn,
                        coord_b_l=coord_b_l,
                        mn_limit=mn_limit,
                    )
                    smem_sfb_res.load_sfb_tile(
                        coord_sfb_k=coord_sfb_k,
                        coord_sfb_mn=coord_sfb_mn,
                    )
                for prefetch_idx in range(prefetch_depth):
                    smem_sfb_res.drain_tail(prefetch_idx=prefetch_idx)
                    smem_b_res.commit()
                    smem_sfb_res.commit()
            else:
                with domain_loop(0, num_k_tiles, 1):
                    coord_b_k, coord_b_mn, coord_b_l, mn_limit = (
                        gmem_b_res.compute_b_coords_loop()
                    )
                    coord_sfb_k, coord_sfb_mn = gmem_sfb_res.compute_sfb_coords_loop()
                    smem_b_res.try_acquire()
                    smem_sfb_res.try_acquire()
                    smem_b_res.acquire()
                    smem_sfb_res.acquire()
                    smem_b_res.load_b_tile(
                        coord_b_k=coord_b_k,
                        coord_b_mn=coord_b_mn,
                        coord_b_l=coord_b_l,
                        mn_limit=mn_limit,
                    )
                    smem_sfb_res.load_sfb_tile(
                        coord_sfb_k=coord_sfb_k,
                        coord_sfb_mn=coord_sfb_mn,
                    )
                    smem_sfb_res.drain_loop()
                    smem_b_res.commit()
                    smem_sfb_res.commit()
        if pdl_launch is not None and not _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()

    extra_resources = []
    if pdl_wait_resource is not None:
        extra_resources.append(pdl_wait_resource)
    if pdl_launch_resource is not None:
        extra_resources.append(pdl_launch_resource)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = fused_gather_sfb_schedule(
        gmem_b,
        smem_b,
        gmem_sfb,
        smem_sfb,
        *extra_resources,
    )
    return Task(
        src_resources=(
            [gmem_b, gmem_sfb]
            + _pdl_wait_resources(pdl_wait_resource)
            + ([work_queue] if cfg.is_persistent else [])
        ),
        dst_resources=[smem_b, smem_sfb] + _pdl_launch_resources(pdl_launch_resource),
        warp_idx=(
            cfg.warp_layout.load_b_warp_idx
            if cfg.is_swap_ab
            else cfg.warp_layout.load_a_warp_idx
        ),
        num_warps=(
            cfg.warp_layout.num_load_b_warps
            if cfg.is_swap_ab
            else cfg.warp_layout.num_load_a_warps
        ),
        schedule=captured_schedule,
        num_registers=max(
            (cfg.load_b_task_regs if cfg.is_swap_ab else cfg.load_a_task_regs),
            cfg.load_sfb_task_regs,
        ),
        name="FusedGatherSfBTask",
    )


def create_sync_task(
    cfg,
    proxy_cluster,
    ready_resources,
    work_queue,
    num_k_tiles: int,
    sync_warp_idx: int = 7,
) -> Task:
    """Cross-CTA sync task (2-CTA only).

    Each CTA waits for its own LDGSTS completions, then contributes to
    the atom leader's proxy. Compact local SF copies also require a relay
    release, preventing their loader from recycling a stage before this wait.
    """
    is_persistent = _is_persistent(cfg)
    releases_local_sfb = (
        cfg.uses_ldgsts_sf_relay
        and cfg.is_swap_ab
        and cfg.sfb_smem_to_tmem_copy == int(SfSmemToTmemCopy.LDS_STTM)
    )

    @schedule
    def sync_schedule(
        proxy: MemoryResource,
        *extra,
    ) -> None:
        ready = extra[: len(ready_resources)]
        wq = extra[-1] if is_persistent else None
        with _k_tile_schedule_loop(cfg, wq, num_k_tiles):
            if releases_local_sfb:
                # With a local copy co-consumer, reserve the proxy slot
                # before observing the next SF completion.
                proxy.try_acquire()
                proxy.acquire()
            for resource in ready:
                resource.try_wait()
                resource.wait()
            if not releases_local_sfb:
                proxy.try_acquire()
                proxy.acquire()
            proxy.publish_smem_writes()
            proxy.commit()
            if releases_local_sfb:
                ready[-1].release()

    captured_schedule = _call_schedule_with_optional_work_queue(
        sync_schedule,
        is_persistent,
        work_queue,
        proxy_cluster,
        *ready_resources,
    )
    return Task(
        src_resources=[
            member
            for resource in ready_resources
            for member in getattr(resource, "members", [resource])
        ]
        + ([work_queue] if cfg.is_persistent else []),
        dst_resources=[proxy_cluster],
        warp_idx=sync_warp_idx,
        num_warps=1,
        schedule=captured_schedule,
        num_registers=cfg.sync_task_regs,
        name="SyncTask",
    )


def create_load_sfa_task(
    cfg,
    gmem_sfa,
    smem_sfa,
    work_queue,
    num_k_tiles: int,
    pdl_wait_resource=None,
    pdl_launch_resource=None,
) -> Task:
    is_persistent = _is_persistent(cfg)
    has_pdl_wait = pdl_wait_resource is not None
    has_pdl_launch = pdl_launch_resource is not None
    has_prepare_sfa_tile = hasattr(smem_sfa, "prepare_sfa_tile")
    needs_drain = (
        cfg.has_routed_sfs
        and cfg.uses_ldgsts_routed_sfs
        and hasattr(smem_sfa, "drain_loop")
        and not (cfg.is_rubin and getattr(smem_sfa, "uses_async_load_pipeline", False))
    )
    prefetch_depth = _producer_commit_prefetch_depth(smem_sfa)

    @schedule
    def load_sfa_schedule(gmem: MemoryResource, smem: MemoryResource, *extra) -> None:
        idx = 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        pdl_launch = extra[idx] if has_pdl_launch else None
        idx += 1 if has_pdl_launch else 0
        wq = extra[idx] if is_persistent else None
        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        if pdl_launch is not None and _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()
        _ = gmem.init_coords_state()
        smem.init_load_state()
        with _work_tile_schedule_loop(cfg, wq):
            _call_named_aux_if_present(smem, "prepare_sfa_tile", has_prepare_sfa_tile)
            if prefetch_depth > 0:
                for prefetch_idx in range(prefetch_depth):
                    coord_sfa_k, coord_sfa_mn = gmem.compute_sfa_coords_head(
                        prefetch_idx=prefetch_idx
                    )
                    smem.try_acquire()
                    smem.acquire()
                    smem.load_sfa_tile(
                        coord_sfa_k=coord_sfa_k,
                        coord_sfa_mn=coord_sfa_mn,
                    )
                with domain_loop(prefetch_depth, num_k_tiles, 1):
                    if needs_drain:
                        smem.drain_loop()
                    smem.commit()
                    coord_sfa_k, coord_sfa_mn = gmem.compute_sfa_coords_loop()
                    smem.try_acquire()
                    smem.acquire()
                    smem.load_sfa_tile(
                        coord_sfa_k=coord_sfa_k,
                        coord_sfa_mn=coord_sfa_mn,
                    )
                for prefetch_idx in range(prefetch_depth):
                    if needs_drain:
                        smem.drain_tail(prefetch_idx=prefetch_idx)
                    smem.commit()
            else:
                with domain_loop(0, num_k_tiles, 1):
                    coord_sfa_k, coord_sfa_mn = gmem.compute_sfa_coords_loop()
                    smem.try_acquire()
                    smem.acquire()
                    smem.load_sfa_tile(
                        coord_sfa_k=coord_sfa_k,
                        coord_sfa_mn=coord_sfa_mn,
                    )
                    if needs_drain:
                        smem.drain_loop()
                    smem.commit()
        if pdl_launch is not None and not _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()

    extra_resources = []
    if pdl_wait_resource is not None:
        extra_resources.append(pdl_wait_resource)
    if pdl_launch_resource is not None:
        extra_resources.append(pdl_launch_resource)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = load_sfa_schedule(
        gmem_sfa, _schedule_resource(smem_sfa), *extra_resources
    )
    return _make_task(
        cfg,
        cga_policy=_resource_cga_policy(cfg, smem_sfa),
        src_resources=(
            [gmem_sfa]
            + _pdl_wait_resources(pdl_wait_resource)
            + ([work_queue] if cfg.is_persistent else [])
        ),
        dst_resources=[smem_sfa] + _pdl_launch_resources(pdl_launch_resource),
        warp_idx=cfg.warp_layout.load_sfa_warp_idx,
        num_warps=cfg.warp_layout.num_load_sfa_warps,
        schedule=captured_schedule,
        num_registers=cfg.load_sfa_task_regs,
        name="LoadSfATask",
    )


def create_load_sfb_task(
    cfg,
    gmem_sfb,
    smem_sfb,
    work_queue,
    num_k_tiles: int,
    pdl_wait_resource=None,
    pdl_launch_resource=None,
) -> Task:
    is_persistent = _is_persistent(cfg)
    has_pdl_wait = pdl_wait_resource is not None
    has_pdl_launch = pdl_launch_resource is not None
    has_prepare_sfb_tile = hasattr(smem_sfb, "prepare_sfb_tile")
    needs_drain = (
        cfg.has_routed_sfs
        and cfg.uses_ldgsts_routed_sfs
        and hasattr(smem_sfb, "drain_loop")
        and not (cfg.is_rubin and getattr(smem_sfb, "uses_async_load_pipeline", False))
    )
    prefetch_depth = _producer_commit_prefetch_depth(smem_sfb)

    @schedule
    def load_sfb_schedule(gmem: MemoryResource, smem: MemoryResource, *extra) -> None:
        idx = 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        pdl_launch = extra[idx] if has_pdl_launch else None
        idx += 1 if has_pdl_launch else 0
        wq = extra[idx] if is_persistent else None
        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        if pdl_launch is not None and _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()
        _ = gmem.init_coords_state()
        smem.init_load_state()
        with _work_tile_schedule_loop(cfg, wq):
            _ = gmem.init_tile_state()
            _call_named_aux_if_present(smem, "prepare_sfb_tile", has_prepare_sfb_tile)
            if prefetch_depth > 0:
                for prefetch_idx in range(prefetch_depth):
                    coord_sfb_k, coord_sfb_mn = gmem.compute_sfb_coords_head(
                        prefetch_idx=prefetch_idx + 1
                    )
                    smem.try_acquire()
                    smem.acquire()
                    smem.load_sfb_tile(
                        coord_sfb_k=coord_sfb_k,
                        coord_sfb_mn=coord_sfb_mn,
                    )
                with domain_loop(prefetch_depth, num_k_tiles, 1):
                    if needs_drain:
                        smem.drain_loop()
                    smem.commit()
                    coord_sfb_k, coord_sfb_mn = gmem.compute_sfb_coords_loop()
                    smem.try_acquire()
                    smem.acquire()
                    smem.load_sfb_tile(
                        coord_sfb_k=coord_sfb_k,
                        coord_sfb_mn=coord_sfb_mn,
                    )
                for prefetch_idx in range(prefetch_depth):
                    if needs_drain:
                        smem.drain_tail(prefetch_idx=prefetch_idx)
                    smem.commit()
            else:
                with domain_loop(0, num_k_tiles, 1):
                    coord_sfb_k, coord_sfb_mn = gmem.compute_sfb_coords_loop()
                    smem.try_acquire()
                    smem.acquire()
                    smem.load_sfb_tile(
                        coord_sfb_k=coord_sfb_k,
                        coord_sfb_mn=coord_sfb_mn,
                    )
                    if needs_drain:
                        smem.drain_loop()
                    smem.commit()
        if pdl_launch is not None and not _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()

    extra_resources = []
    if pdl_wait_resource is not None:
        extra_resources.append(pdl_wait_resource)
    if pdl_launch_resource is not None:
        extra_resources.append(pdl_launch_resource)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = load_sfb_schedule(
        gmem_sfb, _schedule_resource(smem_sfb), *extra_resources
    )
    return _make_task(
        cfg,
        cga_policy=_resource_cga_policy(cfg, smem_sfb),
        src_resources=(
            [gmem_sfb]
            + _pdl_wait_resources(pdl_wait_resource)
            + ([work_queue] if cfg.is_persistent else [])
        ),
        dst_resources=[smem_sfb] + _pdl_launch_resources(pdl_launch_resource),
        warp_idx=cfg.warp_layout.load_sfb_warp_idx,
        num_warps=cfg.warp_layout.num_load_sfb_warps,
        schedule=captured_schedule,
        num_registers=cfg.load_sfb_task_regs,
        name="LoadSfBTask",
    )


# ---------------------------------------------------------------------------
# Copy SF tasks (LDS+STTM, only when not UTCCP-fused)
# ---------------------------------------------------------------------------


def create_copy_sfa_task(
    cfg,
    smem_sfa,
    tmem_sfa,
    work_queue,
    num_k_tiles: int,
    relay_proxy=None,
) -> Task:
    is_persistent = _is_persistent(cfg)
    relay_resources = [relay_proxy] if relay_proxy is not None else []
    has_relay = relay_proxy is not None

    @schedule
    def copy_sfa_schedule(smem: MemoryResource, tmem: MemoryResource, *extra) -> None:
        proxy = extra[0] if has_relay else None
        wq = extra[-1] if is_persistent else None
        _ = smem.init_s2t_state()
        tmem.init_copy_state()
        with _k_tile_schedule_loop(cfg, wq, num_k_tiles):
            if has_relay:
                proxy.wait()
                proxy.acquire_sf_copy_visibility()
            if not (
                has_relay and cfg.sfa_smem_to_tmem_copy == int(SfSmemToTmemCopy.UTCCP)
            ):
                smem.try_wait()
                smem.wait()
            desc_a_s2t_base, smem_sfa_stage_ptr = smem.build_sfa_s2t_desc()
            tmem.acquire()
            tmem.copy_sfa(
                desc_a_s2t_base=desc_a_s2t_base,
                smem_sfa_stage_ptr=smem_sfa_stage_ptr,
            )
            tmem.commit()
            smem.release()

    captured_schedule = _call_schedule_with_optional_work_queue(
        copy_sfa_schedule,
        is_persistent,
        work_queue,
        smem_sfa,
        tmem_sfa,
        *relay_resources,
    )
    copy_is_leader_scoped = cfg.uses_two_cta_mma and cfg.sfa_smem_to_tmem_copy == int(
        SfSmemToTmemCopy.UTCCP
    )
    copy_policy = (
        CgaPolicy.ATOM_LEADER
        if copy_is_leader_scoped and has_multiple_umma_atoms(cfg)
        else CgaPolicy.ALL
    )
    return _make_task(
        cfg,
        cga_policy=copy_policy,
        # LDS+STTM consumes CTA-local SMEM and therefore runs in every CTA.
        # Only UTCCP is owned by one CTA per UMMA atom.
        legacy_run_only_on_cta_id=0 if copy_is_leader_scoped else None,
        src_resources=[smem_sfa]
        + relay_resources
        + ([work_queue] if cfg.is_persistent else []),
        dst_resources=[tmem_sfa],
        warp_idx=cfg.warp_layout.copy_sfa_warp_idx,
        num_warps=cfg.warp_layout.num_copy_sfa_warps,
        schedule=captured_schedule,
        num_registers=cfg.copy_sfa_task_regs,
        name="CopySfATask",
    )


def create_copy_sfb_task(
    cfg,
    smem_sfb,
    tmem_sfb,
    work_queue,
    num_k_tiles: int,
    relay_proxy=None,
) -> Task:
    is_persistent = _is_persistent(cfg)
    relay_resources = [relay_proxy] if relay_proxy is not None else []
    has_relay = relay_proxy is not None

    @schedule
    def copy_sfb_schedule(smem: MemoryResource, tmem: MemoryResource, *extra) -> None:
        proxy = extra[0] if has_relay else None
        wq = extra[-1] if is_persistent else None
        _ = smem.init_s2t_state()
        tmem.init_copy_state()

        def issue_sfb_copy() -> None:
            if has_relay:
                proxy.wait()
                proxy.acquire_sf_copy_visibility()
            if not (has_relay and sfb_copy_uses_atom_leader(cfg)):
                smem.try_wait()
                smem.wait()
            desc_b_s2t_base, smem_sfb_stage_ptr = smem.build_sfb_s2t_desc()
            tmem.acquire()
            tmem.copy_sfb(
                desc_b_s2t_base=desc_b_s2t_base,
                smem_sfb_stage_ptr=smem_sfb_stage_ptr,
            )

        with _k_tile_schedule_loop(cfg, wq, num_k_tiles):
            issue_sfb_copy()
            tmem.commit()
            smem.release()

    captured_schedule = _call_schedule_with_optional_work_queue(
        copy_sfb_schedule,
        is_persistent,
        work_queue,
        smem_sfb,
        tmem_sfb,
        *relay_resources,
    )
    copy_is_leader_scoped = sfb_copy_uses_atom_leader(cfg)
    # A legacy 2-CTA CGA has one UMMA atom, so CTA0 ownership can remain a
    # stock Task constraint.  Wider physical CGAs need CgaTask to select one
    # leader from every atom; in that case run_only_on_cta_id must stay unset.
    copy_policy = (
        CgaPolicy.ATOM_LEADER
        if copy_is_leader_scoped and has_multiple_umma_atoms(cfg)
        else CgaPolicy.ALL
    )
    return _make_task(
        cfg,
        cga_policy=copy_policy,
        legacy_run_only_on_cta_id=0 if copy_is_leader_scoped else None,
        src_resources=[smem_sfb]
        + relay_resources
        + ([work_queue] if cfg.is_persistent else []),
        dst_resources=[tmem_sfb],
        warp_idx=cfg.warp_layout.copy_sfb_warp_idx,
        num_warps=cfg.warp_layout.num_copy_sfb_warps,
        schedule=captured_schedule,
        num_registers=cfg.copy_sfb_task_regs,
        name="CopySfBTask",
    )


def create_copy_sfab_task(
    cfg,
    smem_sfa,
    smem_sfb,
    tmem_sfab,
    work_queue,
    num_k_tiles: int,
    relay_proxy=None,
) -> Task:
    is_persistent = _is_persistent(cfg)
    relay_resources = [relay_proxy] if relay_proxy is not None else []
    has_relay = relay_proxy is not None

    @schedule
    def copy_sfab_schedule(
        smem_a: MemoryResource,
        smem_b: MemoryResource,
        tmem: MemoryResource,
        *extra,
    ) -> None:
        proxy = extra[0] if has_relay else None
        wq = extra[-1] if is_persistent else None
        _ = smem_a.init_s2t_state()
        _ = smem_b.init_s2t_state()
        tmem.init_copy_state()

        def issue_sfab_copy():
            if has_relay:
                proxy.wait()
                proxy.acquire_sf_copy_visibility()
            if not (has_relay and not cfg.is_swap_ab):
                smem_a.try_wait()
            if not (has_relay and cfg.is_swap_ab):
                smem_b.try_wait()
            if not (has_relay and not cfg.is_swap_ab):
                smem_a.wait()
            if not (has_relay and cfg.is_swap_ab):
                smem_b.wait()
            desc_a_s2t_base, smem_sfa_stage_ptr = smem_a.build_sfa_s2t_desc()
            desc_b_s2t_base, smem_sfb_stage_ptr = smem_b.build_sfb_s2t_desc()
            tmem.acquire()
            tmem.copy_sfab(
                desc_a_s2t_base=desc_a_s2t_base,
                smem_sfa_stage_ptr=smem_sfa_stage_ptr,
                desc_b_s2t_base=desc_b_s2t_base,
                smem_sfb_stage_ptr=smem_sfb_stage_ptr,
            )

        def commit_previous_sfab_copy():
            tmem.commit()
            smem_a.release()
            smem_b.release()

        with _work_tile_schedule_loop(cfg, wq):
            issue_sfab_copy()
            with domain_loop(1, num_k_tiles, 1):
                commit_previous_sfab_copy()
                issue_sfab_copy()
            commit_previous_sfab_copy()

    captured_schedule = _call_schedule_with_optional_work_queue(
        copy_sfab_schedule,
        is_persistent,
        work_queue,
        smem_sfa,
        smem_sfb,
        tmem_sfab,
        *relay_resources,
    )
    return _make_task(
        cfg,
        cga_policy=(
            CgaPolicy.ATOM_LEADER if has_multiple_umma_atoms(cfg) else CgaPolicy.ALL
        ),
        legacy_run_only_on_cta_id=0 if cfg.uses_two_cta_mma else None,
        src_resources=[smem_sfa, smem_sfb]
        + relay_resources
        + ([work_queue] if cfg.is_persistent else []),
        dst_resources=[tmem_sfab],
        warp_idx=cfg.warp_layout.copy_sfa_warp_idx,
        num_warps=cfg.warp_layout.num_copy_sfa_warps,
        schedule=captured_schedule,
        num_registers=cfg.copy_sfa_task_regs,
        name="CopySfAbTask",
    )


# ---------------------------------------------------------------------------
# CastA task (MXFP4 A -> BF16 TMEM)
# ---------------------------------------------------------------------------


def create_cast_a_task(
    cfg,
    smem_a,
    smem_sfa,
    tmem_cast_a,
    work_queue,
    num_k_tiles: int,
) -> Task:
    is_persistent = _is_persistent(cfg)

    @schedule
    def cast_a_schedule(
        smem: MemoryResource,
        smem_sf: MemoryResource,
        tmem: MemoryResource,
        wq: WorkQueue = None,
    ) -> None:
        _ = smem.init_mma_state()
        _ = smem_sf.init_s2t_state()
        tmem.init_copy_state()
        with _k_tile_schedule_loop(cfg, wq, num_k_tiles):
            smem.try_wait()
            smem_sf.try_wait()
            smem.wait()
            smem_sf.wait()
            desc_a = smem.build_mma_desc_a()
            desc_sf = smem_sf.build_sfa_s2t_desc()
            tmem.try_acquire()
            tmem.acquire()
            tmem.cast_a(
                smem_a_stage_ptr=desc_a[1],
                smem_sfa_stage_ptr=desc_sf[1],
            )
            tmem.commit()
            tmem.sync_cast_a_warps()
            smem.release()
            smem_sf.release()

    captured_schedule = _call_schedule_with_optional_work_queue(
        cast_a_schedule,
        is_persistent,
        work_queue,
        smem_a,
        smem_sfa,
        tmem_cast_a,
    )
    return Task(
        src_resources=[smem_a, smem_sfa] + ([work_queue] if cfg.is_persistent else []),
        dst_resources=[tmem_cast_a],
        warp_idx=cfg.warp_layout.cast_a_warp_idx_first,
        num_warps=cfg.warp_layout.num_cast_a_warps,
        schedule=captured_schedule,
        num_registers=cfg.cast_a_regs,
        name="CastATask",
    )


# ---------------------------------------------------------------------------
# MMA task
# ---------------------------------------------------------------------------


def create_mma_task(
    cfg,
    smem_a,
    smem_b,
    smem_sfa,
    smem_sfb,
    tmem_c,
    work_queue,
    num_k_tiles: int,
    proxy_cluster=None,
    tmem_sfa=None,
    tmem_sfb=None,
    tmem_sfab=None,
    tmem_cast_a=None,
) -> Task:
    """MMA task.

    smem_sfa/smem_sfb: when not None, MMA does fused S2T+MMA (consumes SmemSf).
    tmem_sfa/tmem_sfb: when not None, MMA consumes TmemSf (SF already in TMEM
      from separate CopySf tasks — used when SF is routed).

    Only one of (smem_sfa, tmem_sfa) should be set for each operand.
    """
    if (smem_sfa is None) != (smem_sfb is None):
        raise ValueError("create_mma_task requires smem_sfa and smem_sfb together")
    if (tmem_sfa is None) != (tmem_sfb is None):
        raise ValueError("create_mma_task requires tmem_sfa and tmem_sfb together")

    tma_group = getattr(smem_a, "pipeline_group", None)
    has_tma_group = bool(cfg.dense_fuse_tma_pipeline)
    has_ldgsts_group = cfg.shares_ldgsts_a_sfa_pipeline
    has_operand_group = has_tma_group or has_ldgsts_group
    has_split_tma = bool(cfg.dense_split_tma_pipeline)
    has_routed_weights = cfg.uses_routed_weight_pipeline
    k_loop_unroll = _dense_split_k_unroll(cfg)
    has_fused_sf = smem_sfa is not None
    has_separate_sf = tmem_sfa is not None
    has_combined_sf = tmem_sfab is not None
    has_cast_a = tmem_cast_a is not None
    # DeepSeek block 32: every K tile holds tile_k / block scale sub-blocks.
    # Each one is issued into its own accumulator stage so the epilogue can
    # scale it separately; block 128 keeps one sub-block per tile.
    dsfp8_k_subblocks = cfg.dsfp8_k_subblocks_per_tile if cfg.use_deepseek_fp8 else 1
    active_sf_modes = [
        name
        for name, enabled in (
            ("fused", has_fused_sf),
            ("separate", has_separate_sf),
            ("combined", has_combined_sf),
        )
        if enabled
    ]
    if len(active_sf_modes) > 1:
        raise ValueError(
            "create_mma_task accepts at most one SF mode; got "
            + ", ".join(active_sf_modes)
        )
    if has_cast_a and active_sf_modes:
        raise ValueError("create_mma_task forbids tmem_cast_a with SF modes")
    has_proxy = proxy_cluster is not None
    is_persistent = _is_persistent(cfg)

    @schedule
    def mma_schedule(
        smem_a_res: MemoryResource,
        smem_b_res: MemoryResource,
        tmem_c_res: MemoryResource,
        *extra,
    ) -> None:
        idx = 0
        proxy = extra[idx] if has_proxy else None
        idx += 1 if has_proxy else 0
        smem_sfa_res = extra[idx] if has_fused_sf else None
        idx += 1 if has_fused_sf else 0
        smem_sfb_res = extra[idx] if has_fused_sf else None
        idx += 1 if has_fused_sf else 0
        tmem_sfa_res = extra[idx] if has_separate_sf else None
        idx += 1 if has_separate_sf else 0
        tmem_sfb_res = extra[idx] if has_separate_sf else None
        idx += 1 if has_separate_sf else 0
        tmem_sfab_res = extra[idx] if has_combined_sf else None
        idx += 1 if has_combined_sf else 0
        tmem_cast_a_res = extra[idx] if has_cast_a else None
        idx += 1 if has_cast_a else 0
        ab_sync = extra[idx] if has_operand_group else None
        idx += 1 if has_operand_group else 0
        weight_sync = extra[idx] if has_split_tma else None
        idx += 1 if has_split_tma else 0
        wq = extra[idx] if is_persistent else None

        if not has_cast_a:
            _ = smem_a_res.init_mma_state()
        _ = smem_b_res.init_mma_state()
        tmem_c_res.init_accumulator_state()
        if proxy is not None:
            pass
        if smem_sfa_res is not None:
            _ = smem_sfa_res.init_s2t_state()
        if smem_sfb_res is not None:
            _ = smem_sfb_res.init_s2t_state()
        if tmem_sfa_res is not None:
            _ = tmem_sfa_res.init_mma_state()
        if tmem_sfb_res is not None:
            _ = tmem_sfb_res.init_mma_state()
        if tmem_sfab_res is not None:
            _ = tmem_sfab_res.init_mma_state()
        if tmem_cast_a_res is not None:
            _ = tmem_cast_a_res.init_mma_state()

        with _work_tile_schedule_loop(cfg, wq):
            if cfg.use_deepseek_fp8:
                with domain_loop(0, num_k_tiles, 1):
                    tmem_c_res.try_acquire()
                    tmem_c_res.acquire()
                    _mma_loop_body(
                        smem_a_res,
                        smem_b_res,
                        tmem_c_res,
                        proxy,
                        smem_sfa_res,
                        smem_sfb_res,
                        tmem_sfa_res,
                        tmem_sfb_res,
                        tmem_sfab_res,
                        tmem_cast_a_res,
                        ab_sync=ab_sync,
                        weight_sync=weight_sync,
                        release_sources=False,
                    )
                    tmem_c_res.commit()
                    _release_mma_sources(
                        smem_a_res,
                        smem_b_res,
                        proxy,
                        smem_sfa_res,
                        smem_sfb_res,
                        tmem_sfa_res,
                        tmem_sfb_res,
                        tmem_sfab_res,
                        tmem_cast_a_res,
                        ab_sync=ab_sync,
                        weight_sync=weight_sync,
                    )
            elif cfg.dense_rolled_mma:
                # DKG acquires the accumulator before the operand loop and
                # carries the first-K accumulation predicate through that loop.
                tmem_c_res.try_acquire()
                tmem_c_res.acquire()
                with domain_loop(0, num_k_tiles, 1, unroll=k_loop_unroll):
                    _mma_loop_body(
                        smem_a_res,
                        smem_b_res,
                        tmem_c_res,
                        proxy,
                        smem_sfa_res,
                        smem_sfb_res,
                        tmem_sfa_res,
                        tmem_sfb_res,
                        tmem_sfab_res,
                        tmem_cast_a_res,
                        ab_sync=ab_sync,
                        weight_sync=weight_sync,
                    )
                tmem_c_res.commit()
            else:
                tmem_c_res.try_acquire()
                # Peel the first K tile so gate-independent descriptor/SF setup
                # can run before the accumulator stage becomes available.  The
                # explicit first-tile flag also keeps the accumulate predicate
                # compile-time constant in both the peeled body and the loop.
                _mma_loop_body(
                    smem_a_res,
                    smem_b_res,
                    tmem_c_res,
                    proxy,
                    smem_sfa_res,
                    smem_sfb_res,
                    tmem_sfa_res,
                    tmem_sfb_res,
                    tmem_sfab_res,
                    tmem_cast_a_res,
                    ab_sync=ab_sync,
                    weight_sync=weight_sync,
                    acquire_accumulator=True,
                    first_k_tile=True,
                )
                if getattr(cfg, "use_unroll_loop_2x_for_mma", 0):
                    with domain_loop(1, num_k_tiles, 1, unroll=2):
                        _mma_loop_body(
                            smem_a_res,
                            smem_b_res,
                            tmem_c_res,
                            proxy,
                            smem_sfa_res,
                            smem_sfb_res,
                            tmem_sfa_res,
                            tmem_sfb_res,
                            tmem_sfab_res,
                            tmem_cast_a_res,
                            ab_sync=ab_sync,
                            weight_sync=weight_sync,
                            first_k_tile=False,
                        )
                else:
                    with domain_loop(1, num_k_tiles, 1):
                        _mma_loop_body(
                            smem_a_res,
                            smem_b_res,
                            tmem_c_res,
                            proxy,
                            smem_sfa_res,
                            smem_sfb_res,
                            tmem_sfa_res,
                            tmem_sfb_res,
                            tmem_sfab_res,
                            tmem_cast_a_res,
                            ab_sync=ab_sync,
                            weight_sync=weight_sync,
                            first_k_tile=False,
                        )
                tmem_c_res.commit()
                if cfg.uses_tmem_overlap_window:
                    tmem_c_res.advance_mma_overlap_window()

    def _mma_loop_body(
        smem_a_res,
        smem_b_res,
        tmem_c_res,
        proxy,
        smem_sfa_res,
        smem_sfb_res,
        tmem_sfa_res,
        tmem_sfb_res,
        tmem_sfab_res,
        tmem_cast_a_res,
        *,
        ab_sync=None,
        weight_sync=None,
        acquire_accumulator: bool = False,
        first_k_tile=None,
        release_sources: bool = True,
    ) -> None:
        if has_tma_group:
            # Split rings wait directly: an immediately preceding probe adds
            # status bookkeeping without overlapping independent work.
            if not has_split_tma:
                ab_sync.try_wait()
            ab_sync.wait()
            if has_split_tma:
                weight_sync.wait()
        elif has_cast_a:
            tmem_cast_a_res.try_wait()
        if has_proxy:
            proxy.try_wait()
            proxy.wait()
            proxy_stage_idx = proxy.consumer_work()
        if has_routed_weights:
            weight_sync.wait()
        if has_proxy and not cfg.has_gather:
            # This proxy publishes SF readiness only. A and B retain their
            # own waits/cursors, including unequal TMA pipeline depths.
            smem_a_res.try_wait()
            if not has_routed_weights:
                smem_b_res.try_wait()
        elif has_cast_a and not has_proxy:
            smem_b_res.try_wait()
        elif not has_proxy and not has_tma_group:
            smem_a_res.try_wait()
            if not has_routed_weights:
                smem_b_res.try_wait()
        if has_fused_sf and not has_tma_group:
            # The relay already established routed-SF readiness in both
            # CTAs. Its consumer owns only the release cursor; unequal SF
            # depths therefore still select their own SMEM slot.
            if not (cfg.uses_ldgsts_sf_relay and not cfg.is_swap_ab):
                smem_sfa_res.try_wait()
            if not has_routed_weights and not (
                cfg.uses_ldgsts_sf_relay and cfg.is_swap_ab
            ):
                smem_sfb_res.try_wait()
        if has_separate_sf:
            tmem_sfa_res.try_wait()
            tmem_sfb_res.try_wait()
        if has_combined_sf:
            tmem_sfab_res.try_wait()
        if has_cast_a:
            tmem_cast_a_res.wait()
        if (not has_proxy or not cfg.has_gather) and not has_tma_group:
            if has_cast_a:
                smem_b_res.wait()
            else:
                smem_a_res.wait()
                if not has_routed_weights:
                    smem_b_res.wait()
        if has_fused_sf and not has_tma_group:
            # The relay already established routed-SF readiness in both
            # CTAs. Its consumer owns only the release cursor; unequal SF
            # depths therefore still select their own SMEM slot.
            if not (cfg.uses_ldgsts_sf_relay and not cfg.is_swap_ab):
                smem_sfa_res.wait()
            if not has_routed_weights and not (
                cfg.uses_ldgsts_sf_relay and cfg.is_swap_ab
            ):
                smem_sfb_res.wait()
        if has_separate_sf:
            tmem_sfa_res.wait()
            tmem_sfb_res.wait()
        if has_combined_sf:
            tmem_sfab_res.wait()
        if has_cast_a:
            tmem_cast_a_addr = tmem_cast_a_res.publish_cast_a_addr()
            desc_b_mma_base, smem_b_stage_ptr = smem_b_res.build_mma_desc_b()
            if acquire_accumulator:
                tmem_c_res.acquire()
            tmem_c_res.mma_cast_a(
                desc_b_mma_base=desc_b_mma_base,
                smem_b_stage_ptr=smem_b_stage_ptr,
                tmem_cast_a_addr=tmem_cast_a_addr,
                first_k_tile=first_k_tile,
            )
        else:
            if has_proxy and cfg.has_gather:
                desc_a_mma_base, smem_a_stage_ptr = (
                    smem_a_res.build_mma_desc_a_at_stage(
                        pipeline_stage_idx=proxy_stage_idx
                    )
                )
                if has_routed_weights:
                    desc_b_mma_base, smem_b_stage_ptr = smem_b_res.build_mma_desc_b()
                else:
                    desc_b_mma_base, smem_b_stage_ptr = (
                        smem_b_res.build_mma_desc_b_at_stage(
                            pipeline_stage_idx=proxy_stage_idx
                        )
                    )
            else:
                desc_a_mma_base, smem_a_stage_ptr = smem_a_res.build_mma_desc_a()
                desc_b_mma_base, smem_b_stage_ptr = smem_b_res.build_mma_desc_b()
            if has_fused_sf:
                desc_a_s2t_base, smem_sfa_stage_ptr = smem_sfa_res.build_sfa_s2t_desc()
                desc_b_s2t_base, smem_sfb_stage_ptr = smem_sfb_res.build_sfb_s2t_desc()
                if cfg.dense_m_repeats == 2 and not cfg.routed_native_sfa:
                    if acquire_accumulator:
                        tmem_c_res.acquire()
                    tmem_c_res.mma_fused_sf_interleaved(
                        desc_a_mma_base=desc_a_mma_base,
                        smem_a_stage_ptr=smem_a_stage_ptr,
                        desc_b_mma_base=desc_b_mma_base,
                        smem_b_stage_ptr=smem_b_stage_ptr,
                        desc_a_s2t_base=desc_a_s2t_base,
                        smem_sfa_stage_ptr=smem_sfa_stage_ptr,
                        desc_b_s2t_base=desc_b_s2t_base,
                        first_k_tile=first_k_tile,
                    )
                else:
                    tmem_c_res.copy_fused_sf(
                        desc_a_s2t_base=desc_a_s2t_base,
                        smem_sfa_stage_ptr=smem_sfa_stage_ptr,
                        desc_b_s2t_base=desc_b_s2t_base,
                        smem_sfb_stage_ptr=smem_sfb_stage_ptr,
                    )
                    if acquire_accumulator:
                        tmem_c_res.acquire()
                    tmem_c_res.mma_fused_sf(
                        desc_a_mma_base=desc_a_mma_base,
                        smem_a_stage_ptr=smem_a_stage_ptr,
                        desc_b_mma_base=desc_b_mma_base,
                        smem_b_stage_ptr=smem_b_stage_ptr,
                        first_k_tile=first_k_tile,
                    )
            elif has_separate_sf:
                sfa_stage_col_offset = tmem_sfa_res.publish_sfa_offset()
                sfb_stage_col_offset = tmem_sfb_res.publish_sfb_offset()
                if acquire_accumulator:
                    tmem_c_res.acquire()
                tmem_c_res.mma_separate_sf(
                    desc_a_mma_base=desc_a_mma_base,
                    smem_a_stage_ptr=smem_a_stage_ptr,
                    desc_b_mma_base=desc_b_mma_base,
                    smem_b_stage_ptr=smem_b_stage_ptr,
                    sfa_stage_col_offset=sfa_stage_col_offset,
                    sfb_stage_col_offset=sfb_stage_col_offset,
                    first_k_tile=first_k_tile,
                )
            elif has_combined_sf:
                sfa_stage_col_offset, sfb_stage_col_offset = (
                    tmem_sfab_res.publish_sfab_offset()
                )
                if acquire_accumulator:
                    tmem_c_res.acquire()
                tmem_c_res.mma_separate_sf(
                    desc_a_mma_base=desc_a_mma_base,
                    smem_a_stage_ptr=smem_a_stage_ptr,
                    desc_b_mma_base=desc_b_mma_base,
                    smem_b_stage_ptr=smem_b_stage_ptr,
                    sfa_stage_col_offset=sfa_stage_col_offset,
                    sfb_stage_col_offset=sfb_stage_col_offset,
                    first_k_tile=first_k_tile,
                )
            else:
                if acquire_accumulator:
                    tmem_c_res.acquire()
                for k_subblock in range(dsfp8_k_subblocks):
                    if k_subblock > 0:
                        tmem_c_res.try_acquire()
                        tmem_c_res.acquire()
                    tmem_c_res.mma(
                        desc_a_mma_base=desc_a_mma_base,
                        smem_a_stage_ptr=smem_a_stage_ptr,
                        desc_b_mma_base=desc_b_mma_base,
                        smem_b_stage_ptr=smem_b_stage_ptr,
                        first_k_tile=first_k_tile,
                        k_subblock=k_subblock if dsfp8_k_subblocks > 1 else None,
                    )
                    if k_subblock + 1 < dsfp8_k_subblocks:
                        tmem_c_res.commit()
        if release_sources:
            _release_mma_sources(
                smem_a_res,
                smem_b_res,
                proxy,
                smem_sfa_res,
                smem_sfb_res,
                tmem_sfa_res,
                tmem_sfb_res,
                tmem_sfab_res,
                tmem_cast_a_res,
                ab_sync=ab_sync,
                weight_sync=weight_sync,
            )

    def _release_mma_sources(
        smem_a_res,
        smem_b_res,
        proxy,
        smem_sfa_res,
        smem_sfb_res,
        tmem_sfa_res,
        tmem_sfb_res,
        tmem_sfab_res,
        tmem_cast_a_res,
        ab_sync=None,
        weight_sync=None,
    ) -> None:
        if has_tma_group:
            ab_sync.release()
            if has_split_tma:
                weight_sync.release()
        elif has_cast_a:
            tmem_cast_a_res.release()
            smem_b_res.release()
        elif has_ldgsts_group:
            ab_sync.release()
            if not has_routed_weights:
                smem_b_res.release()
        else:
            smem_a_res.release()
            if not has_routed_weights:
                smem_b_res.release()
        if has_routed_weights:
            weight_sync.release()
        if has_proxy:
            proxy.release()
        if has_fused_sf and not has_tma_group:
            if not has_ldgsts_group:
                smem_sfa_res.release()
            if not has_routed_weights:
                smem_sfb_res.release()
        if has_separate_sf:
            tmem_sfa_res.release()
            tmem_sfb_res.release()
        if has_combined_sf:
            tmem_sfab_res.release()

    src_resources = [tmem_cast_a, smem_b] if has_cast_a else [smem_a, smem_b]
    if has_proxy:
        src_resources.append(proxy_cluster)
    if has_fused_sf:
        src_resources += [smem_sfa, smem_sfb]
    if has_separate_sf:
        src_resources += [tmem_sfa, tmem_sfb]
    if has_combined_sf:
        src_resources.append(tmem_sfab)
    if cfg.is_persistent:
        src_resources.append(work_queue)
    extra_resources = []
    if has_proxy:
        extra_resources.append(proxy_cluster)
    if has_fused_sf:
        extra_resources += [smem_sfa, smem_sfb]
    if has_separate_sf:
        extra_resources += [tmem_sfa, tmem_sfb]
    if has_combined_sf:
        extra_resources.append(tmem_sfab)
    if has_cast_a:
        extra_resources.append(tmem_cast_a)
    if has_operand_group:
        extra_resources.append(tma_group)
    if has_split_tma:
        extra_resources.append(smem_b.pipeline_group)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = mma_schedule(
        *[_schedule_resource(r) for r in (smem_a, smem_b, tmem_c, *extra_resources)]
    )

    return _make_task(
        cfg,
        cga_policy=(
            CgaPolicy.ATOM_LEADER if has_multiple_umma_atoms(cfg) else CgaPolicy.ALL
        ),
        legacy_run_only_on_cta_id=0 if cfg.uses_two_cta_mma else None,
        src_resources=src_resources,
        dst_resources=[tmem_c],
        warp_idx=cfg.warp_layout.mma_warp_idx,
        num_warps=cfg.warp_layout.num_mma_warps,
        schedule=captured_schedule,
        num_registers=cfg.mma_regs,
        name="MmaTask0",
    )


# ---------------------------------------------------------------------------
# Epilogue task
# ---------------------------------------------------------------------------


def create_epilogue_task(
    cfg,
    tmem_c,
    gmem_c,
    work_queue,
    num_k_tiles: int,
    pdl_wait_resource=None,
) -> Task:
    """Epilogue: drain TmemC and store C.

    With ``pdl_wait_resource`` the epilogue waits before its first global
    read (routing metadata, per-token SFs, bias and scales).  The epilogue runs
    in every CTA, so ranks that run no loader holding the wait still execute
    one before they exit.
    """
    if cfg.is_swap_ab:
        epi_warpgroup_count = max(1, cfg.warp_layout.num_epilogue_warps // 4)
        epi_cols_per_call = cfg.epi_tile_n * epi_warpgroup_count
        epi_subtile_cnt = max(1, cfg.tile_n // max(1, epi_cols_per_call))
    else:
        epi_subtile_cnt = cfg.non_swap_epilogue_subtile_cnt
    is_persistent = _is_persistent(cfg)
    if cfg.dense_rolled_epilogue or cfg.dense_preload_epilogue:
        tmem_c.dense_output_resource = gmem_c
    has_pdl_wait = pdl_wait_resource is not None

    @schedule
    def epilogue_schedule(tmem: MemoryResource, gmem: MemoryResource, *extra) -> None:
        idx = 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        wq = extra[idx] if is_persistent else None
        _ = tmem.init_epilogue_state()
        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        gmem.init_store_state()
        with _work_tile_schedule_loop(cfg, wq):
            gmem.init_epilogue_tile_state()
            with domain_loop(0, num_k_tiles, 1):
                pass
            _epilogue_tail(tmem, gmem)
        # Retire only the final outstanding group; per-tile scratch reuse is
        # guarded inside GmemCResource so persistent tiles can overlap stores.
        gmem.drain_store_tail()

    def _epilogue_tail(tmem, gmem) -> None:
        tmem.try_wait()
        tmem.wait()
        if cfg.uses_tmem_overlap_window:
            # Max-TMEM-overlap schedule: load the shared
            # middle D tile first, release TmemC so the next MMA can begin,
            # then consume/store that preloaded fragment and the remaining D
            # tiles. The corresponding T2R index remap must be SSA-safe; see
            # the tmem_c_resources.py comment around t2r_output_call_idx.
            if cfg.is_swap_ab:
                t2r_rmem, t2r_rmem_1, t2r_output_call_idx = tmem.consumer_work(
                    subtile_idx=0
                )
                tmem.release()
                gmem.store_epilogue(
                    t2r_rmem=t2r_rmem,
                    t2r_rmem_1=t2r_rmem_1,
                    t2r_output_call_idx=t2r_output_call_idx,
                    subtile_idx=0,
                )
                overlap_loads = 1
            else:
                t2r_rmem, t2r_rmem_1, t2r_output_call_idx = (
                    tmem.preload_non_swap_overlap()
                )
                tmem.release()
                gmem.store_non_swap_overlap(
                    t2r_rmem=t2r_rmem,
                    t2r_rmem_1=t2r_rmem_1,
                    t2r_output_call_idx=t2r_output_call_idx,
                )
                overlap_loads = (
                    1 if cfg.has_gated_epilogue else cfg.non_swap_tmem_overlap_loads
                )
            for subtile_idx in range(max(0, epi_subtile_cnt - overlap_loads)):
                t2r_rmem, t2r_rmem_1, t2r_output_call_idx = tmem.load_overlap_subtile(
                    subtile_idx=subtile_idx
                )
                gmem.store_epilogue(
                    t2r_rmem=t2r_rmem,
                    t2r_rmem_1=t2r_rmem_1,
                    t2r_output_call_idx=t2r_output_call_idx,
                    subtile_idx=subtile_idx + 1,
                )
        elif cfg.dense_preload_epilogue:
            # The plan retains converted output in registers or shared memory.
            # Both supported release points follow every accumulator read.
            packed = tmem.preload_packed_epilogue()
            if cfg.preload_epilogue_plan.release_after_output:
                gmem.store_packed_epilogue(packed=packed)
                tmem.release()
            else:
                tmem.release()
                gmem.store_packed_epilogue(packed=packed)
        elif cfg.dense_rolled_epilogue:
            tmem.store_dense_epilogue_loop()
            tmem.release()
        else:
            for subtile_idx in range(epi_subtile_cnt):
                t2r_rmem, t2r_rmem_1, t2r_output_call_idx = tmem.consumer_work(
                    subtile_idx=subtile_idx
                )
                gmem.store_epilogue(
                    t2r_rmem=t2r_rmem,
                    t2r_rmem_1=t2r_rmem_1,
                    t2r_output_call_idx=t2r_output_call_idx,
                    subtile_idx=subtile_idx,
                )
            tmem.release()

    extra_resources = []
    if pdl_wait_resource is not None:
        extra_resources.append(pdl_wait_resource)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = epilogue_schedule(tmem_c, gmem_c, *extra_resources)
    return Task(
        src_resources=(
            [tmem_c]
            + _pdl_wait_resources(pdl_wait_resource)
            + ([work_queue] if cfg.is_persistent else [])
        ),
        dst_resources=[gmem_c],
        warp_idx=cfg.warp_layout.epilogue_warp_idx,
        num_warps=cfg.warp_layout.num_epilogue_warps,
        schedule=captured_schedule,
        num_registers=cfg.warp_layout.epilogue_regs,
        name="EpilogueTask0",
    )


# ---------------------------------------------------------------------------
# DeepSeek FP8 tasks (use_deepseek_fp8=1)
# ---------------------------------------------------------------------------


def create_load_sfab_task(
    cfg,
    smem_dsfp8_sfab,
    work_queue,
    num_k_tiles: int,
    pdl_wait_resource=None,
    pdl_launch_resource=None,
) -> Task:
    """Producer task for DeepSeek FP8 per-K-chunk dequant SFs.

    Single warp issues cp.async groups for one activation-SF tile + 1 weight
    float per K-tile into ``SmemDeepSeekSfAb``. No paired Gmem resource — the GMEM
    pointers (``params.ptrSfA``, ``params.ptrSfB``) are read directly by the
    producer body.
    """
    is_persistent = _is_persistent(cfg)
    has_pdl_wait = pdl_wait_resource is not None
    has_pdl_launch = pdl_launch_resource is not None

    @schedule
    def load_sfab_schedule(smem: MemoryResource, *extra) -> None:
        idx = 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        pdl_launch = extra[idx] if has_pdl_launch else None
        idx += 1 if has_pdl_launch else 0
        wq = extra[idx] if is_persistent else None
        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        if pdl_launch is not None and _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()
        smem.init_load_state()
        with _work_tile_schedule_loop(cfg, wq):
            smem.prepare_sfab_tile()
            with domain_loop(0, num_k_tiles, 1):
                smem.try_acquire()
                smem.acquire()
                smem.load_sfab_tile()
                smem.commit()
        if pdl_launch is not None and not _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()

    extra_resources = []
    if pdl_wait_resource is not None:
        extra_resources.append(pdl_wait_resource)
    if pdl_launch_resource is not None:
        extra_resources.append(pdl_launch_resource)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = load_sfab_schedule(smem_dsfp8_sfab, *extra_resources)
    return Task(
        src_resources=(
            _pdl_wait_resources(pdl_wait_resource)
            + ([work_queue] if cfg.is_persistent else [])
        ),
        dst_resources=[smem_dsfp8_sfab] + _pdl_launch_resources(pdl_launch_resource),
        warp_idx=cfg.warp_layout.load_sfab_warp_idx,
        num_warps=cfg.warp_layout.num_load_sfab_warps,
        schedule=captured_schedule,
        num_registers=cfg.load_sfab_regs,
        name="LoadSfAbTask",
    )


def create_epilogue_task_dsfp8(
    cfg,
    tmem_c,
    smem_dsfp8_sfab,
    gmem_c,
    work_queue,
    num_k_tiles: int,
    pdl_wait_resource=None,
) -> Task:
    """DeepSeek FP8 epilogue: per-K-tile TmemC drain scaled into registers.

    Per K-tile (inside the loop), for each of the ``tile_k / block`` scale
    sub-blocks (one at block 128):
      - Wait on the sub-block's ``TmemC`` stage, LDTM to registers, release.
      - Wait on ``SmemDeepSeekSfAb`` (held for the whole K tile) and ffma2
        ``act_lane * weight`` into the FP32 register accumulator.
    Release ``SmemDeepSeekSfAb`` after the last sub-block.
    Tail (after the K-loop):
      - Cast the register accumulator to ``dtype_c`` and TMA/STG store.

    ``pdl_wait_resource`` places the grid wait before the first global read,
    as in :func:`create_epilogue_task`.
    """
    is_persistent = _is_persistent(cfg)
    dsfp8_k_subblocks = cfg.dsfp8_k_subblocks_per_tile
    has_pdl_wait = pdl_wait_resource is not None

    @schedule
    def epi_schedule(
        tmem: MemoryResource,
        sf: MemoryResource,
        gmem: MemoryResource,
        *extra,
    ) -> None:
        idx = 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        wq = extra[idx] if is_persistent else None
        _ = tmem.init_epilogue_state()
        _ = sf.init_epilogue_state()
        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        gmem.init_store_state()

        def reset_work_tile_state():
            sf.reset_dequant_accumulator()
            if cutlass.const_expr(
                cfg.has_deepseek_fp8_c_scale and cfg.epi_tile_n == 64
            ):
                gmem.reset_dsfp8_absmax()

        with _work_tile_schedule_loop(
            cfg,
            wq,
            work_tile_preheader=reset_work_tile_state,
        ):
            gmem.init_epilogue_tile_state()
            with domain_loop(0, num_k_tiles, 1) as d:
                for k_subblock in range(dsfp8_k_subblocks):
                    tmem.try_wait()
                    if k_subblock == 0:
                        sf.try_wait()
                    tmem.wait()
                    tok = tmem.consumer_work(subtile_idx=0)
                    tmem.release()
                    if k_subblock == 0:
                        sf.wait()
                        sf.consume_sfab_tile()
                    scaled_tok = sf.apply_dequant_to_t2r(
                        t2r_rmem=tok[0],
                        t2r_rmem_1=tok[1],
                        t2r_output_call_idx=tok[2],
                        k_subblock=k_subblock,
                    )
                    acc_tok = sf.accumulate_scaled_t2r(
                        t2r_rmem=scaled_tok[0],
                        t2r_rmem_1=scaled_tok[1],
                        t2r_output_call_idx=scaled_tok[2],
                        t2r_dequant_scale=scaled_tok[3],
                    )
                sf.release()
                with d.last_iter():
                    gmem.store_epilogue(
                        t2r_rmem=acc_tok[0],
                        t2r_rmem_1=acc_tok[1],
                        t2r_output_call_idx=acc_tok[2],
                        subtile_idx=0,
                    )
        # DeepSeek uses a distinct epilogue schedule but the same asynchronous
        # C-store lifetime and therefore needs the same once-per-kernel drain.
        gmem.drain_store_tail()

    extra_resources = []
    if pdl_wait_resource is not None:
        extra_resources.append(pdl_wait_resource)
    if is_persistent:
        extra_resources.append(work_queue)
    captured_schedule = epi_schedule(tmem_c, smem_dsfp8_sfab, gmem_c, *extra_resources)
    return Task(
        src_resources=(
            [tmem_c, smem_dsfp8_sfab]
            + _pdl_wait_resources(pdl_wait_resource)
            + ([work_queue] if cfg.is_persistent else [])
        ),
        dst_resources=[gmem_c],
        warp_idx=cfg.warp_layout.epilogue_warp_idx,
        num_warps=cfg.warp_layout.num_epilogue_warps,
        schedule=captured_schedule,
        num_registers=cfg.warp_layout.epilogue_regs,
        name="EpilogueTask0DsFp8",
    )


# ---------------------------------------------------------------------------
# WorkId task (CLC dynamic persistent only)
# ---------------------------------------------------------------------------


def create_workid_task(
    cfg,
    work_queue,
    num_k_tiles: int,
    work_throttle=None,
) -> Task:
    """CLC dynamic persistent scheduler task.

    The producer side issues CLC queries; the consumer side reads responses.
    domain=0 because this task only runs in the persistent tail loop
    (all schedule entries are Tail-tagged).
    """
    if cfg.is_static_persistent:
        return create_static_workid_task(cfg, work_queue, num_k_tiles, work_throttle)

    has_work_throttle = work_throttle is not None

    @schedule
    def workid_schedule(wq: WorkQueue, throttle: MemoryResource = None) -> None:
        with _persistent_work_tile_loop(cfg, wq) as work_tile:
            with _persistent_skippable(cfg, work_tile):
                with domain_loop(0, 0, 1):
                    pass
                if throttle is not None:
                    throttle.wait()
                    throttle.release()
            wq.acquire()
            wq.fetch_work_tile()
            wq.commit()
            wq.wait()
            wq.get_and_advance_work_tile()
            wq.release()

    if has_work_throttle:
        captured_schedule = workid_schedule(work_queue, work_throttle)
    else:
        captured_schedule = workid_schedule(work_queue)
    return _make_task(
        cfg,
        legacy_run_only_on_cta_id=0 if cfg.uses_two_cta_mma else None,
        src_resources=[work_queue]
        + ([work_throttle] if work_throttle is not None else []),
        dst_resources=[work_queue],
        warp_idx=cfg.warp_layout.workid_warp_idx,
        num_warps=cfg.warp_layout.num_workid_warps,
        schedule=captured_schedule,
        num_registers=cfg.workid_regs,
        name="WorkScheduleTask",
    )


# ---------------------------------------------------------------------------
# Padding task
# ---------------------------------------------------------------------------


def create_padding_task(
    cfg,
    work_queue,
    num_k_tiles: int,
) -> Task:
    is_persistent = _is_persistent(cfg)

    @schedule
    def padding_schedule(wq: WorkQueue = None) -> None:
        with _k_tile_schedule_loop(cfg, wq, num_k_tiles):
            pass

    captured_schedule = (
        padding_schedule(work_queue) if is_persistent else padding_schedule()
    )
    return Task(
        src_resources=[work_queue] if is_persistent else [],
        dst_resources=[],
        warp_idx=cfg.warp_layout.padding_warp_idx,
        num_warps=cfg.warp_layout.num_padding_warps,
        schedule=captured_schedule,
        num_registers=cfg.padding_regs,
        name="PaddingTask",
    )


def create_non_swap_pair_task(
    cfg,
    gmem,
    smem,
    gmem_sf,
    smem_sf,
    work_queue,
    num_k_tiles,
    *,
    operand,
    work_throttle=None,
    pdl_wait_resource=None,
    pdl_launch_resource=None,
):
    """Pair routed A/SFA or TMA B/SFB on the same warps.

    Shared rings issue one commit after both copies. Separate B/SFB rings
    retain independent commits and cursors. The A/SFA relay waits on the
    shared completion barrier in both CTAs before notifying the MMA leader.
    """
    assert not cfg.is_swap_ab and cfg.fuse_operand_sf_loads
    is_a = operand == "a"
    single_a = is_a and cfg.fused_a_single_commit
    shared_cursor = single_a or (not is_a and cfg.uses_routed_weight_pipeline)
    is_persistent = _is_persistent(cfg)
    has_throttle = work_throttle is not None
    has_pdl_wait = pdl_wait_resource is not None
    has_pdl_launch = pdl_launch_resource is not None

    @schedule
    def pair_schedule(
        gmem_res: MemoryResource,
        smem_res: MemoryResource,
        gmem_sf_res: MemoryResource,
        smem_sf_res: MemoryResource,
        *extra,
    ):
        idx = 0
        throttle = extra[idx] if has_throttle else None
        idx += 1 if has_throttle else 0
        pdl_wait = extra[idx] if has_pdl_wait else None
        idx += 1 if has_pdl_wait else 0
        pdl_launch = extra[idx] if has_pdl_launch else None
        idx += 1 if has_pdl_launch else 0
        wq = extra[idx] if is_persistent else None
        if pdl_wait is not None:
            pdl_wait.wait_griddep()
        if pdl_launch is not None and _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()
        _ = gmem_res.init_coords_state()
        _ = gmem_sf_res.init_coords_state()
        smem_res.init_load_state()
        smem_sf_res.init_load_state()
        with _work_tile_schedule_loop(cfg, wq):
            if is_a:
                _ = gmem_res.compute_a_coords_head()
                smem_res.prepare_gather_tile()
                smem_sf_res.prepare_sfa_tile()
            else:
                _ = gmem_res.compute_b_coords_head()
                _ = gmem_sf_res.init_tile_state()
            if throttle is not None:
                throttle.try_acquire()
                throttle.acquire()
                throttle.commit()
            with domain_loop(0, num_k_tiles, 1):
                if is_a:
                    k, mn, l, expert, limit = gmem_res.compute_a_coords_loop()
                    sf_k, sf_mn = gmem_sf_res.compute_sfa_coords_loop()
                else:
                    k, mn, l, limit = gmem_res.compute_b_coords_loop()
                    sf_k, sf_mn = gmem_sf_res.compute_sfb_coords_loop()
                smem_res.try_acquire()
                smem_sf_res.try_acquire()
                smem_res.acquire()
                smem_sf_res.acquire()
                if is_a:
                    smem_res.load_a_tile(
                        coord_a_k=k,
                        coord_a_mn=mn,
                        coord_a_l=l,
                        expert_idx=expert,
                        mn_limit=limit,
                    )
                    smem_sf_res.load_sfa_tile(coord_sfa_k=sf_k, coord_sfa_mn=sf_mn)
                else:
                    smem_res.load_b_tile(
                        coord_b_k=k, coord_b_mn=mn, coord_b_l=l, mn_limit=limit
                    )
                    smem_sf_res.load_sfb_tile(coord_sfb_k=sf_k, coord_sfb_mn=sf_mn)
                smem_res.commit()
                # Newer TS rejects an acquired member without a commit;
                # DenseTmaLoadTask drops the shared-cursor alias's commit.
                if not shared_cursor or _TS_LOWERS_STEPS:
                    smem_sf_res.commit()
        if pdl_launch is not None and not _trigger_dependents_early(cfg):
            pdl_launch.launch_griddep()

    extra = [work_throttle] if has_throttle else []
    extra += [pdl_wait_resource] if has_pdl_wait else []
    extra += [pdl_launch_resource] if has_pdl_launch else []
    extra += [work_queue] if is_persistent else []

    def make_pair_task(**kwargs):
        if shared_cursor:
            return DenseTmaLoadTask(cfg=cfg, **kwargs)
        return _make_task(cfg, **kwargs)

    return make_pair_task(
        # Shared B/SFB owns the issuer/full-owner union, including for the
        # paired LDGSTS/static-queue path. Aliases do not add participants.
        cga_policy=(
            input_tma_group_control(cfg, "b").participants
            if not is_a and cfg.uses_routed_weight_pipeline
            else _resource_cga_policy(cfg, smem)
        ),
        src_resources=[gmem, gmem_sf]
        + _pdl_wait_resources(pdl_wait_resource)
        + ([work_queue] if is_persistent else []),
        dst_resources=[smem, smem_sf]
        + ([work_throttle] if has_throttle else [])
        + _pdl_launch_resources(pdl_launch_resource),
        warp_idx=cfg.warp_layout.load_a_warp_idx
        if is_a
        else cfg.warp_layout.load_b_warp_idx,
        num_warps=cfg.warp_layout.num_load_a_warps
        if is_a
        else cfg.warp_layout.num_load_b_warps,
        schedule=pair_schedule(
            gmem, _schedule_resource(smem), gmem_sf, _schedule_resource(smem_sf), *extra
        ),
        num_registers=max(cfg.load_a_task_regs, cfg.load_sfa_task_regs)
        if is_a
        else max(cfg.load_b_task_regs, cfg.load_sfb_task_regs),
        name="PairedASfALoad" if is_a else "PairedBSfBLoad",
    )


class StaticWorkIdTask(Task):
    """Scheduler task publishing the static persistent tile sequence.

    Step-lowering TS takes the work-tile loop's next tile only from the
    queue-advance step, and runs auxiliary work in a body scope whose attribute
    writes are not loop-carried. ``advance_static_tile`` therefore lowers as the
    queue advance there; otherwise the loop republishes its first tile forever.
    """

    if _TS_LOWERS_STEPS:

        @staticmethod
        def _is_static_tile_advance(step) -> bool:
            return (
                isinstance(step.memory_resource, StaticBatchedGemmWorkQueue)
                and step.label == "advance_static_tile"
            )

        @staticmethod
        def _is_queue_advance_step(step) -> bool:
            return StaticWorkIdTask._is_static_tile_advance(
                step
            ) or Task._is_queue_advance_step(step)

        def _run_queue_advance(self, step, ctx):
            if cutlass.const_expr(not self._is_static_tile_advance(step)):
                return super()._run_queue_advance(step, ctx)
            resource = step.memory_resource
            self._step_comment(step, f"{resource.name}.{step.label}")
            return resource._advance_static_tile_impl()


def create_static_workid_task(cfg, work_queue, num_k_tiles, work_throttle=None):
    assert work_throttle is None

    @schedule
    def workid_schedule(wq: WorkQueue):
        with work_tile_loop(wq):
            with domain_loop(0, 0, 1):
                pass
            wq.acquire()
            wq.fetch_work_tile()
            wq.commit()
            wq.advance_static_tile()

    return StaticWorkIdTask(
        src_resources=[work_queue],
        dst_resources=[work_queue],
        warp_idx=cfg.warp_layout.workid_warp_idx,
        num_warps=1,
        schedule=workid_schedule(work_queue),
        num_registers=cfg.workid_regs,
        name="WorkScheduleTask",
    )
