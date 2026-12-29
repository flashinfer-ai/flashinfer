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

"""Pure-Python schedule construction tests for BatchedGemm TS tasks."""

import inspect
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import cutlass
import cutlass.pipeline as pipeline
import pytest

from cutlass.experimental.task_scheduling.enums import (
    PipelineType,
    ScheduleStage,
    SignalingThreads,
    TileSchedulerType,
    WorkAttr,
)
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
    PdlLaunchBarrier,
    PdlWaitBarrier,
    PipelineConfig,
    TileSchedulerConfig,
    WorkQueue,
)
from cutlass.experimental.task_scheduling.schedule_builder import (
    ConditionalBlock,
    DomainLoop,
    Step,
    WorkTileLoop,
)
from cutlass.experimental.task_scheduling.task import Task

try:
    from cutlass.experimental.task_scheduling.enums import SKIPPABLE
except ImportError:  # CUTLASS DSL 4.7
    from cutlass.experimental.task_scheduling.schedule_builder import BlockCondition

    SKIPPABLE = BlockCondition.Skippable

try:
    from cutlass.experimental.task_scheduling.enums import SKIPPABLE
    from cutlass.experimental.task_scheduling.schedule_builder import (
        ConditionalBlock,
        DomainLoop,
        Step,
        WorkTileLoop,
    )
except ImportError:
    # Flat-list Task runtimes (older CUTLASS DSL wheels) predate these nodes.
    SKIPPABLE = ConditionalBlock = DomainLoop = Step = WorkTileLoop = None

from flashinfer.prims_ts.batched_gemm.batched_gemm_config import (
    ActKind,
    BatchMode,
    BiasType,
    DType,
    RouteImpl,
    SfLayout,
    SfSmemToTmemCopy,
    TileScheduler,
    _ldgsts_sfb_producer_commit_prefetch_depth,
    _resolved_ldgsts_sfb_producer_commit_prefetch_depth,
    compute_warp_layout,
    make_config,
    uniform_pipeline_stage_overrides,
    validate_config,
)
from flashinfer.prims_ts.batched_gemm.config_types import LocalitySplit
from flashinfer.prims_ts.batched_gemm.batched_gemm_kernel import (
    _make_pipeline_configs,
    _uses_clc_exit_cluster_barrier,
)
from flashinfer.prims_ts.batched_gemm.batched_gemm_run import (
    _runtime_config,
)
from flashinfer.prims_ts.batched_gemm.tmem_c_resources import TmemCResource
from flashinfer.prims_ts.batched_gemm.smem_misc_resources import (
    BatchedGemmWorkQueue,
    LocalityBatchedGemmWorkQueue,
    ProxyClusterBarrierResource,
)
from flashinfer.prims_ts.batched_gemm.smem_sf_resources import (
    SmemSfLdgstsBResource,
)
from flashinfer.prims_ts.batched_gemm.batched_gemm_tasks import (
    create_cast_a_task,
    create_copy_sfa_task,
    create_copy_sfab_task,
    create_copy_sfb_task,
    create_dense_tma_load_task,
    create_epilogue_task,
    create_fused_gather_sfb_task,
    create_fused_load_a_sfa_task,
    create_gather_task,
    create_load_a_task,
    create_load_b_task,
    create_load_sfa_task,
    create_load_sfb_task,
    create_mma_task,
    create_padding_task,
    create_sync_task,
    create_workid_task,
)


from cutlass.experimental.task_scheduling import pipeline as ts_pipeline
from cutlass.experimental.task_scheduling.resources import (
    TaskLocalVariable,
    consumer_work as consumer_work_decorator,
    producer_work,
)


@dataclass(kw_only=True)
class _DummyResource(MemoryResource):
    """Stub resource for schedule-shape tests.

    Provides all named work methods that the schedule bodies reference so
    that the schedule builder can resolve labels.
    """

    coord_a_k: TaskLocalVariable = TaskLocalVariable.uninitialized()
    coord_a_mn: TaskLocalVariable = TaskLocalVariable.uninitialized()
    coord_a_l: TaskLocalVariable = TaskLocalVariable.uninitialized()
    expert_idx: TaskLocalVariable = TaskLocalVariable.uninitialized()
    mn_limit: TaskLocalVariable = TaskLocalVariable.uninitialized()
    coord_b_k: TaskLocalVariable = TaskLocalVariable.uninitialized()
    coord_b_mn: TaskLocalVariable = TaskLocalVariable.uninitialized()
    coord_b_l: TaskLocalVariable = TaskLocalVariable.uninitialized()
    coord_sfa_k: TaskLocalVariable = TaskLocalVariable.uninitialized()
    coord_sfa_mn: TaskLocalVariable = TaskLocalVariable.uninitialized()
    coord_sfb_k: TaskLocalVariable = TaskLocalVariable.uninitialized()
    coord_sfb_mn: TaskLocalVariable = TaskLocalVariable.uninitialized()
    desc_a_mma_base: TaskLocalVariable = TaskLocalVariable.uninitialized()
    smem_a_stage_ptr: TaskLocalVariable = TaskLocalVariable.uninitialized()
    desc_b_mma_base: TaskLocalVariable = TaskLocalVariable.uninitialized()
    smem_b_stage_ptr: TaskLocalVariable = TaskLocalVariable.uninitialized()
    desc_a_s2t_base: TaskLocalVariable = TaskLocalVariable.uninitialized()
    smem_sfa_stage_ptr: TaskLocalVariable = TaskLocalVariable.uninitialized()
    desc_b_s2t_base: TaskLocalVariable = TaskLocalVariable.uninitialized()
    smem_sfb_stage_ptr: TaskLocalVariable = TaskLocalVariable.uninitialized()
    sfa_stage_col_offset: TaskLocalVariable = TaskLocalVariable.uninitialized()
    sfb_stage_col_offset: TaskLocalVariable = TaskLocalVariable.uninitialized()
    tmem_cast_a_addr: TaskLocalVariable = TaskLocalVariable.uninitialized()
    t2r_rmem: TaskLocalVariable = TaskLocalVariable.uninitialized()
    t2r_rmem_1: TaskLocalVariable = TaskLocalVariable.uninitialized()
    t2r_output_call_idx: TaskLocalVariable = TaskLocalVariable.uninitialized()
    producer_commit_prefetch_depth: int = 0

    def __post_init__(self) -> None:
        int32 = cutlass.Int32(0)
        int64 = cutlass.Int64(0)
        f32 = cutlass.Float32(0.0)
        for name in (
            "coord_a_k",
            "coord_a_mn",
            "coord_a_l",
            "expert_idx",
            "mn_limit",
            "coord_b_k",
            "coord_b_mn",
            "coord_b_l",
            "coord_sfa_k",
            "coord_sfa_mn",
            "coord_sfb_k",
            "coord_sfb_mn",
            "sfa_stage_col_offset",
            "sfb_stage_col_offset",
            "tmem_cast_a_addr",
            "t2r_output_call_idx",
        ):
            setattr(
                self,
                name,
                TaskLocalVariable(dtype=cutlass.Int32, default=int32),
            )
        for name in (
            "desc_a_mma_base",
            "smem_a_stage_ptr",
            "desc_b_mma_base",
            "smem_b_stage_ptr",
            "desc_a_s2t_base",
            "smem_sfa_stage_ptr",
            "desc_b_s2t_base",
            "smem_sfb_stage_ptr",
        ):
            setattr(
                self,
                name,
                TaskLocalVariable(dtype=cutlass.Int64, default=int64),
            )
        self.t2r_rmem = TaskLocalVariable(dtype=cutlass.Float32, default=f32)
        self.t2r_rmem_1 = TaskLocalVariable(dtype=cutlass.Float32, default=f32)

    @consumer_work_decorator(work_attrs=WorkAttr.AUXILIARY)
    def init_coords_state(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def init_load_state(self, stage_info):
        pass

    @consumer_work_decorator(work_attrs=WorkAttr.AUXILIARY)
    def init_mma_state(self, stage_info):
        pass

    @consumer_work_decorator(work_attrs=WorkAttr.AUXILIARY)
    def init_s2t_state(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def init_copy_state(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def init_accumulator_state(self, stage_info):
        pass

    @consumer_work_decorator(work_attrs=WorkAttr.AUXILIARY)
    def init_epilogue_state(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def init_store_state(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def prepare_gather_tile(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def prepare_sfa_tile(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def prepare_sfb_tile(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def drain_loop(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def drain_tail(self, stage_info, *, prefetch_idx: cutlass.Constexpr[int]):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def drain_store_tail(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def sync_compact_sfb_copy(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def sync_cast_a_warps(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def advance_mma_overlap_window(self, stage_info):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def init_epilogue_tile_state(self, stage_info):
        pass

    # Gmem-style consumer work
    @consumer_work_decorator(
        returns=("coord_a_k", "coord_a_mn", "coord_a_l", "expert_idx", "mn_limit")
    )
    def compute_a_coords_head(self, stage_info):
        pass

    @consumer_work_decorator(
        returns=("coord_a_k", "coord_a_mn", "coord_a_l", "expert_idx", "mn_limit")
    )
    def compute_a_coords_loop(self, stage_info):
        pass

    @consumer_work_decorator(
        returns=("coord_b_k", "coord_b_mn", "coord_b_l", "mn_limit")
    )
    def compute_b_coords_head(self, stage_info):
        pass

    @consumer_work_decorator(
        returns=("coord_b_k", "coord_b_mn", "coord_b_l", "mn_limit")
    )
    def compute_b_coords_prefetch(
        self, stage_info, *, prefetch_idx: cutlass.Constexpr[int]
    ):
        pass

    @consumer_work_decorator(
        returns=("coord_b_k", "coord_b_mn", "coord_b_l", "mn_limit")
    )
    def compute_b_coords_loop(self, stage_info):
        pass

    @consumer_work_decorator(returns=("coord_sfa_k", "coord_sfa_mn"))
    def compute_sfa_coords_head(
        self, stage_info, *, prefetch_idx: cutlass.Constexpr[int]
    ):
        pass

    @consumer_work_decorator(returns=("coord_sfa_k", "coord_sfa_mn"))
    def compute_sfa_coords_loop(self, stage_info):
        pass

    @consumer_work_decorator(returns=("coord_sfb_k", "coord_sfb_mn"))
    def compute_sfb_coords_head(
        self, stage_info, *, prefetch_idx: cutlass.Constexpr[int]
    ):
        pass

    @consumer_work_decorator(work_attrs=WorkAttr.AUXILIARY)
    def init_tile_state(self, stage_info):
        pass

    @consumer_work_decorator(returns=("coord_sfb_k", "coord_sfb_mn"))
    def compute_sfb_coords_loop(self, stage_info):
        pass

    # Smem-style producer work
    @producer_work()
    def load_a_tile(
        self,
        stage_info,
        *,
        coord_a_k,
        coord_a_mn,
        coord_a_l,
        expert_idx,
        mn_limit,
    ):
        pass

    @producer_work()
    def load_b_tile(self, stage_info, *, coord_b_k, coord_b_mn, coord_b_l, mn_limit):
        pass

    @producer_work()
    def load_sfa_tile(self, stage_info, *, coord_sfa_k, coord_sfa_mn):
        pass

    @producer_work()
    def load_sfb_tile(self, stage_info, *, coord_sfb_k, coord_sfb_mn):
        pass

    # SmemSf consumer
    @consumer_work_decorator(returns=("desc_a_s2t_base", "smem_sfa_stage_ptr"))
    def build_sfa_s2t_desc(self, stage_info):
        pass

    @consumer_work_decorator(returns=("desc_b_s2t_base", "smem_sfb_stage_ptr"))
    def build_sfb_s2t_desc(self, stage_info):
        pass

    # SmemAB consumer
    @consumer_work_decorator(returns=("desc_a_mma_base", "smem_a_stage_ptr"))
    def build_mma_desc_a(self, stage_info):
        pass

    @consumer_work_decorator(returns=("desc_a_mma_base", "smem_a_stage_ptr"))
    def build_mma_desc_a_at_stage(self, stage_info, *, pipeline_stage_idx):
        pass

    @consumer_work_decorator(returns=("desc_b_mma_base", "smem_b_stage_ptr"))
    def build_mma_desc_b(self, stage_info):
        pass

    @consumer_work_decorator(returns=("desc_b_mma_base", "smem_b_stage_ptr"))
    def build_mma_desc_b_at_stage(self, stage_info, *, pipeline_stage_idx):
        pass

    # TmemSf producer/consumer
    @producer_work()
    def copy_sfa(self, stage_info, *, desc_a_s2t_base, smem_sfa_stage_ptr):
        pass

    @producer_work()
    def copy_sfb(self, stage_info, *, desc_b_s2t_base, smem_sfb_stage_ptr):
        pass

    @producer_work()
    def copy_sfab(
        self,
        stage_info,
        *,
        desc_a_s2t_base,
        smem_sfa_stage_ptr,
        desc_b_s2t_base,
        smem_sfb_stage_ptr,
    ):
        pass

    @producer_work()
    def cast_a(self, stage_info, *, smem_a_stage_ptr, smem_sfa_stage_ptr):
        pass

    @consumer_work_decorator(returns=("sfa_stage_col_offset",))
    def publish_sfa_offset(self, stage_info):
        pass

    @consumer_work_decorator(returns=("sfb_stage_col_offset",))
    def publish_sfb_offset(self, stage_info):
        pass

    @consumer_work_decorator(returns=("sfa_stage_col_offset", "sfb_stage_col_offset"))
    def publish_sfab_offset(self, stage_info):
        pass

    @consumer_work_decorator(returns=("tmem_cast_a_addr",))
    def publish_cast_a_addr(self, stage_info):
        pass

    # TmemC consumer
    @consumer_work_decorator(returns=("t2r_rmem", "t2r_rmem_1", "t2r_output_call_idx"))
    def consumer_work(self, stage_info, *, subtile_idx: cutlass.Constexpr[int] = 0):
        # ``subtile_idx`` is optional so this stub stands in for both the named
        # TmemC.consumer_work (which passes subtile_idx) and the standard
        # ``proxy.consumer_work()`` pipeline op (which passes nothing).
        pass

    @consumer_work_decorator(
        returns=("t2r_rmem", "t2r_rmem_1", "t2r_output_call_idx"),
        work_attrs=WorkAttr.AUXILIARY,
    )
    def preload_non_swap_overlap(self, stage_info):
        pass

    @consumer_work_decorator(
        returns=("t2r_rmem", "t2r_rmem_1", "t2r_output_call_idx"),
        work_attrs=WorkAttr.AUXILIARY,
    )
    def load_overlap_subtile(self, stage_info, *, subtile_idx: cutlass.Constexpr[int]):
        pass

    # TmemC
    @producer_work()
    def mma(
        self,
        stage_info,
        *,
        desc_a_mma_base,
        smem_a_stage_ptr,
        desc_b_mma_base,
        smem_b_stage_ptr,
        first_k_tile: cutlass.Constexpr[Optional[bool]] = None,
        k_subblock: cutlass.Constexpr[Optional[int]] = None,
    ):
        pass

    @producer_work(work_attrs=WorkAttr.AUXILIARY)
    def copy_fused_sf(
        self,
        stage_info,
        *,
        desc_a_s2t_base,
        smem_sfa_stage_ptr,
        desc_b_s2t_base,
        smem_sfb_stage_ptr,
    ):
        pass

    @producer_work()
    def mma_fused_sf(
        self,
        stage_info,
        *,
        desc_a_mma_base,
        smem_a_stage_ptr,
        desc_b_mma_base,
        smem_b_stage_ptr,
        first_k_tile: cutlass.Constexpr[Optional[bool]] = None,
    ):
        pass

    @producer_work()
    def mma_separate_sf(
        self,
        stage_info,
        *,
        desc_a_mma_base,
        smem_a_stage_ptr,
        desc_b_mma_base,
        smem_b_stage_ptr,
        sfa_stage_col_offset,
        sfb_stage_col_offset,
        first_k_tile: cutlass.Constexpr[Optional[bool]] = None,
    ):
        pass

    @producer_work()
    def mma_cast_a(
        self,
        stage_info,
        *,
        desc_b_mma_base,
        smem_b_stage_ptr,
        tmem_cast_a_addr,
        first_k_tile: cutlass.Constexpr[Optional[bool]] = None,
    ):
        pass

    # GmemC
    @producer_work()
    def store_epilogue(
        self,
        stage_info,
        *,
        t2r_rmem,
        t2r_rmem_1,
        t2r_output_call_idx,
        subtile_idx: cutlass.Constexpr[int],
    ):
        pass

    @producer_work()
    def store_non_swap_overlap(
        self,
        stage_info,
        *,
        t2r_rmem,
        t2r_rmem_1,
        t2r_output_call_idx,
    ):
        pass


@dataclass(kw_only=True)
class _DummyProxyResource(MemoryResource):
    """Proxy stub whose consumer publishes one pipeline-stage token."""

    consumer_stage_idx: TaskLocalVariable = TaskLocalVariable.uninitialized()

    def __post_init__(self) -> None:
        self.consumer_stage_idx = TaskLocalVariable(
            dtype=cutlass.Int32,
            default=cutlass.Int32(0),
        )

    @consumer_work_decorator(returns=consumer_stage_idx)
    def consumer_work(self, stage_info):
        pass

    @producer_work
    def publish_smem_writes(self, stage_info):
        pass


def _res(name: str, **kwargs) -> MemoryResource:
    if name == "Proxy":
        return _DummyProxyResource(name=name, **kwargs)
    return _DummyResource(name=name, **kwargs)


def _work_queue() -> WorkQueue:
    scheduler_config = TileSchedulerConfig(
        tile_scheduler_type=TileSchedulerType.ClcDynamicPersistent,
        tile_scheduler_params=None,
    )
    return BatchedGemmWorkQueue(
        tile_scheduler_config=scheduler_config,
        cfg=SimpleNamespace(use_early_exit=False, is_swap_ab=False),
        name="WorkQueue",
    )


@pytest.mark.cpu_only
def test_fast_drain_work_queue_reserves_response_and_barrier_smem():
    scheduler_config = TileSchedulerConfig(
        tile_scheduler_type=TileSchedulerType.ClcDynamicPersistent,
        tile_scheduler_params=None,
    )
    work_queue = BatchedGemmWorkQueue(
        tile_scheduler_config=scheduler_config,
        cfg=SimpleNamespace(
            is_persistent=True,
            use_early_exit=True,
            use_clc_fast_drain=True,
            is_swap_ab=False,
        ),
        name="WorkQueue",
    )

    allocations = work_queue.get_smem_requirements()

    assert [
        (alloc.name, alloc.size_bytes, alloc.alignment) for alloc in allocations
    ] == [
        ("WorkQueue_fast_drain_response", 64, 16),
        ("WorkQueue_fast_drain_mbar", 8, 8),
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("is_persistent", "use_early_exit", "use_clc_fast_drain"),
    (
        (False, True, True),
        (True, False, True),
        (True, True, False),
    ),
)
def test_fast_drain_work_queue_omits_smem_when_disabled(
    is_persistent, use_early_exit, use_clc_fast_drain
):
    scheduler_config = TileSchedulerConfig(
        tile_scheduler_type=TileSchedulerType.ClcDynamicPersistent,
        tile_scheduler_params=None,
    )
    work_queue = BatchedGemmWorkQueue(
        tile_scheduler_config=scheduler_config,
        cfg=SimpleNamespace(
            is_persistent=is_persistent,
            use_early_exit=use_early_exit,
            use_clc_fast_drain=use_clc_fast_drain,
            is_swap_ab=False,
        ),
        name="WorkQueue",
    )

    assert work_queue.get_smem_requirements() == []


@pytest.fixture(autouse=True)
def _record_captured_schedules(monkeypatch):
    # CUTLASS DSL 4.7/4.8 Tasks lower the captured schedule tree into flat
    # lists and drop it; keep it so every DSL is checked against the same tree.
    init = Task.__init__

    def recording_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._captured_schedule = kwargs["schedule"]

    monkeypatch.setattr(Task, "__init__", recording_init)


def _body(task) -> list:
    return task._captured_schedule.body


def _iter_nodes(nodes):
    for node in nodes:
        yield node
        yield from _iter_nodes(getattr(node, "body", ()))


def _steps(nodes) -> list[Step]:
    return [node for node in _iter_nodes(nodes) if isinstance(node, Step)]


def _nodes_of_type(task, node_type) -> list:
    return [node for node in _iter_nodes(_body(task)) if isinstance(node, node_type)]


def _work_tile_loop(task) -> WorkTileLoop:
    (loop,) = _nodes_of_type(task, WorkTileLoop)
    return loop


def _skippable_steps(task) -> list[Step]:
    return [
        step
        for block in _nodes_of_type(task, ConditionalBlock)
        if block.condition is SKIPPABLE
        for step in _steps(block.body)
    ]


def _k_tile_phases(task) -> tuple[list[Step], list[Step], list[Step]]:
    """Steps before, inside, and after the task's first K-tile DomainLoop."""
    head: list[Step] = []
    loop: list[Step] = []
    tail: list[Step] = []
    current = head

    def visit(nodes):
        nonlocal current
        for node in nodes:
            if isinstance(node, DomainLoop) and current is head:
                loop.extend(_steps(node.body))
                current = tail
            elif isinstance(node, Step):
                current.append(node)
            else:
                visit(getattr(node, "body", ()))

    visit(_body(task))
    return head, loop, tail


def _stages(steps, resource) -> list[ScheduleStage]:
    return [step.schedule_stage for step in steps if step.memory_resource is resource]


def _top_level_index(task, node) -> int:
    return next(i for i, child in enumerate(_body(task)) if child is node)


def _advance_on_acquire_pipeline_cfg() -> PipelineConfig:
    return PipelineConfig.create_async_umma_pipeline_cfg(
        num_stages=4,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=32),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
        cta_layout_vmnk=(2, 1, 1, 1),
        advance_on_acquire=True,
    )


@pytest.mark.cpu_only
def test_clc_exit_barrier_excludes_static_persistent_scheduler(monkeypatch):
    monkeypatch.setenv("FLASHINFER_PRIMS_TS_CLC_EXIT_BARRIER", "1")
    common = dict(cluster_dim_x=2, cluster_dim_y=1)

    assert _uses_clc_exit_cluster_barrier(
        make_config(tile_scheduler=int(TileScheduler.PERSISTENT), **common)
    )
    assert not _uses_clc_exit_cluster_barrier(
        make_config(tile_scheduler=int(TileScheduler.STATIC_PERSISTENT), **common)
    )


def _cfg(**overrides) -> SimpleNamespace:
    values = {
        # These schedule-shape stubs model the legacy logical 2x1 CGA unless a
        # test explicitly overrides the complete physical shape.
        "umma_cta_count": 2,
        "preferred_cluster_shape": (2, 1, 1),
        "fallback_cluster_shape": None,
        "tile_scheduler": int(TileScheduler.PERSISTENT),
        "is_persistent": True,
        "is_static_persistent": False,
        "load_a_warp_idx": 0,
        "num_load_a_warps": 1,
        "load_a_task_regs": 24,
        "load_b_warp_idx": 1,
        "num_load_b_warps": 1,
        "load_b_task_regs": 24,
        "load_b_regs": 24,
        "sync_task_regs": 24,
        "is_rubin": False,
        "has_routed_sfs": True,
        "uses_ldgsts_routed_sfs": True,
        "uses_tma_routed_sfs": False,
        "use_deepseek_fp8": False,
        "dense_rolled_mma": False,
        "dense_rolled_epilogue": False,
        "dense_m_repeats": 1,
        "dense_split_tma_pipeline": False,
        "uses_routed_weight_pipeline": False,
        "dense_fuse_tma_pipeline": False,
        "shares_ldgsts_a_sfa_pipeline": False,
        "uses_ldgsts_relay": False,
        "uses_ldgsts_sf_relay": False,
        "has_gather": True,
        "dense_preload_epilogue": False,
        "uses_two_cta_mma": True,
        "sfa_smem_to_tmem_copy": int(SfSmemToTmemCopy.UTCCP),
        "sfb_smem_to_tmem_copy": int(SfSmemToTmemCopy.UTCCP),
        "smem_sfb_layout": int(SfLayout.R128c4),
        "load_sfa_warp_idx": 3,
        "num_load_sfa_warps": 1,
        "load_sfa_task_regs": 24,
        "load_sfb_warp_idx": 4,
        "num_load_sfb_warps": 1,
        "load_sfb_task_regs": 24,
        "load_sfab_warp_idx": 12,
        "load_sfab_regs": 48,
        "copy_sfa_warp_idx": 5,
        "num_copy_sfa_warps": 1,
        "copy_sfa_task_regs": 24,
        "copy_sfb_warp_idx": 6,
        "num_copy_sfb_warps": 1,
        "copy_sfb_task_regs": 24,
        "cast_a_warp_idx_first": 7,
        "num_cast_a_warps": 1,
        "cast_a_regs": 24,
        "mma_warp_idx": 8,
        "num_mma_warps": 1,
        "mma_regs": 24,
        "use_tile256_tmem_overlap": True,
        # Mirror BatchedGemmConfig.uses_tmem_overlap_window for this default
        # four-warp epilogue fixture. Schedule factories intentionally consume
        # the derived property instead of duplicating its config expression.
        "uses_tmem_overlap_window": True,
        "num_epilogue_warps": 4,
        "batch_mode": int(BatchMode.BATCH_M),
        "transpose_mma_output": 0,
        "is_swap_ab": False,
        "has_gated_epilogue": False,
        "epi_tile_n": 32,
        "non_swap_tmem_load_num_regs": 32,
        "non_swap_tmem_overlap_loads": 1,
        # tile_n=64 with 32 columns consumed by each non-gated call.
        "non_swap_epilogue_subtile_cnt": 2,
        "tile_n": 64,
        "epilogue_warp_idx": 9,
        "epilogue_regs": 24,
        "workid_warp_idx": 10,
        "num_workid_warps": 1,
        "workid_regs": 24,
        "padding_warp_idx": 11,
        "num_padding_warps": 1,
        "padding_regs": 24,
        "use_early_exit": False,
        "weight_l2_evict_first": 0,
        "uses_locality_split": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values, warp_layout=SimpleNamespace(**values))


def _locality_work_queue():
    return LocalityBatchedGemmWorkQueue(
        tile_scheduler_config=TileSchedulerConfig(
            tile_scheduler_type=TileSchedulerType.ClcDynamicPersistent,
            tile_scheduler_params=None,
        ),
        cfg=SimpleNamespace(use_early_exit=True, is_swap_ab=True),
        locality_counter0_tensor=None,
        locality_counter1_tensor=None,
        name="WorkQueue",
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("localized", (False, True))
@pytest.mark.parametrize("loader", ("a", "b", "fused_a_sfa", "dense"))
def test_work_throttle_signals_once_before_the_k_loop(localized, loader):
    cfg = make_config(
        use_early_exit=1,
        use_work_throttle=1,
        tile_scheduler=int(TileScheduler.PERSISTENT),
        locality_split=int(
            LocalitySplit.WEIGHTS_OUTPUT if localized else LocalitySplit.OFF
        ),
    )
    wq = _locality_work_queue() if localized else _work_queue()
    throttle = _res("WorkThrottle")
    factory, operands = {
        "a": (create_load_a_task, ("A",)),
        "b": (create_load_b_task, ("B",)),
        "fused_a_sfa": (create_fused_load_a_sfa_task, ("A", "SfA")),
        "dense": (create_dense_tma_load_task, ("A", "B", "SfA", "SfB")),
    }[loader]
    resources = [_res(prefix + op) for op in operands for prefix in ("Gmem", "Smem")]
    task = factory(cfg, *resources, wq, 5, work_throttle=throttle)
    loop = _work_tile_loop(task)
    (skippable,) = (
        node
        for node in loop.body
        if isinstance(node, ConditionalBlock) and node.condition is SKIPPABLE
    )
    k_pos = next(
        i for i, node in enumerate(skippable.body) if isinstance(node, DomainLoop)
    )
    head = skippable.body[:k_pos]
    tail = skippable.body[k_pos + 1 :]
    assert not _stages(_steps(skippable.body[k_pos].body), throttle)
    stages = _stages(_steps(head), throttle)
    assert stages[-1] == ScheduleStage.ProducerCommit
    assert stages.count(ScheduleStage.ProducerCommit) == 1
    assert not _stages(_steps(tail), throttle)
    assert not any(isinstance(node, ConditionalBlock) for node in head + tail)


@pytest.mark.cpu_only
@pytest.mark.parametrize("localized", (False, True))
@pytest.mark.parametrize("pdl", ("off", "entry_wait", "task_wait"))
@pytest.mark.parametrize(
    "factory", (create_gather_task, create_load_b_task, create_load_a_task)
)
def test_activation_loader_pdl_trigger_placement(factory, pdl, localized):
    cfg = _cfg(use_early_exit=True, uses_locality_split=localized)
    queue = _locality_work_queue() if localized else _work_queue()
    wait = PdlWaitBarrier(name="PdlWait")
    launch = PdlLaunchBarrier(name="PdlLaunch")
    task = factory(
        cfg,
        _res("Gmem"),
        _res("Smem"),
        queue,
        5,
        pdl_wait_resource=wait if pdl == "task_wait" else None,
        pdl_launch_resource=launch if pdl != "off" else None,
    )
    body = _body(task)
    tile_loop = _top_level_index(task, _work_tile_loop(task))
    all_steps = _steps(body)
    assert _stages(all_steps, wait) == (
        [ScheduleStage.ConsumerWork] if pdl == "task_wait" else []
    )
    if pdl == "off":
        assert not _stages(all_steps, launch)
        return
    assert _stages(all_steps, launch) == [ScheduleStage.ProducerWork]
    (launch_step,) = (step for step in all_steps if step.memory_resource is launch)
    # Localized kernels route the early trigger to the epilogue instead.
    assert _top_level_index(task, launch_step) > tile_loop
    if pdl == "task_wait":
        (wait_step,) = (step for step in all_steps if step.memory_resource is wait)
        assert _top_level_index(task, wait_step) < tile_loop


@pytest.mark.cpu_only
@pytest.mark.parametrize("pdl", ("entry_wait", "task_wait"))
def test_epilogue_pdl_trigger_precedes_work_tile_loop(pdl):
    cfg = _cfg(use_early_exit=True, uses_locality_split=True)
    wait = PdlWaitBarrier(name="PdlWait")
    launch = PdlLaunchBarrier(name="PdlLaunch")
    task = create_epilogue_task(
        cfg,
        _res("TmemC"),
        _res("GmemC"),
        _locality_work_queue(),
        5,
        pdl_wait_resource=wait if pdl == "task_wait" else None,
        pdl_launch_resource=launch,
    )
    tile_loop = _top_level_index(task, _work_tile_loop(task))
    all_steps = _steps(_body(task))
    assert _stages(all_steps, launch) == [ScheduleStage.ProducerWork]
    (launch_step,) = (step for step in all_steps if step.memory_resource is launch)
    trigger = _top_level_index(task, launch_step)
    assert trigger < tile_loop
    if pdl == "task_wait":
        (wait_step,) = (step for step in all_steps if step.memory_resource is wait)
        assert _top_level_index(task, wait_step) < trigger
    else:
        assert not _stages(all_steps, wait)


@pytest.mark.cpu_only
@pytest.mark.parametrize("localized", (False, True))
def test_persistent_task_factories_build_captured_schedule_lists(localized):
    cfg = _cfg(use_early_exit=True, uses_locality_split=localized)
    work_queue = _locality_work_queue() if localized else _work_queue()
    work_throttle = _res("WorkThrottle")
    pdl_wait = PdlWaitBarrier(name="PdlWait")
    pdl_launch = PdlLaunchBarrier(name="PdlLaunch")
    num_k_tiles = 5

    load_a = create_load_a_task(
        cfg,
        _res("GmemA"),
        _res("SmemA"),
        work_queue,
        num_k_tiles,
        work_throttle=work_throttle,
        pdl_wait_resource=pdl_wait,
        pdl_launch_resource=pdl_launch,
    )
    load_sfb = create_load_sfb_task(
        cfg,
        _res("GmemSfB"),
        _res("SmemSfB"),
        work_queue,
        num_k_tiles,
        pdl_wait_resource=pdl_wait,
        pdl_launch_resource=pdl_launch,
    )
    workid = create_workid_task(
        cfg,
        work_queue,
        num_k_tiles,
        work_throttle=work_throttle,
    )

    tasks = [
        load_a,
        create_load_b_task(
            cfg,
            _res("GmemB"),
            _res("SmemB"),
            work_queue,
            num_k_tiles,
            work_throttle=work_throttle,
            pdl_wait_resource=pdl_wait,
            pdl_launch_resource=pdl_launch,
        ),
        create_gather_task(
            cfg,
            _res("GmemAct"),
            _res("SmemGather"),
            work_queue,
            num_k_tiles,
            pdl_wait_resource=pdl_wait,
            pdl_launch_resource=pdl_launch,
        ),
        create_sync_task(
            cfg,
            _res("Proxy"),
            [_res("GatherSmem"), _res("TmaSmem")],
            work_queue,
            num_k_tiles,
            sync_warp_idx=12,
        ),
        create_load_sfa_task(
            cfg,
            _res("GmemSfA"),
            _res("SmemSfA"),
            work_queue,
            num_k_tiles,
            pdl_wait_resource=pdl_wait,
            pdl_launch_resource=pdl_launch,
        ),
        load_sfb,
        create_copy_sfa_task(
            cfg, _res("SmemSfA"), _res("TmemSfA"), work_queue, num_k_tiles
        ),
        create_copy_sfb_task(
            cfg, _res("SmemSfB"), _res("TmemSfB"), work_queue, num_k_tiles
        ),
        create_copy_sfab_task(
            cfg,
            _res("SmemSfA"),
            _res("SmemSfB"),
            _res("TmemSfAb"),
            work_queue,
            num_k_tiles,
        ),
        create_cast_a_task(
            cfg,
            _res("SmemA"),
            _res("SmemSfA"),
            _res("TmemCastA"),
            work_queue,
            num_k_tiles,
        ),
        create_mma_task(
            cfg,
            _res("SmemA"),
            _res("SmemB"),
            _res("SmemSfA"),
            _res("SmemSfB"),
            _res("TmemC"),
            work_queue,
            num_k_tiles,
            proxy_cluster=_res("Proxy"),
        ),
        create_mma_task(
            cfg,
            _res("SmemA"),
            _res("SmemB"),
            None,
            None,
            _res("TmemC"),
            work_queue,
            num_k_tiles,
            tmem_sfa=_res("TmemSfA"),
            tmem_sfb=_res("TmemSfB"),
        ),
        create_mma_task(
            cfg,
            _res("SmemA"),
            _res("SmemB"),
            None,
            None,
            _res("TmemC"),
            work_queue,
            num_k_tiles,
            tmem_sfab=_res("TmemSfAb"),
        ),
        create_mma_task(
            cfg,
            _res("SmemA"),
            _res("SmemB"),
            None,
            None,
            _res("TmemC"),
            work_queue,
            num_k_tiles,
            tmem_cast_a=_res("TmemCastA"),
        ),
        create_epilogue_task(
            cfg, _res("TmemC"), _res("GmemC"), work_queue, num_k_tiles
        ),
        workid,
        create_padding_task(cfg, work_queue, num_k_tiles),
    ]

    assert len(tasks) == 17
    assert all(_steps(_body(task)) for task in tasks)
    assert _nodes_of_type(load_sfb, DomainLoop)[0].start == 0

    expected_skip = (
        LocalityBatchedGemmWorkQueue.should_skip_work_tile
        if localized
        else BatchedGemmWorkQueue.should_skip_work_tile
    )
    assert all(_work_tile_loop(task).skip_if is expected_skip for task in tasks)
    assert any(
        step.label == "compute_a_coords_head" for step in _skippable_steps(load_a)
    )
    assert any(
        step.memory_resource is work_throttle for step in _skippable_steps(workid)
    )
    assert not any(
        step.memory_resource is work_queue for step in _skippable_steps(load_a)
    )
    assert any(
        step.memory_resource is work_queue
        and step.schedule_stage == ScheduleStage.ConsumerWork
        for step in _work_tile_loop(load_a).body
        if isinstance(step, Step)
    )


@pytest.mark.cpu_only
def test_persistent_task_factories_omit_skip_when_early_exit_disabled():
    cfg = _cfg(use_early_exit=False)
    work_queue = _work_queue()
    load_a = create_load_a_task(
        cfg,
        _res("GmemA"),
        _res("SmemA"),
        work_queue,
        num_k_tiles=5,
    )

    assert _work_tile_loop(load_a).skip_if is None
    assert not any(
        block.condition is SKIPPABLE
        for block in _nodes_of_type(load_a, ConditionalBlock)
    )


@pytest.mark.cpu_only
def test_mma_u2_uses_compiler_unroll_with_scalar_domain_step():
    mma = create_mma_task(
        _cfg(use_unroll_loop_2x_for_mma=True),
        _res("SmemA"),
        _res("SmemB"),
        None,
        None,
        _res("TmemC"),
        _work_queue(),
        num_k_tiles=12,
    )

    assert [(loop.step, loop.unroll) for loop in _nodes_of_type(mma, DomainLoop)] == [
        (1, 2)
    ]


@pytest.mark.cpu_only
def test_mma_task_rejects_partial_sf_pairs():
    with pytest.raises(ValueError, match="smem_sfa and smem_sfb together"):
        create_mma_task(
            _cfg(),
            _res("SmemA"),
            _res("SmemB"),
            _res("SmemSfA"),
            None,
            _res("TmemC"),
            _work_queue(),
            num_k_tiles=5,
        )

    with pytest.raises(ValueError, match="tmem_sfa and tmem_sfb together"):
        create_mma_task(
            _cfg(),
            _res("SmemA"),
            _res("SmemB"),
            None,
            None,
            _res("TmemC"),
            _work_queue(),
            num_k_tiles=5,
            tmem_sfa=_res("TmemSfA"),
        )


@pytest.mark.cpu_only
def test_mma_task_rejects_conflicting_sf_modes_and_cast_a():
    with pytest.raises(ValueError, match="at most one SF mode"):
        create_mma_task(
            _cfg(),
            _res("SmemA"),
            _res("SmemB"),
            _res("SmemSfA"),
            _res("SmemSfB"),
            _res("TmemC"),
            _work_queue(),
            num_k_tiles=5,
            tmem_sfa=_res("TmemSfA"),
            tmem_sfb=_res("TmemSfB"),
        )

    with pytest.raises(ValueError, match="forbids tmem_cast_a with SF modes"):
        create_mma_task(
            _cfg(),
            _res("SmemA"),
            _res("SmemB"),
            None,
            None,
            _res("TmemC"),
            _work_queue(),
            num_k_tiles=5,
            tmem_sfab=_res("TmemSfAb"),
            tmem_cast_a=_res("TmemCastA"),
        )


@pytest.mark.cpu_only
def test_load_a_try_acquire_is_per_k_tile():
    cfg = _cfg(use_early_exit=False)
    work_queue = _work_queue()
    smem_a = _res("SmemA")
    load_a = create_load_a_task(
        cfg,
        _res("GmemA"),
        smem_a,
        work_queue,
        num_k_tiles=5,
    )

    head, loop, _ = _k_tile_phases(load_a)
    assert all(step.schedule_stage != ScheduleStage.ProducerTryAcquire for step in head)
    assert ScheduleStage.ProducerTryAcquire in _stages(loop, smem_a)


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm_arch", [100, 103, 107])
def test_non_cluster_routed_sf_ldgsts_schedules_pre_commit_hook(sm_arch):
    cfg = _cfg(use_early_exit=False, uses_two_cta_mma=False, is_rubin=sm_arch == 107)
    smem_sfa = _res("SmemSfA")
    smem_sfa.uses_async_load_pipeline = True
    load_sfa = create_load_sfa_task(
        cfg, _res("GmemSfA"), smem_sfa, _work_queue(), num_k_tiles=5
    )

    _, loop, _ = _k_tile_phases(load_sfa)
    has_drain = any(
        step.memory_resource is smem_sfa
        and step.schedule_stage == ScheduleStage.ProducerAuxWork
        and step.label == "drain_loop"
        for step in loop
    )
    assert has_drain == (sm_arch in (100, 103))


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm_arch", [100, 103, 107])
def test_ldgsts_sf_pipeline_configs_join_clustered_routed_producers(sm_arch):
    relay = sm_arch == 107
    producer_op = (
        pipeline.PipelineOp.AsyncLoad if relay else pipeline.PipelineOp.AsyncThread
    )
    cfg = make_config(
        sm_arch=sm_arch,
        umma_cta_count=2,
        mma_m=256,
        mma_n=16,
        tile_k=256,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        batch_mode=int(BatchMode.BATCH_M),
        transpose_mma_output=0,
        sf_layout_b=int(SfLayout.R128c4),
        tile_n=128,
    )
    validate_config(cfg)
    smem_sfa_cfg = _make_pipeline_configs(cfg)["smem_sfa"]
    assert smem_sfa_cfg.pipeline_type == PipelineType.AsyncUmma
    assert smem_sfa_cfg.umma_consumer_producer_op == producer_op
    assert (
        smem_sfa_cfg.producer_group.size
        == cfg.warp_layout.num_load_sfa_warps * 32 * (1 if relay else 2)
    )

    single_cta_cfg = make_config(
        sm_arch=sm_arch,
        umma_cta_count=1,
        tile_k=256,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        batch_mode=int(BatchMode.BATCH_M),
        transpose_mma_output=0,
        sf_layout_b=int(SfLayout.R128c4),
        tile_n=128,
    )
    validate_config(single_cta_cfg)
    single_cta_sfa_cfg = _make_pipeline_configs(single_cta_cfg)["smem_sfa"]
    assert single_cta_sfa_cfg.umma_consumer_producer_op == pipeline.PipelineOp.AsyncLoad
    assert (
        single_cta_sfa_cfg.producer_group.size
        == single_cta_cfg.warp_layout.num_load_sfa_warps * 32
    )

    r128c4_sfb_cfg = make_config(
        sm_arch=sm_arch,
        umma_cta_count=2,
        mma_m=256,
        mma_n=16,
        tile_k=256,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        tile_scheduler=int(TileScheduler.PERSISTENT),
        tile_n=128,
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.LINEAR),
    )
    validate_config(r128c4_sfb_cfg)
    smem_sfa_cfg = _make_pipeline_configs(r128c4_sfb_cfg)["smem_sfa"]
    smem_sfb_cfg = _make_pipeline_configs(r128c4_sfb_cfg)["smem_sfb"]
    assert r128c4_sfb_cfg.use_combined_sfab_copy
    assert smem_sfa_cfg.advance_on_wait
    assert smem_sfb_cfg.pipeline_type == PipelineType.AsyncUmma
    assert smem_sfb_cfg.umma_consumer_producer_op == producer_op
    assert (
        smem_sfb_cfg.producer_group.size
        == r128c4_sfb_cfg.warp_layout.num_load_sfb_warps * 32 * (1 if relay else 2)
    )
    assert smem_sfb_cfg.advance_on_acquire is not relay

    assert smem_sfb_cfg.advance_on_wait
    assert _ldgsts_sfb_producer_commit_prefetch_depth(r128c4_sfb_cfg) == (
        0 if relay else 3
    )

    compact_cfg = make_config(
        sm_arch=sm_arch,
        umma_cta_count=2,
        mma_m=256,
        mma_n=16,
        tile_k=256,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        tile_n=64,
    )
    validate_config(compact_cfg)
    smem_sfb_cfg = _make_pipeline_configs(compact_cfg)["smem_sfb"]
    assert compact_cfg.sfb_smem_to_tmem_copy == int(SfSmemToTmemCopy.LDS_STTM)
    assert compact_cfg.smem_sfb_layout == int(SfLayout.R8c4)
    assert smem_sfb_cfg.pipeline_type == PipelineType.AsyncAsync
    assert smem_sfb_cfg.async_producer_op == pipeline.PipelineOp.AsyncLoad
    assert (
        smem_sfb_cfg.producer_group.size
        == compact_cfg.warp_layout.num_load_sfb_warps * 32
    )
    assert not smem_sfb_cfg.advance_on_acquire
    # Rubin's relay joins the local copy warps before the loader can reuse a stage.
    assert smem_sfb_cfg.consumer_group.size == 32 * (
        compact_cfg.warp_layout.num_copy_sfb_warps + int(relay)
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("sm_arch", [100, 103, 107])
def test_fused_operand_sf_schedule_matches_high_throughput_warp_layout(sm_arch):
    relay = sm_arch == 107
    cfg = make_config(
        sm_arch=sm_arch,
        batch_mode=int(BatchMode.BATCH_N),
        umma_cta_count=2,
        dtype_a=int(DType.E2M1),
        dtype_b=int(DType.E2M1),
        dtype_c=int(DType.E2M1),
        epi_tile_n=32,
        act_kind=int(ActKind.SWIGLU),
        fuse_operand_sf_loads=1,
        fuse_sf_copy_to_mma=1,
        load_b_regs=128,
        load_sfb_regs=128,
        mma_k=64,
        mma_m=256,
        mma_n=128,
        num_load_sfb_warps=4,
        num_stages_a=3,
        num_stages_b=3,
        num_stages_smem_sfa=3,
        num_stages_smem_sfb=3,
        route_act=int(RouteImpl.LDGSTS),
        route_sfs_act=int(RouteImpl.LDGSTS),
        sf_layout_b=int(SfLayout.LINEAR),
        tile_k=512,
        tile_n=128,
        tile_scheduler=int(TileScheduler.PERSISTENT),
        transpose_mma_output=1,
        use_early_exit=1,
    )
    compute_warp_layout(cfg)
    validate_config(cfg)

    assert cfg.warp_layout.threads_per_cta == 384
    assert cfg.warp_layout.epilogue_warp_idx == 0
    assert (
        cfg.warp_layout.load_b_warp_idx
        if cfg.is_swap_ab
        else cfg.warp_layout.load_a_warp_idx
    ) == 4
    assert cfg.warp_layout.load_b_warp_idx == (
        cfg.warp_layout.load_b_warp_idx
        if cfg.is_swap_ab
        else cfg.warp_layout.load_a_warp_idx
    )
    assert cfg.warp_layout.load_sfb_warp_idx == (
        cfg.warp_layout.load_b_warp_idx
        if cfg.is_swap_ab
        else cfg.warp_layout.load_a_warp_idx
    )
    assert cfg.warp_layout.load_a_warp_idx == 8
    assert cfg.warp_layout.load_sfa_warp_idx == cfg.warp_layout.load_a_warp_idx
    assert cfg.warp_layout.mma_warp_idx == 9
    assert cfg.warp_layout.workid_warp_idx == (11 if relay else 10)
    assert cfg.warp_layout.num_padding_warps == (0 if relay else 1)
    assert cfg.warp_layout.sync_warp_idx == 10
    assert cfg.warp_layout.num_sync_warps == int(relay)

    pipeline_cfgs = _make_pipeline_configs(cfg)
    gather_pipeline = pipeline_cfgs["smem_gather"]
    assert gather_pipeline.umma_consumer_producer_op == (
        pipeline.PipelineOp.AsyncLoad if relay else pipeline.PipelineOp.AsyncThread
    )
    assert gather_pipeline.advance_on_acquire is not relay
    assert gather_pipeline.producer_group.size == (
        cfg.warp_layout.num_load_b_warps
        if cfg.is_swap_ab
        else cfg.warp_layout.num_load_a_warps
    ) * 32 * (1 if relay else cfg.umma_cta_count)

    work_queue = _work_queue()
    fused_a = create_fused_load_a_sfa_task(
        cfg,
        _res("GmemA"),
        _res("SmemA"),
        _res("GmemSfA"),
        _res("SmemSfA"),
        work_queue,
        num_k_tiles=14,
    )
    fused_b = create_fused_gather_sfb_task(
        cfg,
        _res("GmemB"),
        _res("SmemB"),
        _res("GmemSfB"),
        _res(
            "SmemSfB",
            pipeline_config=_advance_on_acquire_pipeline_cfg(),
            producer_commit_prefetch_depth=2,
        ),
        work_queue,
        num_k_tiles=14,
    )

    assert fused_a.name == "FusedLoadASfATask"
    assert fused_a.warp_idx == cfg.warp_layout.load_a_warp_idx
    assert fused_a.num_warps == 1
    assert fused_b.name == "FusedGatherSfBTask"
    assert fused_b.warp_idx == (
        cfg.warp_layout.load_b_warp_idx
        if cfg.is_swap_ab
        else cfg.warp_layout.load_a_warp_idx
    )
    assert fused_b.num_warps == 4


@pytest.mark.cpu_only
def test_fused_sf_copy_reserves_tmem_after_accumulator():
    cfg = make_config(
        dtype_a=int(DType.E2M1),
        dtype_b=int(DType.E2M1),
        dtype_c=int(DType.E2M1),
        fuse_sf_copy_to_mma=1,
        mma_k=64,
        mma_m=256,
        mma_n=128,
        num_stages_tmem_acc=2,
        sf_layout_b=int(SfLayout.R128c4),
        tile_k=512,
        tile_n=128,
    )
    resource = TmemCResource(cfg=cfg, pipeline_config=None, name="TmemC")

    assert resource._alloc_c.num_columns == (
        cfg.tmem_c_cols_per_stage * cfg.num_stages_tmem_acc
        + cfg.tmem_sfa_cols
        + cfg.tmem_sfb_cols
    )
    assert resource._alloc_c.num_columns == cfg.tmem_required_cols


@pytest.mark.cpu_only
def test_ts_async_umma_commit_uses_2sm_cluster_arrive():
    source = inspect.getsource(ts_pipeline.TSPipelineAsyncUmma.producer_commit)

    # The 2SM commit arrives on the even (pair-leader) rank's full barrier.
    # CUTLASS DSL 4.8.0 clears the rank bit of the shared::cluster address in
    # inline PTX; later DSLs pass the leader rank to the native arrive.
    inline_ptx_form = (
        "0xFEFFFFFF" in source
        and source.count("mbarrier.arrive.shared::cluster.b64") == 1
    )
    leader_rank_form = (
        "cta_rank & cutlass.Int32(-2)" in source
        and source.count("self.sync_object_full.arrive(state.index, leader_rank") == 1
    )
    assert inline_ptx_form or leader_rank_form


@pytest.mark.cpu_only
def test_ldgsts_sf_relay_commits_without_prefetch_throttle():
    cfg = make_config(
        sm_arch=107,
        umma_cta_count=2,
        mma_m=256,
        mma_n=16,
        tile_k=256,
        num_stages_smem_sfb=6,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        tile_scheduler=int(TileScheduler.PERSISTENT),
        tile_n=128,
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.LINEAR),
    )
    validate_config(cfg)
    res = SmemSfLdgstsBResource(
        cfg=cfg,
        pipeline_config=_make_pipeline_configs(cfg)["smem_sfb"],
        producer_commit_prefetch_depth=_ldgsts_sfb_producer_commit_prefetch_depth(cfg),
        num_k_tiles=8,
        name="SmemSfB",
    )
    assert res.uses_async_load_pipeline
    assert res.producer_commit_prefetch_depth == 0

    two_stage_cfg = make_config(
        sm_arch=107,
        umma_cta_count=2,
        mma_m=256,
        mma_n=16,
        tile_k=256,
        num_stages_smem_sfb=2,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        tile_scheduler=int(TileScheduler.PERSISTENT),
        tile_n=128,
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.LINEAR),
    )
    validate_config(two_stage_cfg)
    two_stage_res = SmemSfLdgstsBResource(
        cfg=two_stage_cfg,
        pipeline_config=_make_pipeline_configs(two_stage_cfg)["smem_sfb"],
        producer_commit_prefetch_depth=_ldgsts_sfb_producer_commit_prefetch_depth(
            two_stage_cfg
        ),
        num_k_tiles=8,
        name="SmemSfB",
    )
    assert two_stage_res.cp_async_wait_group_depth == 0


@pytest.mark.cpu_only
def test_ldgsts_sfb_relay_commits_each_load_without_drain():
    cfg = make_config(
        sm_arch=107,
        umma_cta_count=2,
        num_stages_smem_sfb=6,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        tile_scheduler=int(TileScheduler.PERSISTENT),
        tile_n=128,
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.LINEAR),
    )
    smem_sfb = SmemSfLdgstsBResource(
        name="SmemSfB",
        cfg=cfg,
        pipeline_config=_make_pipeline_configs(cfg)["smem_sfb"],
        producer_commit_prefetch_depth=_ldgsts_sfb_producer_commit_prefetch_depth(cfg),
    )
    load_sfb = create_load_sfb_task(
        cfg,
        _res("GmemSfB"),
        smem_sfb,
        _work_queue(),
        num_k_tiles=8,
    )

    assert not smem_sfb.pipeline_config.advance_on_acquire
    assert not any(
        step.label in ("drain_loop", "drain_tail") for step in _steps(_body(load_sfb))
    )
    _, loop, _ = _k_tile_phases(load_sfb)
    loop_steps = [step for step in loop if step.memory_resource is smem_sfb]
    assert [step.schedule_stage for step in loop_steps][-2:] == [
        ScheduleStage.ProducerWork,
        ScheduleStage.ProducerCommit,
    ]
    assert loop_steps[-2].label == "load_sfb_tile"


@pytest.mark.cpu_only
def test_ldgsts_sfb_advance_on_acquire_prefetches_head_and_drains_tail():
    cfg = make_config(
        umma_cta_count=2,
        num_stages_smem_sfb=6,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        tile_scheduler=int(TileScheduler.PERSISTENT),
        tile_n=128,
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.LINEAR),
    )
    smem_sfb = SmemSfLdgstsBResource(
        name="SmemSfB",
        cfg=cfg,
        pipeline_config=_make_pipeline_configs(cfg)["smem_sfb"],
        producer_commit_prefetch_depth=_ldgsts_sfb_producer_commit_prefetch_depth(cfg),
        num_k_tiles=8,
    )
    load_sfb = create_load_sfb_task(
        cfg,
        _res("GmemSfB"),
        smem_sfb,
        _work_queue(),
        num_k_tiles=8,
    )

    head, loop, tail = _k_tile_phases(load_sfb)
    head_stages = _stages(head, smem_sfb)
    loop_steps = [step for step in loop if step.memory_resource is smem_sfb]
    tail_steps = [step for step in tail if step.memory_resource is smem_sfb]

    assert head_stages.count(ScheduleStage.ProducerWork) == 3
    assert ScheduleStage.ProducerCommit not in head_stages
    assert [step.schedule_stage for step in loop_steps[:2]] == [
        ScheduleStage.ProducerWork,
        ScheduleStage.ProducerCommit,
    ]
    assert loop_steps[0].label == "drain_loop"
    assert [step.schedule_stage for step in tail_steps] == [
        ScheduleStage.ProducerWork,
        ScheduleStage.ProducerCommit,
        ScheduleStage.ProducerWork,
        ScheduleStage.ProducerCommit,
        ScheduleStage.ProducerWork,
        ScheduleStage.ProducerCommit,
    ]
    assert [step.label for step in tail_steps[::2]] == ["drain_tail"] * 3
    assert [step.constexpr_kwargs["prefetch_idx"] for step in tail_steps[::2]] == [
        0,
        1,
        2,
    ]


@pytest.mark.cpu_only
def test_ldgsts_sfa_prefetch_drains_tail_with_prefetch_ordinals():
    smem_sfa = _res(
        "SmemSfA",
        pipeline_config=_advance_on_acquire_pipeline_cfg(),
        producer_commit_prefetch_depth=3,
    )
    load_sfa = create_load_sfa_task(
        _cfg(),
        _res("GmemSfA"),
        smem_sfa,
        _work_queue(),
        num_k_tiles=8,
    )

    _, _, tail = _k_tile_phases(load_sfa)
    tail_steps = [step for step in tail if step.memory_resource is smem_sfa]

    assert [step.label for step in tail_steps[::2]] == ["drain_tail"] * 3
    assert [step.constexpr_kwargs["prefetch_idx"] for step in tail_steps[::2]] == [
        0,
        1,
        2,
    ]


@pytest.mark.cpu_only
def test_ldgsts_sfb_relay_ignores_host_prefetch_depth():
    cfg = make_config(
        sm_arch=107,
        umma_cta_count=2,
        mma_m=256,
        num_stages_smem_sfb=6,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        tile_scheduler=int(TileScheduler.PERSISTENT),
        tile_k=256,
        tile_n=128,
        mma_n=16,
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.LINEAR),
    )

    assert _ldgsts_sfb_producer_commit_prefetch_depth(cfg) == 0

    validate_config(cfg, problem_mnk=(128, 128, 256))

    assert _ldgsts_sfb_producer_commit_prefetch_depth(cfg) == 0
    specialized = _runtime_config(cfg, 256)
    assert _ldgsts_sfb_producer_commit_prefetch_depth(specialized) == 0


@pytest.mark.cpu_only
def test_ldgsts_sfb_prefetch_depth_is_resolved_from_host_k_tiles():
    cfg = make_config(
        umma_cta_count=2,
        mma_m=256,
        num_stages_smem_sfb=6,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        tile_scheduler=int(TileScheduler.PERSISTENT),
        tile_k=256,
        tile_n=128,
        mma_n=16,
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.LINEAR),
    )

    assert _ldgsts_sfb_producer_commit_prefetch_depth(cfg) == 3
    assert _resolved_ldgsts_sfb_producer_commit_prefetch_depth(cfg, num_k_tiles=1) == 1
    with pytest.raises(ValueError, match="resolve_problem_config"):
        _resolved_ldgsts_sfb_producer_commit_prefetch_depth(cfg)

    validate_config(cfg, problem_mnk=(128, 128, 256))

    assert _ldgsts_sfb_producer_commit_prefetch_depth(cfg) == 3
    specialized = _runtime_config(cfg, 256)
    assert _ldgsts_sfb_producer_commit_prefetch_depth(specialized) == 1
    assert _resolved_ldgsts_sfb_producer_commit_prefetch_depth(specialized) == 1
    SmemSfLdgstsBResource(
        cfg=specialized,
        pipeline_config=_make_pipeline_configs(specialized)["smem_sfb"],
        producer_commit_prefetch_depth=(
            _resolved_ldgsts_sfb_producer_commit_prefetch_depth(specialized)
        ),
        num_k_tiles=1,
        name="SmemSfB",
    )


@pytest.mark.cpu_only
def test_combined_tmem_sfab_uses_umma_producer_commit_pipeline():
    cfg = make_config(
        umma_cta_count=2,
        mma_m=256,
        mma_n=16,
        tile_k=256,
        route_act=int(RouteImpl.TMA),
        route_sfs_act=int(RouteImpl.LDGSTS),
        tile_scheduler=int(TileScheduler.PERSISTENT),
        tile_n=128,
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.LINEAR),
    )
    validate_config(cfg)
    assert cfg.use_combined_sfab_copy

    tmem_sfab_cfg = _make_pipeline_configs(cfg)["tmem_sfab"]
    assert tmem_sfab_cfg.pipeline_type == PipelineType.UmmaUmma
    assert tmem_sfab_cfg.producer_group.size == 1
    assert tmem_sfab_cfg.consumer_group.size == 1


@pytest.mark.cpu_only
def test_combined_tmem_sfab_delays_commit_and_smem_release():
    cfg = _cfg()
    smem_sfa = _res("SmemSfA")
    smem_sfb = _res("SmemSfB")
    tmem_sfab = _res("TmemSfAb")

    copy_sfab = create_copy_sfab_task(
        cfg,
        smem_sfa,
        smem_sfb,
        tmem_sfab,
        _work_queue(),
        num_k_tiles=4,
    )

    def non_aux_stages(steps):
        return [
            step.schedule_stage
            for step in steps
            if any(
                step.memory_resource is resource
                for resource in (smem_sfa, smem_sfb, tmem_sfab)
            )
            and step.schedule_stage
            not in (ScheduleStage.ConsumerAuxWork, ScheduleStage.ProducerAuxWork)
        ]

    head, loop, tail = _k_tile_phases(copy_sfab)
    head_stages = non_aux_stages(head)
    loop_stages = non_aux_stages(loop)

    assert ScheduleStage.ProducerCommit not in _stages(head, tmem_sfab)
    assert head_stages[:4] == [
        ScheduleStage.ConsumerTryWait,
        ScheduleStage.ConsumerTryWait,
        ScheduleStage.ConsumerWait,
        ScheduleStage.ConsumerWait,
    ]
    assert head_stages[-2:] == [
        ScheduleStage.ProducerAcquire,
        ScheduleStage.ProducerWork,
    ]
    assert loop_stages[:3] == [
        ScheduleStage.ProducerCommit,
        ScheduleStage.ConsumerRelease,
        ScheduleStage.ConsumerRelease,
    ]
    assert loop_stages[3:7] == [
        ScheduleStage.ConsumerTryWait,
        ScheduleStage.ConsumerTryWait,
        ScheduleStage.ConsumerWait,
        ScheduleStage.ConsumerWait,
    ]
    assert non_aux_stages(tail) == [
        ScheduleStage.ProducerCommit,
        ScheduleStage.ConsumerRelease,
        ScheduleStage.ConsumerRelease,
    ]


@pytest.mark.cpu_only
def test_runtime_config_preserves_plain_bf16_stages():
    cfg = make_config(
        bias_type=int(BiasType.M),
        umma_cta_count=2,
        dtype_a=int(DType.BF16),
        dtype_b=int(DType.BF16),
        dtype_c=int(DType.BF16),
        epi_tile_n=64,
        mma_k=16,
        mma_m=256,
        mma_n=64,
        num_stages_a=5,
        num_stages_b=5,
        tile_k=128,
        tile_n=64,
        tile_scheduler=int(TileScheduler.PERSISTENT),
        use_tma_store=1,
    )

    normalized = _runtime_config(cfg, in_hidden=3072)

    assert normalized.num_stages_a == 5
    assert normalized.num_stages_b == 5


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("in_hidden", "expected_unroll"),
    ((64, 0), (128, 1), (192, 0)),
)
def test_runtime_config_enables_mma_unroll_only_for_even_k_tiles(
    in_hidden, expected_unroll
):
    cfg = make_config(
        dtype_a=int(DType.BF16),
        dtype_b=int(DType.BF16),
        dtype_c=int(DType.BF16),
        tile_k=64,
        mma_k=16,
        tile_n=16,
        use_unroll_loop_2x_for_mma=1,
    )

    normalized = _runtime_config(cfg, in_hidden=in_hidden)

    assert normalized.use_unroll_loop_2x_for_mma == expected_unroll
    validate_config(normalized)


@pytest.mark.cpu_only
def test_runtime_config_preserves_scaled_fp4_stages():
    cfg = make_config(
        bias_type=int(BiasType.M),
        umma_cta_count=2,
        dtype_a=int(DType.E2M1),
        dtype_b=int(DType.E2M1),
        dtype_c=int(DType.BF16),
        epi_tile_n=128,
        mma_k=64,
        mma_m=256,
        mma_n=128,
        num_stages_a=6,
        num_stages_b=6,
        num_stages_smem_sfa=6,
        num_stages_smem_sfb=6,
        num_stages_tmem_sfa=6,
        num_stages_tmem_sfb=6,
        route_act=int(RouteImpl.NONE),
        route_sfs_act=int(RouteImpl.AUTO),
        sf_layout_a=int(SfLayout.R128c4),
        sf_layout_b=int(SfLayout.R128c4),
        tile_k=256,
        tile_n=128,
        tile_scheduler=int(TileScheduler.PERSISTENT),
        use_tma_store=1,
    )

    normalized = _runtime_config(cfg, in_hidden=3072)

    assert normalized.num_stages_a == 6
    assert normalized.num_stages_b == 6
    assert normalized.num_stages_smem_sfa == 6
    assert normalized.num_stages_smem_sfb == 6


@pytest.mark.cpu_only
def test_tmem_sf_utccp_pipeline_configs_use_umma_producer_umma_consumer():
    cfg = make_config(
        umma_cta_count=2,
        tile_n=128,
        mma_n=128,
        epi_tile_n=64,
        tile_k=256,
        sf_layout_b=int(SfLayout.R128c4),
    )
    assert cfg.sfa_smem_to_tmem_copy == int(SfSmemToTmemCopy.UTCCP)
    assert cfg.sfb_smem_to_tmem_copy == int(SfSmemToTmemCopy.UTCCP)

    pcfgs = _make_pipeline_configs(cfg)
    assert pcfgs["tmem_sfa"].pipeline_type == PipelineType.UmmaUmma
    assert pcfgs["tmem_sfb"].pipeline_type == PipelineType.UmmaUmma
    assert pcfgs["tmem_sfb"].producer_group.size == 1
    assert pcfgs["tmem_sfb"].consumer_group.size == 1

    compact_cfg = make_config(
        umma_cta_count=2,
        tile_n=64,
    )
    assert compact_cfg.sfb_smem_to_tmem_copy == int(SfSmemToTmemCopy.LDS_STTM)
    assert compact_cfg.smem_sfb_layout == int(SfLayout.R8c4)

    compact_pcfgs = _make_pipeline_configs(compact_cfg)
    assert compact_pcfgs["tmem_sfa"].pipeline_type == PipelineType.UmmaUmma
    assert compact_pcfgs["tmem_sfb"].pipeline_type == PipelineType.AsyncUmma


@pytest.mark.cpu_only
def test_proxy_cluster_barrier_uses_atom_routing_only_for_multi_atom_cga(
    monkeypatch,
):
    proxy_cfg = PipelineConfig.create_async_umma_pipeline_cfg(
        num_stages=2,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=64),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, size=1),
        cta_layout_vmnk=(2, 1, 1, 1),
        producer_signaling_threads=SignalingThreads.All,
        consumer_signaling_threads=SignalingThreads.CtaLeader,
    )

    assert proxy_cfg.pipeline_type == PipelineType.AsyncUmma

    # Legacy 2x1 retains the stock TS pipeline; a wider physical CGA wraps it
    # so the proxy release addresses the current rank-relative UMMA atom.
    from flashinfer.prims_ts.batched_gemm import mixed_cga_ts

    base = object()
    wrapped = object()
    calls = []
    monkeypatch.setattr(
        MemoryResource,
        "create_pipeline",
        lambda _self, _pipeline_config: base,
    )
    monkeypatch.setattr(
        mixed_cga_ts,
        "override_umma_atom_pipeline",
        lambda actual_base: (calls.append(actual_base), wrapped)[1],
    )

    resource = object.__new__(ProxyClusterBarrierResource)
    object.__setattr__(resource, "cfg", _cfg())
    assert resource.create_pipeline(proxy_cfg) is base
    assert calls == []

    object.__setattr__(
        resource,
        "cfg",
        _cfg(preferred_cluster_shape=(4, 1, 1)),
    )
    assert resource.create_pipeline(proxy_cfg) is wrapped
    assert calls == [base]


@pytest.mark.cpu_only
@pytest.mark.parametrize("localized", (False, True))
def test_bs1_nvfp4_persistent_pdl_wait_completes_before_task_graph(localized):
    from flashinfer.prims_ts.batched_gemm.batched_gemm_kernel import (
        build_batched_gemm_task_manager,
    )

    task_manager = build_batched_gemm_task_manager(
        num_experts=256,
        num_tokens=1,
        top_k=8,
        early_exit_max_token_ctas=8,
        verbose=False,
        dtype_a=int(DType.E2M1),
        dtype_b=int(DType.E2M1),
        dtype_c=int(DType.E2M1),
        act_kind=int(ActKind.SWIGLU),
        batch_mode=int(BatchMode.BATCH_N),
        transpose_mma_output=1,
        route_act=int(RouteImpl.LDGSTS),
        route_sfs_act=int(RouteImpl.LDGSTS),
        tile_n=8,
        mma_n=8,
        epi_tile_n=8,
        tile_k=512,
        mma_k=64,
        tile_scheduler=int(TileScheduler.PERSISTENT),
        num_stages_tmem_acc=2,
        use_clc_fast_drain=int(not localized),
        use_work_throttle=1,
        locality_split=int(
            LocalitySplit.WEIGHTS_OUTPUT if localized else LocalitySplit.OFF
        ),
        use_tma_store=1,
        use_pdl=1,
        use_early_exit=1,
        **uniform_pipeline_stage_overrides(5),
    )
    all_task_resources = [
        resource
        for task in task_manager.tasks
        for resource in task.src_resources + task.dst_resources
    ]

    assert task_manager._assume_pdl_wait_completed is True
    assert not any(
        isinstance(resource, PdlWaitBarrier) for resource in all_task_resources
    )
