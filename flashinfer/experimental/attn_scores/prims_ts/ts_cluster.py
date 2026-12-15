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

"""Shared TS pipeline extension for Blackwell runtime-sized CTA clusters.

On SM100 preferred + fallback launches (e.g. preferred ``4x1`` / ``8x1`` with
coexisting ``2x1`` fallback), preferred and fallback clusters run inside the
same kernel launch, so a cluster's CTA count is known only at runtime via
``cute.arch.cluster_size()``.

Upstream TS ``PipelineConfig`` and CUTLASS ``PipelineTmaUmma.create`` /
``PipelineClcFetchAsync.create`` enforce ``is_static(cta_layout_vmnk)`` and
derive cluster-dependent masks and signaling predicates from that static
layout, even though CUTLASS ``CooperativeGroup`` and ``MbarrierArray`` already
accept dynamic ``Int32`` arrive counts.

This module provides a minimal TS-shaped extension confined to one shared place
so resource and kernel code keep calling TS pipeline factories and never build
sync objects or raw barrier pointers themselves:

- :class:`RuntimeClusterPipelineConfig`: ``PipelineConfig`` subclass with
  ``runtime_cluster: bool = False``.
- :func:`create_tma_umma_pipeline_cfg` / :func:`create_clc_fetch_async_pipeline_cfg`:
  thin wrappers around ``PipelineConfig.create_*_pipeline_cfg`` adding
  ``runtime_cluster: bool = False`` (when ``False``, returns the exact upstream
  ``PipelineConfig`` with zero IR delta).
- :class:`RuntimeClusterPipelineMixin`: ``MemoryResource`` mixin overriding
  ``create_pipeline`` to scale the ``consumer_group`` arrive count by runtime
  ``cute.arch.cluster_size()``, delegate barrier allocation and init to
  ``super().create_pipeline(...)``, and replace only the static-layout mask /
  signaling fields via ``dataclasses.replace``.
- :func:`issue_clc_claim`: single TS-level CLC producer acquire + query op
  handling both CTA-local and clustered (rank-0 multicast) launches.

Upstream TS / CUTLASS candidate: add ``runtime_cluster: bool = False`` to
``PipelineConfig`` and ``PipelineTmaUmma.create`` /
``PipelineClcFetchAsync.create`` so ``create_pipeline`` derives arrive counts,
multicast masks, and CLC signaling predicates from ``cute.arch.cluster_size()``
natively without post-construction ``dataclasses.replace``.
"""

from dataclasses import dataclass, fields, replace
from typing import Any

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Int32
from cutlass.cutlass_dsl import Constexpr
from cutlass.experimental.task_scheduling.enums import PipelineType
from cutlass.experimental.task_scheduling.resources import PipelineConfig

_RUNTIME_CLUSTER_PIPELINE_TYPES = (
    PipelineType.TmaUmma,
    PipelineType.ClcFetchAsync,
)


def _extract_vmnk_shape(cta_layout_vmnk: Any) -> tuple[int, int, int, int]:
    shape = getattr(cta_layout_vmnk, "shape", cta_layout_vmnk)
    if (
        not isinstance(shape, tuple)
        or len(shape) != 4
        or not all(type(dim) is int and dim > 0 for dim in shape)
    ):
        raise ValueError(
            "runtime_cluster requires a static 4-mode positive cta_layout_vmnk; "
            f"got {cta_layout_vmnk!r}"
        )
    return shape


@dataclass(frozen=True)
class RuntimeClusterPipelineConfig(PipelineConfig):
    """TS ``PipelineConfig`` extended with a ``runtime_cluster`` flag.

    When ``runtime_cluster=True``, ``cta_layout_vmnk`` specifies the preferred
    1D cluster layout ``(1, m, n, 1)`` (with ``m * n > 1`` and ``m == 1`` or
    ``n == 1``), and ``consumer_group.size`` gives the total consumer thread
    count for that preferred cluster size. At runtime,
    :class:`RuntimeClusterPipelineMixin` scales the arrive count and derives
    the multicast mask or CLC signaling predicate from
    ``cute.arch.cluster_size()``.
    """

    runtime_cluster: bool = False

    def __post_init__(self) -> None:
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        if not self.runtime_cluster:
            return
        if self.pipeline_type not in _RUNTIME_CLUSTER_PIPELINE_TYPES:
            raise ValueError(
                "runtime_cluster is only supported for TmaUmma and ClcFetchAsync "
                f"pipelines; got {self.pipeline_type!r}"
            )
        v, m, n, k = _extract_vmnk_shape(self.cta_layout_vmnk)
        if v != 1 or k != 1 or (m == 1) == (n == 1):
            raise ValueError(
                "runtime_cluster requires a 1D CTA cluster layout (1, m, 1, 1) or "
                f"(1, 1, n, 1) with size > 1; got {(v, m, n, k)!r}"
            )
        pref_size = m * n
        if (
            self.pipeline_type == PipelineType.TmaUmma
            and self.mcast_mode_mn[0 if n > 1 else 1] != 1
        ):
            raise ValueError(
                "runtime_cluster TmaUmma requires mcast_mode_mn to span the "
                f"active cluster dimension; got layout={(v, m, n, k)!r}, "
                f"mcast_mode_mn={self.mcast_mode_mn!r}"
            )
        if (
            self.consumer_group.agent is not pipeline.Agent.Thread
            or type(self.consumer_group.size) is not int
            or self.consumer_group.size <= 0
            or self.consumer_group.size % pref_size != 0
        ):
            raise ValueError(
                "runtime_cluster requires consumer_group to be Agent.Thread with "
                f"a positive integer multiple of preferred cluster size {pref_size}; "
                f"got {self.consumer_group.agent!r}, size={self.consumer_group.size!r}"
            )

    @property
    def preferred_cluster_size(self) -> int:
        v, m, n, k = _extract_vmnk_shape(self.cta_layout_vmnk)
        return v * m * n * k

    @property
    def consumers_per_cta(self) -> int:
        return int(self.consumer_group.size) // self.preferred_cluster_size


def _pipeline_fields(cfg: PipelineConfig) -> dict:
    return {f.name: getattr(cfg, f.name) for f in fields(PipelineConfig)}


def _cluster_config(cfg: PipelineConfig, runtime_cluster: bool) -> PipelineConfig:
    if not runtime_cluster:
        return cfg
    return RuntimeClusterPipelineConfig(**_pipeline_fields(cfg), runtime_cluster=True)


def create_tma_umma_pipeline_cfg(
    *args: Any,
    runtime_cluster: bool = False,
    **kwargs: Any,
) -> PipelineConfig:
    """Create a TS TMA->UMMA pipeline config with optional runtime cluster sizing."""
    cfg = PipelineConfig.create_tma_umma_pipeline_cfg(*args, **kwargs)
    return _cluster_config(cfg, runtime_cluster)


def create_clc_fetch_async_pipeline_cfg(
    *args: Any,
    runtime_cluster: bool = False,
    **kwargs: Any,
) -> PipelineConfig:
    """Create a TS CLC fetch-async pipeline config with optional runtime cluster sizing."""
    cfg = PipelineConfig.create_clc_fetch_async_pipeline_cfg(*args, **kwargs)
    return _cluster_config(cfg, runtime_cluster)


class RuntimeClusterPipelineMixin:
    """``MemoryResource`` mixin adding ``runtime_cluster`` support to ``create_pipeline``.

    Delegates barrier allocation and initialization to upstream
    ``MemoryResource.create_pipeline`` with a dynamic ``Int32`` consumer
    ``CooperativeGroup`` sized from ``cute.arch.cluster_size()``, then updates
    only the fields that CUTLASS ``PipelineTmaUmma.create`` /
    ``PipelineClcFetchAsync.create`` derived from static ``cta_layout_vmnk``
    using ``dataclasses.replace`` (no private sync-object helpers or raw
    SMEM pointer construction).
    """

    def create_pipeline(self, pipeline_config: PipelineConfig) -> Any:
        if not (
            isinstance(pipeline_config, RuntimeClusterPipelineConfig)
            and pipeline_config.runtime_cluster
        ):
            return super().create_pipeline(pipeline_config)

        cluster_size = Int32(cute.arch.cluster_size())
        consumers_per_cta = cutlass.const_expr(pipeline_config.consumers_per_cta)
        runtime_consumer_count = (
            cluster_size
            if cutlass.const_expr(consumers_per_cta == 1)
            else cluster_size * Int32(consumers_per_cta)
        )
        args = _pipeline_fields(pipeline_config)
        args["consumer_group"] = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, runtime_consumer_count
        )
        pipe = super().create_pipeline(PipelineConfig(**args))

        if cutlass.const_expr(pipeline_config.pipeline_type == PipelineType.TmaUmma):
            mcast_mask = (Int32(1) << cluster_size) - Int32(1)
            return replace(
                pipe,
                producer_mask=mcast_mask,
                consumer_mask=mcast_mask,
            )

        return replace(
            pipe,
            is_signaling_thread=cutlass.Boolean(pipe.producer_mask < cluster_size),
        )


@cute.jit
def _issue_claim(
    claim_pipeline: Any, state: pipeline.PipelineState, response_slot: cute.Pointer
) -> None:
    claim_pipeline.producer_acquire(state)
    mbar = claim_pipeline.producer_get_barrier(state)
    with cute.arch.elect_one():
        cute.arch.issue_clc_query(mbar, response_slot)


@cute.jit
def issue_clc_claim(
    claim_pipeline: Any,
    state: pipeline.PipelineState,
    response_slot: cute.Pointer,
    *,
    clustered: Constexpr[bool] = False,
) -> None:
    """Single TS-level CLC producer acquire + query op.

    In a clustered launch (``clustered=True``), only CTA rank 0 acquires the
    cluster-scoped ``PipelineClcFetchAsync`` slot (signaling every CTA's full
    mbarrier via the pipeline's runtime ``is_signaling_thread`` predicate) and
    issues the hardware multicast ``try_cancel`` query. When ``clustered=False``,
    the cluster-rank guard is eliminated at compile time for byte-identical
    ``cluster_q=1`` codegen.
    """
    if cutlass.const_expr(clustered):
        if cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) == Int32(0):
            _issue_claim(claim_pipeline, state, response_slot)
    else:
        _issue_claim(claim_pipeline, state, response_slot)
