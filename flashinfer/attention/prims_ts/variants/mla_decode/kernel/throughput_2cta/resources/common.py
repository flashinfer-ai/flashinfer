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

"""Base resource and work throttling shared by the 2CTA MLA resources."""

import cutlass
import cutlass.pipeline as pipeline
from cutlass.experimental.task_scheduling.resources import (
    MemoryResource,
)
from dataclasses import dataclass
from typing import ClassVar
from flashinfer.cute_dsl.cluster_pipeline import with_cluster_barriers
from ...device.task_locals import install_task_local_specs


@dataclass(kw_only=True)
class HighThroughputMlaResource(MemoryResource):
    """Base class that binds captured-schedule task-local variables."""

    task_local_specs: ClassVar[tuple[tuple, ...]] = ()

    def __post_init__(self) -> None:
        install_task_local_specs(self, self.task_local_specs)

    def create_pipeline(self, pipeline_config):
        # TMA and softmax publish operands to the MMA leader. Its commits
        # signal both CTAs for operand reuse and score/output consumption.
        base = super().create_pipeline(pipeline_config)
        if (
            isinstance(base, pipeline.PipelineAsyncUmma)
            and base.sync_object_full.op_type is pipeline.PipelineOp.AsyncThread
        ):
            # The task scheduler inlines a CTA-scoped arrive for P. The base
            # implementation uses the same leader rank via the barrier object.
            base = pipeline.PipelineAsyncUmma(
                base.sync_object_full,
                base.sync_object_empty,
                base.num_stages,
                base.producer_mask,
                base.consumer_mask,
                base.cta_group,
            )
        if isinstance(
            base,
            (
                pipeline.PipelineTmaUmma,
                pipeline.PipelineAsyncUmma,
                pipeline.PipelineUmmaAsync,
            ),
        ):
            return with_cluster_barriers(base)
        return base


# =====================================================================
# WorkThrottleBarrierResource — Cluster-safe CLC scheduler pacing
# =====================================================================


@dataclass(kw_only=True)
class WorkThrottleBarrierResource(MemoryResource):
    """Pace CLC schedule token reuse against the leader CTA's active MMA task.

    The barrier has no payload.  Its producer task already runs only on CTA 0,
    so ordinary public pipeline ownership is sufficient for every stage and
    producer-tail operation.
    """

    is_barrier: cutlass.Constexpr[bool] = True
