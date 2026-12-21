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

"""Cluster-scoped mbarriers for pipelines with peer CTA participants."""

from dataclasses import replace

import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.pipeline import MbarrierArray, PipelineOp

from .utils import _primitives


@dsl_user_op
def cluster_wait_parity(bar, phase, *, test=False, loc=None, ip=None):
    prims = _primitives()
    return prims.mbarrier_wait_parity(
        bar,
        phase,
        prims.MBarrierWait.TEST if test else prims.MBarrierWait.TRY,
        scope=prims.MBarrierScope.CLUSTER,
        order=prims.MemOrder.ACQUIRE,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _wait(bar, phase):
    while not cluster_wait_parity(bar, phase):
        pass


class _ClusterBarriers(MbarrierArray):
    """Reuse the existing pipeline's barrier storage, phase logic and signalling masks."""

    def __init__(self, barriers):
        # Task scheduling checks for MbarrierArray. Keep its existing state
        # without running the constructor, which would initialize SMEM twice.
        vars(self).update(vars(barriers))

    def __new_from_mlir_values__(self, values):
        return _ClusterBarriers(super().__new_from_mlir_values__(values))

    @dsl_user_op
    def try_wait(self, index, phase, *, loc=None, ip=None):
        return cluster_wait_parity(self.get_barrier(index), phase, loc=loc, ip=ip)

    @dsl_user_op
    def wait(self, index, phase, *, loc=None, ip=None):
        _wait(self.get_barrier(index), phase)

    @dsl_user_op
    def arrive_and_expect_tx(self, index, tx_count, *, loc=None, ip=None):
        prims = _primitives()
        with cute.arch.elect_one(loc=loc, ip=ip):
            prims.mbarrier_arrive_expect_tx(
                self.get_barrier(index),
                tx_count,
                scope=prims.MemScope.CLUSTER,
                loc=loc,
                ip=ip,
            )

    @dsl_user_op
    def arrive(self, index, dst, cta_group=None, *, loc=None, ip=None):
        # UMMA commit already signals all CTAs in its mask. A software arrival
        # also needs cluster scope, even when its address maps to the local CTA.
        if self.op_type not in (PipelineOp.AsyncThread, PipelineOp.ClcLoad):
            super().arrive(index, dst, cta_group, loc=loc, ip=ip)
            return
        prims = _primitives()
        bar = self.get_barrier(index)
        if dst is not None:
            bar = prims.mapa(bar, dst, loc=loc, ip=ip)
        if self.op_type is PipelineOp.ClcLoad:
            prims.mbarrier_arrive_expect_tx(
                bar, self.tx_count, scope=prims.MemScope.CLUSTER, loc=loc, ip=ip
            )
        else:
            prims.mbarrier_arrive(bar, scope=prims.MemScope.CLUSTER, loc=loc, ip=ip)


def with_cluster_barriers(pipe):
    """Use cluster scope on both the ready and reuse paths of a peer pipeline."""
    return replace(
        pipe,
        sync_object_full=_ClusterBarriers(pipe.sync_object_full),
        sync_object_empty=_ClusterBarriers(pipe.sync_object_empty),
    )
