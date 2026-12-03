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

"""Order one warp's asynchronous tcgen05 ops before another warp's tcgen05 ops.

PTX "pipelined instructions, different thread": the issuing thread executes
tcgen05.fence::before_thread_sync after its tcgen05.cp / tcgen05.mma and before
an execution sync (bar.sync, mbarrier arrive); the receiving thread executes
tcgen05.fence::after_thread_sync after that sync and before its own tcgen05 ops.
tcgen05.wait::st (cute.arch.fence_view_async_tmem_store) covers tcgen05.st only,
not tcgen05.cp, so it does not order a TMEM copy for another warp's MMA."""
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import nvvm


@dsl_user_op
def tcgen05_fence_before_thread_sync(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.BEFORE_THREAD_SYNC, loc=loc, ip=ip)


@dsl_user_op
def tcgen05_fence_after_thread_sync(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)
