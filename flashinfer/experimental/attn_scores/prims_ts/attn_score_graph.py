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

"""Host placement hints for captured attention-score kernels."""

import ctypes
from dataclasses import dataclass
import functools

from cuda.bindings import driver as cuda_driver
import torch

from .attn_score_config import AttnScoreArchitectures

# NOTE: Do NOT add global constants here.


@dataclass(frozen=True, kw_only=True)
class CaptureKernelSpec:
    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Kernels captured after this one; the lookup walks back that many graph nodes.
    followers: int = 0
    # Required one-dimensional grid size; None matches any grid.
    grid_ctas: int | None = None
    # Kernel symbol, or its prefix before a "_" suffix, matched in the captured node.
    symbol: str
    # TMEM columns one CTA of the kernel allocates.
    tmem_columns: int


@dataclass(frozen=True)
class CandidatePlacement:
    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Captured K2 candidate kernel that receives the placement hint.
    kernel: CaptureKernelSpec
    # Per-SM shared-memory bytes available to co-resident CTAs.
    smem_capacity: int
    # Per-SM TMEM columns available to co-resident CTAs.
    tmem_capacity: int


@dataclass(frozen=True)
class CtaFootprint:
    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Registers per CTA: per-thread allocation rounded to the granularity, times threads.
    registers: int
    # Dynamic plus static shared-memory bytes per CTA.
    smem_bytes: int
    # TMEM columns per CTA.
    tmem_columns: int

    def fits_with(
        self, other: "CtaFootprint", *, smem_capacity: int, tmem_capacity: int
    ) -> bool:
        # The opt-in shared-memory limit already excludes the first CTA reservation.
        cta_smem_reservation = 1024
        # The accumulator allocator addresses up to 512 TMEM columns.
        addressable_tmem_columns = 512
        # This minimum mix lets K2 overlap the remaining scorer CTA as
        # earlier scorer CTAs retire. The sampler limits the work per CTA.
        return (
            self.smem_bytes + other.smem_bytes <= smem_capacity - cta_smem_reservation
            and self.registers + other.registers
            <= AttnScoreArchitectures.default.registers_per_sm
            and self.tmem_columns + other.tmem_columns
            <= min(tmem_capacity, addressable_tmem_columns)
        )


@dataclass(frozen=True)
class CapturedKernel:
    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Resource footprint of one CTA of the kernel.
    cta: CtaFootprint
    # Captured kernel node in the CUDA graph.
    node: cuda_driver.CUgraphNode

    def prefer_shared_memory(self) -> bool:
        max_shared_carveout = 100  # percent of the unified L1/shared storage
        attribute = cuda_driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
        success = cuda_driver.CUresult.CUDA_SUCCESS
        get_carveout = cuda_driver.cuGraphKernelNodeGetAttribute
        set_carveout = cuda_driver.cuGraphKernelNodeSetAttribute
        status, original = get_carveout(self.node, attribute)
        if status != success:
            return False
        if original.sharedMemCarveout == max_shared_carveout:
            return True
        value = cuda_driver.CUkernelNodeAttrValue()
        value.sharedMemCarveout = max_shared_carveout
        (status,) = set_carveout(self.node, attribute, value)
        if status != success:
            return False
        status, observed = get_carveout(self.node, attribute)
        if status == success and observed.sharedMemCarveout == max_shared_carveout:
            return True
        set_carveout(self.node, attribute, original)
        return False


@functools.cache
def _capture_queries():
    """Get PDL-aware queries with caller-owned edge storage."""
    try:
        library = ctypes.CDLL("libcuda.so.1")
        capture_info = library.cuStreamGetCaptureInfo_v3
        get_dependencies = library.cuGraphNodeGetDependencies_v2
    except (OSError, AttributeError):
        return None
    handle = ctypes.c_void_p
    handles = ctypes.POINTER(handle)
    number = ctypes.POINTER(ctypes.c_size_t)
    # The CUDA graph edge ABI uses eight bytes, including its reserved fields.
    edge = ctypes.c_ubyte * 8
    edges = ctypes.POINTER(edge)
    capture_info.argtypes = (
        handle,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        handles,
        ctypes.POINTER(handles),
        ctypes.POINTER(edges),
        number,
    )
    get_dependencies.argtypes = (handle, handles, edges, number)
    capture_info.restype = get_dependencies.restype = ctypes.c_int
    return capture_info, get_dependencies, handles, edge, edges


def _matches_kernel(params, symbol: str, spec: CaptureKernelSpec) -> bool:
    # CuTe appends a mangled argument suffix after the complete specialization.
    return (symbol == spec.symbol or symbol.startswith(spec.symbol + "_")) and (
        spec.grid_ctas is None
        or (params.gridDimX, params.gridDimY, params.gridDimZ) == (spec.grid_ctas, 1, 1)
    )


def captured_kernel(spec: CaptureKernelSpec) -> CapturedKernel | None:
    """Identify a kernel near the capture tip and copy its CTA footprint."""
    queries = _capture_queries()
    if queries is None:
        return None
    capture_info, get_dependencies, handles, edge, edges = queries
    state = ctypes.c_int()
    dependencies = handles()
    annotations = edges()
    count = ctypes.c_size_t()
    stream = torch.cuda.current_stream().cuda_stream
    status = capture_info(
        stream,
        ctypes.byref(state),
        None,
        None,
        ctypes.byref(dependencies),
        ctypes.byref(annotations),
        ctypes.byref(count),
    )
    if status or count.value != 1:
        return None
    node = dependencies[0]
    for _ in range(spec.followers):
        parent = ctypes.c_void_p()
        edge_data = edge()
        count.value = 1
        status = get_dependencies(
            node, ctypes.byref(parent), ctypes.byref(edge_data), ctypes.byref(count)
        )
        if status or count.value != 1:
            return None
        node = parent.value

    handle = cuda_driver.CUgraphNode(node)
    success = cuda_driver.CUresult.CUDA_SUCCESS
    status, params = cuda_driver.cuGraphKernelNodeGetParams(handle)
    if status != success or not int(params.func):
        return None
    status, symbol = cuda_driver.cuFuncGetName(params.func)
    if status != success:
        return None
    if isinstance(symbol, bytes):
        symbol = symbol.decode()
    if not _matches_kernel(params, symbol, spec):
        return None
    attributes = cuda_driver.CUfunction_attribute
    footprint = []
    for attribute in (
        attributes.CU_FUNC_ATTRIBUTE_NUM_REGS,
        attributes.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    ):
        status, value = cuda_driver.cuFuncGetAttribute(attribute, params.func)
        if status != success:
            return None
        footprint.append(value)
    registers, static_smem = footprint
    granularity = AttnScoreArchitectures.default.register_granularity
    registers = (registers + granularity - 1) // granularity * granularity
    threads = params.blockDimX * params.blockDimY * params.blockDimZ
    return CapturedKernel(
        node=handle,
        cta=CtaFootprint(
            smem_bytes=params.sharedMemBytes + static_smem,
            registers=registers * threads,
            tmem_columns=spec.tmem_columns,
        ),
    )
