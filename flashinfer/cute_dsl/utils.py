"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import contextlib
import ctypes
import functools
import warnings
from typing import Optional, Tuple, Union

import cutlass
import cutlass._mlir.dialects.cute as _cute_ir
import cutlass.cute as cute
import torch
from cutlass._mlir import ir
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import Int32, dsl_user_op
from cutlass.cute.typing import AddressSpace, Numeric, Pointer, Type

from .availability import (  # noqa: F401
    cute_dsl_compile_arch,
    is_cute_dsl_arch_supported,
    is_cute_dsl_available,
    is_cute_dsl_experimental_available,
    is_rubin_cute_dsl_available,
    require_cute_dsl_arch,
)

if not hasattr(cute.nvgpu, "OperandMajorMode"):
    with contextlib.suppress(AttributeError):
        cute.nvgpu.OperandMajorMode = cute.nvgpu.tcgen05.OperandMajorMode


def _primitives():
    """``cutlass.experimental.primitives``, imported when a kernel first needs it.

    The namespace exists from CuTe DSL 4.7; importing it here instead of at
    module scope keeps ``flashinfer.cute_dsl`` importable on an older DSL.
    """
    try:
        import cutlass.experimental.primitives as prims
    except ImportError as e:
        raise RuntimeError(
            "mbarrier_wait_acquire_cluster needs CuTe DSL 4.7 or newer"
        ) from e
    return prims


def _try_wait_parity_relaxed_cluster(mbar_ptr, phase):
    prims = _primitives()
    return prims.mbarrier_try_wait_parity(
        mbar_ptr,
        phase,
        scope=prims.MBarrierScope.CLUSTER,
        order=prims.MemOrder.RELAXED,
    )


def _fence_acquire_sync_restrict():
    prims = _primitives()
    prims.fence_sync_restrict(prims.MemOrder.ACQUIRE)


@cute.jit
def mbarrier_wait_acquire_cluster(mbar_ptr: cute.Pointer, phase: cutlass.Int32) -> None:
    """Wait at cluster scope on a barrier that a peer CTA's ``st.async`` completes.

    A relaxed cluster-scope wait followed by an acquire fence restricted to
    ``shared::cluster``: the acquire pattern of the PTX memory model without the
    L1 invalidation an ``.acquire.cluster`` wait would cost.
    """
    while not _try_wait_parity_relaxed_cluster(mbar_ptr, phase):
        pass
    _fence_acquire_sync_restrict()


def ceil_div(a: int, b: int) -> int:
    """Ceiling division."""
    return (a + b - 1) // b


def get_cutlass_dtype(dtype: str) -> cutlass.dtype:
    dtype_map = {
        "float16": cutlass.Float16,
        "bfloat16": cutlass.BFloat16,
        "float32": cutlass.Float32,
        "float8_e5m2": cutlass.Float8E5M2,
        "float8_e4m3fn": cutlass.Float8E4M3FN,
        "float8_e8m0fnu": cutlass.Float8E8M0FNU,
        "float4_e2m1fn": cutlass.Float4E2M1FN,
    }
    return dtype_map[dtype]


def torch_to_cutlass_dtype(dtype: torch.dtype) -> cutlass.dtype:
    """Return the corresponding cutlass dtype for the given torch.dtype."""
    dtype_map = {
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
        torch.float8_e5m2: cutlass.Float8E5M2,
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    }
    if dtype not in dtype_map:
        raise TypeError(f"{dtype} is not supported by cutlass")
    return dtype_map[dtype]


def _as_cute_dsl_workspace_i8(
    workspace_buffer: torch.Tensor,
    *,
    name: str = "workspace_buffer",
) -> torch.Tensor:
    if workspace_buffer.dtype not in (torch.int8, torch.uint8):
        raise ValueError(
            f"{name} must be a torch.int8 or torch.uint8 byte tensor, "
            f"got {workspace_buffer.dtype}"
        )
    if not workspace_buffer.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return workspace_buffer.view(-1).view(torch.int8)


def cutlass_to_torch_dtype(cutlass_dtype):
    """
    Return the corresponding torch.dtype per the given DSL type
    """
    torch_dtype = getattr(torch, cutlass_dtype.__name__.lower(), None)

    torch_type_map = {
        cutlass.TFloat32: torch.float32,
        cutlass.Float32: torch.float32,
        cutlass.Float16: torch.float16,
        cutlass.BFloat16: torch.bfloat16,
        cutlass.Float8E5M2: torch.float8_e5m2,
        cutlass.Float8E4M3FN: torch.float8_e4m3fn,
        cutlass.Float8E4M3B11FNUZ: torch.float8_e4m3fnuz,
        cutlass.Float4E2M1FN: torch.float4_e2m1fn_x2,  # FP4 packed (2 values per byte)
    }
    if torch_dtype is None:
        torch_dtype = torch_type_map.get(cutlass_dtype)

    if torch_dtype is None:
        raise TypeError(f"{cutlass_dtype} is not supported by torch")
    return torch_dtype


def torch_dtype_to_cutlass(dtype: torch.dtype):
    """Convert torch.dtype to corresponding cutlass dtype.

    :param dtype: PyTorch data type
    :type dtype: torch.dtype
    :return: Corresponding CUTLASS data type
    :rtype: cutlass.dtype
    :raises TypeError: If the dtype is not supported
    """
    torch_to_cutlass_map = {
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
        torch.float8_e5m2: cutlass.Float8E5M2,
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
    }
    if dtype not in torch_to_cutlass_map:
        raise TypeError(f"Unsupported torch dtype: {dtype}")
    return torch_to_cutlass_map[dtype]


@functools.cache
def get_num_sm(device: torch.device) -> int:
    # get the compute capability of the device, which would be cached
    return torch.cuda.get_device_properties(device).multi_processor_count


def _current_cuda_stream_impl():
    """Return the current Torch CUDA stream as a CUDA driver stream handle."""
    import cuda.bindings.driver as cuda

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def current_cuda_stream():  # noqa: F811
    """Lazy wrapper that applies torch._dynamo.disable on first call to avoid
    importing torch._dynamo at module load time (which fails in containers
    running as unmapped UIDs without /etc/passwd entries)."""
    global current_cuda_stream
    _ensure_user_env()
    current_cuda_stream = torch._dynamo.disable(_current_cuda_stream_impl)
    return current_cuda_stream()


def _ensure_user_env():
    """Ensure a USER env var exists so that torch._dynamo initialization
    (which calls getpass.getuser()) doesn't crash in containers running
    as UIDs without /etc/passwd entries."""
    import os

    if not any(os.environ.get(v) for v in ("LOGNAME", "USER", "LNAME", "USERNAME")):
        os.environ["USER"] = str(os.getuid())


def _resolve_cuda_device_index(
    device: Optional[Union[torch.device, int, str]],
) -> int:
    if isinstance(device, int) and not isinstance(device, bool):
        return device
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device) and device.index is not None:
        return device.index
    return torch.cuda.current_device() if torch.cuda.is_available() else 0


@functools.cache
def _get_hardware_info_for_device(device_idx: int) -> "cutlass.utils.HardwareInfo":
    if torch.cuda.is_available():
        with torch.cuda.device(device_idx):
            return cutlass.utils.HardwareInfo(device_id=device_idx)
    return cutlass.utils.HardwareInfo(device_id=device_idx)


def get_hardware_info(
    device: Optional[Union[torch.device, int, str]] = None,
) -> "cutlass.utils.HardwareInfo":
    """Get cached HardwareInfo for a CUDA device (defaults to current device).

    HardwareInfo queries CUDA device capabilities, which can be expensive.
    This function caches one instance per device index to avoid repeated queries.
    """
    return _get_hardware_info_for_device(_resolve_cuda_device_index(device))


@functools.cache
def _get_max_active_clusters_for_device(device_idx: int, cluster_size: int) -> int:
    try:
        # HardwareInfo reads attributes of device_id and loads its probe kernel
        # in the current context, so both must target the same device.
        if torch.cuda.is_available():
            with torch.cuda.device(device_idx):
                return get_hardware_info(device_idx).get_max_active_clusters(
                    cluster_size
                )
        return get_hardware_info(device_idx).get_max_active_clusters(cluster_size)
    except Exception as exc:
        # nvidia_cutlass_dsl's hardware probe (cuKernelGetFunction) can fail
        # in spawned subprocesses (e.g. vLLM EngineCore) when the CUDA driver
        # API context is not current at first use, even if the PyTorch CUDA
        # runtime is initialised. Fall back to the GPU's physical SM count
        # divided by cluster_size, which is a safe upper bound that never
        # over-requests (which could deadlock a resident grid).
        warnings.warn(
            f"cutlass.get_max_active_clusters failed "
            f"({type(exc).__name__}: {exc}); falling back to "
            f"sm_count // cluster_size. This can happen in spawned "
            f"subprocesses where the CUDA driver API context is not current.",
            RuntimeWarning,
            stacklevel=3,
        )
        return get_num_sm(torch.device("cuda", device_idx)) // max(cluster_size, 1)


def get_max_active_clusters(
    cluster_size: int,
    device: Optional[Union[torch.device, int, str]] = None,
) -> int:
    """Get max active clusters for a given cluster size and CUDA device (cached).

    Args:
        cluster_size: Product of cluster_shape_mn dimensions.
        device: CUDA device or device index. Defaults to the current CUDA device.

    Returns:
        Maximum number of active clusters supported by hardware on ``device``.
    """
    return _get_max_active_clusters_for_device(
        _resolve_cuda_device_index(device), cluster_size
    )


def get_budgeted_max_active_clusters(cluster_size: int, budget: Optional[int]) -> int:
    """:func:`get_max_active_clusters`, capped by an SM budget (None: no cap).

    Callers pass the budget they read once for the whole kernel lookup, so the
    cache key and the grid size cannot see two different budgets.
    """
    clusters = get_max_active_clusters(cluster_size)
    if budget is None:
        return clusters
    if budget < cluster_size:
        raise ValueError(
            f"SM budget {budget} is smaller than one {cluster_size}-CTA cluster"
        )
    return min(clusters, budget // cluster_size)


# WAR for CuTeDSL make_ptr implementation for flashinfer
class _Pointer(Pointer):
    """Runtime representation of a pointer that can inter-operate with
    various data structures, including numpy arrays and device memory.

    :param pointer: The pointer to the data
    :type pointer: int or pointer-like object
    :param dtype: Data type of the elements pointed to
    :type dtype: Type
    :param mem_space: Memory space where the pointer resides, defaults generic
    :type mem_space: _cute_ir.AddressSpace, optional
    :param assumed_align: Alignment of input pointer in bytes, defaults None
    :type assumed_align: int, optional

    :ivar _pointer: The underlying pointer
    :ivar _dtype: Data type of the elements
    :ivar _addr_space: Memory space of the pointer
    :ivar _assumed_align: Alignment of the pointer in bytes
    :ivar _desc: C-type descriptor for the pointer
    :ivar _c_pointer: C-compatible pointer representation
    """

    def __init__(
        self,
        pointer,
        dtype,
        mem_space: _cute_ir.AddressSpace = _cute_ir.AddressSpace.generic,
        assumed_align=None,
    ):
        self._pointer = pointer
        self._dtype = dtype
        self._addr_space = mem_space

        if assumed_align is None:
            self._assumed_align = dtype.width // 8
        else:
            self._assumed_align = assumed_align

        self._desc = None
        self._c_pointer = None
        assert int(self._pointer) % self._assumed_align == 0, (
            f"pointer must be {self._assumed_align} bytes aligned"
        )

    @property
    def address(self) -> int:
        """Device address for a TVM-FFI launch after alignment validation."""
        return self._pointer

    def size_in_bytes(self) -> int:
        return ctypes.sizeof(ctypes.c_void_p(int(self._pointer)))

    def __get_mlir_types__(self):
        return [self.mlir_type]

    def __c_pointers__(self):
        if self._c_pointer is None:
            self._desc = ctypes.c_void_p(int(self._pointer))
            self._c_pointer = ctypes.addressof(self._desc)
        return [self._c_pointer]

    def __new_from_mlir_values__(self, values):
        assert len(values) == 1
        return values[0]

    # Move mlir Type out of __init__ to decouple with mlir Context
    @property
    def mlir_type(self) -> ir.Type:
        return _cute_ir.PtrType.get(
            self._dtype.mlir_type, self._addr_space, self._assumed_align
        )

    @property
    def dtype(self) -> Type[Numeric]:
        return self._dtype

    @property
    def memspace(self):
        return self._addr_space

    def align(self, min_align: int, *, loc=None, ip=None) -> Pointer:
        raise NotImplementedError("align is not supported in runtime")

    def verify(self, expected_py_type):
        # if expected_py_type is Pointer:
        #     return True
        # elif isinstance(expected_py_type, ir.Value) and expected_py_type.ty is Pointer:
        #     return True
        if expected_py_type is Pointer or (
            isinstance(expected_py_type, ir.Value) and expected_py_type.ty is Pointer
        ):
            return True

        return False

    def __str__(self) -> str:
        return f"Ptr<0x{int(self._pointer):016x}@{self._addr_space}>"

    def __repr__(self):
        return self.__str__()


def make_ptr(
    dtype: Type[Numeric],
    value: Union[int, ctypes._Pointer],
    mem_space: AddressSpace = AddressSpace.generic,
    assumed_align=None,
) -> Pointer:
    """Create a pointer from a memory address

    :param dtype: Data type of the pointer elements
    :type dtype: Type[Numeric]
    :param value: Memory address as integer or ctypes pointer
    :type value: Union[int, ctypes._Pointer]
    :param mem_space: Memory address space, defaults to AddressSpace.generic
    :type mem_space: AddressSpace, optional
    :param assumed_align: Alignment in bytes, defaults to None
    :type assumed_align: int, optional
    :return: A pointer object
    :rtype: Pointer

    .. code-block:: python

        import numpy as np
        import ctypes

        from cutlass import Float32
        from cutlass.cute.runtime import make_ptr

        # Create a numpy array
        a = np.random.randn(16, 32).astype(np.float32)

        # Get pointer address as integer
        ptr_address = a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        # Create pointer from address
        y = make_ptr(cutlass.Float32, ptr_address)
    """
    # check if value is int or ctypes.POINTER
    if isinstance(value, int):
        address_value = value
    elif isinstance(value, ctypes._Pointer):
        # get address value
        address_value = ctypes.cast(value, ctypes.c_void_p).value
        assert address_value is not None, "Pointer address is None"
    else:
        raise TypeError(
            f"Expect int or ctypes.POINTER for value but got {type(value)=}"
        )

    return _Pointer(address_value, dtype, mem_space, assumed_align=assumed_align)


def convert_sf_to_mma_layout(
    sf: torch.Tensor,
    m: int,
    k: int,
    num_groups: int = 1,
    sf_vec_size: int = 16,
) -> torch.Tensor:
    """Convert scale factors from swizzled 2D layout to 6D MMA-compatible layout.

    This function converts scale factors produced by `fp4_quantize(..., is_sf_swizzled_layout=True)`
    to the 6D layout expected by CuteDSL grouped GEMM kernels.

    The swizzled scale factors from `fp4_quantize` have shape `(M, K/sf_vec_size)` but are
    stored in a swizzled pattern internally. This function reshapes them to the explicit
    6D MMA-compatible layout: `(32, 4, m_tiles, 4, k_tiles, num_groups)` with the
    physical storage order `(num_groups, m_tiles, k_tiles, 32, 4, 4)`.

    Layout mapping (from linear (m, k) position):
        - m_tile = m // 128
        - outer_m = m % 32
        - inner_m = (m % 128) // 32
        - k_tile = k // 4
        - inner_k = k % 4
        - 6D position: (outer_m, inner_m, m_tile, inner_k, k_tile, group)

    Args:
        sf: Scale factor tensor from `fp4_quantize(..., is_sf_swizzled_layout=True)`.
            Shape: `(M, K/sf_vec_size)` or `(num_groups * M, K/sf_vec_size)`.
        m: The M dimension (rows) of the original matrix before quantization.
        k: The K dimension (columns) of the original matrix before quantization.
        num_groups: Number of groups (e.g., experts). Default: 1.
        sf_vec_size: Scale factor vector size. Default: 16.

    Returns:
        Scale factors in 6D MMA layout: `(32, 4, m_tiles, 4, k_tiles, num_groups)`.
        This is a strided view (not contiguous) with physical storage order
        `(num_groups, m_tiles, k_tiles, 32, 4, 4)`.

    Example:
        >>> # Quantize weight tensor
        >>> w_q, w_sf = fp4_quantize(weight, global_scale=gs, is_sf_swizzled_layout=True)
        >>> # Convert scale factors to MMA layout
        >>> w_sf_mma = convert_sf_to_mma_layout(w_sf, m=weight.shape[0], k=weight.shape[1])

    Note:
        - The input `sf` must be produced with `is_sf_swizzled_layout=True`.
        - M and K dimensions must be multiples of 128 and 64 respectively for proper alignment.
        - For grouped tensors (e.g., expert weights), reshape to `(num_groups * M, K)`
          before quantization, then use this function with the appropriate `num_groups`.
        - The returned tensor is a strided view, NOT contiguous. This is intentional as
          the CuteDSL kernel expects the specific physical memory layout.
    """
    sf_k = ceil_div(k, sf_vec_size)
    m_tiles = ceil_div(m, 128)
    k_tiles = ceil_div(sf_k, 4)

    # Verify input shape
    expected_elements = num_groups * m_tiles * k_tiles * 32 * 4 * 4
    actual_elements = sf.numel()
    if actual_elements != expected_elements:
        raise ValueError(
            f"Scale factor tensor has {actual_elements} elements, "
            f"expected {expected_elements} for m={m}, k={k}, num_groups={num_groups}"
        )

    # Reshape from flat 2D to 6D physical storage order
    # Physical storage: (num_groups, m_tiles, k_tiles, 32, 4, 4)
    sf_6d = sf.view(num_groups, m_tiles, k_tiles, 32, 4, 4)

    # Permute to MMA logical order: (32, 4, m_tiles, 4, k_tiles, num_groups)
    # This creates a strided view (non-contiguous), which is what the kernel expects
    sf_6d = sf_6d.permute(3, 4, 1, 5, 2, 0)

    return sf_6d  # Return strided view, NOT contiguous


def convert_row_major_sf_to_mma_layout(
    sf: torch.Tensor,
    m: int,
    k: int,
    num_groups: int = 1,
    sf_vec_size: int = 32,
) -> torch.Tensor:
    """Convert row-major (unswizzled) block scales to the 6D MMA layout.

    Checkpoints store block scales row-major, one ``uint8`` (E8M0) per
    ``sf_vec_size`` elements along K, e.g. ``[num_groups, m, k // sf_vec_size]`` for
    stacked expert weights. This swizzles them (``block_scale_interleave``) and
    returns the same view as :func:`convert_sf_to_mma_layout`, so it matches
    ``mxfp8_quantize(..., is_sf_swizzled_layout=True)`` followed by that function.

    Args:
        sf: ``uint8`` (or ``float8_e8m0fnu``) scales of shape
            ``(num_groups, m, ceil(k / sf_vec_size))``, or ``(m, ceil(k / sf_vec_size))``
            when ``num_groups == 1``.
        m: Rows of the quantized matrix.
        k: Columns (the quantized dimension) of the matrix before block scaling.
        num_groups: Number of stacked matrices (e.g. experts).
        sf_vec_size: Elements per scale (32 for MXFP8).

    Returns:
        Scales in the 6D MMA layout ``(32, 4, m_tiles, 4, k_tiles, num_groups)``.
    """
    from ..quantization.fp4_quantization import block_scale_interleave

    sf_k = ceil_div(k, sf_vec_size)
    if sf.dtype != torch.uint8:
        sf = sf.view(torch.uint8)
    if tuple(sf.shape) not in ((num_groups, m, sf_k), (m, sf_k)):
        raise ValueError(
            f"Row-major scales must have shape ({num_groups}, {m}, {sf_k}), "
            f"got {tuple(sf.shape)}"
        )
    swizzled = block_scale_interleave(sf.reshape(num_groups, m, sf_k).contiguous())
    return convert_sf_to_mma_layout(swizzled, m, k, num_groups, sf_vec_size)


def convert_sf_from_mma_layout(
    sf_6d: torch.Tensor,
    m: int,
    k: int,
    num_groups: int = 1,
    sf_vec_size: int = 16,
) -> torch.Tensor:
    """Convert scale factors from 6D MMA layout back to 2D swizzled layout.

    This is the inverse of `convert_sf_to_mma_layout`.

    Args:
        sf_6d: Scale factors in 6D MMA layout: `(32, 4, m_tiles, 4, k_tiles, num_groups)`.
               Can be either a strided view or contiguous.
        m: The M dimension (rows) of the original matrix.
        k: The K dimension (columns) of the original matrix.
        num_groups: Number of groups. Default: 1.
        sf_vec_size: Scale factor vector size. Default: 16.

    Returns:
        Scale factors in 2D swizzled layout: `(num_groups * M_padded, K_padded/sf_vec_size)`.
    """
    sf_k = ceil_div(k, sf_vec_size)
    m_tiles = ceil_div(m, 128)
    k_tiles = ceil_div(sf_k, 4)

    # Permute from MMA logical order back to storage order
    # From: (32, 4, m_tiles, 4, k_tiles, num_groups)
    # To: (num_groups, m_tiles, k_tiles, 32, 4, 4)
    sf_storage = sf_6d.permute(5, 2, 4, 0, 1, 3).contiguous()

    # Reshape to 2D
    padded_m = m_tiles * 128
    padded_sf_k = k_tiles * 4
    sf_2d = sf_storage.reshape(num_groups * padded_m, padded_sf_k)

    return sf_2d


def get_mma_sf_shape(
    m: int,
    k: int,
    num_groups: int = 1,
    sf_vec_size: int = 16,
) -> Tuple[int, int, int, int, int, int]:
    """Get the 6D MMA-compatible scale factor shape.

    Args:
        m: The M dimension (rows) of the matrix.
        k: The K dimension (columns) of the matrix.
        num_groups: Number of groups. Default: 1.
        sf_vec_size: Scale factor vector size. Default: 16.

    Returns:
        Shape tuple: (32, 4, m_tiles, 4, k_tiles, num_groups)
    """
    sf_k = ceil_div(k, sf_vec_size)
    m_tiles = ceil_div(m, 128)
    k_tiles = ceil_div(sf_k, 4)
    return (32, 4, m_tiles, 4, k_tiles, num_groups)


@dsl_user_op
def sm120_make_smem_layout_sfa(
    tiled_mma: cute.TiledMma,
    tile_shape_mnk: cute.Tile,
    sf_vec_size: int,
    num_stages: int,
    *,
    loc=None,
    ip=None,
) -> cute.Layout:
    """Make shared memory layout for scale factors A on SM120.

    Constructs the SMEM layout for SFA based on BlockScaledBasicChunk,
    MMA tiler shape, scale factor vector size, and number of pipeline stages.

    Args:
        tiled_mma: The tiled MMA operation.
        tile_shape_mnk: The tile shape (M, N, K).
        sf_vec_size: Scale factor vector size (16 or 32).
        num_stages: Number of pipeline stages.

    Returns:
        Staged shared memory layout for SFA.
    """
    assert sf_vec_size == 16 or sf_vec_size == 32, "sf_vec_size must be 16 or 32"

    blk_mn = 128
    blk_sf = 4
    blk_elems = blk_mn * blk_sf
    mma_nsf = tiled_mma.shape_mnk[2] // sf_vec_size

    mn_basic_block_shape = (32, 4)
    mn_basic_block_stride = (16, 4)
    k_basic_block_shape = (sf_vec_size, mma_nsf)
    k_basic_block_stride = (0, 1)

    # Sub-64-row M tiles appear only in the b12x dense GEMM path, whose SF
    # fragment layouts handle them.
    assert tile_shape_mnk[0] % (blk_mn // 8) == 0, (
        "tile_shape_mnk[0] must be divisible by 16"
    )

    # Scale-factor tiles are quantized in 128-row blocks, so narrower MMA
    # tiles still allocate one full SF block and consume only the live subset.
    sfa_tile_m = max(blk_mn, ceil_div(tile_shape_mnk[0], blk_mn) * blk_mn)

    sSFA_shapeM = (mn_basic_block_shape, sfa_tile_m // blk_mn)
    sSF_strideM = (mn_basic_block_stride, blk_elems)

    assert tile_shape_mnk[2] % (blk_sf * mma_nsf) == 0, (
        "tile_shape_mnk[2] must be divisible by blk_sf * mma_nsf"
    )
    assert tile_shape_mnk[2] % (sf_vec_size * blk_sf) == 0, (
        "tile_shape_mnk[2] must be divisible by sf_vec_size * blk_sf"
    )
    assert blk_sf % mma_nsf == 0, "blk_sf must be divisible by mma_nsf"

    sSFA_shapeK = (
        k_basic_block_shape,
        blk_sf // mma_nsf,
        tile_shape_mnk[2] // sf_vec_size // blk_sf,
    )
    sSF_strideK = (
        k_basic_block_stride,
        mma_nsf,
        sfa_tile_m // blk_mn * blk_elems,
    )

    sSFA_shape = (sSFA_shapeM, sSFA_shapeK)
    sSFA_stride = (sSF_strideM, sSF_strideK)

    smem_layout = cute.make_layout(sSFA_shape, stride=sSFA_stride)

    sfa_smem_layout_staged = cute.append(
        smem_layout,
        cute.make_layout(
            num_stages, stride=cute.cosize(cute.filter_zeros(smem_layout))
        ),
    )

    return sfa_smem_layout_staged


@dsl_user_op
def sm120_make_smem_layout_sfb(
    tiled_mma: cute.TiledMma,
    tile_shape_mnk: cute.Tile,
    sf_vec_size: int,
    num_stages: int,
    *,
    loc=None,
    ip=None,
) -> cute.Layout:
    """Make shared memory layout for scale factors B on SM120.

    Constructs the SMEM layout for SFB based on BlockScaledBasicChunk,
    MMA tiler shape, scale factor vector size, and number of pipeline stages.

    Args:
        tiled_mma: The tiled MMA operation.
        tile_shape_mnk: The tile shape (M, N, K).
        sf_vec_size: Scale factor vector size (16 or 32).
        num_stages: Number of pipeline stages.

    Returns:
        Staged shared memory layout for SFB.
    """
    blk_mn = 128
    blk_sf = 4
    blk_elems = blk_mn * blk_sf

    assert sf_vec_size == 16 or sf_vec_size == 32, "sf_vec_size must be 16 or 32"

    assert tile_shape_mnk[1] % (blk_mn // 8) == 0, (
        "tile_shape_mnk[1] must be divisible by 16"
    )

    assert tile_shape_mnk[2] % sf_vec_size == 0, (
        "tile_shape_mnk[2] must be divisible by sf_vec_size"
    )

    mma_nsf = tiled_mma.shape_mnk[2] // sf_vec_size

    mn_basic_block_shape = (32, 4)
    mn_basic_block_stride = (16, 4)
    k_basic_block_shape = (sf_vec_size, mma_nsf)
    k_basic_block_stride = (0, 1)

    # Scale-factor tiles are quantized in 128-column blocks, so narrower MMA
    # tiles still allocate one full SF block and consume only the live subset.
    sfb_tile_n = max(blk_mn, ceil_div(tile_shape_mnk[1], blk_mn) * blk_mn)

    sSFB_shapeN = (mn_basic_block_shape, sfb_tile_n // blk_mn)
    sSF_strideN = (mn_basic_block_stride, blk_elems)

    assert tile_shape_mnk[2] % (blk_sf * mma_nsf) == 0, (
        "tile_shape_mnk[2] must be divisible by blk_sf * mma_nsf"
    )
    assert tile_shape_mnk[2] % (sf_vec_size * blk_sf) == 0, (
        "tile_shape_mnk[2] must be divisible by sf_vec_size * blk_sf"
    )
    assert blk_sf % mma_nsf == 0, "blk_sf must be divisible by mma_nsf"

    sSFB_shapeK = (
        k_basic_block_shape,
        blk_sf // mma_nsf,
        tile_shape_mnk[2] // sf_vec_size // blk_sf,
    )
    sSF_strideK = (
        k_basic_block_stride,
        mma_nsf,
        sfb_tile_n // blk_mn * blk_elems,
    )

    sSFB_shape = (sSFB_shapeN, sSFB_shapeK)
    sSFB_stride = (sSF_strideN, sSF_strideK)

    smem_layout = cute.make_layout(sSFB_shape, stride=sSFB_stride)

    sfb_smem_layout_staged = cute.append(
        smem_layout,
        cute.make_layout(
            num_stages, stride=cute.cosize(cute.filter_zeros(smem_layout))
        ),
    )

    return sfb_smem_layout_staged


@dsl_user_op
def barrier_unaligned(*, barrier_id, number_of_threads, loc=None, ip=None):
    """Emit ``barrier.cta.sync`` without ``.aligned``.

    Use this when warps participating in the same named barrier reach it from
    distinct call sites (e.g., an MMA warp and epilogue warps synchronizing
    before reading a TMEM pointer). ``cute.arch.barrier`` always emits the
    ``.aligned`` form, which violates PTX's same-instruction requirement and
    triggers ``compute-sanitizer --tool synccheck`` divergent-thread errors.
    """
    nvvm.barrier_cta_sync(
        Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(number_of_threads).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )
