"""
Copyright (c) 2026 by FlashInfer team.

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

import logging
import os
from typing import Optional

import torch

from ..utils import get_device_index

logger = logging.getLogger(__name__)


def _blockscaled_gemm_cache_key_files() -> tuple:
    """Source files whose content invalidates the on-disk mm_fp4 kernels."""
    from .kernels import (
        dense_blockscaled_gemm_sm100,
        dense_blockscaled_gemm_sm100_common,
        dense_blockscaled_gemm_sm100_splitk,
        dense_blockscaled_gemm_sm103,
        epilogue_utils,
    )

    # By path: importing the SM107 kernel needs a CuTe DSL with Rubin support.
    sm107 = os.path.join(
        os.path.dirname(dense_blockscaled_gemm_sm100.__file__),
        "dense_blockscaled_gemm_sm107.py",
    )
    return (
        __file__,
        dense_blockscaled_gemm_sm100.__file__,
        dense_blockscaled_gemm_sm100_common.__file__,
        dense_blockscaled_gemm_sm100_splitk.__file__,
        dense_blockscaled_gemm_sm103.__file__,
        sm107,
        epilogue_utils.__file__,
    )


def _blockscaled_mxfp8_gemm_cache_key_files() -> tuple:
    """Source files whose content invalidates the on-disk mm_mxfp8 kernels."""
    from . import gemm_base, gemm_mm_mxfp8_precompile

    return (
        *_blockscaled_gemm_cache_key_files(),
        gemm_mm_mxfp8_precompile.__file__,
        gemm_base.__file__,
    )


def _block_scaled_kernel_cache_key(device_index, cache_key, budget):
    """In-memory kernel cache key; carries the SM budget, which sets the grid size."""
    if budget is None:
        return (device_index, cache_key)
    return (device_index, cache_key, budget)


def _compile_block_scaled_gemm(
    cache,
    cache_key,
    make_gemm_kernel,
    ab_cutlass_dtype,
    sf_dtype,
    c_cutlass_dtype,
    ab_assumed_align,
    cluster_shape_mn,
    swap_ab,
    sf_m,
    sf_n,
    sf_k,
    batch_size,
    cluster_shape_k=1,
    cache_module_name=None,
    device_index=None,
    per_token_alpha=None,
    disk_kernel_name_fn=None,
    cache_key_files_fn=None,
    dynamic_max_active_clusters=False,
):
    """Compile a block-scaled GEMM kernel via CuTe DSL and cache it.

    ``make_gemm_kernel`` is a zero-arg callable that returns a kernel instance
    (Sm100 or Sm103).  It is only invoked on a cache miss.

    TVM-FFI compilation pattern:
      - A, B, C, alpha: make_fake_compact_tensor -> torch tensors
        passed directly at runtime via TVM-FFI C-level dlpack
      - SF tensors: make_ptr (complex 6D BlockScaledBasicChunk
        layout can't be expressed as torch tensor) -> data_ptr() at runtime
      - Stream: make_fake_stream -> automatic env stream at runtime

    For FP4 runners, ``ab_cutlass_dtype`` is ``Uint8`` because FP4 data is
    stored as uint8 in torch (2 FP4 values per byte); the kernel wrapper
    recasts from Uint8 to Float4E2M1FN internally.

    With ``dynamic_max_active_clusters`` the compiled kernel takes the returned
    ``max_active_clusters`` as its last launch argument, and its disk name does
    not depend on the GPU, so jit-cache providers can ship it.
    """
    if device_index is None:
        device_index = torch.cuda.current_device()
    from ..utils import get_sm_budget

    budget = get_sm_budget()
    mem_key = _block_scaled_kernel_cache_key(device_index, cache_key, budget)
    if mem_key in cache:
        return cache[mem_key]

    from flashinfer.cute_dsl.utils import get_budgeted_max_active_clusters

    gemm = make_gemm_kernel()

    launch_cluster_size = cluster_shape_mn[0] * cluster_shape_mn[1] * cluster_shape_k
    max_active_clusters = get_budgeted_max_active_clusters(launch_cluster_size, budget)

    compile_kernel = _make_blockscaled_gemm_compile_fn(
        gemm,
        ab_cutlass_dtype=ab_cutlass_dtype,
        sf_dtype=sf_dtype,
        c_cutlass_dtype=c_cutlass_dtype,
        ab_assumed_align=ab_assumed_align,
        swap_ab=swap_ab,
        sf_m=sf_m,
        sf_n=sf_n,
        sf_k=sf_k,
        batch_size=batch_size,
        max_active_clusters=max_active_clusters,
        per_token_alpha=per_token_alpha,
        dynamic_max_active_clusters=dynamic_max_active_clusters,
    )

    if cache_module_name is None:
        compiled_gemm = compile_kernel()
    else:
        from ..jit.cute_dsl_core import build_and_load_cute_dsl_kernel

        if disk_kernel_name_fn is None:
            disk_kernel_name_fn = _blockscaled_kernel_disk_name
        if cache_key_files_fn is None:
            cache_key_files_fn = _blockscaled_gemm_cache_key_files
        compiled_gemm = build_and_load_cute_dsl_kernel(
            cache_module_name,
            disk_kernel_name_fn(
                cache_key,
                batch_size,
                None if dynamic_max_active_clusters else max_active_clusters,
            ),
            compile_kernel,
            extra_key_files=cache_key_files_fn(),
        )

    result = (compiled_gemm, max_active_clusters)
    cache[mem_key] = result
    return result


def _blockscaled_kernel_disk_name(cache_key, batch_size, max_active_clusters):
    """On-disk kernel name encoding every mm_fp4 codegen parameter.

    ``max_active_clusters`` None means the kernel takes it at launch.
    Must be symbol-safe as produced (see tests/jit/test_cute_dsl_cache.py):
    JitSpecCuteDsl sanitizes names, and two names differing only in
    sanitized-away characters would collide on one artifact.
    """
    (
        sf_vec_size,
        mma_tiler_mn,
        cluster_shape_mn,
        swap_ab,
        use_prefetch,
        kernel_type,
        use_tma_store,
        enable_pdl,
        out_dtype,
        per_token_alpha,
        l2_policy,
    ) = cache_key
    # On SM107 the use_tma_store slot is repurposed to carry the Rubin kernel
    # shape (inst_m, inst_n, inst_k, tiler_k, prefetch_dist), so render it as a
    # symbol-safe joined string; a bare int() would raise on the tuple.
    if use_tma_store is None:
        tma = "x"
    elif isinstance(use_tma_store, tuple):
        # prefetch_dist is enumerated as (0, 2, None) - None means "auto" and
        # compiles differently from 0, so render it as its own symbol rather
        # than letting int(None) raise.
        tma = "s" + "s".join("x" if v is None else str(int(v)) for v in use_tma_store)
    else:
        tma = int(use_tma_store)
    dtype = str(out_dtype).removeprefix("torch.")
    alpha = "x" if per_token_alpha is None else per_token_alpha
    l2 = "x" if l2_policy is None else l2_policy
    return (
        f"sf{sf_vec_size}_t{mma_tiler_mn[0]}x{mma_tiler_mn[1]}"
        f"_c{cluster_shape_mn[0]}x{cluster_shape_mn[1]}"
        f"_swap{int(swap_ab)}_pf{int(use_prefetch)}_{kernel_type}"
        f"_tma{tma}_pdl{int(enable_pdl)}_{dtype}"
        f"_pta{alpha}_l2{l2}"
        f"_b{batch_size}_mac{'dyn' if max_active_clusters is None else max_active_clusters}"
    )


def _mm_mxfp8_use_clc_scheduler(
    mma_tiler_mn,
    cluster_shape_mn,
    kernel_m,
    kernel_n,
    split_k_slices,
    max_active_clusters,
):
    """Use CLC from ten cluster waves, where uncontended GEMM starts to benefit.
    Its per-tile grid must fit CUDA's grid.y limit. Split-K uses its own kernel.
    Never under an SM budget: CLC launches one cluster per tile, so only the
    static scheduler's grid can be capped to the budget.
    """
    from ..utils import get_sm_budget

    if split_k_slices > 1 or get_sm_budget() is not None:
        return False
    cta_tile_m = mma_tiler_mn[0] // (2 if mma_tiler_mn[0] == 256 else 1)
    cluster_m, cluster_n = cluster_shape_mn
    ctas_m = (kernel_m + cta_tile_m - 1) // cta_tile_m
    ctas_n = (kernel_n + mma_tiler_mn[1] - 1) // mma_tiler_mn[1]
    clusters_m = (ctas_m + cluster_m - 1) // cluster_m
    clusters_n = (ctas_n + cluster_n - 1) // cluster_n
    if clusters_n * cluster_n > 65535:
        return False
    return clusters_m * clusters_n >= 10 * max_active_clusters


def _mm_mxfp8_cache_key(
    sf_vec_size,
    mma_tiler_mn,
    cluster_shape_mn,
    swap_ab,
    use_prefetch,
    enable_pdl,
    out_dtype,
    split_k_slices,
    use_clc_scheduler,
):
    """In-memory and on-disk specialization key for SM100 mm_mxfp8."""
    return (
        sf_vec_size,
        mma_tiler_mn,
        cluster_shape_mn,
        swap_ab,
        use_prefetch,
        enable_pdl,
        out_dtype,
        split_k_slices,
        use_clc_scheduler,
    )


def _mxfp8_blockscaled_kernel_disk_name(cache_key, batch_size, max_active_clusters):
    """On-disk kernel name encoding every SM100 mm_mxfp8 codegen parameter.

    ``max_active_clusters`` None means the kernel takes it at launch.
    """
    (
        sf_vec_size,
        mma_tiler_mn,
        cluster_shape_mn,
        swap_ab,
        use_prefetch,
        enable_pdl,
        out_dtype,
        split_k_slices,
        use_clc_scheduler,
    ) = cache_key
    dtype = str(out_dtype).removeprefix("torch.")
    return (
        f"sf{sf_vec_size}_t{mma_tiler_mn[0]}x{mma_tiler_mn[1]}"
        f"_c{cluster_shape_mn[0]}x{cluster_shape_mn[1]}"
        f"_swap{int(swap_ab)}_pf{int(use_prefetch)}"
        f"_pdl{int(enable_pdl)}_{dtype}_splitk{split_k_slices}"
        f"_clc{int(use_clc_scheduler)}"
        f"_b{batch_size}_mac{'dyn' if max_active_clusters is None else max_active_clusters}"
    )


def _mm_mxfp8_sm107_cache_key(
    mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m, out_dtype
):
    """In-memory and on-disk specialization key for SM107 mm_mxfp8."""
    return (mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m, out_dtype)


def _mxfp8_sm107_kernel_disk_name(cache_key, batch_size, max_active_clusters):
    """On-disk kernel name encoding every SM107 mm_mxfp8 codegen parameter.

    The SM107 kernel's MMA inst/tiler K are module constants, so they are
    covered by the source fingerprint rather than the name.
    """
    mma_tiler_mn, cluster_shape_mn, swap_ab, mma_inst_shape_m, out_dtype = cache_key
    dtype = str(out_dtype).removeprefix("torch.")
    return (
        f"t{mma_tiler_mn[0]}x{mma_tiler_mn[1]}"
        f"_c{cluster_shape_mn[0]}x{cluster_shape_mn[1]}"
        f"_swap{int(swap_ab)}_im{mma_inst_shape_m}_{dtype}"
        f"_b{batch_size}_mac{max_active_clusters}"
    )


def _blockscaled_mxfp8_sm107_cache_key_files() -> tuple:
    """Source files whose content invalidates the on-disk SM107 mm_mxfp8 kernels."""
    from ..quantization import quantization_cute_dsl_utils
    from . import gemm_base
    from .kernels import (
        dense_blockscaled_gemm_sm100,
        dense_blockscaled_gemm_sm100_common,
        dense_blockscaled_gemm_sm107,
        epilogue_utils,
        utils as kernel_utils,
    )

    # Include the SM100 base, epilogue helpers, and SM107 MMA K constants.
    # epilogue_utils traced-imports the UE8M0 device helpers from
    # quantization_cute_dsl_utils for the MXFP8-output epilogue, so that
    # module must invalidate the cache too.
    return (
        __file__,
        dense_blockscaled_gemm_sm107.__file__,
        dense_blockscaled_gemm_sm100.__file__,
        dense_blockscaled_gemm_sm100_common.__file__,
        epilogue_utils.__file__,
        kernel_utils.__file__,
        gemm_base.__file__,
        quantization_cute_dsl_utils.__file__,
    )


def _mm_mxfp8_sm120_cache_key(
    sf_vec_size,
    mma_tiler_mn,
    cluster_shape_mn,
    swap_ab,
    use_prefetch,
    kernel_type,
    use_tma_store,
    enable_pdl,
    out_dtype,
    raster_along_m,
):
    """In-memory and on-disk specialization key for SM120 (b12x) mm_mxfp8."""
    return (
        sf_vec_size,
        mma_tiler_mn,
        cluster_shape_mn,
        swap_ab,
        use_prefetch,
        kernel_type,
        use_tma_store,
        enable_pdl,
        out_dtype,
        raster_along_m,
    )


def _mxfp8_sm120_kernel_disk_name(cache_key, batch_size, max_active_clusters):
    """On-disk kernel name encoding every SM120 mm_mxfp8 codegen parameter."""
    (
        sf_vec_size,
        mma_tiler_mn,
        cluster_shape_mn,
        swap_ab,
        use_prefetch,
        kernel_type,
        use_tma_store,
        enable_pdl,
        out_dtype,
        raster_along_m,
    ) = cache_key
    tma = "x" if use_tma_store is None else int(use_tma_store)
    dtype = str(out_dtype).removeprefix("torch.")
    return (
        f"sf{sf_vec_size}_t{mma_tiler_mn[0]}x{mma_tiler_mn[1]}"
        f"_c{cluster_shape_mn[0]}x{cluster_shape_mn[1]}"
        f"_swap{int(swap_ab)}_pf{int(use_prefetch)}_{kernel_type}"
        f"_tma{tma}_pdl{int(enable_pdl)}_{dtype}"
        f"_rm{int(raster_along_m)}"
        f"_b{batch_size}_mac{max_active_clusters}"
    )


def _blockscaled_mxfp8_sm120_cache_key_files() -> tuple:
    """Source files whose content invalidates the on-disk SM120 mm_mxfp8 kernels."""
    from ..cute_dsl import utils as cute_dsl_utils
    from . import gemm_mm_mxfp8_cute_dsl
    from .kernels import dense_blockscaled_gemm_sm120_b12x

    # cute_dsl.utils builds the kernel's scale-factor shared-memory layouts.
    return (
        __file__,
        dense_blockscaled_gemm_sm120_b12x.__file__,
        cute_dsl_utils.__file__,
        gemm_mm_mxfp8_cute_dsl.__file__,
    )


def _blockscaled_fp4_sm120_cache_key_files() -> tuple:
    """Source files whose content invalidates the on-disk SM120 b12x mm_fp4 kernels."""
    from ..cute_dsl import utils as cute_dsl_utils
    from .kernels import dense_blockscaled_gemm_sm120_b12x

    # cute_dsl.utils builds the kernel's scale-factor shared-memory layouts.
    return (
        __file__,
        dense_blockscaled_gemm_sm120_b12x.__file__,
        cute_dsl_utils.__file__,
    )


def _make_blockscaled_gemm_compile_fn(
    gemm,
    ab_cutlass_dtype,
    sf_dtype,
    c_cutlass_dtype,
    ab_assumed_align,
    swap_ab,
    sf_m,
    sf_n,
    sf_k,
    batch_size,
    max_active_clusters,
    per_token_alpha=None,
    dynamic_max_active_clusters=False,
):
    """Build a zero-arg closure that runs ``cute.compile`` for gemm."""
    import cutlass
    import cutlass.cute as cute

    from cutlass.cute.runtime import make_ptr

    from .kernels.dense_blockscaled_gemm_sm103 import (
        Sm103BlockScaledPersistentDenseGemmKernel,
    )

    c_assumed_align = (
        32
        if isinstance(gemm, Sm103BlockScaledPersistentDenseGemmKernel)
        and not gemm.use_tma_store
        and not swap_ab
        else 16
    )

    # The kernels type max_active_clusters as Constexpr (public classes, other
    # callers). Only the top-level annotation decides what becomes a launch
    # argument, so this wrapper makes it one without changing the kernels.
    @cute.jit
    def dynamic_occupancy_wrapper(
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        sf_m: cutlass.Int64,
        sf_n: cutlass.Int64,
        sf_k: cutlass.Int64,
        l: cutlass.Constexpr,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        alpha_tensor: cute.Tensor,
        max_active_clusters: cutlass.Int32,
        current_stream,
        swap_ab: cutlass.Constexpr,
    ):
        gemm.wrapper(
            mA,
            mB,
            mC,
            sf_m,
            sf_n,
            sf_k,
            l,
            a_sf_ptr,
            b_sf_ptr,
            alpha_tensor,
            max_active_clusters,
            current_stream,
            swap_ab,
        )

    def compile_kernel():
        sym_m = cute.sym_int()
        sym_k = cute.sym_int()
        sym_n = cute.sym_int()

        a_fake = cute.runtime.make_fake_compact_tensor(
            ab_cutlass_dtype,
            (sym_m, sym_k),
            stride_order=(1, 0),
            assumed_align=ab_assumed_align,
        )
        b_fake = cute.runtime.make_fake_compact_tensor(
            ab_cutlass_dtype,
            (sym_n, sym_k),
            stride_order=(1, 0),
            assumed_align=ab_assumed_align,
        )
        if swap_ab:
            c_fake = cute.runtime.make_fake_compact_tensor(
                c_cutlass_dtype,
                (sym_n, sym_m),
                stride_order=(0, 1),
                assumed_align=c_assumed_align,
            )
        else:
            c_fake = cute.runtime.make_fake_compact_tensor(
                c_cutlass_dtype,
                (sym_m, sym_n),
                stride_order=(1, 0),
                assumed_align=c_assumed_align,
            )

        a_sf_ptr = make_ptr(sf_dtype, 16, cute.AddressSpace.gmem, 16)
        b_sf_ptr = make_ptr(sf_dtype, 16, cute.AddressSpace.gmem, 16)
        # Binding alpha to the symbolic extent the tokens live on keeps one
        # compiled kernel across all token counts.
        alpha_extent = {None: 1, "m": sym_m, "n": sym_n}[per_token_alpha]
        alpha_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (alpha_extent,), assumed_align=4
        )

        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

        return cute.compile(
            dynamic_occupancy_wrapper if dynamic_max_active_clusters else gemm.wrapper,
            a_fake,
            b_fake,
            c_fake,
            sf_m,
            sf_n,
            sf_k,
            batch_size,
            a_sf_ptr,
            b_sf_ptr,
            alpha_fake,
            cutlass.Int32(max_active_clusters)
            if dynamic_max_active_clusters
            else max_active_clusters,
            stream_fake,
            swap_ab,
            options="--opt-level 2 --enable-tvm-ffi",
        )

    return compile_kernel


_CUTE_DSL_ALPHA_ONE_CACHE: dict = {}


def _prepare_alpha_for_launch(
    alpha_tensor: Optional[torch.Tensor], device: torch.device
) -> torch.Tensor:
    """Prepare alpha as a 1-dim float32 device tensor with shape [1].

    When *alpha_tensor* is ``None``, returns a cached 1.0 on *device*. The
    first such call outside CUDA graph capture creates it, and the 1.0 is
    filled before the tensor is cached. During capture with the cache
    still empty, it returns a new 1.0 that is not cached. Call it on the
    stream the kernel launches on: the capture check reads the current stream.
    The first call outside capture synchronizes its private stream, which
    CUDA does not allow while another thread is capturing in global mode, so
    make that call before such a capture starts. On a device that is not
    CUDA, the first call creates and caches the 1.0 directly. The cached
    1.0 is shared by every caller on that device, so never write to it.

    A given *alpha_tensor* is converted to float32 on *device* (no copy when
    it already is a float32 tensor on *device*) and reshaped to [1]. During
    capture, pass it already on *device*: a copy from host memory is not
    allowed there.
    """
    if alpha_tensor is None:
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        cached = _CUTE_DSL_ALPHA_ONE_CACHE.get(device)
        if cached is None and device.type != "cuda":
            # No capture or stream on other devices: create a 1.0 and cache
            # it; setdefault returns the one cached first.
            fresh = torch.ones(1, dtype=torch.float32, device=device)
            return _CUTE_DSL_ALPHA_ONE_CACHE.setdefault(device, fresh)
        if cached is None:
            # During CUDA graph capture, do not create the cached 1.0. The
            # private-stream fill and synchronize below are not allowed there,
            # and a fill captured instead would run only when that graph
            # replays. Each capture records its own fill instead.
            with torch.cuda.device(device):
                capturing = torch.cuda.is_current_stream_capturing()
            if capturing:
                return torch.ones(1, dtype=torch.float32, device=device)
            # Fill on a private stream and synchronize only that stream; the
            # caller's stream is not synchronized. The fill completes before
            # the tensor is cached, so a later caller that takes it from the
            # cache sees 1.0.
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                fresh = torch.ones(1, dtype=torch.float32, device=device)
            stream.synchronize()
            cached = _CUTE_DSL_ALPHA_ONE_CACHE.setdefault(device, fresh)
        return cached
    alpha_tensor = alpha_tensor.to(device=device, dtype=torch.float32)
    if alpha_tensor.dim() == 0:
        return alpha_tensor.unsqueeze(0)
    return alpha_tensor.reshape(1)


# kernel_type of the low-M cluster split-K tactics of mm_fp4(backend="cute-dsl");
# their use_tma_store slot carries the K-slice count (2 or 4).
_SM100_SPLITK_KERNEL_TYPE = "sm100sk"


def make_mm_fp4_kernel(cache_key):
    """The kernel for an mm_fp4 cache key: SM100 persistent or cluster split-K,
    or the SM103 / SM107 persistent kernel the runner adds on SM107.

    Shared by the runner, the precompile workers and the jit-cache export, so
    one name always maps to one kernel.
    """
    (
        sf_vec_size,
        mma_tiler_mn,
        cluster_shape_mn,
        _swap_ab,
        use_prefetch,
        kernel_type,
        use_tma_store,
        enable_pdl,
        _out_dtype,
        per_token_alpha,
        l2_policy,
    ) = cache_key
    if kernel_type == "sm107":
        from .kernels.dense_blockscaled_gemm_sm107 import (
            Sm107BlockScaledPersistentDenseGemmKernel,
        )

        # The use_tma_store slot carries (inst_m, inst_n, inst_k, tiler_k,
        # prefetch_dist).
        inst_m, inst_n, inst_k, tiler_k, prefetch_dist = use_tma_store
        return Sm107BlockScaledPersistentDenseGemmKernel(
            sf_vec_size,
            (inst_m, inst_n, inst_k),
            (*mma_tiler_mn, tiler_k),
            cluster_shape_mn,
            prefetch_dist=prefetch_dist,
        )
    if kernel_type == "sm103":
        from .kernels.dense_blockscaled_gemm_sm103 import (
            Sm103BlockScaledPersistentDenseGemmKernel,
        )

        return Sm103BlockScaledPersistentDenseGemmKernel(
            sf_vec_size, mma_tiler_mn, cluster_shape_mn, use_tma_store, enable_pdl
        )

    from .kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )
    from .kernels.dense_blockscaled_gemm_sm100_splitk import (
        Sm100BlockScaledSplitKGemmKernel,
    )

    if kernel_type == _SM100_SPLITK_KERNEL_TYPE:
        return Sm100BlockScaledSplitKGemmKernel(
            sf_vec_size, mma_tiler_mn, int(use_tma_store), enable_pdl, per_token_alpha
        )
    if kernel_type != "sm100":
        raise ValueError(f"not an mm_fp4 kernel type: {kernel_type}")
    # The use_tma_store slot of an "sm100" tactic carries the MMA K
    # instructions per stage (None -> 4, 8 -> K tile 512).
    return Sm100BlockScaledPersistentDenseGemmKernel(
        sf_vec_size,
        mma_tiler_mn,
        cluster_shape_mn,
        use_prefetch,
        enable_pdl,
        per_token_alpha,
        mma_inst_tile_k=use_tma_store or 4,
        a_l2_evict_first=l2_policy == "a_ef",
        b_l2_evict_first=l2_policy == "b_ef",
        a_l2_evict_last=l2_policy == "ab_el",
        b_l2_evict_last=l2_policy == "ab_el",
    )


def make_mm_fp4_compile_fn(cache_key):
    """``cute.compile`` closure for one mm_fp4 specialization.

    M/N/K, the scale-factor extents and the occupancy are launch arguments, so
    no GPU is needed and the result serves every shape and SKU.
    """
    import cutlass

    from ..cute_dsl.utils import torch_to_cutlass_dtype

    sf_vec_size, _, _, swap_ab = cache_key[:4]
    out_dtype, per_token_alpha = cache_key[8:10]
    return _make_blockscaled_gemm_compile_fn(
        make_mm_fp4_kernel(cache_key),
        ab_cutlass_dtype=cutlass.Uint8,
        sf_dtype=cutlass.Float8E4M3FN if sf_vec_size == 16 else cutlass.Float8E8M0FNU,
        c_cutlass_dtype=torch_to_cutlass_dtype(out_dtype),
        ab_assumed_align=32,
        swap_ab=swap_ab,
        sf_m=1,
        sf_n=1,
        sf_k=1,
        batch_size=1,
        max_active_clusters=1,
        per_token_alpha=per_token_alpha,
        dynamic_max_active_clusters=True,
    )


def _mm_fp4_precompile_worker(payload):
    """Compile one mm_fp4 tactic in a spawned subprocess and persist it to
    the on-disk CuTe-DSL kernel cache.

    Returns ``(kernel_name, None, builds)`` on success or
    ``(kernel_name, error, builds)``; the parent logs failures, lets
    ``forward`` compile those tactics in-process on demand, and passes
    ``builds`` to its build listeners.
    """
    kernel_name = payload["kernel_name"]
    builds: list = []
    try:
        # Set the current GPU in this subprocess
        torch.cuda.set_device(payload["device_index"])

        from ..jit.core import _set_build_listener
        from ..jit.cute_dsl_core import JitSpecCuteDsl, _hash_source_files

        _set_build_listener(builds.append)
        spec = JitSpecCuteDsl(
            "mm_fp4",
            kernel_name,
            make_mm_fp4_compile_fn(payload["cache_key"]),
            _hash_source_files(tuple(payload["key_files"])),
        )
        spec.compile_and_persist(force=False)
        return (kernel_name, None, builds)
    except Exception as e:  # noqa: BLE001 -- reported to the parent
        return (kernel_name, f"{type(e).__name__}: {e}", builds)


# Empirically measured host-RAM budget (RSS) per precompile worker -- 1 GiB
_MM_FP4_PRECOMPILE_WORKER_RAM_BYTES = 1 << 30


def _cgroup_available_memory_bytes() -> Optional[int]:
    """Headroom under the current cgroup memory limit, or None if
    unlimited/unreadable.

    Inside containers /proc/meminfo reports *host* memory, so the cgroup
    limit is what actually prevents an OOM kill.
    cgroup's memory.current is profiled here to estimate the headroom.
    """
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            limit = f.read().strip()
        if limit != "max":
            with open("/sys/fs/cgroup/memory.current") as f:
                current = int(f.read())
            return max(0, int(limit) - current)
    except (OSError, ValueError):
        pass
    # cgroup v1
    try:
        with open("/sys/fs/cgroup/memory/memory.limit_in_bytes") as f:
            limit_v1 = int(f.read())
        if limit_v1 < 1 << 60:  # values near 2**63 mean "unlimited"
            with open("/sys/fs/cgroup/memory/memory.usage_in_bytes") as f:
                usage = int(f.read())
            return max(0, limit_v1 - usage)
    except (OSError, ValueError):
        pass
    return None


def _available_host_memory_bytes() -> Optional[int]:
    """Best-effort available memory: the tighter of host MemAvailable and
    the cgroup limit headroom, or None if neither is readable."""
    candidates = []
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    candidates.append(int(line.split()[1]) * 1024)
                    break
    except OSError:
        pass
    cgroup = _cgroup_available_memory_bytes()
    if cgroup is not None:
        candidates.append(cgroup)
    return min(candidates) if candidates else None


def _get_mm_fp4_cute_dsl_compile_workers() -> int:
    """How many subprocesses to use for precompiling mm_fp4 cute-dsl tactics.

    Starts from FLASHINFER_MM_FP4_CUTE_DSL_COMPILE_WORKERS (default 4), then
    lowers it to what host RAM can hold using 1 GiB per spawned worker as a safety measure.
    """
    workers = int(os.environ.get("FLASHINFER_MM_FP4_CUTE_DSL_COMPILE_WORKERS", "4"))
    if workers <= 1:
        return workers
    available = _available_host_memory_bytes()
    if available is not None:
        mem_cap = int(available // _MM_FP4_PRECOMPILE_WORKER_RAM_BYTES)
        if mem_cap < workers:
            logger.warning(
                f"[mm_fp4 cute-dsl] capping tactic precompile workers "
                f"{workers} -> {mem_cap} (host MemAvailable = "
                f"{available / (1 << 30):.1f} GiB)."
            )
            workers = mem_cap
    return workers


def _run_mm_fp4_precompile_pool(payloads) -> None:
    """Compile mm_fp4 tactics with workers shared by the autotune context.

    Each device's pool is sized on first use and released when the outermost
    tuning-enabled context exits. Calls outside a context use a temporary pool.
    """
    from multiprocessing import get_context

    from ..autotuner._resources import get_tuning_resource
    from ..jit.core import _notify_build_listeners

    logger.info(f"[mm_fp4 cute-dsl] precompiling {len(payloads)} tactics")

    def make_pool():
        num_workers = min(_get_mm_fp4_cute_dsl_compile_workers(), len(payloads))
        logger.info(f"[mm_fp4 cute-dsl] starting {num_workers} compile workers")
        return get_context("spawn").Pool(num_workers)

    # Size once: live workers themselves lower the available host memory.
    key = ("mm_fp4_compile_pool", payloads[0]["device_index"])
    pool = get_tuning_resource(key, make_pool)
    if pool is None:
        with make_pool() as pool:
            results = pool.map(_mm_fp4_precompile_worker, payloads)
    else:
        results = pool.map(_mm_fp4_precompile_worker, payloads)
    for kernel_name, err, builds in results:
        for build in builds:
            _notify_build_listeners(build)
        if err is not None:
            logger.debug(
                f"[mm_fp4 cute-dsl] precompile failed for {kernel_name}: {err}"
            )


def per_token_alpha_mode(per_token_alpha, swap_ab):
    """Kernel extent the alpha vector indexes, or ``None`` for a scalar alpha.

    The SM100 runner swaps A and B at the call site, so under ``swap_ab`` the
    caller's rows are the kernel's N extent.
    """
    if not per_token_alpha:
        return None
    return "n" if swap_ab else "m"


def _mm_fp4_cache_key(
    sf_vec_size,
    tactic,
    enable_pdl,
    out_dtype,
    per_token_alpha=None,
    l2_policy=None,
):
    """In-memory kernel-cache key for one mm_fp4 tactic tuple.

    Shared by the runner's forward path and the precompile path, which
    must agree byte-for-byte: the on-disk kernel name derives from it.
    ``l2_policy`` is :func:`mm_fp4_l2_policy` for the shape.
    """
    return (
        sf_vec_size,
        *tactic,
        enable_pdl,
        out_dtype,
        per_token_alpha,
        l2_policy,
    )


def mm_fp4_l2_policy(m, mma_tiler_mn, swap_ab, kernel_type):
    """L2 eviction policy for the operand streams of an ``"sm100"`` tactic.

    The persistent kernel streams the weight matrix once per token tile while
    every CTA of a column re-reads the same token tile and its scale factors.

    * With at most two token tiles the weights are read at most twice, so
      loading them with ``evict_first`` keeps the shared token tile resident
      instead of letting the 32-117 MB weight stream flush it (1.04-1.24x on
      the M <= 512 rows of the projection shapes, both B200 and GB300).
      Returns ``"a_ef"`` (weights are the kernel's A operand, ``swap_ab``) or
      ``"b_ef"`` (B operand).
    * With more token tiles both operands are re-read through L2 (the
      weights by every M tile, the token tiles by every N tile): loading both
      with ``evict_last`` gains 0.1-10 % on the M = 2048 / 8192 rows of the
      no-swap kernel (32/32 rows > 1 on B200 and GB300; ``evict_last`` on the
      token operand alone left two GB300 rows at 0.999). Returns ``"ab_el"``.

    Returns ``None`` for other kernels. Cache hints only: outputs do not
    change.
    """
    if kernel_type != "sm100":
        return None
    token_tile = mma_tiler_mn[1] if swap_ab else mma_tiler_mn[0]
    if (m + token_tile - 1) // token_tile <= 2:
        return "a_ef" if swap_ab else "b_ef"
    return None if swap_ab else "ab_el"


def precompile_mm_fp4_tactics(
    tactics,
    m,
    n,
    real_k,
    use_nvfp4,
    enable_pdl,
    out_dtype,
    kernel_cache,
    device,
    per_token_alpha=False,
) -> None:
    """Batch-compile not-yet-cached mm_fp4 tactics into the on-disk
    CuTe-DSL cache with a pool of subprocesses.

    Called by autotuner's do_preparation, before the per-tactic profiling loop.
    Failures are non-fatal: any tactic missing from kernel_cache and
    the disk cache compiles in-process on first use.
    """
    from ..jit.cute_dsl_core import (
        JitSpecCuteDsl,
        _hash_source_files,
        cute_dsl_cache_disabled,
    )

    if os.environ.get("FLASHINFER_DISABLE_JIT"):
        return  # workers would compile and publish kernels
    if cute_dsl_cache_disabled():
        return  # workers hand kernels to the parent via the disk cache
    if _get_mm_fp4_cute_dsl_compile_workers() <= 1:
        return

    from ..utils import get_sm_budget

    budget = get_sm_budget()
    sf_vec_size = 16 if use_nvfp4 else 32
    device_index = get_device_index(device)
    key_files = _blockscaled_gemm_cache_key_files()
    source_sha256 = _hash_source_files(tuple(key_files))

    payloads = []
    for tactic in tactics:
        (
            mma_tiler_mn,
            cluster_shape_mn,
            swap_ab,
            _use_prefetch,
            kernel_type,
            _use_tma_store,
        ) = tactic
        if kernel_type not in ("sm100", "sm103", "sm107"):
            continue
        cluster_size = cluster_shape_mn[0] * cluster_shape_mn[1]
        if budget is not None and cluster_size > budget:
            continue  # cannot launch under the budget; forward raises if picked
        cache_key = _mm_fp4_cache_key(
            sf_vec_size,
            tactic,
            enable_pdl,
            out_dtype,
            per_token_alpha_mode(per_token_alpha, swap_ab),
            mm_fp4_l2_policy(m, mma_tiler_mn, swap_ab, kernel_type),
        )
        if (
            _block_scaled_kernel_cache_key(device_index, cache_key, budget)
            in kernel_cache
        ):
            continue

        kernel_name = _blockscaled_kernel_disk_name(cache_key, 1, None)
        spec = JitSpecCuteDsl("mm_fp4", kernel_name, lambda: None, source_sha256)
        if spec.is_compiled:
            continue  # already on disk or in a provider; forward will load it

        payloads.append(
            {
                "cache_key": cache_key,
                "kernel_name": kernel_name,
                "key_files": key_files,
                "device_index": device_index,
            }
        )

    # A single missing tactic compiles faster in-process than the
    # spawn + import cost of a one-worker pool.
    if len(payloads) < 2:
        return

    _run_mm_fp4_precompile_pool(payloads)
