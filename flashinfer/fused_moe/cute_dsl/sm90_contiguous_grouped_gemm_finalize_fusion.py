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

Host wrapper for the SM90 MoE GEMM2: contiguous grouped GEMM + fused
finalize.
"""

from typing import Any, Dict, Tuple

import torch

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from ...cute_dsl.utils import get_max_active_clusters, make_ptr
from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from ...utils import get_compute_capability
from ._cache_utils import cached_source_sha256, canonical_cache_digest
from .hopper import (
    contiguous_grouped_gemm_finalize_fusion as _hopper_finalize_module,
    utils as _hopper_utils_module,
)
from .hopper.contiguous_grouped_gemm_finalize_fusion import (
    Sm90ContiguousGroupedGemmFinalizeFusionKernel,
)
from .hopper.utils import TORCH_TO_CUTLASS_DTYPE

_DISK_MODULE_NAME = "sm90_moe_finalize_gemm"
_finalize_kernel_cache: Dict[Tuple, Any] = {}


def _sm90_finalize_cache_key_files() -> Tuple[str, ...]:
    """Source files whose content invalidates persisted SM90 finalize-GEMM kernels."""
    from .common import kernel_utils

    return (
        __file__,
        _hopper_finalize_module.__file__,
        _hopper_utils_module.__file__,
        kernel_utils.__file__,
    )


def _sm90_finalize_disk_kernel_name(
    arch_cap: Tuple[int, int],
    ab_dtype: type,
    c_dtype: type,
    tile_shape_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int],
    topk: int,
    use_fused_finalize: bool,
    raster_along_m: bool,
    max_active_clusters: int,
    enable_pdl: bool,
) -> str:
    """Symbol-safe on-disk kernel name encoding every SM90 finalize-GEMM codegen parameter."""
    digest = canonical_cache_digest(
        {
            "arch_cap": arch_cap,
            "ab_dtype": ab_dtype,
            "c_dtype": c_dtype,
            "tile_shape_mn": tile_shape_mn,
            "cluster_shape_mn": cluster_shape_mn,
            "topk": topk,
            "use_fused_finalize": use_fused_finalize,
            "raster_along_m": raster_along_m,
            "max_active_clusters": max_active_clusters,
            "enable_pdl": enable_pdl,
        }
    )
    return (
        f"sm{arch_cap[0]}{arch_cap[1]}"
        f"_t{tile_shape_mn[0]}x{tile_shape_mn[1]}"
        f"_c{cluster_shape_mn[0]}x{cluster_shape_mn[1]}_{digest}"
    )


def _get_compiled_finalize_kernel(
    permuted_m: int,
    n: int,
    k: int,
    num_experts: int,
    num_tokens: int,
    out_rows: int,
    a_ptr: int,
    b_ptr: int,
    out_ptr: int,
    tile_idx_ptr: int,
    mn_limit_ptr: int,
    token_id_ptr: int,
    num_tiles_ptr: int,
    token_scales_ptr: int,
    max_active_clusters: int,
    stream: int,
    ab_dtype: type,
    c_dtype: type,
    tile_shape_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int],
    topk: int,
    use_fused_finalize: bool,
    raster_along_m: bool,
    enable_pdl: bool,
) -> Any:
    """Get or compile one GEMM2 specialization.

    Problem dimensions, pointers, and the CUDA stream are runtime parameters;
    pointer dtypes and the kernel-specializing parameters
    (tile_size/cluster_shape_mn/raster_along_m tactics, ``topk``,
    ``use_fused_finalize``, ``max_active_clusters``, ``enable_pdl``) form the
    process-local compile key.

    The kernel is compiled as a TVM-FFI function so that a launch takes the
    raw device addresses, the dimensions and the stream handle directly (a
    few microseconds of host time); pointer objects are built only here, as
    compile-time examples of the pointer types.
    """
    device_index = torch.cuda.current_device()
    cache_key = (
        device_index,
        ab_dtype,
        c_dtype,
        tile_shape_mn,
        cluster_shape_mn,
        topk,
        use_fused_finalize,
        raster_along_m,
        max_active_clusters,
        enable_pdl,
    )
    compiled = _finalize_kernel_cache.get(cache_key)
    if compiled is not None:
        return compiled

    arch_cap = get_compute_capability(torch.device("cuda", device_index))
    gemm = Sm90ContiguousGroupedGemmFinalizeFusionKernel(
        acc_dtype=cutlass.Float32,
        tile_shape_mn=tile_shape_mn,
        topk=topk,
        use_fused_finalize=use_fused_finalize,
        cluster_shape_mn=cluster_shape_mn,
        raster_along_m=raster_along_m,
        enable_pdl=enable_pdl,
    )

    def ptr(dtype: type, address: int, align: int):
        return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)

    disk_name = _sm90_finalize_disk_kernel_name(
        arch_cap=arch_cap,
        ab_dtype=ab_dtype,
        c_dtype=c_dtype,
        tile_shape_mn=tile_shape_mn,
        cluster_shape_mn=cluster_shape_mn,
        topk=topk,
        use_fused_finalize=use_fused_finalize,
        raster_along_m=raster_along_m,
        max_active_clusters=max_active_clusters,
        enable_pdl=enable_pdl,
    )
    key_files = _sm90_finalize_cache_key_files()
    compiled = build_and_load_cute_dsl_kernel(
        _DISK_MODULE_NAME,
        disk_name,
        lambda: cute.compile(
            gemm.wrapper,
            ptr(ab_dtype, a_ptr, 16),
            ptr(ab_dtype, b_ptr, 16),
            ptr(c_dtype, out_ptr, 16),
            ptr(cutlass.Int32, tile_idx_ptr, 4),
            ptr(cutlass.Int32, mn_limit_ptr, 4),
            ptr(cutlass.Int32, token_id_ptr, 4),
            ptr(cutlass.Int32, num_tiles_ptr, 4),
            ptr(cutlass.Float32, token_scales_ptr, 4),
            permuted_m,
            n,
            k,
            num_experts,
            num_tokens,
            out_rows,
            max_active_clusters=max_active_clusters,
            stream=cuda.CUstream(stream),
            options="--enable-tvm-ffi",
        ),
        extra_key_files=key_files,
        source_sha256=cached_source_sha256(key_files),
    )
    _finalize_kernel_cache[cache_key] = compiled
    return compiled


def sm90_contiguous_grouped_gemm_finalize_fusion(
    a: torch.Tensor,
    w2_weight: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    token_final_scales: torch.Tensor,
    out: torch.Tensor,
    *,
    topk: int,
    use_fused_finalize: bool = True,
    tile_shape_mn: Tuple[int, int] = (128, 128),
    cluster_shape_mn: Tuple[int, int] = (1, 1),
    raster_along_m: bool = False,
    enable_pdl: bool = True,
) -> torch.Tensor:
    """MoE GEMM2 on SM90 with fused finalize.

    Fused mode: ``out[token, :] += router_scale * (a[row] @ w2_weight[e].T)``;
    the caller must pass a zero-initialized ``out [num_tokens, hidden]``.
    Deterministic mode scatters to ``out [num_tokens * topk, hidden]`` and
    leaves the routing-weight reduction to the host pipeline.

    ``a``, ``w2_weight`` and ``out`` must be 16-byte aligned (checked on every
    call); the int32 routing metadata and ``token_final_scales`` must be 4-byte
    aligned (not checked per call).
    """
    major, minor = get_compute_capability(a.device)
    if major != 9:
        raise ValueError(
            "sm90_contiguous_grouped_gemm_finalize_fusion requires SM90. "
            f"Got SM{major}{minor}."
        )
    if a.dtype not in TORCH_TO_CUTLASS_DTYPE or a.dtype != w2_weight.dtype:
        raise ValueError(f"unsupported/mismatched dtypes: {a.dtype}, {w2_weight.dtype}")
    if token_final_scales.dtype != torch.float32:
        raise ValueError("token_final_scales must be float32")

    permuted_m, k = a.shape
    num_local_experts, n, w_k = w2_weight.shape
    if w_k != k:
        raise ValueError(f"k mismatch: a k={k}, w2_weight k={w_k}")
    num_tokens = token_final_scales.shape[0]
    out_rows = out.shape[0]
    expected_rows = num_tokens if use_fused_finalize else num_tokens * topk
    if out_rows != expected_rows or out.shape[1] != n:
        raise ValueError(f"out shape {tuple(out.shape)} != ({expected_rows}, {n})")

    ab_dtype = TORCH_TO_CUTLASS_DTYPE[a.dtype]
    c_dtype = TORCH_TO_CUTLASS_DTYPE[out.dtype]
    if not Sm90ContiguousGroupedGemmFinalizeFusionKernel.can_implement(
        ab_dtype,
        ab_dtype,
        c_dtype,
        tile_shape_mn,
        cluster_shape_mn,
        permuted_m,
        n,
        k,
        num_local_experts,
    ):
        raise ValueError(
            "sm90_contiguous_grouped_gemm_finalize_fusion cannot implement "
            f"tile_shape_mn={tile_shape_mn}, cluster_shape_mn={cluster_shape_mn} "
            f"for permuted_m={permuted_m}, n={n} (hidden), "
            f"k={k} (I), {a.dtype} -> {out.dtype}"
        )
    max_active_clusters = get_max_active_clusters(
        cluster_shape_mn[0] * cluster_shape_mn[1], a.device
    )
    a_ptr = a.data_ptr()
    b_ptr = w2_weight.data_ptr()
    out_ptr = out.data_ptr()
    tile_idx_ptr = tile_idx_to_expert_idx.data_ptr()
    mn_limit_ptr = tile_idx_to_mn_limit.data_ptr()
    token_id_ptr = permuted_idx_to_expanded_idx.data_ptr()
    num_tiles_ptr = num_non_exiting_tiles.data_ptr()
    token_scales_ptr = token_final_scales.data_ptr()
    if (a_ptr | b_ptr | out_ptr) % 16:
        raise ValueError("a, w2_weight and out must be 16-byte aligned")
    with torch.cuda.device(a.device):
        stream = torch.cuda.current_stream(a.device).cuda_stream

        compiled = _get_compiled_finalize_kernel(
            permuted_m=permuted_m,
            n=n,
            k=k,
            num_experts=num_local_experts,
            num_tokens=num_tokens,
            out_rows=out_rows,
            a_ptr=a_ptr,
            b_ptr=b_ptr,
            out_ptr=out_ptr,
            tile_idx_ptr=tile_idx_ptr,
            mn_limit_ptr=mn_limit_ptr,
            token_id_ptr=token_id_ptr,
            num_tiles_ptr=num_tiles_ptr,
            token_scales_ptr=token_scales_ptr,
            max_active_clusters=max_active_clusters,
            stream=stream,
            ab_dtype=ab_dtype,
            c_dtype=c_dtype,
            tile_shape_mn=tile_shape_mn,
            cluster_shape_mn=cluster_shape_mn,
            topk=topk,
            use_fused_finalize=use_fused_finalize,
            raster_along_m=raster_along_m,
            enable_pdl=enable_pdl,
        )
        compiled(
            a_ptr,
            b_ptr,
            out_ptr,
            tile_idx_ptr,
            mn_limit_ptr,
            token_id_ptr,
            num_tiles_ptr,
            token_scales_ptr,
            permuted_m,
            n,
            k,
            num_local_experts,
            num_tokens,
            out_rows,
            stream,
        )
    return out
