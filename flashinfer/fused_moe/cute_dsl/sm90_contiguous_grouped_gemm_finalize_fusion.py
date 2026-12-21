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

import functools
from typing import Any, Callable, Dict, Tuple

import torch

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from ...cute_dsl.utils import get_max_active_clusters, make_ptr
from ...jit._cute_dsl_source import _hash_source_files
from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from ...utils import get_compute_capability
from .hopper.contiguous_grouped_gemm_finalize_fusion import (
    Sm90ContiguousGroupedGemmFinalizeFusionKernel,
)
from .hopper.utils import TORCH_TO_CUTLASS_DTYPE

_MODULE_NAME = "sm90_moe_gemm2"

# Process-local L1 over the disk cache / jit-cache provider: compile key ->
# TVM-FFI function.
_finalize_kernel_cache: Dict[Tuple, Any] = {}


def finalize_kernel_key(
    ab_dtype: torch.dtype,
    c_dtype: torch.dtype,
    tile_shape_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int],
    use_fused_finalize: bool,
    raster_along_m: bool,
    enable_pdl: bool,
) -> Tuple:
    """Every codegen parameter of one GEMM2 kernel, picklable.

    Problem dimensions, ``topk`` and the occupancy are launch arguments, so
    one kernel serves every shape, MoE configuration and SM count.
    """
    return (
        str(ab_dtype).removeprefix("torch."),
        str(c_dtype).removeprefix("torch."),
        tuple(int(v) for v in tile_shape_mn),
        tuple(int(v) for v in cluster_shape_mn),
        bool(use_fused_finalize),
        bool(raster_along_m),
        bool(enable_pdl),
    )


def finalize_kernel_name(key: Tuple) -> str:
    """Symbol-safe on-disk name of a GEMM2 kernel."""
    ab, c, tile, cluster, fused, raster, pdl = key
    return (
        f"{ab}_{c}_t{tile[0]}x{tile[1]}_c{cluster[0]}x{cluster[1]}"
        f"_f{int(fused)}_r{int(raster)}_pdl{int(pdl)}"
    )


def _finalize_cache_key_files() -> Tuple[str, ...]:
    from .hopper import contiguous_grouped_gemm_finalize_fusion, utils

    return (__file__, contiguous_grouped_gemm_finalize_fusion.__file__, utils.__file__)


@functools.cache
def finalize_source_sha256() -> str:
    return _hash_source_files(_finalize_cache_key_files())


def make_finalize_compile_fn(key: Tuple) -> Callable[[], Any]:
    """``cute.compile`` closure for one GEMM2 kernel; needs no GPU."""
    ab, c, tile, cluster, fused, raster, pdl = key

    def compile_fn():
        gemm = Sm90ContiguousGroupedGemmFinalizeFusionKernel(
            acc_dtype=cutlass.Float32,
            tile_shape_mn=tile,
            use_fused_finalize=fused,
            cluster_shape_mn=cluster,
            raster_along_m=raster,
            enable_pdl=pdl,
        )

        # The kernel types max_active_clusters as Constexpr; this top-level
        # annotation makes it a launch argument instead.
        @cute.jit
        def launch(
            a_ptr: cute.Pointer,
            b_ptr: cute.Pointer,
            out_ptr: cute.Pointer,
            tile_idx_ptr: cute.Pointer,
            mn_limit_ptr: cute.Pointer,
            token_id_ptr: cute.Pointer,
            num_tiles_ptr: cute.Pointer,
            token_scales_ptr: cute.Pointer,
            m: cutlass.Int64,
            n: cutlass.Int64,
            k: cutlass.Int64,
            l: cutlass.Int64,  # noqa: E741
            num_tokens: cutlass.Int64,
            out_rows: cutlass.Int64,
            topk: cutlass.Int32,
            max_active_clusters: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            gemm.wrapper(
                a_ptr,
                b_ptr,
                out_ptr,
                tile_idx_ptr,
                mn_limit_ptr,
                token_id_ptr,
                num_tiles_ptr,
                token_scales_ptr,
                m,
                n,
                k,
                l,
                num_tokens,
                out_rows,
                topk,
                max_active_clusters,
                stream,
            )

        def ptr(dtype: type, align: int):
            return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)

        ab_dtype = TORCH_TO_CUTLASS_DTYPE[getattr(torch, ab)]
        c_dtype = TORCH_TO_CUTLASS_DTYPE[getattr(torch, c)]
        return cute.compile(
            launch,
            ptr(ab_dtype, 16),
            ptr(ab_dtype, 16),
            ptr(c_dtype, 16),
            ptr(cutlass.Int32, 4),
            ptr(cutlass.Int32, 4),
            ptr(cutlass.Int32, 4),
            ptr(cutlass.Int32, 4),
            ptr(cutlass.Float32, 4),
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            cuda.CUstream(0),
            options="--enable-tvm-ffi",
        )

    return compile_fn


def make_finalize_spec(key: Tuple):
    from ...jit.cute_dsl_core import JitSpecCuteDsl

    return JitSpecCuteDsl(
        _MODULE_NAME,
        finalize_kernel_name(key),
        make_finalize_compile_fn(key),
        finalize_source_sha256(),
    )


def _get_compiled_finalize_kernel(key: Tuple) -> Any:
    """The GEMM2 kernel for ``key``: process cache, then a jit-cache
    provider or the disk cache, else a compile."""
    compiled = _finalize_kernel_cache.get(key)
    if compiled is None:
        compiled = build_and_load_cute_dsl_kernel(
            _MODULE_NAME,
            finalize_kernel_name(key),
            make_finalize_compile_fn(key),
            source_sha256=finalize_source_sha256(),
        )
        _finalize_kernel_cache[key] = compiled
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
        cluster_shape_mn[0] * cluster_shape_mn[1]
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
    stream = torch.cuda.current_stream(a.device).cuda_stream

    compiled = _get_compiled_finalize_kernel(
        finalize_kernel_key(
            a.dtype,
            out.dtype,
            tile_shape_mn,
            cluster_shape_mn,
            use_fused_finalize,
            raster_along_m,
            enable_pdl,
        )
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
        topk,
        max_active_clusters,
        stream,
    )
    return out
