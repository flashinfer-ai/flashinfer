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

Host wrapper for the SM90 MoE GEMM1: gather grouped GEMM + fused activation
(gated SwiGLU/OAI/SiTU and GeGLU-tanh, or non-gated ReLU^2).
"""

import functools
import hashlib
from typing import Any, Callable, Dict, Optional, Tuple

import torch

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from ...cute_dsl.utils import get_max_active_clusters, make_ptr
from ...jit._cute_dsl_source import _hash_source_files
from ...jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from ...tllm_enums import (
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
    ActivationType,
)
from ...utils import get_compute_capability
from .hopper.contiguous_gather_grouped_gemm_act_fusion import (
    Sm90ContiguousGatherGroupedGemmActFusionKernel,
)
from .hopper.utils import TORCH_TO_CUTLASS_DTYPE
from .moe_utils import (
    SM90_CUTE_DSL_MOE_ACTIVATION_TYPES,
    normalize_cute_dsl_moe_activation_type,
    validate_cute_dsl_moe_situ_config,
    validate_cute_dsl_moe_swiglu_config,
)

_MODULE_NAME = "sm90_moe_gemm1"

# Process-local L1 over the disk cache / jit-cache provider: compile key ->
# TVM-FFI function.
_gather_kernel_cache: Dict[Tuple, Any] = {}

_DEFAULT_ACTIVATION_PARAMS = (
    float(DEFAULT_SWIGLU_ALPHA),
    float(DEFAULT_SWIGLU_BETA),
    float(DEFAULT_SWIGLU_LIMIT),
    None,
    None,
)


def gather_kernel_key(
    ab_dtype: torch.dtype,
    c_dtype: torch.dtype,
    tile_shape_mn: Tuple[int, int],
    cluster_shape_mn: Tuple[int, int],
    swizzle_size: int,
    raster_along_m: bool,
    enable_pdl: bool,
    activation_type: int,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    swiglu_beta: float = DEFAULT_SWIGLU_BETA,
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
) -> Tuple:
    """Every codegen parameter of one GEMM1 kernel, picklable.

    Problem dimensions, ``topk`` and the occupancy are launch arguments, so
    one kernel serves every shape, MoE configuration and SM count.
    """
    return (
        str(ab_dtype).removeprefix("torch."),
        str(c_dtype).removeprefix("torch."),
        tuple(int(v) for v in tile_shape_mn),
        tuple(int(v) for v in cluster_shape_mn),
        int(swizzle_size),
        bool(raster_along_m),
        bool(enable_pdl),
        int(activation_type),
        (
            float(swiglu_alpha),
            float(swiglu_beta),
            float(swiglu_limit),
            None if situ_beta is None else float(situ_beta),
            None if situ_linear_beta is None else float(situ_linear_beta),
        ),
    )


def gather_kernel_name(key: Tuple) -> str:
    """Symbol-safe on-disk name of a GEMM1 kernel; non-default activation
    constants are folded into a digest of their exact values."""
    ab, c, tile, cluster, swizzle, raster, pdl, activation, params = key
    name = (
        f"{ab}_{c}_t{tile[0]}x{tile[1]}_c{cluster[0]}x{cluster[1]}"
        f"_s{swizzle}_r{int(raster)}_pdl{int(pdl)}_{ActivationType(activation).name}"
    )
    if params != _DEFAULT_ACTIVATION_PARAMS:
        name += "_" + hashlib.sha256(repr(params).encode()).hexdigest()[:16]
    return name


def _gather_cache_key_files() -> Tuple[str, ...]:
    from . import moe_utils
    from .common import kernel_utils
    from .hopper import contiguous_gather_grouped_gemm_act_fusion, utils

    return (
        __file__,
        contiguous_gather_grouped_gemm_act_fusion.__file__,
        utils.__file__,
        kernel_utils.__file__,
        moe_utils.__file__,
    )


@functools.cache
def gather_source_sha256() -> str:
    return _hash_source_files(_gather_cache_key_files())


def make_gather_compile_fn(key: Tuple) -> Callable[[], Any]:
    """``cute.compile`` closure for one GEMM1 kernel; needs no GPU."""
    ab, c, tile, cluster, swizzle, raster, pdl, activation, params = key
    alpha, beta, limit, situ_beta, situ_linear_beta = params

    def compile_fn():
        gemm = Sm90ContiguousGatherGroupedGemmActFusionKernel(
            acc_dtype=cutlass.Float32,
            tile_shape_mn=tile,
            cluster_shape_mn=cluster,
            swizzle_size=swizzle,
            raster_along_m=raster,
            enable_pdl=pdl,
            activation_type=activation,
            swiglu_alpha=alpha,
            swiglu_beta=beta,
            swiglu_limit=limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )

        # The kernel types max_active_clusters as Constexpr; this top-level
        # annotation makes it a launch argument instead.
        @cute.jit
        def launch(
            a_ptr: cute.Pointer,
            b_ptr: cute.Pointer,
            c_ptr: cute.Pointer,
            tile_idx_ptr: cute.Pointer,
            mn_limit_ptr: cute.Pointer,
            token_id_ptr: cute.Pointer,
            num_tiles_ptr: cute.Pointer,
            orig_m: cutlass.Int64,
            m: cutlass.Int64,
            n: cutlass.Int64,
            k: cutlass.Int64,
            l: cutlass.Int64,  # noqa: E741
            topk: cutlass.Int32,
            max_active_clusters: cutlass.Int32,
            stream: cuda.CUstream,
        ):
            gemm.wrapper(
                a_ptr,
                b_ptr,
                c_ptr,
                tile_idx_ptr,
                mn_limit_ptr,
                token_id_ptr,
                num_tiles_ptr,
                orig_m,
                m,
                n,
                k,
                l,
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


def make_gather_spec(key: Tuple):
    from ...jit.cute_dsl_core import JitSpecCuteDsl

    return JitSpecCuteDsl(
        _MODULE_NAME,
        gather_kernel_name(key),
        make_gather_compile_fn(key),
        gather_source_sha256(),
    )


def _get_compiled_gather_kernel(key: Tuple) -> Any:
    """The GEMM1 kernel for ``key``: process cache, then a jit-cache
    provider or the disk cache, else a compile.

    The kernel is a TVM-FFI function, so a launch takes the raw device
    addresses, the dimensions and the stream handle directly (a few
    microseconds of host time).
    """
    compiled = _gather_kernel_cache.get(key)
    if compiled is None:
        compiled = build_and_load_cute_dsl_kernel(
            _MODULE_NAME,
            gather_kernel_name(key),
            make_gather_compile_fn(key),
            source_sha256=gather_source_sha256(),
        )
        _gather_kernel_cache[key] = compiled
    return compiled


def _interleave_gated_halves(up: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Interleave per-expert ``up``/``gate`` halves (each ``[E, I, K]``) at
    32-column granularity along the I dimension into the ``[E, 2I, K]``
    layout the SM90 gated GEMM1 epilogue expects:
    ``[up 0:32 | gate 0:32 | up 32:64 | ...]``."""
    e, inter, k = up.shape
    if inter % 32 != 0:
        raise ValueError(f"intermediate size {inter} must be a multiple of 32")
    # [E, inter/32, 2, 32, K]: dim2=0 -> up, dim2=1 -> gate.
    stacked = torch.stack(
        (
            up.reshape(e, inter // 32, 32, k),
            gate.reshape(e, inter // 32, 32, k),
        ),
        dim=2,
    )
    return stacked.reshape(e, 2 * inter, k).contiguous()


def interleave_up_gate_sm90(w_gate_up: torch.Tensor) -> torch.Tensor:
    """Repack ``[E, 2I, K]`` gate-first concatenated weights (``[gate; up]``)
    into the 32-column up/gate interleave this kernel expects.

    The input order is the reverse of the unified MoE canonical ``[up, gate]``
    pack; :func:`_interleave_gated_halves` takes the two halves explicitly.
    Reference implementation, used by the in-tree tests — frameworks own
    their weight conversion and keep a local copy of this trivial reshape.
    The result places each 32-column up block immediately before its matching
    gate block."""
    inter = w_gate_up.shape[1] // 2
    return _interleave_gated_halves(w_gate_up[:, inter:], w_gate_up[:, :inter])


def sm90_contiguous_gather_grouped_gemm_act_fusion(
    x: torch.Tensor,
    w1_weight: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    token_id_mapping: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    topk: int,
    permuted_m: int,
    tile_shape_mn: Tuple[int, int] = (128, 128),
    cluster_shape_mn: Tuple[int, int] = (1, 1),
    swizzle_size: int = 1,
    raster_along_m: bool = False,
    enable_pdl: bool = True,
    activation_type: int = ActivationType.Swiglu.value,
    swiglu_alpha: float = DEFAULT_SWIGLU_ALPHA,
    swiglu_beta: float = DEFAULT_SWIGLU_BETA,
    swiglu_limit: float = DEFAULT_SWIGLU_LIMIT,
    situ_beta: Optional[float] = None,
    situ_linear_beta: Optional[float] = None,
) -> torch.Tensor:
    """MoE GEMM1 on SM90: gather + grouped GEMM + fused activation, bf16/fp16.

    Gated activations (``ActivationType.Swiglu``, ``ActivationType.GegluTanh``):
    ``out[r, j] = act(gate_j) * up_j`` with
    ``[up, gate] = x[token(r)] @ w1_weight[expert(r)].T``. Non-gated
    (``ActivationType.Relu2``): ``out[r, j] = relu(h_j)^2`` with
    ``h = x[token(r)] @ w1_weight[expert(r)].T``. Both hold for every valid
    permuted row ``r``; the token permute is fused into the A load (never
    materialized).

    ``x``, ``w1_weight`` and ``out`` must be 16-byte aligned (checked on every
    call); the int32 routing metadata must be 4-byte aligned (not checked per
    call).

    Args:
        x: Unpermuted activations ``[num_tokens, k]``, row-major bf16/fp16.
        w1_weight: Expert weights, k contiguous. Gated:
            ``[num_local_experts, 2I, k]`` with up/gate interleaved at 32
            columns (see :func:`interleave_up_gate_sm90`). Non-gated:
            ``[num_local_experts, I, k]``, no interleave.
        tile_idx_to_expert_idx: ``moe_sort`` output, local expert per tile
            (tile size = ``tile_shape_mn[0]``).
        tile_idx_to_mn_limit: ``moe_sort`` output, valid-row limit per tile.
        num_non_exiting_tiles: ``moe_sort`` output, number of live tiles.
        token_id_mapping: ``moe_sort``'s ``permuted_idx_to_expanded_idx``
            (``[permuted_m]`` int32; garbage on padding rows).
        out: Optional ``[permuted_m, I]`` output. Padding rows hold garbage.
        topk: MoE top-k.
        permuted_m: ``max_num_tiles * tile_m`` (padded row count).
        tile_shape_mn: CTA tile over the accumulator (for gated activations
            N counts up+gate columns); ``tile_n % 64 == 0``.
        cluster_shape_mn: CTA cluster, ``(1, 1)`` or a ``(2, 1)`` M-pair.
        swizzle_size: Persistent-walk swizzle — groups the tile walk into
            blocks of this many M-tiles so each expert's B streams once per
            block instead of once per M-tile row (1 = plain N-fast walk).
        raster_along_m: Walk the tile grid M-fast instead of N-fast.
        enable_pdl: Launch with Programmatic Dependent Launch.
        activation_type: ``ActivationType.Swiglu`` (default; the OAI variant
            through ``swiglu_alpha``/``swiglu_beta``/``swiglu_limit``, SiTU
            through ``situ_beta``), ``ActivationType.GegluTanh`` or the
            non-gated ``ActivationType.Relu2``.
        swiglu_alpha: SwiGLU sigmoid multiplier.
        swiglu_beta: SwiGLU up-projection bias.
        swiglu_limit: SwiGLU clamp limit.
        situ_beta: With ``Swiglu``, selects the SiTU gate.
        situ_linear_beta: Optional SiTU tanh clamp of the up branch.

    Returns:
        The output tensor ``[permuted_m, I]`` where ``I`` is
        ``w1_weight.shape[1] // 2`` for gated activations and
        ``w1_weight.shape[1]`` otherwise.
    """
    activation, gated = normalize_cute_dsl_moe_activation_type(
        activation_type,
        SM90_CUTE_DSL_MOE_ACTIVATION_TYPES,
        backend="the SM90 CuTe-DSL MoE",
    )
    validate_cute_dsl_moe_swiglu_config(swiglu_alpha, swiglu_beta, swiglu_limit)
    validate_cute_dsl_moe_situ_config(activation, situ_beta, situ_linear_beta)
    out_n_factor = 2 if gated else 1
    major, minor = get_compute_capability(x.device)
    if major != 9:
        raise ValueError(
            "sm90_contiguous_gather_grouped_gemm_act_fusion requires SM90. "
            f"Got SM{major}{minor}."
        )
    if x.dtype not in TORCH_TO_CUTLASS_DTYPE or x.dtype != w1_weight.dtype:
        raise ValueError(f"unsupported/mismatched dtypes: {x.dtype}, {w1_weight.dtype}")
    if not (x.dim() == 2 and x.is_contiguous()):
        raise ValueError("x must be a contiguous 2D [num_tokens, k] tensor")
    if not (w1_weight.dim() == 3 and w1_weight.stride(2) == 1):
        raise ValueError(
            "w1_weight must be [num_local_experts, 2I (gated) or I, k] with k "
            "contiguous"
        )

    orig_m, k = x.shape
    num_local_experts, n, w_k = w1_weight.shape
    if w_k != k:
        raise ValueError(f"k mismatch: x k={k}, w1_weight k={w_k}")
    if token_id_mapping.numel() != permuted_m:
        raise ValueError(
            f"token_id_mapping has {token_id_mapping.numel()} entries, "
            f"expected permuted_m={permuted_m}"
        )

    ab_dtype = TORCH_TO_CUTLASS_DTYPE[x.dtype]
    inter = n // out_n_factor
    if out is None:
        out = torch.empty(permuted_m, inter, dtype=x.dtype, device=x.device)
    elif out.shape != (permuted_m, inter):
        raise ValueError(f"out shape {tuple(out.shape)} != ({permuted_m}, {inter})")
    elif not out.is_contiguous() or out.device != x.device:
        raise ValueError("out must be a contiguous tensor on x's device")
    c_dtype = TORCH_TO_CUTLASS_DTYPE[out.dtype]

    if not Sm90ContiguousGatherGroupedGemmActFusionKernel.can_implement(
        ab_dtype,
        ab_dtype,
        c_dtype,
        tile_shape_mn,
        cluster_shape_mn,
        permuted_m,
        n,
        k,
        num_local_experts,
        swizzle_size=swizzle_size,
        gated=gated,
    ):
        raise ValueError(
            "sm90_contiguous_gather_grouped_gemm_act_fusion cannot implement "
            f"tile_shape_mn={tile_shape_mn}, cluster_shape_mn={cluster_shape_mn}, "
            f"swizzle_size={swizzle_size} for "
            f"permuted_m={permuted_m}, n={n} ({'2I' if gated else 'I'}), k={k}, "
            f"{x.dtype} -> {out.dtype}"
        )
    max_active_clusters = get_max_active_clusters(
        cluster_shape_mn[0] * cluster_shape_mn[1]
    )

    a_ptr = x.data_ptr()
    b_ptr = w1_weight.data_ptr()
    c_ptr = out.data_ptr()
    tile_idx_ptr = tile_idx_to_expert_idx.data_ptr()
    mn_limit_ptr = tile_idx_to_mn_limit.data_ptr()
    token_id_ptr = token_id_mapping.data_ptr()
    num_tiles_ptr = num_non_exiting_tiles.data_ptr()
    if (a_ptr | b_ptr | c_ptr) % 16:
        raise ValueError("x, w1_weight and out must be 16-byte aligned")
    stream = torch.cuda.current_stream(x.device).cuda_stream

    compiled = _get_compiled_gather_kernel(
        gather_kernel_key(
            x.dtype,
            out.dtype,
            tile_shape_mn,
            cluster_shape_mn,
            swizzle_size,
            raster_along_m,
            enable_pdl,
            int(activation),
            swiglu_alpha,
            swiglu_beta,
            swiglu_limit,
            situ_beta,
            situ_linear_beta,
        )
    )
    compiled(
        a_ptr,
        b_ptr,
        c_ptr,
        tile_idx_ptr,
        mn_limit_ptr,
        token_id_ptr,
        num_tiles_ptr,
        orig_m,
        permuted_m,
        n,
        k,
        num_local_experts,
        topk,
        max_active_clusters,
        stream,
    )
    return out
