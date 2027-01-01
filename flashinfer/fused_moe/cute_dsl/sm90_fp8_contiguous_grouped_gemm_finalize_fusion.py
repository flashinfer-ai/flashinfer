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

Host wrapper for the SM90 FP8 MoE GEMM2: contiguous grouped GEMM + fused finalize.
"""

import functools
from typing import Any, Dict

import torch

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from ...cute_dsl.utils import get_max_active_clusters, get_num_sm, make_ptr
from ...utils import get_compute_capability
from .hopper.contiguous_grouped_gemm_finalize_fusion_fp8 import (
    CLUSTER_N,
    MOE_SORT_TILE,
    MAX_COLUMN_GROUPS,
    Sm90Fp8ContiguousGroupedGemmFinalizeFusionKernel,
    Sm90Fp8FinalizeFusionConfig,
    select_config,
    unsupported_reason,
)

_fp8_finalize_kernel_cache: Dict[Sm90Fp8FinalizeFusionConfig, Any] = {}


@functools.lru_cache(maxsize=None)
def _l2_bytes(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).L2_cache_size


def _get_compiled_kernel(
    config: Sm90Fp8FinalizeFusionConfig, addresses, dims, stream: int
) -> Any:
    """Get or compile one specialization, keyed by its config.

    Compiled as a TVM-FFI function: a launch passes raw addresses, dimensions and the
    stream handle, so the pointer objects here are compile-time examples only."""
    compiled = _fp8_finalize_kernel_cache.get(config)
    if compiled is not None:
        return compiled
    gmem = cute.AddressSpace.gmem
    dtypes_aligns = (
        (cutlass.Float8E4M3FN, 16),  # a
        (cutlass.Float8E4M3FN, 16),  # w2_weight
        (cutlass.BFloat16, 16),  # out
        (cutlass.Int32, 4),  # tile_idx_to_expert_idx
        (cutlass.Int32, 4),  # tile_idx_to_mn_limit
        (cutlass.Int32, 4),  # permuted_idx_to_expanded_idx
        (cutlass.Int32, 4),  # num_non_exiting_tiles
        (cutlass.Float32, 4),  # token_final_scales
        (cutlass.Float32, 4),  # a_scale
        (cutlass.Float32, 4),  # w2_scale
        (cutlass.Int32, 16),  # zero_counters workspace
        (cutlass.Int32, 16),  # row_token workspace
        (cutlass.Float32, 16),  # row_scale workspace
    )
    ptrs = [
        make_ptr(dt, addr, gmem, assumed_align=al)
        for (dt, al), addr in zip(dtypes_aligns, addresses, strict=True)
    ]
    compiled = cute.compile(
        Sm90Fp8ContiguousGroupedGemmFinalizeFusionKernel(config).wrapper,
        *ptrs,
        *dims,
        cuda.CUstream(stream),
        options="--enable-tvm-ffi",
    )
    _fp8_finalize_kernel_cache[config] = compiled
    return compiled


def sm90_fp8_contiguous_grouped_gemm_finalize_fusion(
    a: torch.Tensor,
    w2_weight: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    token_final_scales: torch.Tensor,
    out: torch.Tensor,
    *,
    a_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk: int,
    enable_pdl: bool = True,
) -> torch.Tensor:
    """FP8 MoE GEMM2 on SM90 with fused finalize.

    For every token ``t``::

        out[t, :] = sum_j token_final_scales[t, j] * a_scale[r] * w2_scale[e, :]
                          * (a[r] @ w2_weight[e].T)

    over the valid permuted rows ``r`` with
    ``permuted_idx_to_expanded_idx[r] == t * topk + j``, ``e`` being the expert of
    ``r``'s tile. Inputs follow ``moe_sort``'s layout with tile size 128; padding rows
    may hold any data.

    ``out`` needs no initialization (the kernel zeroes it). Each route's term is
    rounded to BF16 and added with BF16 atomics, so results are not bitwise
    reproducible when a token has more than one route. The routing maps must be
    written before this op on the device, e.g. by ``moe_sort`` earlier on the same
    stream.

    Parameters
    ----------
    a : torch.Tensor
        ``[P, K]`` float8_e4m3fn, permuted rows (``P`` a multiple of 128, ``K`` a
        multiple of 16).
    w2_weight : torch.Tensor
        ``[E, H, K]`` float8_e4m3fn, K-major (``H`` a multiple of 8, at most 16,384 when
        ``K <= 512``).
    tile_idx_to_expert_idx : torch.Tensor
        ``[P / 128]`` int32: local expert of each active 128-row tile.
    tile_idx_to_mn_limit : torch.Tensor
        ``[P / 128]`` int32: for each active tile, the end (exclusive) of its valid rows
        as an absolute permuted row index.
    permuted_idx_to_expanded_idx : torch.Tensor
        ``[P]`` int32: valid row -> ``token * topk + slot``.
    num_non_exiting_tiles : torch.Tensor
        ``[1]`` int32: number of active tiles, the leading tiles of ``a``.
    token_final_scales : torch.Tensor
        ``[T, topk]`` float32 router weights.
    out : torch.Tensor
        ``[T, H]`` bfloat16 output.
    a_scale : torch.Tensor
        ``[P]`` float32, one dequantization scale per permuted row.
    w2_scale : torch.Tensor
        ``[E, H]`` float32, one dequantization scale per (expert, output column).
    topk : int
        Routes per token.
    enable_pdl : bool
        Launch the main kernel with programmatic dependent launch: it may start once all
        prep blocks have exited, and waits for the prep kernel's results inside the
        kernel.

    Returns
    -------
    torch.Tensor
        ``out``.

    Notes ----- Checked on every call: SM90, dtypes, ``topk`` (a positive int), the
    shapes of all inputs with the routing maps sized for ``P`` rows, that every tensor
    is contiguous and on ``a``'s CUDA device, 16-byte alignment of ``a``, ``w2_weight``
    and ``out``, and, when there is work (``T > 0`` and ``P > 0``), the kernel's limits
    (``unsupported_reason``: ``P``, ``H`` and ``K`` granularity, the column-group count,
    at least one expert, and 32-bit index bounds). The routing maps' values are trusted:
    ``0 <= num_non_exiting_tiles <= P / 128``; for active tile ``i``, an expert id in
    ``[0, E)`` and a row limit in ``[128 i, 128 (i + 1)]``; for valid rows, an expanded
    index in ``[0, T * topk)``. Entries of inactive tiles and padding rows are read but
    masked out, so they may hold any value. ``out`` must not overlap any input; this
    is the caller's responsibility and is not checked.
    """
    major, minor = get_compute_capability(a.device)
    if major != 9:
        raise ValueError(
            "sm90_fp8_contiguous_grouped_gemm_finalize_fusion requires SM90, got "
            f"SM{major}{minor}"
        )
    if a.dtype != torch.float8_e4m3fn or w2_weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"a and w2_weight must be float8_e4m3fn, got {a.dtype}, {w2_weight.dtype}"
        )
    if out.dtype != torch.bfloat16:
        raise ValueError(f"out must be bfloat16, got {out.dtype}")
    if (
        a_scale.dtype != torch.float32
        or w2_scale.dtype != torch.float32
        or token_final_scales.dtype != torch.float32
    ):
        raise ValueError("a_scale, w2_scale and token_final_scales must be float32")

    if isinstance(topk, bool) or not isinstance(topk, int) or topk < 1:
        raise ValueError(f"topk must be a positive int, got {topk!r}")
    routing_maps = (
        tile_idx_to_expert_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
    )
    if any(t.dtype != torch.int32 for t in routing_maps):
        raise ValueError("the routing maps must be int32")

    permuted_m, k = a.shape
    num_experts, hidden, w_k = w2_weight.shape
    num_tokens = token_final_scales.shape[0]
    if w_k != k:
        raise ValueError(f"K mismatch: a has {k}, w2_weight has {w_k}")
    if tuple(token_final_scales.shape) != (num_tokens, topk):
        raise ValueError(
            f"token_final_scales shape {tuple(token_final_scales.shape)} != "
            f"({num_tokens}, {topk})"
        )
    if tuple(out.shape) != (num_tokens, hidden):
        raise ValueError(f"out shape {tuple(out.shape)} != ({num_tokens}, {hidden})")
    if tuple(a_scale.shape) != (permuted_m,) or tuple(w2_scale.shape) != (
        num_experts,
        hidden,
    ):
        raise ValueError(
            f"a_scale must be [{permuted_m}] and w2_scale [{num_experts}, {hidden}]"
        )
    map_shapes = [tuple(t.shape) for t in routing_maps]
    n_tiles = (permuted_m + MOE_SORT_TILE - 1) // MOE_SORT_TILE
    if map_shapes != [(n_tiles,), (n_tiles,), (permuted_m,), (1,)]:
        raise ValueError(
            f"routing map shapes {map_shapes} != "
            f"[({n_tiles},), ({n_tiles},), ({permuted_m},), (1,)]"
        )
    device = a.get_device()
    tensors = (a, w2_weight, *routing_maps, token_final_scales, out, a_scale, w2_scale)
    if any(
        not t.is_cuda or t.get_device() != device or not t.is_contiguous()
        for t in tensors
    ):
        raise ValueError("all tensors must be contiguous and on the same CUDA device")
    a_ptr, w2_ptr, out_ptr = a.data_ptr(), w2_weight.data_ptr(), out.data_ptr()
    if (a_ptr | w2_ptr | out_ptr) % 16:
        raise ValueError("a, w2_weight and out must be 16-byte aligned")
    if num_tokens == 0:
        return out
    if permuted_m == 0:
        return out.zero_()

    config = select_config(
        num_tokens, topk, k, hidden, _l2_bytes(device), enable_pdl=enable_pdl
    )
    reason = unsupported_reason(config, num_tokens, permuted_m, hidden, k, num_experts)
    if reason is not None:
        raise ValueError(
            "sm90_fp8_contiguous_grouped_gemm_finalize_fusion cannot implement this "
            f"problem: {reason}"
        )

    # per-call workspaces, rewritten by the prep kernel
    zero_counters = torch.empty(
        (2 * MAX_COLUMN_GROUPS,), dtype=torch.int32, device=a.device
    )
    row_token = torch.empty((permuted_m,), dtype=torch.int32, device=a.device)
    row_scale = torch.empty((permuted_m,), dtype=torch.float32, device=a.device)
    addresses = (
        a_ptr,
        w2_ptr,
        out_ptr,
        tile_idx_to_expert_idx.data_ptr(),
        tile_idx_to_mn_limit.data_ptr(),
        permuted_idx_to_expanded_idx.data_ptr(),
        num_non_exiting_tiles.data_ptr(),
        token_final_scales.data_ptr(),
        a_scale.data_ptr(),
        w2_scale.data_ptr(),
        zero_counters.data_ptr(),
        row_token.data_ptr(),
        row_scale.data_ptr(),
    )
    # probe, compile and launch on the tensors' device, which need not be the current
    # one
    with torch.cuda.device(device):
        # persistent grid; get_max_active_clusters falls back to the SM count when its
        # probe fails, hence the clamp
        n_clusters = min(
            get_max_active_clusters(CLUSTER_N), get_num_sm(a.device) // CLUSTER_N
        )
        dims = (permuted_m, hidden, k, num_experts, num_tokens, n_clusters)
        stream = torch.cuda.current_stream().cuda_stream
        compiled = _get_compiled_kernel(config, addresses, dims, stream)
        compiled(*addresses, *dims, stream)
    return out
