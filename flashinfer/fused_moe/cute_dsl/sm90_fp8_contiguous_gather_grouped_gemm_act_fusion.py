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

Host wrapper for the SM90 FP8 MoE GEMM1: gather grouped GEMM + fused gated activation
(GeGLU-tanh or SwiGLU) + FP8 quantization of the output (the A operand of the FP8
GEMM2).
"""

import functools
from typing import Any, Dict, Tuple

import cuda.bindings.driver as cuda
import torch

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr

from ...cute_dsl.utils import get_max_active_clusters, get_num_sm
from ...tllm_enums import ActivationType
from ...utils import get_compute_capability
from .hopper.contiguous_gather_grouped_gemm_act_fusion_fp8 import (
    CLUSTER_SHAPE_MN,
    MOE_SORT_TILE,
    Sm90Fp8PermutedRowQuantKernel,
    Sm90Fp8ContiguousGatherGroupedGemmActFusionKernel,
    Sm90Fp8GatherActFusionConfig,
    normalize_activation_type,
    select_config,
    unsupported_reason,
)


@functools.cache
def _gemm1_max_active_clusters(device_index: int) -> int:
    """GEMM1's persistent grid size in clusters on the current device (``device_index``
    keys the cache): the clusters that fit."""
    cluster_size = CLUSTER_SHAPE_MN[0] * CLUSTER_SHAPE_MN[1]
    n_sms = get_num_sm(torch.device("cuda", device_index))
    # get_max_active_clusters falls back to the SM count when its probe fails, hence the
    # clamp.
    fit = min(get_max_active_clusters(cluster_size), n_sms // cluster_size)
    return max(1, fit)


_gather_kernel_cache: Dict[Tuple, Any] = {}

# dtype and alignment of GEMM1's pointer arguments, in launch order
_GEMM1_POINTERS = (
    (cutlass.Float8E4M3FN, 16),  # x
    (cutlass.Float8E4M3FN, 16),  # w1_weight
    (cutlass.BFloat16, 16),  # h
    (cutlass.Int32, 4),  # tile_idx_to_expert_idx
    (cutlass.Int32, 4),  # tile_idx_to_mn_limit
    (cutlass.Int32, 4),  # permuted_idx_to_expanded_idx
    (cutlass.Int32, 4),  # num_non_exiting_tiles
    (cutlass.Float32, 4),  # x_scale
    (cutlass.Float32, 4),  # w13_scale
)


def _get_compiled_gather_kernel(
    config: Sm90Fp8GatherActFusionConfig,
    n: int,
    k: int,
    num_experts: int,
    addresses: Tuple[int, ...],
    dims: Tuple[int, int],
    stream: int,
) -> Any:
    """Get or compile one GEMM1 specialization; N, K, E (model constants) and ``config``
    form the process-local compile key.

    Compiled as a TVM-FFI function: a launch passes the raw addresses (the 9 pointers),
    the token counts (T, P) and the stream handle, so the pointer objects built here are
    compile-time examples only."""
    cache_key = ((n, k, num_experts), config)
    compiled = _gather_kernel_cache.get(cache_key)
    if compiled is not None:
        return compiled
    gmem = cute.AddressSpace.gmem
    ptrs = [
        make_ptr(dtype, address, gmem, assumed_align=align)
        for (dtype, align), address in zip(_GEMM1_POINTERS, addresses, strict=True)
    ]
    gemm = Sm90Fp8ContiguousGatherGroupedGemmActFusionKernel(config, n, k, num_experts)
    compiled = cute.compile(
        gemm.wrapper,
        *ptrs,
        *dims,
        max_active_clusters=config.max_active_clusters,
        stream=cuda.CUstream(stream),
        options="--enable-tvm-ffi",
    )
    _gather_kernel_cache[cache_key] = compiled
    return compiled


# argument types of the row quantization's launch: h, a2, a2_scale, mn_limit, num_tiles,
# M tiles
_ROW_QUANT_ARG_TYPES = (cutlass.Int64,) * 5 + (cutlass.Int32,)

_row_quant_cache: Dict[int, Any] = {}


def _get_compiled_row_quant(n_cols: int, args: Tuple[int, ...], stream: int) -> Any:
    """Get or compile the row quantization for ``n_cols`` = I (TVM-FFI; launched with
    raw ints and the stream)."""
    fn = _row_quant_cache.get(n_cols)
    if fn is None:
        fn = _row_quant_cache[n_cols] = cute.compile(
            Sm90Fp8PermutedRowQuantKernel(n_cols),
            *(t(a) for t, a in zip(_ROW_QUANT_ARG_TYPES, args, strict=True)),
            cuda.CUstream(stream),
            options="--enable-tvm-ffi",
        )
    return fn


def _run_fc1(
    x,
    x_scale,
    w1_weight,
    w1_scale,
    tile_idx_to_expert_idx,
    tile_idx_to_mn_limit,
    permuted_idx_to_expanded_idx,
    num_non_exiting_tiles,
    a2,
    a2_scale,
    topk,
    activation_type,
    h,
):
    """Launch GEMM1 (FP8 gather grouped GEMM + activation into the BF16 workspace ``h``
    [P, I]) and the row quantization (``h`` -> ``a2``, ``a2_scale``, padding rows 0 / 0)
    back to back on x's current stream. No input checks (see the public entry); call
    with x's device current."""
    permuted_m, inter = a2.shape
    orig_m, k = x.shape
    num_local_experts, n, _ = w1_weight.shape
    stream = torch.cuda.current_stream(x.device).cuda_stream
    gemm_addresses = (
        x.data_ptr(),
        w1_weight.data_ptr(),
        h.data_ptr(),
        tile_idx_to_expert_idx.data_ptr(),
        tile_idx_to_mn_limit.data_ptr(),
        permuted_idx_to_expanded_idx.data_ptr(),
        num_non_exiting_tiles.data_ptr(),
        x_scale.data_ptr(),
        w1_scale.data_ptr(),
    )
    gemm_dims = (orig_m, permuted_m)
    config = select_config(
        inter,
        int(topk),
        _gemm1_max_active_clusters(x.device.index),
        activation_type=activation_type,
    )
    gemm_fn = _get_compiled_gather_kernel(
        config, n, k, num_local_experts, gemm_addresses, gemm_dims, stream
    )
    a2_args = (
        h.data_ptr(),
        a2.data_ptr(),
        a2_scale.data_ptr(),
        tile_idx_to_mn_limit.data_ptr(),
        num_non_exiting_tiles.data_ptr(),
        permuted_m // MOE_SORT_TILE,
    )
    a2_fn = _get_compiled_row_quant(inter, a2_args, stream)
    gemm_fn(*gemm_addresses, *gemm_dims, stream)
    a2_fn(*a2_args, stream)


def _check_inputs(
    x,
    x_scale,
    w1_weight,
    w1_scale,
    tile_idx_to_expert_idx,
    tile_idx_to_mn_limit,
    permuted_idx_to_expanded_idx,
    num_non_exiting_tiles,
    a2,
    a2_scale,
    topk,
    activation_type,
) -> None:
    """Metadata checks of the public entry: types, activation, device, dtypes, ranks,
    shapes, contiguity, alignment, overlap."""
    if isinstance(topk, bool) or not isinstance(topk, int) or topk < 1:
        raise ValueError(f"topk must be a positive int, got {topk!r}")
    normalize_activation_type(activation_type)
    tensors = {
        "x": (x, torch.float8_e4m3fn, 2),
        "x_scale": (x_scale, torch.float32, 1),
        "w1_weight": (w1_weight, torch.float8_e4m3fn, 3),
        "w1_scale": (w1_scale, torch.float32, 2),
        "tile_idx_to_expert_idx": (tile_idx_to_expert_idx, torch.int32, 1),
        "tile_idx_to_mn_limit": (tile_idx_to_mn_limit, torch.int32, 1),
        "permuted_idx_to_expanded_idx": (permuted_idx_to_expanded_idx, torch.int32, 1),
        "num_non_exiting_tiles": (num_non_exiting_tiles, torch.int32, 1),
        "a2": (a2, torch.float8_e4m3fn, 2),
        "a2_scale": (a2_scale, torch.float32, 1),
    }
    if not isinstance(x, torch.Tensor) or x.device.type != "cuda":
        raise ValueError("x must be a CUDA tensor")
    device = x.device
    byte_ranges = {}
    for name, (t, dtype, rank) in tensors.items():
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor")
        if t.device != device:
            raise ValueError(f"{name} is on {t.device}, expected x's device {device}")
        if t.dtype != dtype or t.dim() != rank:
            raise ValueError(
                f"{name} must be a {rank}-D {dtype} tensor, got {t.dim()}-D {t.dtype}"
            )
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        ptr = t.data_ptr()
        byte_ranges[name] = (ptr, ptr + t.nbytes)
    num_tokens, hidden = x.shape
    num_experts, n, w_hidden = w1_weight.shape
    permuted_m, inter = a2.shape
    expected = {
        "x_scale": (num_tokens,),
        "w1_weight": (num_experts, 2 * inter, hidden),
        "w1_scale": (num_experts, 2 * inter),
        "tile_idx_to_expert_idx": (permuted_m // MOE_SORT_TILE,),
        "tile_idx_to_mn_limit": (permuted_m // MOE_SORT_TILE,),
        "permuted_idx_to_expanded_idx": (permuted_m,),
        "num_non_exiting_tiles": (1,),
        "a2_scale": (permuted_m,),
    }
    if permuted_m % MOE_SORT_TILE:
        raise ValueError(
            f"a2 rows P = {permuted_m} must be a multiple of the moe_sort tile "
            f"{MOE_SORT_TILE}"
        )
    for name, shape in expected.items():
        if tuple(tensors[name][0].shape) != shape:
            raise ValueError(
                f"{name} shape {tuple(tensors[name][0].shape)} != {shape} "
                f"(T = {num_tokens}, H = {hidden}, E = {num_experts}, I = {inter}, "
                f"P = {permuted_m})"
            )
    for name in ("x", "w1_weight", "a2"):
        if byte_ranges[name][0] % 16:
            raise ValueError(f"{name} must be 16-byte aligned")
    # Outputs must not alias each other or any input (the row quantization reads the
    # routing maps while it writes).
    for out_name in ("a2", "a2_scale"):
        lo, hi = byte_ranges[out_name]
        if lo == hi:
            continue
        for name, (t_lo, t_hi) in byte_ranges.items():
            if name != out_name and t_lo < hi and lo < t_hi:
                raise ValueError(f"{out_name} overlaps {name}")
    major, minor = get_compute_capability(x.device)
    if major != 9:
        raise ValueError(
            "sm90_fp8_contiguous_gather_grouped_gemm_act_fusion requires SM90, got "
            f"SM{major}{minor}"
        )


def sm90_fp8_contiguous_gather_grouped_gemm_act_fusion(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w1_weight: torch.Tensor,
    w1_scale: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    a2: torch.Tensor,
    a2_scale: torch.Tensor,
    *,
    topk: int,
    activation_type: int = ActivationType.GegluTanh.value,
) -> None:
    """MoE GEMM1 on SM90 with FP8 inputs: gather grouped GEMM, gated activation and
    per-row FP8 quantization of the result, the A operand of the FP8 GEMM2
    (``sm90_fp8_contiguous_grouped_gemm_finalize_fusion``). Writes ``a2`` and
    ``a2_scale``.

    For every valid row ``r`` of the ``moe_sort`` layout, with token
    ``t = permuted_idx_to_expanded_idx[r] // topk`` and local expert
    ``e = tile_idx_to_expert_idx[r // 128]``::

        acc         = (x[t] * x_scale[t]) @ (w1_weight[e] * w1_scale[e][:, None]).T
        up, gate    = acc[64 j : 64 j + 32], acc[64 j + 32 : 64 j + 64]
        h           = bf16(act(gate) * up)
        a2_scale[r] = max(max(|h|) / 448, 1 / (448 * 512))
        a2[r]       = e4m3(h * rcp_approx(a2_scale[r]))

    ``acc`` has 2I values; block ``j < I / 32`` gives columns ``32 j : 32 j + 32`` of
    ``h``. ``act`` is ``gelu_tanh`` (GeGLU-tanh) or ``silu`` (SwiGLU), selected by
    ``activation_type``. The E4M3 conversion rounds to nearest even and saturates.

    The first line is the algebraic form: the FP8 WGMMA accumulates
    ``x[t] @ w1_weight[e].T`` in its FP32 accumulator across the whole K loop, with
    no periodic accumulation in separate FP32 registers (the fast accumulation of
    ``torch._scaled_mm(..., use_fast_accum=True)``), and both scales multiply the
    accumulator afterwards. Rows that are not valid (inactive tiles, rows
    at or beyond ``tile_idx_to_mn_limit``) get ``a2 = 0`` and ``a2_scale = 0``. Results
    are bitwise reproducible. The op runs on the inputs' device and that device's
    current stream, and allocates its workspaces per call (h, ``2 * P * I`` bytes).

    Parameters
    ----------
    x : torch.Tensor
        ``[T, H]`` float8_e4m3fn activations in token order (``H`` a multiple of 16).
    x_scale : torch.Tensor
        ``[T]`` float32, the per-token dequantization scale of ``x``.
    w1_weight : torch.Tensor
        ``[E, 2I, H]`` float8_e4m3fn expert weights with up and gate rows interleaved
        per 32 rows: ``[up 0:32, gate 0:32, up 32:64, ...]`` (convert a ``[gate; up]``
        weight before the call; ``I`` a multiple of 32).
    w1_scale : torch.Tensor
        ``[E, 2I]`` float32, the per-row dequantization scale of ``w1_weight``, in the
        same row order.
    tile_idx_to_expert_idx : torch.Tensor
        ``[P / 128]`` int32: local expert of each active 128-row tile.
    tile_idx_to_mn_limit : torch.Tensor
        ``[P / 128]`` int32: for each active tile, the end (exclusive) of its valid rows
        as an absolute permuted row index.
    permuted_idx_to_expanded_idx : torch.Tensor
        ``[P]`` int32: valid row -> ``token * topk + slot``.
    num_non_exiting_tiles : torch.Tensor
        ``[1]`` int32: number of active tiles, the leading tiles of the layout.
    a2 : torch.Tensor
        ``[P, I]`` float8_e4m3fn output.
    a2_scale : torch.Tensor
        ``[P]`` float32 output, the per-row dequantization scale of ``a2``.
    topk : int
        Routes per token (``moe_sort``'s ``top_k``).
    activation_type : int
        ``ActivationType.GegluTanh`` (default) or ``ActivationType.Swiglu`` (plain
        SwiGLU: ``silu(gate) * up``).

    Notes ----- Checked on every call: SM90, ``topk`` (a positive int),
    ``activation_type`` (one of the two values), dtypes and
    ranks, that every tensor is contiguous and on ``x``'s CUDA device, the shapes of all
    inputs with the routing maps sized for ``P`` rows, 16-byte alignment of ``x``,
    ``w1_weight`` and ``a2``, that the outputs overlap neither each other nor any input,
    and, when ``P > 0``, the kernel's limits (``unsupported_reason``: ``I <= 16384`` and
    32-bit index bounds). ``P = 0`` returns without a launch; ``T = 0`` with ``P > 0``
    (no token routes anywhere) zeroes ``a2`` and ``a2_scale`` once the limits pass. The
    routing maps' values are trusted, as ``moe_sort`` writes them for this ``P`` with
    128-row tiles: ``0 <= num_non_exiting_tiles <= P / 128``; for active tile ``i``, an
    expert id in ``[0, E)`` and a row limit in ``[128 i, 128 (i + 1)]``; for valid rows,
    an expanded index in ``[0, T * topk)``. Padding rows' entries of
    ``permuted_idx_to_expanded_idx`` are not used as indices, so they may hold any
    value. Inputs and intermediate values must be finite.
    """
    _check_inputs(
        x,
        x_scale,
        w1_weight,
        w1_scale,
        tile_idx_to_expert_idx,
        tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx,
        num_non_exiting_tiles,
        a2,
        a2_scale,
        topk,
        activation_type,
    )
    num_tokens, hidden = x.shape
    num_experts, n, _ = w1_weight.shape
    permuted_m, inter = a2.shape
    if permuted_m == 0:
        return
    reason = unsupported_reason(num_tokens, hidden, n, num_experts, permuted_m, topk)
    if reason is not None:
        raise ValueError(
            "sm90_fp8_contiguous_gather_grouped_gemm_act_fusion cannot implement "
            f"this problem: {reason}"
        )
    with torch.cuda.device(x.device):
        if num_tokens == 0:
            # No token routes anywhere: every row is padding (GEMM1 would otherwise read
            # x_scale[0]).
            a2.zero_()
            a2_scale.zero_()
            return
        h = torch.empty((permuted_m, inter), dtype=torch.bfloat16, device=x.device)
        _run_fc1(
            x,
            x_scale,
            w1_weight,
            w1_scale,
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            permuted_idx_to_expanded_idx,
            num_non_exiting_tiles,
            a2,
            a2_scale,
            topk,
            activation_type,
            h,
        )
