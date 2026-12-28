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

Recurrent KDA (Kimi Delta Attention) decode kernels using CuTe DSL for SM100.

Supports single-token decode and fused speculative-token updates with
per-key-dimension gating.
Stored state S[V,K] is updated via:
S = S @ diag(g_exp) + beta * outer(v - S @ k, k)
Output: o = S @ q

Inputs:  q,k [B,T,H,K]  v,g [B,T,HV,K]  beta [B,T,HV]
State:   [N,HV,V,K] bf16 or fp32, updated in-place with optional separate initial source
Output:  o [B,T,HV,V]

Supports GQA (H != HV), cu_seqlens for variable-length batches, and
compile-time gate modes (pre-computed, softplus, lower_bound * sigmoid).

The host wrapper makes one architecture decision. Single-token workloads with
at least 128 sequence-heads use the latency-efficient one-warp kernel. Smaller
single-token grids and all multi-token workloads use the grouped-CTA kernel,
which amortizes token preprocessing across its V-column tile.
"""

import functools
import math
import os
from typing import Callable, Literal, Optional, cast

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
import torch
from cutlass._mlir.dialects import arith as mlir_arith
from cutlass._mlir.dialects import math as mlir_math
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.utils import SmemAllocator
import tvm_ffi  # noqa: F401 -- TVM FFI required for zero-overhead kernel dispatch

from ..jit.cake_kda_decode import (
    CAKE_KDA_DECODE_DIRECT_VARIANTS,
    CakeKDADecodeTarget,
    CakeKDADecodeVariant,
    get_cake_kda_decode_module,
)
from ..jit.flash_kda_decode import (
    FLASH_KDA_DECODE_DIRECT_VARIANTS,
    FlashKDADecodeTarget,
    FlashKDADecodeVariant,
    get_flash_kda_decode_module,
)
from ..jit.cpp_ext import is_cuda_version_at_least
from ..jit.cute_dsl_core import build_and_load_cute_dsl_kernel
from .packed_kda_decode_cute import launch_unpacked_kda_decode_cute
from ..gdn_kernels.cute_dsl_cache_naming import (
    make_kernel_name,
    persist_cute_dsl_compile,
)
from ..utils import get_compute_capability

FlashKDADecodeDeviceArch = Literal["sm100a", "sm103a"]

_FLASH_KDA_DECODE_ARCH_BY_COMPUTE_CAPABILITY: dict[
    tuple[int, int], FlashKDADecodeDeviceArch
] = {
    (10, 0): "sm100a",
    (10, 3): "sm103a",
}

# ==============================================================================
# CONSTANTS
# ==============================================================================
# One-warp dot-product evaluation schedules. Both remain active specializations:
# the balanced tree minimizes dependency depth at low-grid row-8 shapes, while
# dual accumulators expose more instruction-level parallelism elsewhere.
DOT_REDUCTION_TREE = 0
DOT_REDUCTION_DUAL_ACCUM = 1

# This threshold applies to both D64 and D128. Sequence-heads express available
# one-warp grid parallelism without a head-dimension or benchmark-row table.
ONE_WARP_MIN_SEQUENCE_HEADS = 128

# T=1 fast path: eligible decode calls are routed to the pipelined packed-KDA
# kernel (flashinfer.kda_kernels.packed_kda_decode_cute), which indexes the
# state pool in-kernel instead of gathering/scattering slots on the host.
# Toggle with FLASHINFER_KDA_T1_FAST_PATH=0 (default: enabled).
_T1_FAST_PATH_HEADS = 12
_T1_FAST_PATH_HEAD_DIM = 128
_T1_FAST_PATH_LOWER_BOUND = -5.0


@functools.cache
def _t1_fast_path_dummy_params(device_index: int):
    """Placeholder A_log/dt_bias for the pre-computed gate convention (the
    kernel signature keeps them; the precomputed variant never reads them)."""
    device = torch.device("cuda", device_index)
    return (
        torch.zeros(_T1_FAST_PATH_HEADS, dtype=torch.float32, device=device),
        torch.zeros(
            _T1_FAST_PATH_HEADS * _T1_FAST_PATH_HEAD_DIM,
            dtype=torch.float32,
            device=device,
        ),
    )


def _t1_fast_path_mode(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    scale,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel,
    use_gate_in_kernel,
    lower_bound,
    cu_seqlens,
    ssm_state_indices,
    num_spec_tokens,
    num_accepted_tokens,
    output,
    initial_state_source,
    beta_is_logit,
):
    """Return "raw", "precomputed", or None when not eligible."""
    H = _T1_FAST_PATH_HEADS
    K = _T1_FAST_PATH_HEAD_DIM
    if os.environ.get("FLASHINFER_KDA_T1_FAST_PATH", "1") != "1":
        return None
    if not use_qk_l2norm_in_kernel or output_final_state:
        return None
    if (
        use_gate_in_kernel
        and beta_is_logit
        and lower_bound == _T1_FAST_PATH_LOWER_BOUND
        and A_log is not None
        and dt_bias is not None
    ):
        mode = "raw"
    elif (
        not use_gate_in_kernel
        and not beta_is_logit
        and lower_bound is None
        and dt_bias is None
    ):
        # g is the pre-computed log-space decay; beta is pre-sigmoided.
        mode = "precomputed"
    else:
        return None
    if (
        cu_seqlens is not None
        or num_spec_tokens is not None
        or num_accepted_tokens is not None
        or initial_state_source is not None
    ):
        return None
    if scale is not None and abs(scale - K**-0.5) > 1e-9:
        return None
    if q.shape[1] != 1 or q.shape[2] != H or q.shape[3] != K:
        return None
    if v.shape[2] != H or v.shape[3] != K:
        return None
    B = q.shape[0]
    # The kernel reads each row as one contiguous [H, K] block (any row
    # stride), and needs the pool + a 1-D slot map it can index in-kernel.
    for t in (q, k, v, g):
        if t.stride(3) != 1 or t.stride(2) != K:
            return None
    if beta.stride(2) != 1:
        return None
    if (
        initial_state is None
        or initial_state.dtype != torch.bfloat16
        or initial_state.ndim != 4
        or initial_state.shape[1:] != (H, K, K)
        or tuple(initial_state.stride()[1:]) != (K * K, K, 1)
        or initial_state.stride(0) < H * K * K
    ):
        return None
    if (
        ssm_state_indices is None
        or ssm_state_indices.ndim != 1
        or ssm_state_indices.dtype != torch.int32
        or ssm_state_indices.shape[0] != B
        or not ssm_state_indices.is_contiguous()
    ):
        return None
    if mode == "raw":
        if A_log.shape != (H,) or not A_log.is_contiguous():
            return None
        if dt_bias.numel() != H * K or not dt_bias.is_contiguous():
            return None
    if output is not None and (
        output.dtype != torch.bfloat16
        or output.shape != (B, 1, H, K)
        or not output.is_contiguous()
    ):
        return None
    if get_compute_capability(q.device) not in ((10, 0), (10, 3), (10, 7)):
        return None
    if not is_cuda_version_at_least("12.8"):
        return None
    return mode


# ==============================================================================
# SHARED HELPER FUNCTIONS
# ==============================================================================


@cute.jit
def compute_gate_value(
    g_val,
    k_idx,
    A_log_val,
    gDtBias,
    h_K_offset,
    lower_bound_val,
    USE_GATE_IN_KERNEL: cutlass.Constexpr[int],
    HAS_DT_BIAS: cutlass.Constexpr[int],
    USE_LOWER_BOUND: cutlass.Constexpr[int],
):
    """Compute one exp(gate) value in registers.

    When USE_GATE_IN_KERNEL=0: g is pre-computed log-space gate, just exp it.
    When USE_GATE_IN_KERNEL=1, USE_LOWER_BOUND=0:
        g_log = -exp(A_log) * softplus(g + dt_bias); return exp(g_log)
    When USE_GATE_IN_KERNEL=1, USE_LOWER_BOUND=1:
        g_log = lower_bound * sigmoid(exp(A_log) * (g + dt_bias)); return exp(g_log)

    Args:
        g_val: raw or log-space gate scalar
        k_idx: K-dimension index for the optional dt_bias load
        A_log_val: exp(A_log) for this head (Float32), precomputed outside
        gDtBias: dt_bias tensor [H*K] Float32 (or dummy if HAS_DT_BIAS=0)
        h_K_offset: query_head_idx * K offset into dt_bias
        lower_bound_val: lower bound float (negative, e.g. -5.0)
        USE_GATE_IN_KERNEL: 0 = pre-computed gate, 1 = in-kernel gate
        HAS_DT_BIAS: 0 = no dt_bias, 1 = add dt_bias
        USE_LOWER_BOUND: 0 = softplus formula, 1 = lower_bound * sigmoid formula

    The optional dt_bias load remains at the token-local gate computation site.
    """
    if USE_GATE_IN_KERNEL == 1:
        if HAS_DT_BIAS == 1:
            g_val = g_val + gDtBias[h_K_offset + k_idx].to(cutlass.Float32)
        if USE_LOWER_BOUND == 1:
            LOG2_E = cutlass.Float32(1.4426950408889634)
            neg_A_log2e = -A_log_val * LOG2_E
            lb_log2e = lower_bound_val * LOG2_E
            one = cutlass.Float32(1.0)
            fm = mlir_arith.FastMathFlags.fast
            one_ir = one.ir_value()
            neg_A_ir = neg_A_log2e.ir_value()
            lb_ir = lb_log2e.ir_value()
            ag = mlir_arith.mulf(neg_A_ir, g_val.ir_value(), fastmath=fm)
            exp_neg = mlir_math.exp2(ag, fastmath=fm)
            denom = mlir_arith.addf(one_ir, exp_neg, fastmath=fm)
            sig = mlir_arith.divf(one_ir, denom, fastmath=fm)
            ls = mlir_arith.mulf(lb_ir, sig, fastmath=fm)
            g_val = mlir_math.exp2(ls, fastmath=fm)
        else:
            exp_g = cute.exp(g_val, fastmath=True)
            one = cutlass.Float32(1.0)
            log2_v = cute.log2(one + exp_g, fastmath=True)
            g_val = cute.exp2(-A_log_val * log2_v, fastmath=True)
    else:
        g_val = cute.exp(g_val, fastmath=True)
    return g_val


# ==============================================================================
# REGISTER-TILE KERNEL
# ==============================================================================


@cute.jit
def _dot8_row(lhs, row, rhs, reduction_schedule: cutlass.Constexpr[int]):
    """Evaluate an eight-element dot product with the selected dependency graph."""
    if cutlass.const_expr(reduction_schedule == DOT_REDUCTION_DUAL_ACCUM):
        even = lhs[row, 0] * rhs[0]
        odd = lhs[row, 1] * rhs[1]
        for pair in cutlass.range_constexpr(1, 4):
            i = 2 * pair
            even = lhs[row, i] * rhs[i] + even
            odd = lhs[row, i + 1] * rhs[i + 1] + odd
        return even + odd
    return (
        (lhs[row, 0] * rhs[0] + lhs[row, 1] * rhs[1])
        + (lhs[row, 2] * rhs[2] + lhs[row, 3] * rhs[3])
    ) + (
        (lhs[row, 4] * rhs[4] + lhs[row, 5] * rhs[5])
        + (lhs[row, 6] * rhs[6] + lhs[row, 7] * rhs[7])
    )


@cute.jit
def _reduce_k_group(value, HEAD_DIM: cutlass.Constexpr[int]):
    """Reduce one partial dot product across the lanes that partition K."""
    if cutlass.const_expr(HEAD_DIM == 64):
        for offset in [4, 2, 1]:
            value = value + cute.arch.shuffle_sync_bfly(
                value, offset=offset, mask=0xFFFFFFFF
            )
    else:
        for offset in [8, 4, 2, 1]:
            value = value + cute.arch.shuffle_sync_bfly(
                value, offset=offset, mask=0xFFFFFFFF
            )
    return value


@cute.kernel
def recurrent_kda_decode_kernel(
    gQ: cute.Tensor,
    gK: cute.Tensor,
    gV: cute.Tensor,
    gG: cute.Tensor,
    gBeta: cute.Tensor,
    gH: cute.Tensor,
    gInitialStateSource: cute.Tensor,
    gInitialStateIndices: cute.Tensor,
    gO: cute.Tensor,
    gALog: cute.Tensor,
    gDtBias: cute.Tensor,
    gCuSeqlens: cute.Tensor,
    gSsmStateIndices: cute.Tensor,
    gNumAcceptedTokens: cute.Tensor,
    scale: cutlass.Float32,
    eps: cutlass.Float32,
    lower_bound: cutlass.Float32,
    HEAD_DIM: cutlass.Constexpr[int],
    USE_QK_L2NORM: cutlass.Constexpr[int],
    USE_GATE_IN_KERNEL: cutlass.Constexpr[int],
    HAS_DT_BIAS: cutlass.Constexpr[int],
    USE_LOWER_BOUND: cutlass.Constexpr[int],
    USE_CU_SEQLENS: cutlass.Constexpr[int],
    NUM_TOKENS: cutlass.Constexpr[int],
    TILE_ROWS: cutlass.Constexpr[int],
    DOT_REDUCTION_SCHEDULE: cutlass.Constexpr[int],
    HAS_INITIAL_STATE_SOURCE: cutlass.Constexpr[int],
    BETA_IS_LOGIT: cutlass.Constexpr[int],
    ZERO_PADDED_OUTPUT: cutlass.Constexpr[int],
    HAS_NUM_ACCEPTED_TOKENS: cutlass.Constexpr[int],
):
    """One warp owns a [TILE_ROWS V, HEAD_DIM K] tile in registers.

    Lanes partition K into contiguous eight-element vectors; the remaining lane
    groups partition V rows. State I/O uses 128-bit autovectorized copies.
    TILE_ROWS is 8, 16, or 32.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()

    HV = cutlass.Int32(gV.shape[2])
    H = cutlass.Int32(gQ.shape[2])
    NUM_V_TILES = HEAD_DIM // TILE_ROWS
    v_tile_idx = bidx % NUM_V_TILES
    bh = bidx // NUM_V_TILES
    value_head_idx = bh % HV
    batch_idx = bh // HV
    query_head_idx = value_head_idx // (HV // H)
    v_offset = v_tile_idx * TILE_ROWS

    K_LANES = HEAD_DIM // 8
    V_LANES = 32 // K_LANES
    VALUES_PER_THREAD = HEAD_DIM // 32
    k_lane = tidx % K_LANES
    v_lane = tidx // K_LANES

    token_base_offset = cutlass.Int32(0)
    seq_len = cutlass.Int32(1)
    if USE_CU_SEQLENS == 1:
        token_base_offset = gCuSeqlens[batch_idx].to(cutlass.Int32)
        seq_len = gCuSeqlens[batch_idx + 1].to(cutlass.Int32) - token_base_offset
    if ZERO_PADDED_OUTPUT == 1 and tidx < TILE_ROWS:
        padded_o_head = gO[(0, batch_idx, value_head_idx, None)]
        padded_o_head[v_offset + tidx] = cutlass.BFloat16(0.0)

    init_seq_idx = batch_idx
    if USE_CU_SEQLENS == 1:
        init_raw_slot = gSsmStateIndices[batch_idx * NUM_TOKENS].to(cutlass.Int32)
        if NUM_TOKENS > 1 and HAS_NUM_ACCEPTED_TOKENS == 1:
            nat_raw = gNumAcceptedTokens[batch_idx].to(cutlass.Int32)
            nat_offset = nat_raw - 1
            nat_offset = cutlass.Int32(0) if nat_offset < 0 else nat_offset
            nat_offset = (
                cutlass.Int32(NUM_TOKENS - 1)
                if nat_offset >= NUM_TOKENS
                else nat_offset
            )
            init_raw_slot = gSsmStateIndices[batch_idx * NUM_TOKENS + nat_offset].to(
                cutlass.Int32
            )
        init_seq_idx = cutlass.Int32(0) if init_raw_slot < 0 else init_raw_slot

    h_read = gH[(init_seq_idx, value_head_idx, None, None)]
    if HAS_INITIAL_STATE_SOURCE == 1:
        source_raw_slot = gInitialStateIndices[batch_idx].to(cutlass.Int32)
        source_seq_idx = cutlass.Int32(0) if source_raw_slot < 0 else source_raw_slot
        h_read = gInitialStateSource[(source_seq_idx, value_head_idx, None, None)]

    h_layout = cute.make_layout((TILE_ROWS // V_LANES, 8), stride=(8, 1))
    vec8_layout = cute.make_layout((8,), stride=(1,))
    src_layout = cute.make_layout((VALUES_PER_THREAD,), stride=(1,))
    h_reg = cute.make_rmem_tensor(h_layout, cutlass.Float32)
    h_bf16 = cute.make_rmem_tensor(vec8_layout, gH.element_type)
    q_src = cute.make_rmem_tensor(src_layout, cutlass.Float32)
    k_src = cute.make_rmem_tensor(src_layout, cutlass.Float32)
    gate_src = cute.make_rmem_tensor(src_layout, cutlass.Float32)
    q_bf16 = cute.make_rmem_tensor(src_layout, cutlass.BFloat16)
    k_bf16 = cute.make_rmem_tensor(src_layout, cutlass.BFloat16)
    gate_bf16 = cute.make_rmem_tensor(src_layout, cutlass.BFloat16)
    q_reg = cute.make_rmem_tensor(vec8_layout, cutlass.Float32)
    k_reg = cute.make_rmem_tensor(vec8_layout, cutlass.Float32)
    gate_reg = cute.make_rmem_tensor(vec8_layout, cutlass.Float32)

    for j in cutlass.range_constexpr(TILE_ROWS // V_LANES):
        v_idx = v_offset + v_lane + V_LANES * j
        h_tile = cute.local_tile(h_read, (1, 8), (v_idx, k_lane))
        cute.autovec_copy(h_tile, h_bf16)
        for i in cutlass.range_constexpr(8):
            h_reg[j, i] = h_bf16[i].to(cutlass.Float32)

    A_log_val = cutlass.Float32(0.0)
    h_K_offset = query_head_idx * HEAD_DIM
    if USE_GATE_IN_KERNEL == 1:
        A_log_val = cute.exp(gALog[query_head_idx].to(cutlass.Float32), fastmath=True)

    seq_idx = batch_idx
    is_active = seq_len > 0
    raw_slot = cutlass.Int32(0)
    token_offset = token_base_offset
    beta = cutlass.Float32(0.0)
    v_loaded = cutlass.Float32(0.0)
    q_head = gQ[(0, 0, query_head_idx, None)]
    k_head = gK[(0, 0, query_head_idx, None)]
    gate_head = gG[(0, 0, value_head_idx, None)]
    v_head = gV[(0, 0, value_head_idx, None)]
    o_head = gO[(0, 0, value_head_idx, None)]
    h_out = gH[(batch_idx, value_head_idx, None, None)]

    for token_t in cutlass.range(NUM_TOKENS):
        token_offset = token_base_offset + token_t
        if USE_CU_SEQLENS == 1:
            raw_slot = gSsmStateIndices[batch_idx * NUM_TOKENS + token_t].to(
                cutlass.Int32
            )
            has_token = token_t < seq_len
            is_active = raw_slot >= 0 and has_token
            token_offset = token_offset if has_token else cutlass.Int32(0)
            seq_idx = cutlass.Int32(0) if raw_slot < 0 else raw_slot
        else:
            seq_idx = batch_idx
            is_active = seq_len > 0
        if USE_CU_SEQLENS == 1:
            q_head = gQ[(0, token_offset, query_head_idx, None)]
            k_head = gK[(0, token_offset, query_head_idx, None)]
            gate_head = gG[(0, token_offset, value_head_idx, None)]
            v_head = gV[(0, token_offset, value_head_idx, None)]
            o_head = gO[(0, token_offset, value_head_idx, None)]
            beta = gBeta[(0, token_offset, value_head_idx)].to(cutlass.Float32)
        else:
            q_head = gQ[(batch_idx, 0, query_head_idx, None)]
            k_head = gK[(batch_idx, 0, query_head_idx, None)]
            gate_head = gG[(batch_idx, 0, value_head_idx, None)]
            v_head = gV[(batch_idx, 0, value_head_idx, None)]
            o_head = gO[(batch_idx, 0, value_head_idx, None)]
            beta = gBeta[(batch_idx, 0, value_head_idx)].to(cutlass.Float32)

        if BETA_IS_LOGIT == 1:
            beta = cutlass.Float32(1.0) / (
                cutlass.Float32(1.0) + cute.exp(-beta, fastmath=True)
            )

        q_tile = cute.local_tile(q_head, (VALUES_PER_THREAD,), (tidx,))
        k_tile = cute.local_tile(k_head, (VALUES_PER_THREAD,), (tidx,))
        gate_tile = cute.local_tile(gate_head, (VALUES_PER_THREAD,), (tidx,))
        cute.autovec_copy(q_tile, q_bf16)
        cute.autovec_copy(k_tile, k_bf16)
        cute.autovec_copy(gate_tile, gate_bf16)
        v_loaded = cutlass.Float32(0.0)
        # D128 row-16 hides V latency behind gate/norm work. Other measured
        # specializations are faster with the load left next to its consumer.
        if cutlass.const_expr(HEAD_DIM == 128 and TILE_ROWS == 16):
            if tidx < TILE_ROWS:
                v_loaded = v_head[v_offset + tidx].to(cutlass.Float32)

        for i in cutlass.range_constexpr(VALUES_PER_THREAD):
            k_idx = tidx * VALUES_PER_THREAD + i
            q_src[i] = q_bf16[i].to(cutlass.Float32)
            k_src[i] = k_bf16[i].to(cutlass.Float32)
            gate_src[i] = compute_gate_value(
                gate_bf16[i].to(cutlass.Float32),
                k_idx,
                A_log_val,
                gDtBias,
                h_K_offset,
                lower_bound,
                USE_GATE_IN_KERNEL,
                HAS_DT_BIAS,
                USE_LOWER_BOUND,
            )

        q_sum_sq = cutlass.Float32(0.0)
        k_sum_sq = cutlass.Float32(0.0)
        if HEAD_DIM == 64:
            q_sum_sq = q_src[0] * q_src[0] + q_src[1] * q_src[1]
            k_sum_sq = k_src[0] * k_src[0] + k_src[1] * k_src[1]
        elif cutlass.const_expr(DOT_REDUCTION_SCHEDULE == DOT_REDUCTION_DUAL_ACCUM):
            q_sum_even = q_src[0] * q_src[0]
            q_sum_odd = q_src[1] * q_src[1]
            q_sum_even = q_src[2] * q_src[2] + q_sum_even
            q_sum_odd = q_src[3] * q_src[3] + q_sum_odd
            q_sum_sq = q_sum_even + q_sum_odd
            k_sum_even = k_src[0] * k_src[0]
            k_sum_odd = k_src[1] * k_src[1]
            k_sum_even = k_src[2] * k_src[2] + k_sum_even
            k_sum_odd = k_src[3] * k_src[3] + k_sum_odd
            k_sum_sq = k_sum_even + k_sum_odd
        else:
            q_sum_sq = (q_src[0] * q_src[0] + q_src[1] * q_src[1]) + (
                q_src[2] * q_src[2] + q_src[3] * q_src[3]
            )
            k_sum_sq = (k_src[0] * k_src[0] + k_src[1] * k_src[1]) + (
                k_src[2] * k_src[2] + k_src[3] * k_src[3]
            )
        for offset in [16, 8, 4, 2, 1]:
            q_sum_sq = q_sum_sq + cute.arch.shuffle_sync_bfly(
                q_sum_sq, offset=offset, mask=0xFFFFFFFF
            )
            k_sum_sq = k_sum_sq + cute.arch.shuffle_sync_bfly(
                k_sum_sq, offset=offset, mask=0xFFFFFFFF
            )

        q_scale_factor = scale
        k_scale_factor = cutlass.Float32(1.0)
        if USE_QK_L2NORM == 1:
            q_scale_factor = cute.rsqrt(q_sum_sq + eps, fastmath=True) * scale
            k_scale_factor = cute.rsqrt(k_sum_sq + eps, fastmath=True)
        for i in cutlass.range_constexpr(8):
            source_lane = V_LANES * k_lane + i // VALUES_PER_THREAD
            source_value = i % VALUES_PER_THREAD
            q_reg[i] = (
                cute.arch.shuffle_sync(
                    q_src[source_value], offset=source_lane, mask=0xFFFFFFFF
                )
                * q_scale_factor
            )
            k_reg[i] = (
                cute.arch.shuffle_sync(
                    k_src[source_value], offset=source_lane, mask=0xFFFFFFFF
                )
                * k_scale_factor
            )
            gate_reg[i] = cute.arch.shuffle_sync(
                gate_src[source_value], offset=source_lane, mask=0xFFFFFFFF
            )

        if cutlass.const_expr(HEAD_DIM != 128 or TILE_ROWS != 16):
            if tidx < TILE_ROWS:
                v_loaded = v_head[v_offset + tidx].to(cutlass.Float32)
        for j in cutlass.range_constexpr(TILE_ROWS // V_LANES):
            for i in cutlass.range_constexpr(8):
                h_reg[j, i] = h_reg[j, i] * gate_reg[i]
            pred = _reduce_k_group(
                _dot8_row(h_reg, j, k_reg, DOT_REDUCTION_SCHEDULE), HEAD_DIM
            )

            v_idx = v_offset + v_lane + V_LANES * j
            v_val = cute.arch.shuffle_sync(
                v_loaded, offset=v_lane + V_LANES * j, mask=0xFFFFFFFF
            )
            delta = (v_val - pred) * beta
            for i in cutlass.range_constexpr(8):
                h_reg[j, i] = k_reg[i] * delta + h_reg[j, i]
            out = _reduce_k_group(
                _dot8_row(h_reg, j, q_reg, DOT_REDUCTION_SCHEDULE), HEAD_DIM
            )

            if is_active:
                if k_lane == j:
                    o_head[v_idx] = out.to(cutlass.BFloat16)

        if is_active:
            h_out = gH[(seq_idx, value_head_idx, None, None)]
            for j in cutlass.range_constexpr(TILE_ROWS // V_LANES):
                v_idx = v_offset + v_lane + V_LANES * j
                for i in cutlass.range_constexpr(8):
                    h_bf16[i] = h_reg[j, i].to(gH.element_type)
                h_tile = cute.local_tile(h_out, (1, 8), (v_idx, k_lane))
                cute.autovec_copy(h_bf16, h_tile)


# ==============================================================================
# GROUPED-CTA FALLBACK KERNEL
# ==============================================================================
# This is one coherent register-column implementation for low-grid T=1 and all
# multi-token workloads. It stages token data once per CTA and reuses it across
# the CTA-owned V columns; the public wrapper selects it with one dispatch rule.

GROUPED_LOG2E = 1.4426950408889634


@cute.kernel
def _grouped_kda_kernel(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    g: cute.Tensor,
    beta: cute.Tensor,
    a_log: cute.Tensor,
    dt_bias: cute.Tensor,
    cu: cute.Tensor,
    ssm_idx: cute.Tensor,
    nat: cute.Tensor,
    parents: cute.Tensor,
    state: cute.Tensor,
    src: cute.Tensor,
    src_idx: cute.Tensor,
    out: cute.Tensor,
    q_total: cutlass.Int32,
    scale: cutlass.Float32,
    lower_bound: cutlass.Float32,
    D: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    KS: cutlass.Constexpr[int],
    RATIO: cutlass.Constexpr[int],
    GATE_MODE: cutlass.Constexpr[int],
    HAS_DT_BIAS: cutlass.Constexpr[int],
    BETA_LOGIT: cutlass.Constexpr[int],
    USE_L2: cutlass.Constexpr[int],
    USE_SRC: cutlass.Constexpr[int],
    VSPLIT: cutlass.Constexpr[int],
    HAS_PARENTS: cutlass.Constexpr[int],
):
    tid, _, _ = cute.arch.thread_idx()
    hv, n, vz = cute.arch.block_idx()
    _, n_seq, _ = cute.arch.grid_dim()
    h = hv // RATIO
    KC: cutlass.Constexpr = D // KS  # state elems per thread
    G: cutlass.Constexpr = KC // 8  # 16B granules per thread
    CPB: cutlass.Constexpr = D // VSPLIT  # columns per block
    NT: cutlass.Constexpr = (D * KS) // VSPLIT  # threads per block
    EPT: cutlass.Constexpr = max(D // NT, 1)  # preprocess elems per thread
    SW: cutlass.Constexpr = min(D, NT) // 32  # warp partials in L2 reduce

    v_idx = vz * CPB + tid // KS  # global column owned
    part = tid % KS  # slice of that column

    smem = SmemAllocator()
    s_eg = smem.allocate_tensor(cutlass.Float32, cute.make_layout(T * D), 16)
    s_kr = smem.allocate_tensor(cutlass.Float32, cute.make_layout(T * D), 16)
    s_qr = smem.allocate_tensor(cutlass.Float32, cute.make_layout(T * D), 16)
    s_red = smem.allocate_tensor(cutlass.Float32, cute.make_layout(T * 16), 16)

    # per-thread strided views into the T-batched smem: (8, G, token) at `part`
    eg_v = cute.make_tensor(
        s_eg.iterator, cute.make_layout((8, G, KS, T), stride=(1, KS * 8, 8, D))
    )[None, None, part, None]
    kr_v = cute.make_tensor(
        s_kr.iterator, cute.make_layout((8, G, KS, T), stride=(1, KS * 8, 8, D))
    )[None, None, part, None]
    qr_v = cute.make_tensor(
        s_qr.iterator, cute.make_layout((8, G, KS, T), stride=(1, KS * 8, 8, D))
    )[None, None, part, None]

    token_base = cu[n]
    seq_len = cu[n + 1] - token_base

    # ---- initial-state checkpoint slot -------------------------------------
    s = cute.make_rmem_tensor((8, G), cutlass.Float32)
    if cutlass.const_expr(USE_SRC):
        slot0 = src_idx[n]
    else:
        ic = cutlass.Int32(0)
        if cutlass.const_expr(T > 1):
            ic = nat[n] - 1
            if ic < 0:
                ic = cutlass.Int32(0)
            if ic > T - 1:
                ic = cutlass.Int32(T - 1)
        slot0 = ssm_idx[n, ic]
    if slot0 < 0:
        slot0 = cutlass.Int32(0)

    if cutlass.const_expr(USE_SRC):
        row0 = src[slot0, hv, v_idx, None]
    else:
        row0 = state[slot0, hv, v_idx, None]
    grow0 = cute.make_tensor(
        row0.iterator, cute.make_layout((8, G, KS), stride=(1, KS * 8, 8))
    )
    gv0 = grow0[None, None, part]
    sb0 = cute.make_rmem_tensor((8, G), state.element_type)
    cute.autovec_copy(
        gv0, sb0, l1c_evict_priority=cute.nvgpu.common.CacheEvictionPriority.NO_ALLOCATE
    )
    s.store(sb0.load().to(cutlass.Float32))

    # loop-invariant gate constants
    d = tid % D
    av = cutlass.Float32(1.0)
    if cutlass.const_expr(GATE_MODE != 0):
        av = cute.exp2(a_log[h] * GROUPED_LOG2E, fastmath=True)
    dtbs = []
    for e in cutlass.range_constexpr(EPT):
        if cutlass.const_expr(GATE_MODE != 0 and HAS_DT_BIAS != 0):
            dtbs.append(dt_bias[h * D + d + e * NT])
        else:
            dtbs.append(cutlass.Float32(0.0))

    # ---- phase A: preprocess ALL tokens, one barrier -----------------------
    slots = []
    ves = []
    bbs = []
    for t in cutlass.range_constexpr(T):
        slots.append(ssm_idx[n, t])
        pidx = token_base + t
        if t >= seq_len:
            pidx = cutlass.Int32(0)
        ves.append(v[pidx, hv, v_idx].to(cutlass.Float32))
        bbv = beta[pidx, hv].to(cutlass.Float32)
        if cutlass.const_expr(BETA_LOGIT):
            bbv = 1.0 / (1.0 + cute.exp2(-bbv * GROUPED_LOG2E, fastmath=True))
        bbs.append(bbv)

        sqp = cutlass.Float32(0.0)
        skp = cutlass.Float32(0.0)
        for e in cutlass.range_constexpr(EPT):
            de = d + e * NT
            qe = q[pidx, h, de].to(cutlass.Float32)
            ke = k[pidx, h, de].to(cutlass.Float32)
            ge = g[pidx, hv, de].to(cutlass.Float32)
            sqp += qe * qe
            skp += ke * ke

            gate = ge
            if cutlass.const_expr(GATE_MODE != 0):
                x = ge
                if cutlass.const_expr(HAS_DT_BIAS):
                    x = x + dtbs[e]
                if cutlass.const_expr(GATE_MODE == 1):
                    sp = cute.log1p(cute.exp2(x * GROUPED_LOG2E, fastmath=True))
                    if x > 20.0:
                        sp = x
                    gate = -av * sp
                else:
                    sig = 1.0 / (
                        1.0 + cute.exp2(-(av * x) * GROUPED_LOG2E, fastmath=True)
                    )
                    gate = lower_bound * sig

            s_eg[t * D + de] = cute.exp2(gate * GROUPED_LOG2E, fastmath=True)
            s_kr[t * D + de] = ke
            s_qr[t * D + de] = qe

        if cutlass.const_expr(USE_L2):
            sq = cute.arch.warp_reduction_sum(sqp)
            sk = cute.arch.warp_reduction_sum(skp)
            lane = tid % 32
            wid = tid // 32
            if (lane == 0) & (wid < SW):
                s_red[t * 16 + wid] = sq
                s_red[t * 16 + 8 + wid] = sk
    cute.arch.sync_threads()

    pf = cute.make_rmem_tensor((8,), cutlass.Float32)

    # ---- phase B: barrier-free sequential recurrence -----------------------
    for t in cutlass.range_constexpr(T):
        slot = slots[t]
        in_row = t < seq_len
        active = in_row & (slot >= 0)
        if cutlass.const_expr(HAS_PARENTS == 1 and t > 0):
            if active:
                par = parents[n, t]
                if par < 0:
                    par = cutlass.Int32(t - 1)
                if par >= t:
                    par = cutlass.Int32(t - 1)
                if par != t - 1:
                    pslot = ssm_idx[n, par]
                    if pslot >= 0:
                        row_p = state[pslot, hv, v_idx, None]
                        grow_p = cute.make_tensor(
                            row_p.iterator,
                            cute.make_layout((8, G, KS), stride=(1, KS * 8, 8)),
                        )
                        sbp = cute.make_rmem_tensor((8, G), state.element_type)
                        cute.autovec_copy(grow_p[None, None, part], sbp)
                        s.store(sbp.load().to(cutlass.Float32))
        if active:
            pidx = token_base + t
            ve = ves[t]
            bb = bbs[t]

            rk = cutlass.Float32(1.0)
            rq = scale
            if cutlass.const_expr(USE_L2):
                sqt = cutlass.Float32(0.0)
                skt = cutlass.Float32(0.0)
                for w in cutlass.range_constexpr(SW):
                    sqt += s_red[t * 16 + w]
                    skt += s_red[t * 16 + 8 + w]
                rk = cute.rsqrt(skt + 1e-6)
                rq = cute.rsqrt(sqt + 1e-6) * scale

            # pass 1: decay state + raw prediction
            svec = s[None, 0].load() * eg_v[None, 0, t].load()
            s[None, 0].store(svec)
            pvec = kr_v[None, 0, t].load() * svec
            for gi in cutlass.range_constexpr(1, G, 1):
                svec = s[None, gi].load() * eg_v[None, gi, t].load()
                s[None, gi].store(svec)
                pvec = pvec + kr_v[None, gi, t].load() * svec
            pf.store(pvec)
            pred = ((pf[0] + pf[1]) + (pf[2] + pf[3])) + (
                (pf[4] + pf[5]) + (pf[6] + pf[7])
            )
            if cutlass.const_expr(KS > 1):
                for off_i in cutlass.range_constexpr((KS - 1).bit_length()):
                    pred += cute.arch.shuffle_sync_bfly(pred, 1 << off_i)
            deltak = rk * bb * (ve - rk * pred)

            # pass 2: rank-1 update + raw output projection
            svec = s[None, 0].load() + kr_v[None, 0, t].load() * deltak
            s[None, 0].store(svec)
            ovec = qr_v[None, 0, t].load() * svec
            for gi in cutlass.range_constexpr(1, G, 1):
                svec = s[None, gi].load() + kr_v[None, gi, t].load() * deltak
                s[None, gi].store(svec)
                ovec = ovec + qr_v[None, gi, t].load() * svec
            pf.store(ovec)
            o = ((pf[0] + pf[1]) + (pf[2] + pf[3])) + (
                (pf[4] + pf[5]) + (pf[6] + pf[7])
            )
            if cutlass.const_expr(KS > 1):
                for off_i in cutlass.range_constexpr((KS - 1).bit_length()):
                    o += cute.arch.shuffle_sync_bfly(o, 1 << off_i)
            if part == 0:
                out[pidx, hv, v_idx] = (rq * o).to(cutlass.BFloat16)

            row_w = state[slot, hv, v_idx, None]
            grow_w = cute.make_tensor(
                row_w.iterator, cute.make_layout((8, G, KS), stride=(1, KS * 8, 8))
            )
            gw = grow_w[None, None, part]
            sb1 = cute.make_rmem_tensor((8, G), state.element_type)
            sb1.store(s.load().to(state.element_type))
            cute.autovec_copy(
                sb1,
                gw,
                l1c_evict_priority=cute.nvgpu.common.CacheEvictionPriority.NO_ALLOCATE,
            )
        else:
            if in_row:
                if part == 0:
                    out[token_base + t, hv, v_idx] = cutlass.BFloat16(0.0)

    # orphan packed-suffix zeroing (carrier tokens owned by no row)
    if (n == 0) & (vz == 0):
        if tid < D:
            covered = cu[n_seq]
            for pos in cutlass.range(covered, q_total, 1):
                for e in cutlass.range_constexpr(EPT):
                    out[pos, hv, tid + e * NT] = cutlass.BFloat16(0.0)


@cute.jit
def _grouped_kda_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    g: cute.Tensor,
    beta: cute.Tensor,
    a_log: cute.Tensor,
    dt_bias: cute.Tensor,
    cu: cute.Tensor,
    ssm_idx: cute.Tensor,
    nat: cute.Tensor,
    parents: cute.Tensor,
    state: cute.Tensor,
    src: cute.Tensor,
    src_idx: cute.Tensor,
    out: cute.Tensor,
    n_seq: cutlass.Int32,
    q_total: cutlass.Int32,
    g_stride_q: cutlass.Int32,
    state_stride0: cutlass.Int32,
    src_stride0: cutlass.Int32,
    src_idx_stride: cutlass.Int32,
    scale: cutlass.Float32,
    lower_bound: cutlass.Float32,
    stream: cuda.CUstream,
    D: cutlass.Constexpr[int],
    T: cutlass.Constexpr[int],
    KS: cutlass.Constexpr[int],
    H: cutlass.Constexpr[int],
    HV: cutlass.Constexpr[int],
    GATE_MODE: cutlass.Constexpr[int],
    HAS_DT_BIAS: cutlass.Constexpr[int],
    BETA_LOGIT: cutlass.Constexpr[int],
    USE_L2: cutlass.Constexpr[int],
    USE_SRC: cutlass.Constexpr[int],
    VSPLIT: cutlass.Constexpr[int],
    HAS_PARENTS: cutlass.Constexpr[int],
):
    qt = q_total
    st0 = cute.assume(state_stride0, divby=8)
    ss0 = cute.assume(src_stride0, divby=8)

    q3 = cute.make_tensor(
        q.iterator, cute.make_layout((qt, H, D), stride=(H * D, D, 1))
    )
    k3 = cute.make_tensor(
        k.iterator, cute.make_layout((qt, H, D), stride=(H * D, D, 1))
    )
    v3 = cute.make_tensor(
        v.iterator, cute.make_layout((qt, HV, D), stride=(HV * D, D, 1))
    )
    g3 = cute.make_tensor(
        g.iterator, cute.make_layout((qt, HV, D), stride=(g_stride_q, D, 1))
    )
    b2 = cute.make_tensor(beta.iterator, cute.make_layout((qt, HV), stride=(HV, 1)))
    o3 = cute.make_tensor(
        out.iterator, cute.make_layout((qt, HV, D), stride=(HV * D, D, 1))
    )
    st4 = cute.make_tensor(
        state.iterator,
        cute.make_layout((n_seq * T + 8, HV, D, D), stride=(st0, D * D, D, 1)),
    )
    sr4 = cute.make_tensor(
        src.iterator, cute.make_layout((n_seq + 8, HV, D, D), stride=(ss0, D * D, D, 1))
    )
    si2 = cute.make_tensor(
        ssm_idx.iterator, cute.make_layout((n_seq, T), stride=(T, 1))
    )
    sx1 = cute.make_tensor(
        src_idx.iterator, cute.make_layout((n_seq,), stride=(src_idx_stride,))
    )
    vp2 = cute.make_tensor(
        parents.iterator, cute.make_layout((n_seq, T), stride=(T, 1))
    )

    kern = _grouped_kda_kernel(
        q3,
        k3,
        v3,
        g3,
        b2,
        a_log,
        dt_bias,
        cu,
        si2,
        nat,
        vp2,
        st4,
        sr4,
        sx1,
        o3,
        q_total,
        scale,
        lower_bound,
        D,
        T,
        KS,
        HV // H,
        GATE_MODE,
        HAS_DT_BIAS,
        BETA_LOGIT,
        USE_L2,
        USE_SRC,
        VSPLIT,
        HAS_PARENTS,
    )
    kern.launch(
        grid=(HV, n_seq, VSPLIT),
        block=(D * KS // VSPLIT, 1, 1),
        stream=stream,
        preferred_smem_carveout=25,
    )


_CUTE_DSL_MODULE = "recurrent_kda"
_SOURCE_FILES = (os.path.realpath(__file__),)

_grouped_compiled_cache: dict[tuple, Callable[..., None]] = {}


def _get_grouped_compiled(
    key,
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    verify_parents,
    initial_state,
    initial_state_source,
    initial_state_indices,
    output,
):
    fn = _grouped_compiled_cache.get(key)
    if fn is None:
        D, T, H, HV, gm, hdb, bl, ul2, us, _state_dtype, hp = key
        KS = 4 if T == 1 else 2
        VSPLIT = 4

        def dyn(t, ld):
            return from_dlpack(
                t, assumed_align=16, enable_tvm_ffi=True
            ).mark_layout_dynamic(leading_dim=ld)

        def compile_fn():
            return cute.compile(
                _grouped_kda_host,
                dyn(q, 3),
                dyn(k, 3),
                dyn(v, 3),
                dyn(g, 3),
                dyn(beta, 2),
                dyn(A_log, 0),
                dyn(dt_bias, 0),
                dyn(cu_seqlens, 0),
                dyn(ssm_state_indices, 1),
                dyn(num_accepted_tokens, 0),
                dyn(verify_parents, 0),
                dyn(initial_state, 3),
                dyn(initial_state_source, 3),
                from_dlpack(
                    initial_state_indices, assumed_align=4, enable_tvm_ffi=True
                ).mark_layout_dynamic(),
                dyn(output, 3),
                1,
                1,
                1,
                1,
                1,
                1,
                1.0,
                1.0,
                make_fake_stream(),
                D,
                T,
                KS,
                H,
                HV,
                gm,
                hdb,
                bl,
                ul2,
                us,
                VSPLIT,
                hp,
                options="--enable-tvm-ffi",
            )

        fn = build_and_load_cute_dsl_kernel(
            _CUTE_DSL_MODULE,
            make_kernel_name(
                "grouped",
                *key,
                *(
                    t.dtype
                    for t in (
                        q,
                        k,
                        v,
                        g,
                        beta,
                        A_log,
                        dt_bias,
                        cu_seqlens,
                        ssm_state_indices,
                        num_accepted_tokens,
                        verify_parents,
                        initial_state,
                        initial_state_source,
                        initial_state_indices,
                        output,
                    )
                ),
            ),
            compile_fn,
            extra_key_files=_SOURCE_FILES,
        )
        _grouped_compiled_cache[key] = fn
    return fn


# ==============================================================================
# LAUNCH WRAPPERS
# ==============================================================================


@cute.jit
def recurrent_kda_launch(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mV: cute.Tensor,
    mG: cute.Tensor,
    mBeta: cute.Tensor,
    mH: cute.Tensor,
    mInitialStateSource: cute.Tensor,
    mInitialStateIndices: cute.Tensor,
    mO: cute.Tensor,
    mALog: cute.Tensor,
    mDtBias: cute.Tensor,
    mCuSeqlens: cute.Tensor,
    mSsmStateIndices: cute.Tensor,
    mNumAcceptedTokens: cute.Tensor,
    scale: cutlass.Float32,
    eps: cutlass.Float32,
    lower_bound: cutlass.Float32,
    stream: cuda.CUstream,
    HEAD_DIM: cutlass.Constexpr[int],
    USE_QK_L2NORM: cutlass.Constexpr[int],
    USE_GATE_IN_KERNEL: cutlass.Constexpr[int],
    HAS_DT_BIAS: cutlass.Constexpr[int],
    USE_LOWER_BOUND: cutlass.Constexpr[int],
    USE_CU_SEQLENS: cutlass.Constexpr[int],
    NUM_TOKENS: cutlass.Constexpr[int],
    TILE_ROWS: cutlass.Constexpr[int],
    DOT_REDUCTION_SCHEDULE: cutlass.Constexpr[int],
    HAS_INITIAL_STATE_SOURCE: cutlass.Constexpr[int],
    BETA_IS_LOGIT: cutlass.Constexpr[int],
    ZERO_PADDED_OUTPUT: cutlass.Constexpr[int],
    HAS_NUM_ACCEPTED_TOKENS: cutlass.Constexpr[int],
):
    batch_size = mQ.shape[0]
    if USE_CU_SEQLENS == 1:
        batch_size = mCuSeqlens.shape[0] - 1
    HV = mV.shape[2]
    recurrent_kda_decode_kernel(
        mQ,
        mK,
        mV,
        mG,
        mBeta,
        mH,
        mInitialStateSource,
        mInitialStateIndices,
        mO,
        mALog,
        mDtBias,
        mCuSeqlens,
        mSsmStateIndices,
        mNumAcceptedTokens,
        scale,
        eps,
        lower_bound,
        HEAD_DIM,
        USE_QK_L2NORM,
        USE_GATE_IN_KERNEL,
        HAS_DT_BIAS,
        USE_LOWER_BOUND,
        USE_CU_SEQLENS,
        NUM_TOKENS,
        TILE_ROWS,
        DOT_REDUCTION_SCHEDULE,
        HAS_INITIAL_STATE_SOURCE,
        BETA_IS_LOGIT,
        ZERO_PADDED_OUTPUT,
        HAS_NUM_ACCEPTED_TOKENS,
    ).launch(
        grid=[batch_size * HV * (HEAD_DIM // TILE_ROWS), 1, 1],
        block=[32, 1, 1],
        stream=stream,
    )


# ==============================================================================
# PUBLIC API
# ==============================================================================

_dummy_cache: dict[torch.device, dict[str, torch.Tensor]] = {}


def _cache_for_write(cache):
    # Captured initializers only run at replay. Keep new tensors private
    # to this call, and avoid querying capture status on warm cache hits.
    return cache.copy() if torch.cuda.is_current_stream_capturing() else cache


def _make_compile_inputs(HEAD_DIM, USE_CU_SEQLENS, state_dtype=cute.BFloat16):
    """Build the shared symbolic runtime argument list for CuTe compilation."""
    B, H, HV, N, N0 = (
        cute.sym_int(),
        cute.sym_int(),
        cute.sym_int(),
        cute.sym_int(),
        cute.sym_int(),
    )
    K = V = HEAD_DIM
    T_dim = cute.sym_int() if USE_CU_SEQLENS == 1 else 1

    def make_compact(shape, dtype=cute.BFloat16):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            assumed_align=32,
            stride_order=tuple(reversed(range(len(shape)))),
        )

    # State pools permit a padded outer stride while retaining compact [HV,V,K]
    # blocks. This supports block-based caches without constraining their prefix.
    HV_state = cute.sym_int()
    state_fake = cute.runtime.make_fake_tensor(
        state_dtype,
        shape=(N, HV_state, V, K),
        stride=(cute.sym_int64(divisibility=16), V * K, K, 1),
        assumed_align=32,
    )
    source_fake = cute.runtime.make_fake_tensor(
        state_dtype,
        shape=(N0, HV_state, V, K),
        stride=(cute.sym_int64(divisibility=16), V * K, K, 1),
        assumed_align=32,
    )

    # Gate views may have non-compact batch/token strides after splitting a
    # fused projection; the head and K dimensions remain compact.
    gate_fake = cute.runtime.make_fake_tensor(
        cute.BFloat16,
        shape=(B, T_dim, HV, K),
        stride=(
            cute.sym_int64(divisibility=16),
            cute.sym_int64(divisibility=16),
            K,
            1,
        ),
        assumed_align=32,
    )

    return (
        make_compact((B, T_dim, H, K)),
        make_compact((B, T_dim, H, K)),
        make_compact((B, T_dim, HV, V)),
        gate_fake,
        make_compact((B, T_dim, HV)),
        state_fake,
        source_fake,
        make_compact((cute.sym_int(),), dtype=cute.Int32),
        make_compact((B, T_dim, HV, V)),
        make_compact((cute.sym_int(),), dtype=cute.Float32),
        make_compact((cute.sym_int(),), dtype=cute.Float32),
        make_compact((cute.sym_int(),), dtype=cute.Int32),
        make_compact((cute.sym_int(),), dtype=cute.Int32),
        make_compact((cute.sym_int(),), dtype=cute.Int32),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )


@functools.cache
@persist_cute_dsl_compile(_CUTE_DSL_MODULE, _SOURCE_FILES)
def _get_compiled_kernel(
    HEAD_DIM,
    USE_QK_L2NORM,
    USE_GATE_IN_KERNEL,
    HAS_DT_BIAS,
    USE_LOWER_BOUND,
    USE_CU_SEQLENS,
    HAS_INITIAL_STATE_SOURCE,
    BETA_IS_LOGIT,
    NUM_TOKENS,
    TILE_ROWS,
    DOT_REDUCTION_SCHEDULE,
    ZERO_PADDED_OUTPUT,
    HAS_NUM_ACCEPTED_TOKENS,
    STATE_FP32=0,
):
    """Compile a register-tile specialization."""
    return cute.compile(
        recurrent_kda_launch,
        *_make_compile_inputs(
            HEAD_DIM,
            USE_CU_SEQLENS,
            cute.Float32 if STATE_FP32 else cute.BFloat16,
        ),
        HEAD_DIM,
        USE_QK_L2NORM,
        USE_GATE_IN_KERNEL,
        HAS_DT_BIAS,
        USE_LOWER_BOUND,
        USE_CU_SEQLENS,
        NUM_TOKENS,
        TILE_ROWS,
        DOT_REDUCTION_SCHEDULE,
        HAS_INITIAL_STATE_SOURCE,
        BETA_IS_LOGIT,
        ZERO_PADDED_OUTPUT,
        HAS_NUM_ACCEPTED_TOKENS,
        options="--enable-tvm-ffi --generate-line-info",
    )


def _select_kernel_schedule(
    head_dim,
    num_tokens,
    use_gate,
    sequence_heads,
):
    """Select tile rows and dot-product reduction for the active kernel."""
    if head_dim == 64:
        if not use_gate and sequence_heads <= 256:
            tile_rows = 8
        elif sequence_heads >= 4096 or (sequence_heads >= 2048 and num_tokens >= 6):
            tile_rows = 32
        else:
            tile_rows = 16
    elif num_tokens == 2:
        tile_rows = 8 if sequence_heads <= 192 else 16
    elif (
        sequence_heads <= 176
        or 304 <= sequence_heads <= 368
        or 448 <= sequence_heads <= 560
        or sequence_heads >= 720
    ):
        tile_rows = 8
    elif 224 <= sequence_heads <= 288:
        tile_rows = 32
    else:
        tile_rows = 16

    if head_dim == 128 and use_gate and sequence_heads >= 224:
        tile_rows = 16
    # The measured 64-sequence-head T1 gate path amortizes its front end better
    # with row-16 despite the smaller grid and higher register allocation.
    if head_dim == 128 and use_gate and num_tokens == 1 and sequence_heads == 64:
        tile_rows = 16

    reduction_schedule = (
        DOT_REDUCTION_DUAL_ACCUM
        if tile_rows != 8 or sequence_heads >= 304
        else DOT_REDUCTION_TREE
    )
    return tile_rows, reduction_schedule


def _tensor_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    """Return the conservative byte range touched by a strided tensor."""

    begin = tensor.data_ptr()
    if tensor.numel() == 0:
        return begin, begin
    last_element = sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return begin, begin + (last_element + 1) * tensor.element_size()


def _byte_ranges_overlap(lhs: tuple[int, int], rhs: tuple[int, int]) -> bool:
    return lhs[0] < rhs[1] and rhs[0] < lhs[1]


def _tensors_overlap(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    return _byte_ranges_overlap(_tensor_byte_range(lhs), _tensor_byte_range(rhs))


@functools.cache
def _device_multi_processor_count(device_index: int) -> int:
    """Return the SM count of one CUDA device, queried once per process."""

    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _multi_processor_count(device) -> int:
    """Resolve ``device`` to an index before reading the cached SM count."""

    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    return _device_multi_processor_count(index)


def _select_flash_kda_decode_value_split_current(
    num_tokens: int, work: int, sm_count: int
) -> int:
    """Apply the B200-measured public-export split policy."""

    if num_tokens == 1:
        return 16 if work <= 2 * sm_count else 8
    if num_tokens == 2:
        return 4
    if num_tokens == 4:
        return 2
    if num_tokens in (5, 6):
        three_wave_ctas = 3 * sm_count
        if 8 * work <= three_wave_ctas:
            return 8
        if 2 * work <= sm_count:
            return 2
        if 4 * work <= three_wave_ctas:
            return 4
        if 2 * work <= three_wave_ctas:
            return 2
        return 1
    raise ValueError(f"unsupported precomputed token count: {num_tokens}")


def _select_flash_kda_decode_value_split_sm103a(
    num_tokens: int, work: int, sm_count: int
) -> int:
    """Apply the GB300-measured public-export split policy."""

    if num_tokens == 1:
        # Direct split16 won every measured point through W/S=26.95. Keep the
        # next natural wave boundary as a conservative extrapolation guard.
        return 16 if work <= 32 * sm_count else 8
    if num_tokens == 2:
        return 8 if 2 * work <= sm_count else 4
    if num_tokens == 4:
        if 2 * work <= sm_count:
            return 8
        if work <= sm_count:
            return 4
        if 2 * work <= 3 * sm_count:
            return 2
        if work <= 2 * sm_count:
            return 1
        return 2
    if num_tokens == 5:
        if 4 * work > 3 * sm_count and work <= sm_count:
            return 1
        return _select_flash_kda_decode_value_split_current(num_tokens, work, sm_count)
    if num_tokens == 6:
        if 8 * work <= 3 * sm_count:
            return 8
        if 2 * work <= sm_count:
            return 2
        return 1
    raise ValueError(f"unsupported precomputed token count: {num_tokens}")


def _select_cake_kda_unbounded_softplus_t1_value_split(work: int, sm_count: int) -> int:
    """Apply the B200/B300-measured unbounded-softplus T1 split policy."""

    # Cold-L2 CUPTI screening establishes the same three bands on B200 and
    # GB300. Split16 wins through W/S=4, split8 owns the middle band, and
    # split4 wins at W/S>=8. The exact boundary keeps serving-local H4 on the
    # unchanged split16 path while routing H32 B64/B128 to split4.
    if work >= 8 * sm_count:
        return 4
    if work <= 4 * sm_count:
        return 16
    return 8


def _select_cake_kda_unbounded_softplus_t1_variant(
    work: int, sm_count: int
) -> CakeKDADecodeVariant:
    """Select the measured value split and CTA grouping for unbounded T1."""

    # Paired cold-L2 CUPTI screening on B200 and GB300 finds that grouping two
    # split-8 value tiles per CTA wins every measured row from three through
    # fourteen SM-equivalents. Smaller grids lose parallelism; work=4096 loses
    # to the one-warp split-4 route on both architectures.
    if 3 * sm_count <= work <= 14 * sm_count:
        return "d128_t1_unbounded_softplus_direct_split8_warp2"
    value_split = _select_cake_kda_unbounded_softplus_t1_value_split(work, sm_count)
    return cast(
        CakeKDADecodeVariant,
        f"d128_t1_unbounded_softplus_direct_split{value_split}",
    )


_FLASH_KDA_DECODE_VALUE_SPLIT_SELECTOR_BY_ARCH: dict[
    FlashKDADecodeDeviceArch, Callable[[int, int, int], int]
] = {
    "sm100a": _select_flash_kda_decode_value_split_current,
    "sm103a": _select_flash_kda_decode_value_split_sm103a,
}


def _select_flash_kda_decode_value_split(
    num_tokens: int,
    work: int,
    sm_count: int,
    arch: FlashKDADecodeDeviceArch = "sm100a",
) -> int:
    """Select a frozen value-row split using the target architecture policy."""

    try:
        selector = _FLASH_KDA_DECODE_VALUE_SPLIT_SELECTOR_BY_ARCH[arch]
    except KeyError as error:
        raise ValueError(f"unsupported FlashKDA decode architecture: {arch}") from error
    return selector(num_tokens, work, sm_count)


def _select_flash_kda_decode_variant(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor],
    ssm_state_indices: Optional[torch.Tensor],
    num_accepted_tokens: torch.Tensor,
    scale: float,
    num_tokens: int,
    num_spec_tokens: Optional[int],
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    lower_bound: Optional[float],
    A_log: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    initial_state_source: Optional[torch.Tensor],
    beta_is_logit: bool,
) -> Optional[FlashKDADecodeVariant | CakeKDADecodeVariant]:
    """Select a frozen SM100-family schedule for the strict Cake contract.

    The exported family covers D128/T=1..6. T=3 preserves its measured
    lower-bound contract; T=1/2/4/5/6 use precomputed gates, with T1 routed to
    measured one-warp direct-state schedules. A separate equal-head T1 path
    fuses Kimi-Linear's unbounded softplus gate from raw G, A_log, and dt_bias.
    The T3 route is limited to its measured N1/2/4/8/16, H=HV=16 coordinates.
    ``None`` denotes an unsupported Cake contract and causes the explicit Cake
    backend to raise.
    """

    f32_max = torch.finfo(torch.float32).max
    is_t3_lower_bound = (
        num_spec_tokens == 2
        and num_tokens == 3
        and use_gate_in_kernel
        and lower_bound is not None
        and math.isfinite(lower_bound)
        and -f32_max <= lower_bound < 0.0
        and A_log is not None
        and dt_bias is not None
    )
    is_t1_unbounded_softplus = (
        num_spec_tokens is None
        and num_tokens == 1
        and use_gate_in_kernel
        and lower_bound is None
        and A_log is not None
        and dt_bias is not None
    )
    is_precomputed = (
        num_tokens in (1, 2, 4, 5, 6)
        and (
            (num_tokens == 1 and num_spec_tokens is None)
            or (num_tokens > 1 and num_spec_tokens == num_tokens - 1)
        )
        and not use_gate_in_kernel
        and lower_bound is None
        and A_log is None
        and dt_bias is None
    )
    if not q.is_cuda:
        return None
    arch = _FLASH_KDA_DECODE_ARCH_BY_COMPUTE_CAPABILITY.get(
        get_compute_capability(q.device)
    )
    if arch is None:
        return None
    if (
        not (is_t3_lower_bound or is_t1_unbounded_softplus or is_precomputed)
        or cu_seqlens is None
        or ssm_state_indices is None
        or initial_state_source is not None
        or (beta_is_logit and not is_t1_unbounded_softplus)
        or not use_qk_l2norm_in_kernel
        or not math.isfinite(scale)
        or abs(scale) > f32_max
    ):
        return None

    _, total_tokens, num_heads, head_dim = q.shape
    _, _, num_value_heads, value_dim = v.shape
    num_sequences = cu_seqlens.numel() - 1
    int32_max = torch.iinfo(torch.int32).max
    route_gate_tensors = (
        (A_log, dt_bias) if is_t3_lower_bound or is_t1_unbounded_softplus else ()
    )
    tensors = (
        q,
        k,
        v,
        g,
        beta,
        state,
        out,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
    ) + route_gate_tensors
    if (
        head_dim != 128
        or value_dim != 128
        or q.shape[0] != 1
        or total_tokens <= 0
        or num_heads <= 0
        or num_value_heads < num_heads
        or num_value_heads % num_heads
        or num_sequences <= 0
        or num_sequences > 65535
        or (
            is_t3_lower_bound
            and (
                num_sequences not in (1, 2, 4, 8, 16)
                or num_heads != 16
                or num_value_heads != 16
            )
        )
        or (is_t1_unbounded_softplus and num_value_heads != num_heads)
        or total_tokens != num_sequences * num_tokens
        or total_tokens * num_heads * head_dim > int32_max
        or total_tokens * num_value_heads * head_dim > int32_max
        or num_value_heads * 8 > int32_max
        or any(not tensor.is_cuda or tensor.device != q.device for tensor in tensors)
        or any(
            tensor.dtype != torch.bfloat16 for tensor in (q, k, v, g, beta, state, out)
        )
        or cu_seqlens.dtype != torch.int32
        or ssm_state_indices.dtype != torch.int32
        or num_accepted_tokens.dtype != torch.int32
        or k.shape != q.shape
        or v.shape != (1, total_tokens, num_value_heads, value_dim)
        or g.shape != (1, total_tokens, num_value_heads, head_dim)
        or beta.shape != (1, total_tokens, num_value_heads)
        or out.shape != v.shape
        or (
            is_t1_unbounded_softplus
            and (
                q.stride(-1) != 1
                or q.stride(-2) != head_dim
                or q.stride(1) < num_heads * head_dim
                or q.stride(1) <= 0
                or q.stride(1) > int32_max
                or q.stride(1) % 4
                or k.stride(-1) != 1
                or k.stride(-2) != head_dim
                or k.stride(1) < num_heads * head_dim
                or k.stride(1) <= 0
                or k.stride(1) > int32_max
                or k.stride(1) % 4
                or v.stride(-1) != 1
                or v.stride(-2) != value_dim
                or v.stride(1) < num_value_heads * value_dim
                or v.stride(1) <= 0
                or v.stride(1) > int32_max
                or v.stride(1) % 4
                or beta.stride(-1) != 1
                or beta.stride(1) < num_value_heads
                or beta.stride(1) <= 0
                or beta.stride(1) > int32_max
            )
        )
        or (
            not is_t1_unbounded_softplus
            and not all(tensor.is_contiguous() for tensor in (q, k, v, beta))
        )
        or not out.is_contiguous()
        or any(stride < 0 for tensor in tensors for stride in tensor.stride())
        or g.stride(-1) != 1
        or g.stride(-2) != head_dim
        or g.stride(1) <= 0
        or g.stride(1) < num_value_heads * head_dim
        or g.stride(1) > int32_max
        or g.stride(1) % 4
        or total_tokens * g.stride(1) > int32_max
        or total_tokens * q.stride(1) > int32_max
        or total_tokens * k.stride(1) > int32_max
        or total_tokens * v.stride(1) > int32_max
        or total_tokens * beta.stride(1) > int32_max
        or q.data_ptr() % 8
        or k.data_ptr() % 8
        or g.data_ptr() % 8
        or state.ndim != 4
        or state.shape[0] <= 0
        or state.shape[1:] != (num_value_heads, value_dim, head_dim)
        or state.stride(-1) != 1
        or state.stride(-2) != head_dim
        or state.stride(-3) != value_dim * head_dim
        or state.stride(0) < num_value_heads * value_dim * head_dim
        or state.stride(0) % 8
        or state.stride(0) > int32_max
        or state.shape[0] * state.stride(0) > int32_max
        or state.data_ptr() % 16
        or not cu_seqlens.is_contiguous()
        or cu_seqlens.ndim != 1
        or not ssm_state_indices.is_contiguous()
        or ssm_state_indices.numel() != num_sequences * num_tokens
        or not num_accepted_tokens.is_contiguous()
        or num_accepted_tokens.ndim != 1
        or num_accepted_tokens.numel() != num_sequences
        or (
            (is_t3_lower_bound or is_t1_unbounded_softplus)
            and (
                A_log.dtype != torch.float32
                or dt_bias.dtype != torch.float32
                or not A_log.is_contiguous()
                or not dt_bias.is_contiguous()
                or A_log.numel() < num_heads
                or dt_bias.numel() < num_heads * head_dim
            )
        )
    ):
        return None

    read_tensors = (
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
    ) + route_gate_tensors
    # Each byte range is computed once; the pairwise test is pure integer math.
    out_range = _tensor_byte_range(out)
    state_range = _tensor_byte_range(state)
    read_ranges = [_tensor_byte_range(read) for read in read_tensors]
    if _byte_ranges_overlap(out_range, state_range) or any(
        _byte_ranges_overlap(mutated, read)
        for mutated in (out_range, state_range)
        for read in read_ranges
    ):
        return None

    if is_t3_lower_bound:
        return "d128_t3_lower_bound_split4"

    work = num_sequences * num_value_heads
    sm_count = _multi_processor_count(q.device)
    if is_t1_unbounded_softplus:
        return _select_cake_kda_unbounded_softplus_t1_variant(work, sm_count)
    value_split = _select_flash_kda_decode_value_split(num_tokens, work, sm_count, arch)
    if num_tokens == 1:
        return cast(
            FlashKDADecodeVariant,
            f"d128_t1_precomputed_direct_split{value_split}",
        )

    variant_prefixes = {
        2: "d128_t2_precomputed_split",
        4: "d128_t4_precomputed_split",
        5: "d128_t5_precomputed_gram_split",
        6: "d128_t6_precomputed_gram_split",
    }
    return cast(
        FlashKDADecodeVariant,
        f"{variant_prefixes[num_tokens]}{value_split}",
    )


_FROZEN_SELECTION_TENSOR_FIELDS = (
    "q",
    "k",
    "v",
    "g",
    "beta",
    "state",
    "out",
    "cu_seqlens",
    "ssm_state_indices",
    "num_accepted_tokens",
    "A_log",
    "dt_bias",
)
_FROZEN_SELECTION_CACHE_LIMIT = 1024
_frozen_selection_cache: dict[
    tuple, Optional[FlashKDADecodeVariant | CakeKDADecodeVariant]
] = {}


def _reset_frozen_decode_caches() -> None:
    """Forget memoized selections and resolved modules (tests, device resets)."""

    _frozen_selection_cache.clear()
    _frozen_decode_module.cache_clear()


def _frozen_selection_key(kwargs: dict) -> tuple:
    """Fingerprint everything ``_select_flash_kda_decode_variant`` reads.

    The selector is a pure function of each tensor's address, shape, strides and
    dtype (contiguity, alignment, element counts and aliasing all derive from
    those), of the query device (architecture and SM count) and of the scalar
    contract flags. Two calls with equal fingerprints therefore select the same
    schedule, so the ~250-predicate chain and its aliasing scan run once per
    distinct contract instead of on every decode step.
    """

    parts = []
    for name in _FROZEN_SELECTION_TENSOR_FIELDS:
        tensor = kwargs[name]
        parts.append(
            None
            if tensor is None
            else (tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype)
        )
    return (
        tuple(parts),
        kwargs["q"].device,
        kwargs["scale"],
        kwargs["num_tokens"],
        kwargs["num_spec_tokens"],
        kwargs["use_qk_l2norm_in_kernel"],
        kwargs["use_gate_in_kernel"],
        kwargs["lower_bound"],
        kwargs["initial_state_source"] is None,
        kwargs["beta_is_logit"],
    )


def _select_flash_kda_decode_variant_cached(
    **kwargs,
) -> Optional[FlashKDADecodeVariant | CakeKDADecodeVariant]:
    """Memoized front door for ``_select_flash_kda_decode_variant``."""

    key = _frozen_selection_key(kwargs)
    if key in _frozen_selection_cache:
        return _frozen_selection_cache[key]
    variant = _select_flash_kda_decode_variant(**kwargs)
    if len(_frozen_selection_cache) >= _FROZEN_SELECTION_CACHE_LIMIT:
        _frozen_selection_cache.clear()
    _frozen_selection_cache[key] = variant
    return variant


_RAW_STREAM_OF = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def _current_raw_stream(device: torch.device) -> int:
    """Raw handle of the current stream on ``device`` without a Stream object."""

    if _RAW_STREAM_OF is None or getattr(device, "type", None) != "cuda":
        return int(torch.cuda.current_stream(device).cuda_stream)
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    return int(_RAW_STREAM_OF(index))


@functools.lru_cache(maxsize=None)
def _frozen_decode_module(
    device: torch.device, variant: FlashKDADecodeVariant | CakeKDADecodeVariant
):
    """Resolve the target and load the module for one frozen variant once per device.

    The compute capability, CUDA version and target never change within a
    process, so the launch path only pays for them on the first call of each
    (device, variant) pair.
    """

    compute_capability = get_compute_capability(device)
    if compute_capability not in _FLASH_KDA_DECODE_ARCH_BY_COMPUTE_CAPABILITY:
        raise RuntimeError(
            "frozen recurrent-KDA decode requires exact compute capability "
            "10.0 (SM100a) or 10.3 (SM103a); got "
            f"{compute_capability[0]}.{compute_capability[1]}"
        )
    if compute_capability == (10, 0):
        if is_cuda_version_at_least("12.9"):
            target: FlashKDADecodeTarget | CakeKDADecodeTarget = "sm100f"
        elif is_cuda_version_at_least("12.8"):
            target = "sm100a"
        else:
            raise RuntimeError(
                "frozen recurrent-KDA decode on compute capability 10.0 "
                "requires CUDA 12.8 or newer"
            )
    else:
        if not is_cuda_version_at_least("12.9"):
            raise RuntimeError(
                "frozen recurrent-KDA decode on compute capability 10.3 "
                "requires CUDA 12.9 or newer"
            )
        target = (
            "sm103a"
            if variant
            in (*FLASH_KDA_DECODE_DIRECT_VARIANTS, *CAKE_KDA_DECODE_DIRECT_VARIANTS)
            else "sm100f"
        )
    if variant in CAKE_KDA_DECODE_DIRECT_VARIANTS:
        module = get_cake_kda_decode_module(
            cast(CakeKDADecodeVariant, variant),
            cast(CakeKDADecodeTarget, target),
        )
    else:
        module = get_flash_kda_decode_module(
            cast(FlashKDADecodeVariant, variant),
            cast(FlashKDADecodeTarget, target),
        )
    return module


def _run_flash_kda_decode(
    variant: FlashKDADecodeVariant | CakeKDADecodeVariant,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    scale: float,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    beta_is_logit: bool,
) -> None:
    """Launch one frozen decode specialization on the current CUDA stream."""

    module = _frozen_decode_module(q.device, variant)
    common_args = (
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        state,
        out,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        float(scale),
        float(lower_bound),
    )
    module.run(*common_args, int(beta_is_logit), _current_raw_stream(q.device))


_VALIDATE_VERIFY_PARENTS = (
    os.environ.get("FLASHINFER_VALIDATE_VERIFY_PARENTS", "0") == "1"
)


def _assert_verify_parents(parents: torch.Tensor) -> None:
    """Device-side ``parent[i] < i`` check; FLASHINFER_VALIDATE_VERIFY_PARENTS=1 only."""
    if not _VALIDATE_VERIFY_PARENTS:
        return
    steps = torch.arange(parents.shape[1], device=parents.device, dtype=parents.dtype)
    lower = torch.where(steps == 0, -1, 0)
    torch._assert_async(
        ((parents >= lower) & (parents < steps.clamp_min(1))).all(),
        "verify_parents[:, i] must be in [0, i) for i >= 1 (the root may be -1 or 0)",
    )


def _can_index_state_in_place(
    state: Optional[torch.Tensor], hv: int, v: int, k: int
) -> bool:
    """Whether ``state`` satisfies the packed CuTe-DSL pool stride contract."""
    if state is None:
        return True
    if state.is_contiguous():
        return state.ndim == 4 and (hv * v * k) % 16 == 0
    return (
        state.ndim == 4
        and tuple(state.stride()[1:]) == (v * k, k, 1)
        and state.stride(0) >= hv * v * k
        and state.stride(0) % 16 == 0
    )


def run_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = False,
    lower_bound: Optional[float] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    num_spec_tokens: Optional[int] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    initial_state_source: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    beta_is_logit: bool = False,
    *,
    verify_parents: Optional[torch.Tensor] = None,
    backend: Literal["cute-dsl", "cake", "auto"] = "cute-dsl",
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    r"""Recurrent KDA (Kimi Delta Attention) decode kernel.

    This implements the decode phase of KDA linear attention with per-key-dimension
    gating, processing one token at a time and updating the recurrent state in-place.
    The logical recurrent state ``S`` is ``[K, V]`` and is stored transposed as
    ``[V, K]`` in the kernel. Per token:
    ``S = exp(g)[..., None] * S + beta * outer(k, v - k @ S)`` and
    ``o = q @ S``.

    Args:
        q (torch.Tensor):
            Current query of shape ``[B, T, H, K]``, where ``T=1`` for standard
            decode and ``T=1+S`` for speculative decode with ``num_spec_tokens=S``.
            With ``cu_seqlens``, use packed shape ``[1, total_tokens, H, K]``;
            k, v, g, beta, and output use the same packed leading dimensions.
            Must be bfloat16.
        k (torch.Tensor):
            Current key of shape ``[B, T, H, K]``. Must be bfloat16.
        v (torch.Tensor):
            Current value of shape ``[B, T, HV, V]``. Must be bfloat16.
            GQA is applied when ``HV != H``.
        g (torch.Tensor):
            Per-K-dimension gate of shape ``[B, T, HV, K]``. Must be bfloat16.
            Log-space if pre-computed, raw input if ``use_gate_in_kernel=True``.
        beta (torch.Tensor):
            Delta-rule learning rate of shape ``[B, T, HV]``. Must be bfloat16.
            Pre-sigmoided unless ``beta_is_logit=True``.
        A_log (Optional[torch.Tensor]):
            Log decay parameter of shape ``[H]``. Must be float32.
            Required when ``use_gate_in_kernel=True``.
        dt_bias (Optional[torch.Tensor]):
            Per-head-K decay bias of shape ``[H*K]``. Must be float32.
        scale (Optional[float]):
            Scale factor for queries. If None, defaults to ``1 / sqrt(K)``.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape ``[N, HV, V, K]``. bfloat16 or float32; the
            state is read and written back in its own dtype.
            If None, zero-initialized. Updated in-place. For batched spec decode
            without ``cu_seqlens``, ``N`` is the packed checkpoint-slot count
            ``B * (1 + num_spec_tokens)`` when ``ssm_state_indices`` is omitted.
        output_final_state (bool):
            Whether to return the final state. Default: ``False``.
        use_qk_l2norm_in_kernel (bool):
            Whether to apply L2 normalization to Q and K. Default: ``True``.
        use_gate_in_kernel (bool):
            Whether to compute the gate inside the kernel from ``A_log`` and ``g``.
            Default: ``False``.
        lower_bound (Optional[float]):
            If set, uses ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``
            gate formula. If ``None``, uses
            ``-exp(A_log) * softplus(g + dt_bias)``. A supplied bound must be
            negative.
        cu_seqlens (Optional[torch.Tensor]):
            Cumulative sequence lengths of shape ``[N+1]``. Must be int32.
            Explicit ``T=1`` metadata (one token per sequence, ``N == T``) is
            served by every backend: ``backend="cake"`` launches it on the same
            frozen schedule as the dense ``[B, 1, ...]`` form, while ``"auto"``
            keeps it on CuTe.
        ssm_state_indices (Optional[torch.Tensor]):
            Indexed CUDA graph capture requires a preallocated ``initial_state``.
            State cache indices. Shape ``[N]`` int32 for standard decode, or
            ``[N, 1+S]`` int32 for spec decode (``num_spec_tokens`` must also be
            set). The wrapper flattens 2D indices to ``[N*(1+S)]`` before
            passing to the kernel.
        num_spec_tokens (Optional[int]):
            Number of speculative tokens (S). When set, processes 1+S tokens in a single
            fused kernel launch. If ``cu_seqlens`` is provided, requires 2D
            ``ssm_state_indices`` ``[N, 1+S]``. If ``cu_seqlens`` is not provided,
            the wrapper auto-builds the packed format from ``[B, 1+S, ...]`` inputs
            (batched spec-decode shim). Must be >= 1.
        num_accepted_tokens (Optional[torch.Tensor]):
            Per-sequence accepted token count from the previous spec decode round.
            Shape ``[N]`` int32. When provided, the kernel loads initial state from
            ``ssm_state_indices[n, num_accepted_tokens[n] - 1]`` instead of
            ``ssm_state_indices[n, 0]``.
            Kernel still writes all T=1+S checkpoint slots. Caller contract:
            ``num_accepted_tokens >= 1`` (the bonus token is always accepted).
            Values above ``1+S`` are clamped to the final checkpoint slot.
            If ``None``, initial state is loaded from ``ssm_state_indices[n, 0]``.
        output (Optional[torch.Tensor]):
            Pre-allocated output tensor. Shape ``[B, 1, HV, V]`` for standard
            decode, ``[1, N*(1+S), HV, V]`` for spec decode with
            ``cu_seqlens``, or ``[B, 1+S, HV, V]`` for batched spec decode
            (``num_spec_tokens=S`` without ``cu_seqlens``). Must be
            pre-allocated for CUDA graph capture; auto-allocated if ``None``.
        initial_state_source (Optional[torch.Tensor]):
            Optional read-only committed state pool ``[N0, HV, V, K]``. When
            provided, token 0 is loaded directly from this pool instead of from
            ``initial_state``, avoiding an external gather into speculative scratch.
        initial_state_indices (Optional[torch.Tensor]):
            Source slot per sequence, shape ``[N]`` int32. Required together
            with ``initial_state_source``.
        beta_is_logit (bool):
            If True, apply sigmoid to ``beta`` inside the recurrent kernel.
            Default False preserves the pre-sigmoided input contract.
        verify_parents (Optional[torch.Tensor]):
            Int32 ``[N, 1+S]`` parent index of each draft token for
            tree-structured drafts (spec mode only). Token ``i`` continues from
            the state token ``verify_parents[n, i]`` left in its checkpoint
            slot instead of from token ``i - 1``, so a fork reloads that slot.
            Requires ``0 <= parent[i] < i`` for ``i >= 1`` (``-1`` is valid only
            at index 0, it is not a second root); the root entry may be -1 or 0.
            The slots of one row of ``ssm_state_indices`` must be distinct, since
            a fork reloads a slot an earlier token wrote. Committing an accepted leaf needs no extra call: pass
            ``num_accepted_tokens = leaf_index + 1`` on the next round. With
            ``None`` the draft is a chain. Checked on device only when
            ``FLASHINFER_VALIDATE_VERIFY_PARENTS=1``; with the check off, an
            out-of-range parent or one whose slot is ``-1`` continues from
            token ``i - 1``. Not supported with ``backend="cake"``.
        backend (Literal["cute-dsl", "cake", "auto"]):
            ``"cute-dsl"`` preserves the existing implementation.
            ``"cake"`` strictly selects one exported Cake specialization and
            raises rather than falling back when its contract is unsupported.
            ``"auto"`` selects Cake only for its native equal-head/D128/T1
            unbounded-softplus contract and otherwise preserves CuTe DSL.
            ``"auto"`` accepts exactly what ``"cute-dsl"`` accepts. With
            ``ssm_state_indices`` and ``output_final_state=True``, both Cake
            and CuTe DSL update and return the caller's state pool in place.

    Returns:
        Tuple[torch.Tensor, Optional[torch.Tensor]]:
            - output: Shape ``[B, 1, HV, V]`` (standard),
              ``[1, N*(1+S), HV, V]`` (spec decode with ``cu_seqlens``), or
              ``[B, 1+S, HV, V]`` (batched spec decode without
              ``cu_seqlens``). Padded sequence positions are zero-filled
              in spec mode.
            - state: Updated state of shape ``[N, HV, V, K]`` if
              ``output_final_state=True``, else ``None``. For batched spec
              decode without ``cu_seqlens``, this is the packed checkpoint
              state pool used by the shim.

    Note:
        - Requires SM100 (Blackwell) architecture
        - State is bfloat16 or float32 ``[N, HV, V, K]`` and updated in-place
        - HEAD_DIM (K=V) must be 64 or 128
        - When using ``cu_seqlens``, batch size ``B`` must be 1
        - Spec mode (``num_spec_tokens=S``): ``cu_seqlens`` must step by
          ``1+S`` for every row, including padded sequences (which signal via
          ``ssm_state_indices == -1``). This caller contract is not validated
          at runtime to preserve CUDA graph compatibility.
    """
    if backend not in ("cute-dsl", "cake", "auto"):
        raise ValueError(
            f"backend must be 'cute-dsl', 'cake', or 'auto', got {backend!r}"
        )
    if verify_parents is not None:
        if backend == "cake":
            raise ValueError("verify_parents is not supported by backend='cake'")
        if num_spec_tokens is None:
            raise ValueError("verify_parents requires num_spec_tokens (spec decode)")

    B, T, H, K = q.shape
    _, _, HV, V = v.shape
    device = q.device
    if K != V:
        raise ValueError(f"K must equal V, got K={K}, V={V}")
    if K not in (64, 128):
        raise ValueError(f"HEAD_DIM must be 64 or 128, got K={K}")
    for name, tensor in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)):
        if tensor.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be bfloat16, got {tensor.dtype}")
    if initial_state is not None and initial_state.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise TypeError(
            "the CuTe DSL recurrent decode kernels require a bfloat16 or float32 "
            f"state, got {initial_state.dtype}"
        )
    if HV < H or HV % H != 0:
        raise ValueError(f"HV must be a positive multiple of H, got H={H}, HV={HV}")

    if use_gate_in_kernel:
        if A_log is None:
            raise ValueError("A_log is required when use_gate_in_kernel=True")
        if A_log.dtype != torch.float32:
            raise TypeError(f"A_log must be float32, got {A_log.dtype}")
    if dt_bias is not None and dt_bias.dtype != torch.float32:
        raise TypeError(f"dt_bias must be float32, got {dt_bias.dtype}")
    if lower_bound is not None:
        if not use_gate_in_kernel:
            raise ValueError("lower_bound requires use_gate_in_kernel=True")
        if lower_bound >= 0.0:
            raise ValueError("lower_bound must be negative")

    if (
        T == 1
        and H == HV == _T1_FAST_PATH_HEADS
        and K == _T1_FAST_PATH_HEAD_DIM
        and backend in ("cute-dsl", "auto")
        and initial_state_indices is None
        and (
            fast_path_mode := _t1_fast_path_mode(
                q,
                k,
                v,
                g,
                beta,
                A_log,
                dt_bias,
                scale,
                initial_state,
                output_final_state,
                use_qk_l2norm_in_kernel,
                use_gate_in_kernel,
                lower_bound,
                cu_seqlens,
                ssm_state_indices,
                num_spec_tokens,
                num_accepted_tokens,
                output,
                initial_state_source,
                beta_is_logit,
            )
        )
        is not None
    ):
        o = output if output is not None else q.new_empty((B, 1, H, V))
        if fast_path_mode == "raw":
            fp_a_log, fp_dt_bias = A_log, dt_bias.view(-1)
        else:
            fp_a_log, fp_dt_bias = _t1_fast_path_dummy_params(q.device.index)
        launch_unpacked_kda_decode_cute(
            q[:, 0],
            k[:, 0],
            v[:, 0],
            g[:, 0],
            beta[:, 0],
            fp_a_log,
            fp_dt_bias,
            initial_state,
            ssm_state_indices,
            o.view(B, H, V),
            precomputed_gate=(fast_path_mode == "precomputed"),
        )
        return o, None

    if (initial_state_source is None) != (initial_state_indices is None):
        raise ValueError(
            "initial_state_source and initial_state_indices must be provided together"
        )
    if initial_state_source is not None:
        if initial_state_indices.ndim != 1:
            raise ValueError(
                "initial_state_indices must be 1D, "
                f"got shape {list(initial_state_indices.shape)}"
            )
        source_dtype = (
            initial_state.dtype if initial_state is not None else torch.bfloat16
        )
        if initial_state_source.dtype != source_dtype:
            raise ValueError(
                f"initial_state_source must be {source_dtype}, "
                f"got {initial_state_source.dtype}"
            )
        if initial_state_source.shape[1:] != (HV, V, K):
            raise ValueError(
                "initial_state_source must have trailing shape "
                f"[{HV}, {V}, {K}], got {list(initial_state_source.shape)}"
            )

    if (
        num_spec_tokens is not None
        and cu_seqlens is not None
        and ssm_state_indices is None
    ):
        raise ValueError(
            "ssm_state_indices is required when num_spec_tokens is set with cu_seqlens"
        )

    # Batched spec-decode shim: auto-converts [B,T,...] to packed [1,B*T,...] format.
    _batched_spec_B = None
    if num_spec_tokens is not None and cu_seqlens is None:
        T_spec = 1 + num_spec_tokens
        if T_spec != T:
            raise ValueError(
                f"q.shape[1]={T} must equal 1+num_spec_tokens={T_spec} "
                f"when cu_seqlens is not provided"
            )
        if (
            initial_state is not None
            and ssm_state_indices is None
            and initial_state.shape[0] < B * T_spec
        ):
            raise ValueError(
                "initial_state must have at least B*(1+num_spec_tokens) slots "
                "when batched spec decode auto-generates ssm_state_indices"
            )
        _batched_spec_B = B  # save original B for output reshape
        # Reshape [B, T, ...] -> [1, B*T, ...] -- pure view, no copy
        q = q.reshape(1, B * T_spec, H, K)
        k = k.reshape(1, B * T_spec, H, K)
        v = v.reshape(1, B * T_spec, HV, V)
        g = g.reshape(1, B * T_spec, HV, K)
        beta = beta.reshape(1, B * T_spec, HV)
        # Auto-build cu_seqlens: [0, T, 2T, ..., B*T]
        cu_seqlens = torch.arange(
            0, B * T_spec + 1, step=T_spec, dtype=torch.int32, device=device
        )
        # Auto-build ssm_state_indices [B, T] if not provided
        if ssm_state_indices is None:
            ssm_state_indices = torch.arange(
                B * T_spec, dtype=torch.int32, device=device
            ).reshape(B, T_spec)
        # Output pre-allocation: reshape caller-provided output if shape matches
        if output is not None and output.shape == (B, T_spec, HV, V):
            output = output.reshape(1, B * T_spec, HV, V)
        # Update B, T to reflect packed format
        B, T = 1, B * T_spec

    NUM_TOKENS = 1
    zero_padded_output = False
    auto_unbounded_softplus_candidate = (
        backend == "auto"
        and num_spec_tokens is None
        and H > 0
        and HV == H
        and K == 128
        and V == 128
        and use_gate_in_kernel
        and lower_bound is None
        and A_log is not None
        and dt_bias is not None
        # Explicit T=1 ``cu_seqlens`` stays on CuTe under "auto": the Cake
        # route serves it (``backend="cake"``), but in the launch-bound regime
        # CuTe's host path is the cheaper one.
        and cu_seqlens is None
    )
    if (
        initial_state is None
        and ssm_state_indices is not None
        and torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError(
            "Provide initial_state for indexed CUDA graph capture: "
            "the pool size depends on device-side ssm_state_indices"
        )
    if cu_seqlens is not None:
        if B != 1:
            raise ValueError(f"Batch size must be 1 with cu_seqlens, got B={B}")
        if num_spec_tokens is not None:
            if num_spec_tokens <= 0:
                raise ValueError(
                    f"num_spec_tokens must be >= 1, got {num_spec_tokens}. "
                    f"Use num_spec_tokens=None for standard decode."
                )
            NUM_TOKENS = 1 + num_spec_tokens
            N = cu_seqlens.shape[0] - 1
            if ssm_state_indices.ndim != 2 or ssm_state_indices.shape[1] != NUM_TOKENS:
                raise ValueError(
                    f"ssm_state_indices must be 2D [N, {NUM_TOKENS}] in spec mode, "
                    f"got shape {list(ssm_state_indices.shape)}"
                )
            if ssm_state_indices.shape[0] != N:
                raise ValueError(
                    f"ssm_state_indices.shape[0]={ssm_state_indices.shape[0]} must equal "
                    f"N={N} (cu_seqlens.shape[0]-1)"
                )
            if initial_state is not None and initial_state.shape[0] == 0:
                raise ValueError(
                    "initial_state must have at least 1 slot when cu_seqlens is used"
                )
        N = cu_seqlens.shape[0] - 1
        grid_seqs = N
        sequence_heads = grid_seqs * HV
        use_one_warp = NUM_TOKENS == 1 and sequence_heads >= ONE_WARP_MIN_SEQUENCE_HEADS
        if verify_parents is not None:
            if not isinstance(verify_parents, torch.Tensor):
                raise TypeError("verify_parents must be a torch.Tensor")
            if verify_parents.dtype != torch.int32:
                raise TypeError(
                    f"verify_parents must be int32, got {verify_parents.dtype}"
                )
            if verify_parents.device != device:
                raise ValueError("verify_parents must be on the query device")
            if tuple(verify_parents.shape) != (N, NUM_TOKENS):
                raise ValueError(
                    f"verify_parents must have shape [{N}, {NUM_TOKENS}], "
                    f"got {list(verify_parents.shape)}"
                )
            _assert_verify_parents(verify_parents)
        if initial_state_indices is not None and initial_state_indices.shape[0] < N:
            raise ValueError(
                "initial_state_indices must contain one entry per sequence, "
                f"got {initial_state_indices.shape[0]} entries for N={N}"
            )
        cu_seqlens_i32 = cu_seqlens.to(torch.int32)
        ssi = (
            ssm_state_indices.to(torch.int32).contiguous().view(-1)
            if ssm_state_indices is not None
            else torch.arange(N, dtype=torch.int32, device=device)
        )
        if initial_state is None:
            max_idx = (
                max(0, int(ssi[ssi >= 0].max().item())) + 1 if (ssi >= 0).any() else 1
            )
            state = torch.zeros(max_idx, HV, V, K, device=device, dtype=torch.bfloat16)
        else:
            state = initial_state
        if num_spec_tokens is not None:
            # The grouped-CTA kernel defines padded and orphan output positions,
            # so reuse the caller buffer without a separate zero-fill launch.
            if (
                output is not None
                and output.shape == (1, N * NUM_TOKENS, HV, V)
                and output.dtype == q.dtype
                and output.device == device
            ):
                out_buf = output
            else:
                out_buf = torch.empty(
                    1, N * NUM_TOKENS, HV, V, device=device, dtype=q.dtype
                )
        else:
            zero_padded_output = use_one_warp and K == 128 and v.shape[1] == N
            if (
                output is not None
                and output.shape == v.shape
                and output.dtype == q.dtype
                and output.device == device
            ):
                # D128 one-warp writes inactive rows itself. D64 one-warp still
                # needs the fill; the grouped path defines every output slot.
                if use_one_warp and not zero_padded_output:
                    output.zero_()
                out_buf = output
            else:
                if use_one_warp and not zero_padded_output:
                    out_buf = torch.zeros_like(v)
                else:
                    out_buf = torch.empty_like(v)
    else:
        if T != 1:
            raise ValueError(
                f"Decode only supports T=1 without cu_seqlens, got T={T}. "
                f"For multi-token decode, use cu_seqlens or num_spec_tokens."
            )
        if (
            initial_state is not None
            and not initial_state.is_contiguous()
            and backend != "cake"
            # Only the indexed Cake convention tolerates a non-contiguous pool: it
            # passes the pool through and gathers via ``ssi``. Without indices it
            # would copy, so the check still applies to the "auto" candidate.
            and not (
                auto_unbounded_softplus_candidate and ssm_state_indices is not None
            )
        ):
            raise ValueError(
                "non-contiguous initial_state requires cu_seqlens: without cu_seqlens "
                "the wrapper calls .contiguous() which copies the state, so in-place "
                "updates would be silently lost on the original tensor"
            )
        grid_seqs = B
        sequence_heads = grid_seqs * HV
        use_one_warp = sequence_heads >= ONE_WARP_MIN_SEQUENCE_HEADS
        cu_seqlens_i32 = None
        ssi = None
        copy_back_indices = None
        if initial_state_indices is not None and initial_state_indices.shape[0] < B:
            raise ValueError(
                "initial_state_indices must contain one entry per batch row, "
                f"got {initial_state_indices.shape[0]} entries for B={B}"
            )
        if ssm_state_indices is not None:
            if (
                ssm_state_indices.ndim not in (1, 2)
                or (ssm_state_indices.ndim == 2 and ssm_state_indices.shape != (B, 1))
                or ssm_state_indices.numel() != B
            ):
                raise ValueError(
                    "ssm_state_indices must have shape [B] or [B, 1] for single-token "
                    f"decode, got {list(ssm_state_indices.shape)} for B={B}"
                )
            ssi = (
                ssm_state_indices
                if ssm_state_indices.dtype == torch.int32
                and ssm_state_indices.ndim == 1
                and ssm_state_indices.is_contiguous()
                else ssm_state_indices.to(torch.int32).contiguous().view(-1)
            )
        if initial_state is None:
            if ssm_state_indices is not None:
                max_idx = (
                    max(0, int(ssi[ssi >= 0].max().item())) + 1
                    if (ssi >= 0).any()
                    else 1
                )
                state = torch.zeros(
                    max_idx, HV, V, K, device=device, dtype=torch.bfloat16
                )
            else:
                state = torch.zeros(B, HV, V, K, device=device, dtype=torch.bfloat16)
        elif (
            ssm_state_indices is not None
            or backend == "cake"
            or auto_unbounded_softplus_candidate
        ):
            state = initial_state
        else:
            state = initial_state.contiguous()
        if (
            output is not None
            and output.shape == (B, 1, HV, V)
            and output.dtype == q.dtype
            and output.device == device
        ):
            out_buf = output
        else:
            out_buf = torch.empty(B, 1, HV, V, device=device, dtype=q.dtype)

    # With no packed tokens there is no safe address for predicated loads and
    # no recurrent update to perform. Output initialization above defines the
    # result while the caller-owned state remains unchanged.
    if cu_seqlens_i32 is not None and q.shape[1] == 0:
        if backend == "cake":
            raise ValueError(
                "backend='cake' does not support this recurrent_kda decode contract"
            )
        return (out_buf, state if output_final_state else None)

    # Compile-time controls shared by both kernel architectures.
    USE_QK_NORM = 1 if use_qk_l2norm_in_kernel else 0
    HAS_BIAS = 1 if dt_bias is not None else 0
    USE_LB = 1 if lower_bound is not None else 0
    HAS_SOURCE = 1 if initial_state_source is not None else 0
    BETA_LOGIT = 1 if beta_is_logit else 0

    # Dummy tensors for unused optional args (TVM FFI requires all args present)
    global _dummy_cache
    dc = _dummy_cache.get(device)
    if dc is None:
        dc = {
            "f32_1": torch.zeros(1, device=device, dtype=torch.float32),
            "i32_1": torch.zeros(1, device=device, dtype=torch.int32),
        }
        if not torch.cuda.is_current_stream_capturing():
            _dummy_cache[device] = dc

    if num_accepted_tokens is not None:
        num_accepted_tokens_i32 = (
            num_accepted_tokens
            if num_accepted_tokens.dtype == torch.int32
            else num_accepted_tokens.to(torch.int32)
        )
    elif cu_seqlens_i32 is not None and NUM_TOKENS > 1:
        nat_key = f"i32_ones_{cu_seqlens_i32.shape[0] - 1}"
        if nat_key not in dc:
            dc = _cache_for_write(dc)
            dc[nat_key] = torch.ones(
                cu_seqlens_i32.shape[0] - 1, device=device, dtype=torch.int32
            )
        num_accepted_tokens_i32 = dc[nat_key]
    else:
        num_accepted_tokens_i32 = dc["i32_1"]

    # The frozen family uses one packed token axis and explicit sequence
    # metadata for every T. Standard decode exposes [B, 1, ...] and no
    # metadata, so normalize its exact dense contract with views plus cached
    # identity tensors. An explicit Cake request raises if normalization cannot
    # satisfy the frozen ABI.
    frozen_q = q
    frozen_k = k
    frozen_v = v
    frozen_g = g
    frozen_beta = beta
    frozen_out = out_buf
    frozen_cu_seqlens = cu_seqlens_i32
    frozen_ssi = ssi
    frozen_num_accepted_tokens = num_accepted_tokens_i32
    auto_unbounded_softplus = auto_unbounded_softplus_candidate and NUM_TOKENS == 1
    if (
        (backend == "cake" or auto_unbounded_softplus)
        and NUM_TOKENS == 1
        and cu_seqlens_i32 is None
        and initial_state_indices is None
        and copy_back_indices is None
    ):
        try:
            q_strides = q.stride()
            frozen_q = torch.as_strided(
                q,
                (1, grid_seqs, H, K),
                (
                    grid_seqs * q_strides[0],
                    q_strides[0],
                    q_strides[2],
                    q_strides[3],
                ),
                storage_offset=q.storage_offset(),
            )
            k_strides = k.stride()
            frozen_k = torch.as_strided(
                k,
                (1, grid_seqs, H, K),
                (
                    grid_seqs * k_strides[0],
                    k_strides[0],
                    k_strides[2],
                    k_strides[3],
                ),
                storage_offset=k.storage_offset(),
            )
            v_strides = v.stride()
            frozen_v = torch.as_strided(
                v,
                (1, grid_seqs, HV, V),
                (
                    grid_seqs * v_strides[0],
                    v_strides[0],
                    v_strides[2],
                    v_strides[3],
                ),
                storage_offset=v.storage_offset(),
            )
            beta_strides = beta.stride()
            frozen_beta = torch.as_strided(
                beta,
                (1, grid_seqs, HV),
                (grid_seqs * beta_strides[0], beta_strides[0], beta_strides[2]),
                storage_offset=beta.storage_offset(),
            )
            out_strides = out_buf.stride()
            frozen_out = torch.as_strided(
                out_buf,
                (1, grid_seqs, HV, V),
                (
                    grid_seqs * out_strides[0],
                    out_strides[0],
                    out_strides[2],
                    out_strides[3],
                ),
                storage_offset=out_buf.storage_offset(),
            )
            g_strides = g.stride()
            frozen_g = g.as_strided(
                (1, grid_seqs, HV, K),
                (grid_seqs * g_strides[0], g_strides[0], g_strides[2], g_strides[3]),
            )
        except RuntimeError:
            pass
        else:
            cu_key = f"flashkda_t1_cu_seqlens_{grid_seqs}"
            if cu_key not in dc:
                dc = _cache_for_write(dc)
                dc[cu_key] = torch.arange(
                    grid_seqs + 1,
                    dtype=torch.int32,
                    device=device,
                )
            if frozen_ssi is None:
                ssi_key = f"flashkda_t1_state_indices_{grid_seqs}"
                if ssi_key not in dc:
                    dc = _cache_for_write(dc)
                    dc[ssi_key] = torch.arange(
                        grid_seqs,
                        dtype=torch.int32,
                        device=device,
                    ).reshape(grid_seqs, 1)
                frozen_ssi = dc[ssi_key].view(-1)
            nat_key = f"flashkda_t1_num_accepted_tokens_{grid_seqs}"
            if nat_key not in dc:
                dc = _cache_for_write(dc)
                dc[nat_key] = torch.ones(
                    grid_seqs,
                    dtype=torch.int32,
                    device=device,
                )
            frozen_cu_seqlens = dc[cu_key]
            frozen_num_accepted_tokens = dc[nat_key]
    elif (
        (backend == "cake" or auto_unbounded_softplus)
        and NUM_TOKENS == 1
        and cu_seqlens_i32 is not None
        and num_accepted_tokens is None
    ):
        # Explicit T=1 metadata carries exactly one token per sequence, so the
        # per-sequence accepted-token count the frozen ABI reads is always 1;
        # supply the same cached ones vector the dense form synthesizes instead
        # of the one-element placeholder the CuTe path ignores.
        nat_key = f"flashkda_t1_num_accepted_tokens_{grid_seqs}"
        if nat_key not in dc:
            dc = _cache_for_write(dc)
            dc[nat_key] = torch.ones(grid_seqs, dtype=torch.int32, device=device)
        frozen_num_accepted_tokens = dc[nat_key]

    effective_scale = scale if scale is not None else 1.0 / math.sqrt(K)
    flash_kda_decode_variant = (
        _select_flash_kda_decode_variant_cached(
            q=frozen_q,
            k=frozen_k,
            v=frozen_v,
            g=frozen_g,
            beta=frozen_beta,
            state=state,
            out=frozen_out,
            cu_seqlens=frozen_cu_seqlens,
            ssm_state_indices=frozen_ssi,
            num_accepted_tokens=frozen_num_accepted_tokens,
            scale=effective_scale,
            num_tokens=NUM_TOKENS,
            num_spec_tokens=num_spec_tokens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            lower_bound=lower_bound,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state_source=initial_state_source,
            beta_is_logit=beta_is_logit,
        )
        if backend == "cake" or auto_unbounded_softplus
        else None
    )
    if flash_kda_decode_variant is None:
        if backend == "cake":
            raise ValueError(
                "the requested Cake recurrent_kda decode contract is unsupported"
            )
        if (
            auto_unbounded_softplus
            and cu_seqlens_i32 is None
            and initial_state is not None
            and ssm_state_indices is None
        ):
            # Cake was not selected; restore CuTe's dense convention.
            state = initial_state.contiguous()
    if flash_kda_decode_variant is not None:
        _run_flash_kda_decode(
            flash_kda_decode_variant,
            q=frozen_q,
            k=frozen_k,
            v=frozen_v,
            g=frozen_g,
            beta=frozen_beta,
            state=state,
            out=frozen_out,
            cu_seqlens=frozen_cu_seqlens,
            ssm_state_indices=frozen_ssi,
            num_accepted_tokens=frozen_num_accepted_tokens,
            scale=effective_scale,
            A_log=A_log if A_log is not None else dc["f32_1"],
            dt_bias=dt_bias if dt_bias is not None else dc["f32_1"],
            lower_bound=lower_bound if lower_bound is not None else 0.0,
            beta_is_logit=beta_is_logit,
        )
        if _batched_spec_B is not None:
            out_buf = out_buf.reshape(_batched_spec_B, 1 + num_spec_tokens, HV, V)
        return (out_buf, state if output_final_state else None)

    q_kern = q
    k_kern = k
    v_kern = v
    g_kern = g
    beta_kern = beta
    out_kern = out_buf
    copy_out_back = False
    if cu_seqlens_i32 is None and ssm_state_indices is not None:
        if _can_index_state_in_place(initial_state, HV, V, K):
            if B == 0:
                return (out_buf, state if output_final_state else None)
            if use_one_warp:
                # Route batched [B, 1] + ssm_state_indices onto the packed kernel
                # path to avoid host gather/scatter of the selected state rows (#6560).
                cu_key = f"batched_t1_cu_seqlens_{B}"
                if cu_key not in dc:
                    dc = _cache_for_write(dc)
                    dc[cu_key] = torch.arange(B + 1, dtype=torch.int32, device=device)
                cu_seqlens_i32 = dc[cu_key]
                q_kern = (
                    q.view(1, B, H, K)
                    if q.is_contiguous()
                    else q.reshape(1, B, H, K).contiguous()
                )
                k_kern = (
                    k.view(1, B, H, K)
                    if k.is_contiguous()
                    else k.reshape(1, B, H, K).contiguous()
                )
                v_kern = (
                    v.view(1, B, HV, V)
                    if v.is_contiguous()
                    else v.reshape(1, B, HV, V).contiguous()
                )
                beta_kern = (
                    beta.view(1, B, HV)
                    if beta.is_contiguous()
                    else beta.reshape(1, B, HV).contiguous()
                )
                if g.is_contiguous():
                    g_kern = g.view(1, B, HV, K)
                elif g.stride(2) == K and g.stride(3) == 1 and g.stride(0) % 16 == 0:
                    g_kern = torch.as_strided(
                        g,
                        (1, B, HV, K),
                        (B * g.stride(0), g.stride(0), g.stride(2), g.stride(3)),
                        storage_offset=g.storage_offset(),
                    )
                else:
                    g_kern = g.reshape(1, B, HV, K).contiguous()
                if out_buf.is_contiguous():
                    out_kern = out_buf.view(1, B, HV, V)
                else:
                    out_kern = torch.empty(1, B, HV, V, device=device, dtype=q.dtype)
                    copy_out_back = True
                zero_padded_output = K == 128
                if not zero_padded_output:
                    out_kern.zero_()
            elif not out_buf.is_contiguous():
                # The grouped branch already normalizes inputs to [1, -1, ...] and
                # caches grouped_cu_seqlens; only stage a non-contiguous caller output.
                out_kern = torch.empty(1, B, HV, V, device=device, dtype=q.dtype)
                copy_out_back = True
        else:
            # Non-16-aligned outer stride can arrive via the auto fallback for
            # Cake; keep gather/scatter because state_fake requires div-16 stride.
            # Gather by flattened slot, keeping a dense row per request.
            # Padding must neither alias the last pool row nor be written back.
            copy_back_indices = ssi
            state = initial_state.index_select(0, ssi.clamp_min(0))
            ssi = None

    if dt_bias is not None and dt_bias.ndim != 1:
        dt_bias = dt_bias.reshape(-1)

    if use_one_warp:
        USE_GATE = 1 if use_gate_in_kernel else 0
        USE_CU = 1 if cu_seqlens_i32 is not None else 0
        ZERO_PADDED_OUTPUT = 1 if zero_padded_output else 0
        HAS_NAT = 1 if num_accepted_tokens is not None else 0
        tile_rows, reduction_schedule = _select_kernel_schedule(
            K,
            NUM_TOKENS,
            use_gate_in_kernel,
            sequence_heads,
        )
        compiled = _get_compiled_kernel(
            K,
            USE_QK_NORM,
            USE_GATE,
            HAS_BIAS,
            USE_LB,
            USE_CU,
            HAS_SOURCE,
            BETA_LOGIT,
            NUM_TOKENS,
            tile_rows,
            reduction_schedule,
            ZERO_PADDED_OUTPUT,
            HAS_NAT,
            1 if state.dtype == torch.float32 else 0,
        )
        compiled(
            q_kern,
            k_kern,
            v_kern,
            g_kern,
            beta_kern,
            state,
            initial_state_source if initial_state_source is not None else state,
            initial_state_indices.to(torch.int32).contiguous()
            if initial_state_indices is not None
            else dc["i32_1"],
            out_kern,
            A_log if A_log is not None else dc["f32_1"],
            dt_bias if dt_bias is not None else dc["f32_1"],
            cu_seqlens_i32 if cu_seqlens_i32 is not None else dc["i32_1"],
            ssi if ssi is not None else dc["i32_1"],
            num_accepted_tokens_i32,
            scale if scale is not None else 1.0 / math.sqrt(K),
            1e-6,
            lower_bound if lower_bound is not None else 0.0,
        )
    else:
        # Normalize both dense and indexed calls to the grouped kernel's packed
        # token axis. Only a non-contiguous gate requires materialization.
        q_grouped = q_kern.reshape(1, -1, H, K)
        k_grouped = k_kern.reshape(1, -1, H, K)
        v_grouped = v_kern.reshape(1, -1, HV, V)
        g_grouped = g_kern.reshape(1, -1, HV, K)
        if not g_grouped.is_contiguous():
            g_grouped = g_grouped.contiguous()
        beta_grouped = beta_kern.reshape(1, -1, HV)
        out_grouped = out_kern.reshape(1, -1, HV, V)

        # The grouped kernel always uses packed sequence metadata. Cache the
        # identity forms needed by dense standard decode and optional sources.
        if ssi is None:
            state_indices_key = f"grouped_state_indices_{grid_seqs}_{NUM_TOKENS}"
            if state_indices_key not in dc:
                dc = _cache_for_write(dc)
                dc[state_indices_key] = torch.arange(
                    grid_seqs * NUM_TOKENS,
                    dtype=torch.int32,
                    device=device,
                ).reshape(grid_seqs, NUM_TOKENS)
            state_indices_grouped = dc[state_indices_key]
        else:
            state_indices_grouped = ssi.reshape(grid_seqs, NUM_TOKENS)

        row_indices_key = f"grouped_row_indices_{grid_seqs}"
        if row_indices_key not in dc:
            dc = _cache_for_write(dc)
            dc[row_indices_key] = torch.zeros(
                grid_seqs, dtype=torch.int32, device=device
            )
        source_indices_grouped = (
            initial_state_indices.to(torch.int32).contiguous()
            if initial_state_indices is not None
            else dc[row_indices_key]
        )

        if cu_seqlens_i32 is None:
            cu_key = f"grouped_cu_seqlens_{grid_seqs}"
            if cu_key not in dc:
                dc = _cache_for_write(dc)
                dc[cu_key] = torch.arange(
                    grid_seqs + 1, dtype=torch.int32, device=device
                )
            cu_grouped = dc[cu_key]
        else:
            cu_grouped = cu_seqlens_i32

        a_log_key = f"grouped_a_log_{H}"
        if a_log_key not in dc:
            dc = _cache_for_write(dc)
            dc[a_log_key] = torch.empty(H, dtype=torch.float32, device=device)
        gate_mode = 0 if not use_gate_in_kernel else (2 if USE_LB else 1)
        a_log_grouped = A_log if A_log is not None else dc[a_log_key]
        dt_bias_grouped = dt_bias if dt_bias is not None else dc["f32_1"]
        source_grouped = (
            initial_state_source if initial_state_source is not None else state
        )
        grouped_key = (
            K,
            NUM_TOKENS,
            H,
            HV,
            gate_mode,
            HAS_BIAS,
            BETA_LOGIT,
            USE_QK_NORM,
            HAS_SOURCE,
            state.dtype,
            1 if verify_parents is not None else 0,
        )
        parents_grouped = (
            verify_parents.contiguous().view(-1)
            if verify_parents is not None
            else dc["i32_1"]
        )
        compiled_grouped = _get_grouped_compiled(
            grouped_key,
            q_grouped,
            k_grouped,
            v_grouped,
            g_grouped,
            beta_grouped,
            a_log_grouped,
            dt_bias_grouped,
            cu_grouped,
            state_indices_grouped,
            num_accepted_tokens_i32,
            parents_grouped,
            state,
            source_grouped,
            source_indices_grouped,
            out_grouped,
        )
        compiled_grouped(
            q_grouped,
            k_grouped,
            v_grouped,
            g_grouped,
            beta_grouped,
            a_log_grouped,
            dt_bias_grouped,
            cu_grouped,
            state_indices_grouped,
            num_accepted_tokens_i32,
            parents_grouped,
            state,
            source_grouped,
            source_indices_grouped,
            out_grouped,
            int(grid_seqs),
            int(q_grouped.shape[1]),
            int(g_grouped.stride(1)),
            int(state.stride(0)),
            int(source_grouped.stride(0)),
            int(source_indices_grouped.stride(0)),
            float(scale if scale is not None else 1.0 / math.sqrt(K)),
            float(lower_bound if lower_bound is not None else 0.0),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )

    if copy_out_back:
        out_buf.copy_(out_kern.view(B, 1, HV, V))

    if cu_seqlens_i32 is None and copy_back_indices is not None:
        from ._scatter_state import scatter_state

        scatter_state(state, initial_state, copy_back_indices)
        out_buf.masked_fill_(copy_back_indices[:, None, None, None] < 0, 0)
        returned_state = initial_state
    else:
        returned_state = state

    # Reshape output back to [B, T, HV, V] for batched spec decode
    if _batched_spec_B is not None:
        T_spec = 1 + num_spec_tokens
        out_buf = out_buf.reshape(_batched_spec_B, T_spec, HV, V)

    return (out_buf, returned_state if output_final_state else None)
