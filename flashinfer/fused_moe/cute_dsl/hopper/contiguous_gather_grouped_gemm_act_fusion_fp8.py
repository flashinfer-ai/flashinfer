# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Kernel structure adapted from FlashInfer's SM90 MoE GEMM1
# (contiguous_gather_grouped_gemm_act_fusion.py) and the NVIDIA CUTLASS CuTe-DSL
# example examples/python/CuTeDSL/hopper/dense_gemm_persistent.py (BSD-3-Clause).

"""SM90 FP8 MoE GEMM1 with a fused gated activation, and the FP8 quantization of its
output (CuTe DSL).

For every valid row r of the ``moe_sort`` layout (token t = expanded index // topk,
local expert e):

    [up, gate]  = (x[t] * x_scale[t]) @ (w1[e] * w1_scale[e][:, None]).T
    h[r]        = act(gate) * up, rounded to BF16                  [P, I]
    a2_scale[r] = max(max(abs(h[r])) / 448, 1 / (448 * 512))
    a2[r]       = e4m3(h[r] * rcp_approx(a2_scale[r]))

``act`` is gelu_tanh (``ActivationType.GegluTanh``, GeGLU-tanh) or silu
(``ActivationType.Swiglu``, SwiGLU), a compile-time choice.
The up and gate columns are interleaved every 32 columns. The E4M3 conversion
rounds to nearest even and saturates. Padding rows get a2 = 0 and a2_scale = 0.

FP8 WGMMA keeps its FP32 accumulator fragment across the K loop; the kernel does
not periodically accumulate partial sums in separate FP32 registers. (For FP8
inputs the PTX ISA documents this accumulation as more precise than half and less
precise than single precision.) The scales are applied afterwards; for GeGLU-tanh
the GELU's 0.5 is folded into the up columns' scale.

Two kernels run back to back on one stream:

- ``Sm90Fp8ContiguousGatherGroupedGemmActFusionKernel``: persistent
  warp-specialized grouped GEMM on 128 x 256 accumulator tiles. Warp 0 loads the
  weight tile by TMA (multicast over a (2, 1) cluster when both M tiles belong to
  the same expert), warps 1-3 gather the token rows of x by cp.async, and two
  consumer warpgroups run FP8 WGMMA, dequantize, apply the activation and store h
  from registers.
- ``Sm90Fp8PermutedRowQuantKernel``: launched with Programmatic Dependent Launch;
  every CTA waits for GEMM1 (``griddepcontrol.wait``) before it reads h, then
  quantizes part of the rows of one M tile.
"""

import dataclasses
import math
from typing import Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import cpasync
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from flashinfer.cute_dsl.fp4_common import (
    FLOAT8_E4M3_MAX,
    bfloat2_to_float2_scaled,
    fdiv_rn,
)
from flashinfer.tllm_enums import ActivationType

from .utils import (
    gmem_i32,
    make_smem_layouts,
    make_tma_atoms_and_tensors,
    pack_bf16x2,
)
from ..common.kernel_utils import silu_f32
from ..moe_utils import normalize_cute_dsl_moe_activation_type


MOE_SORT_TILE = 128
# Rows of an M tile that the 96 gather threads load per pass (8 chunks of 16 bytes
# per row).
GATHER_ROWS_PER_PASS = 12
# Row-quantization passes per CTA; a tile is split over more CTAs instead.
MAX_PASSES_PER_CTA = 4
# The operator's fixed tactic: 128-row ``moe_sort`` tiles by 256 accumulator columns
# (128 up/gate column pairs of h) on two consumer warpgroups, (2, 1) clusters,
# persistent walk along N with swizzle 8. The kernel is written for (2, 1)
# clusters only: B's multicast and the per-cluster tile validity assume the pair.
TILE_SHAPE_MN = (MOE_SORT_TILE, 256)
CLUSTER_SHAPE_MN = (2, 1)
SWIZZLE_SIZE = 8
INT32_LIMIT = 2**31
# The row quantization holds a whole row of h in registers (up to 4 chunks per
# thread).
MAX_INTER = 16384
# Gated activations of the epilogue, h = act(gate) * up.
SUPPORTED_ACTIVATION_TYPES = (ActivationType.Swiglu, ActivationType.GegluTanh)


def normalize_activation_type(activation_type) -> int:
    """``activation_type`` as an int; raises ValueError unless it is one of
    ``SUPPORTED_ACTIVATION_TYPES``."""
    activation, _ = normalize_cute_dsl_moe_activation_type(
        activation_type, SUPPORTED_ACTIVATION_TYPES, backend="the SM90 FP8 MoE GEMM1"
    )
    return int(activation)


def _ld_global_s32(addr):
    """Int32 load from a global-memory byte address."""
    return cute.arch.load(gmem_i32(addr), cutlass.Int32)


@cute.jit
def _ld_global_cg_v4_pred(addr, pred):
    """16-byte ``ld.global.cg`` load (cached in L2, not in L1) when ``pred`` (Int32)
    is non-zero; otherwise four zero words and no memory access."""
    r = cute.make_rmem_tensor((4,), cutlass.Int32)
    r.fill(0)
    if pred != 0:
        ptr = cute.make_ptr(
            cutlass.Int32, addr, cute.AddressSpace.gmem, assumed_align=16
        )
        v = cute.TensorSSA(
            cute.arch.load(
                ptr, ir.VectorType.get([4], cutlass.Int32.mlir_type), cop="cg"
            ),
            (4,),
            cutlass.Int32,
        )
        r.store(v)
    return r[0], r[1], r[2], r[3]


@dsl_user_op
def _cvt_e4m3x4_satfinite(a, b, c, d, *, loc=None, ip=None):
    """Pack four FP32 values into E4M3 bytes using round-to-nearest-even and finite
    saturation (to +-448), with ``a`` in the low byte and ``d`` in the high byte.
    Inline PTX: fp4_common.cvt_f32_to_e4m3 converts one value per call."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n"
        " cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n mov.b32 $0, {lo, hi}; }",
        "=r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


def _packed_bf16_warp_max(m, mask):
    """Maximum over the ``mask`` lanes of the two BF16 magnitudes packed in ``m``, as
    FP32. The sign-cleared halves order like the magnitudes they encode, so an
    unsigned integer warp reduction finds the largest bit pattern (the floating-point
    ``redux.sync`` needs SM100). That pattern becomes the high half of the FP32."""
    w = cutlass.Uint32(m)
    lo = w & cutlass.Uint32(0x7FFF)
    hi = (w >> cutlass.Uint32(16)) & cutlass.Uint32(0x7FFF)
    c = cute.arch.warp_redux_sync(cutlass.max(lo, hi), "umax", mask)
    t = cute.make_rmem_tensor((1,), cutlass.Uint32)
    t[0] = c << cutlass.Uint32(16)
    return cute.recast_tensor(t, cutlass.Float32)[0]


@dsl_user_op
def _packed_bf16x8_absmax(m, w0, w1, w2, w3, *, loc=None, ip=None):
    """Running packed maximum magnitude over eight BF16 values (four words): each
    half of the result holds max(|m|, |w0|, ..., |w3|) of that half.
    ``max.xorsign.abs.bf16x2`` selects the larger magnitude, so the result is exact.
    Its sign bit carries no meaning; _packed_bf16_warp_max drops it. Inline PTX: one
    instruction per word, where fp4_common needs an abs and a max."""
    res = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Int32(m).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(w3).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 t;\n max.xorsign.abs.bf16x2 t, $1, $2;\n"
        " max.xorsign.abs.bf16x2 t, t, $3;\n"
        " max.xorsign.abs.bf16x2 t, t, $4;\n max.xorsign.abs.bf16x2 $0, t, $5; }",
        "=r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


def _quantize_bf16x8_to_e4m3x8(w0, w1, w2, w3, y):
    """Output quantization: multiply eight BF16 values of h (four packed words) by the
    FP32 reciprocal ``y`` and convert them to E4M3. Returns two words of four codes
    each."""
    a0, a1 = bfloat2_to_float2_scaled(cutlass.Uint32(w0), y)
    a2, a3 = bfloat2_to_float2_scaled(cutlass.Uint32(w1), y)
    a4, a5 = bfloat2_to_float2_scaled(cutlass.Uint32(w2), y)
    a6, a7 = bfloat2_to_float2_scaled(cutlass.Uint32(w3), y)
    return (
        _cvt_e4m3x4_satfinite(a0, a1, a2, a3),
        _cvt_e4m3x4_satfinite(a4, a5, a6, a7),
    )


def _st_global_v2_b32(addr, a, b):
    """8-byte store of two 32-bit words to a global-memory byte address."""
    w = cute.make_rmem_tensor((2,), cutlass.Int32)
    w[0] = a
    w[1] = b
    cute.arch.store(gmem_i32(addr, align=8), w.load().ir_value())


def _st_global_f32(addr, v):
    """Float32 store to a global-memory byte address."""
    cute.arch.store(
        cute.make_ptr(cutlass.Float32, addr, cute.AddressSpace.gmem, assumed_align=4),
        cutlass.Float32(v).ir_value(),
    )


def _dequant_acc(acc, s_row_scale, s_col_scale, acc_row_base, acc_col_base, acc_n8):
    """Scale the accumulator in place, in FP32:
    acc[i] *= x_scale[row] * w13_scale[col]. For GeGLU-tanh the up columns' scale
    already carries the GELU's 0.5."""
    for i in range(cute.size(acc)):
        row = acc_row_base + 8 * ((i // 2) % 2)
        col = acc_col_base + (i % 2) + 8 * ((i // 4) % acc_n8)
        acc[i] = acc[i] * s_row_scale[row] * s_col_scale[col]


def _act_store(
    activation_type, tRS_rAcc, n_subs, size_tRS_rD, tRS_rD, lane, h_row0, h_row1
):
    """Apply the gated activation to every 32-column subtile, round to BF16 and
    store h to global memory. With gate g and up u of one h column:

        GeGLU-tanh:  h = u' * (g + g * tanh(c * (g + 0.044715 * g^3)))
        SwiGLU:      h = u * (g * rcp_approx(1 + exp(-g)))

    GeGLU-tanh: c = sqrt(2 / pi) and u' = 0.5 * u, the 0.5 being folded into the up
    columns' scale. This is not common.kernel_utils.gelu_tanh_f32, which applies its
    own 0.5 and builds tanh from a sigmoid. SwiGLU is common.kernel_utils.silu_f32
    with the fast-math exponential, as in the BF16 GEMM1; for g below about -88.7
    exp(-g) overflows and h is a zero (the exact |h| is below 1e-36 * |u| there).

    Subtile s takes two consecutive 16-element chunks of the WGMMA accumulator
    fragment: the up chunk 2s and the gate chunk 2s + 1. Element
    v = v0 + 2 v1 + 4 v2 of a chunk is 8 v1 rows below the thread's first row, at
    column 2 (lane % 4) + v0 + 8 v2 of the subtile.

    Lanes q and q ^ 1 of a quad exchange half of their column pairs, so that each
    lane writes 8 contiguous bytes and each store instruction of a quad covers 32
    contiguous bytes of one row (whole sectors).

    h_row0 / h_row1: byte addresses of the thread's two rows at the tile's first h
    column."""
    q = lane % 4
    par = q % 2
    pm = cutlass.Int32(0) - cutlass.Int32(par)  # all ones on odd lanes

    def sel(x, y):  # odd lane ? x : y (bitwise, no branch)
        return y ^ ((x ^ y) & pm)

    col1 = cutlass.Int64((2 * (q - par) + 8 * par) * 2)
    for nc in range(n_subs):
        base = 2 * nc * size_tRS_rD
        gate_base = base + size_tRS_rD
        for v in range(size_tRS_rD):
            g = tRS_rAcc[gate_base + v]
            if activation_type == ActivationType.GegluTanh.value:
                t = cute.math.tanh(  # hardware approximation (one SFU instruction)
                    g
                    * (
                        cutlass.Float32(0.7978845608028654)
                        + cutlass.Float32(0.7978845608028654 * 0.044715) * (g * g)
                    ),
                    fastmath=True,
                )
                tRS_rD[v] = tRS_rAcc[base + v] * (g + g * t)
            else:
                tRS_rD[v] = tRS_rAcc[base + v] * silu_f32(g, fastmath=True)
        for v1 in range(2):
            a = [
                pack_bf16x2(tRS_rD[2 * v1 + 4 * j], tRS_rD[1 + 2 * v1 + 4 * j])
                for j in range(4)
            ]
            s0 = sel(a[0], a[1])
            s1 = sel(a[2], a[3])
            r0 = cute.arch.shuffle_sync_bfly(s0, offset=1)
            r1 = cute.arch.shuffle_sync_bfly(s1, offset=1)
            lo1 = sel(r0, a[0])
            hi1 = sel(a[1], r0)
            lo2 = sel(r1, a[2])
            hi2 = sel(a[3], r1)
            addr = (h_row1 if v1 == 1 else h_row0) + cutlass.Int64(nc * 64) + col1
            _st_global_v2_b32(addr, lo1, hi1)
            _st_global_v2_b32(addr + 32, lo2, hi2)


@dataclasses.dataclass(frozen=True)
class Sm90Fp8GatherActFusionConfig:
    """Compile-time configuration of
    Sm90Fp8ContiguousGatherGroupedGemmActFusionKernel; one compiled kernel per
    distinct value and problem shape (2I, H, E)."""

    # Token id = token_id_mapping[row] // topk.
    topk: int
    # Accumulator width of the last N tile: 2I - 256 * (N tiles - 1), a multiple of
    # 64.
    last_n: int
    # Maximum number of clusters in GEMM1's persistent grid.
    max_active_clusters: int
    # Launch GEMM1 with PDL; it waits for the kernel before it on the stream.
    enable_pdl: bool = True
    # Gated activation of the epilogue, an int of SUPPORTED_ACTIVATION_TYPES.
    activation_type: int = ActivationType.GegluTanh.value


def select_config(
    inter: int,
    topk: int,
    max_active_clusters: int,
    enable_pdl: bool = True,
    activation_type: int = ActivationType.GegluTanh.value,
) -> Sm90Fp8GatherActFusionConfig:
    """Configuration for one call: ``last_n`` follows from I, ``activation_type`` is
    validated, and the rest passes through."""
    n = 2 * inter
    tile_n = TILE_SHAPE_MN[1]
    return Sm90Fp8GatherActFusionConfig(
        topk=topk,
        last_n=n - tile_n * ((n - 1) // tile_n),
        max_active_clusters=max_active_clusters,
        enable_pdl=enable_pdl,
        activation_type=normalize_activation_type(activation_type),
    )


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def unsupported_reason(
    num_tokens: int, hidden: int, n: int, num_experts: int, permuted_m: int, topk: int
) -> Optional[str]:
    """``None`` if the kernel supports the problem, else the reason it does not.

    ``n`` is the weight row count 2I (interleaved up/gate rows) and ``permuted_m``
    the ``moe_sort`` row count P.
    """
    if hidden <= 0 or hidden % 16:
        return f"H = {hidden} must be a positive multiple of 16 (16-byte FP8 chunks)"
    if n <= 0 or n % 64:
        return (
            f"2I = {n} must be a positive multiple of 64 (whole 32-column up/gate "
            "pairs)"
        )
    if n > 2 * MAX_INTER:
        return f"I = {n // 2} exceeds the supported {MAX_INTER}"
    if num_experts < 1:
        return f"E = {num_experts} must be at least 1"
    if topk < 1:
        return f"topk = {topk} must be at least 1"
    if permuted_m <= 0 or permuted_m % MOE_SORT_TILE:
        return (
            f"permuted rows P = {permuted_m} must be a positive multiple of the "
            f"moe_sort tile {MOE_SORT_TILE}"
        )
    # 32-bit index arithmetic: gather offsets (token * H), expanded indices (token *
    # topk + slot), row numbers, weight-scale offsets (expert * 2I + column), and the
    # weight layout's expert stride (2I * H elements; also the largest stride of the
    # weight's TMA descriptor).
    if (
        num_tokens * hidden >= INT32_LIMIT
        or num_tokens * topk >= INT32_LIMIT
        or permuted_m >= INT32_LIMIT
        or num_experts * n >= INT32_LIMIT
        or n * hidden >= INT32_LIMIT
    ):
        return (
            f"T = {num_tokens}, H = {hidden}, topk = {topk}, P = {permuted_m}, "
            f"E = {num_experts}, 2I = {n} overflow 32-bit indices"
        )
    # The persistent scheduler walks the M x N tile space linearly in 32-bit integers;
    # bound it with M rounded up to whole swizzle groups of clusters and N to whole
    # swizzle groups, with room for the last increment.
    m_tiles = _round_up(permuted_m // MOE_SORT_TILE, CLUSTER_SHAPE_MN[0] * SWIZZLE_SIZE)
    n_tiles = _round_up(
        _round_up(n, TILE_SHAPE_MN[1]) // TILE_SHAPE_MN[1], SWIZZLE_SIZE
    )
    if m_tiles * n_tiles >= INT32_LIMIT // 2:
        return (
            f"P = {permuted_m}, 2I = {n}: {m_tiles} x {n_tiles} tiles overflow the "
            "scheduler's 32-bit index"
        )
    return None


class Sm90Fp8ContiguousGatherGroupedGemmActFusionKernel:
    """Persistent warp-specialized MoE GEMM1: gather + grouped GEMM + activation.

    CTA tile ``TILE_SHAPE_MN`` over the **accumulator**: N counts the interleaved
    up+gate columns, and the C output (h) has N/2 columns. ``config`` holds the
    rest of the specialization (``Sm90Fp8GatherActFusionConfig``).

    Output C (h) is ``[permuted_m, N_total // 2]`` where ``N_total`` is B's row
    count per expert. Only valid rows of h are consumed: the row quantization
    skips h for all other rows and writes zero to both a2 and a2_scale.

    The tensor entry (``__call__``) checks only the A/B dtype. The host wrapper
    ``sm90_fp8_contiguous_gather_grouped_gemm_act_fusion`` validates shapes,
    devices, contiguity and alignment, and applies ``unsupported_reason``.
    """

    @classmethod
    def can_implement(
        cls,
        num_tokens: int,
        hidden: int,
        n: int,
        num_experts: int,
        permuted_m: int,
        topk: int,
    ) -> bool:
        """Whether the kernel supports the problem; ``unsupported_reason`` gives
        the reason when it does not."""
        return (
            unsupported_reason(num_tokens, hidden, n, num_experts, permuted_m, topk)
            is None
        )

    def __init__(
        self, config: Sm90Fp8GatherActFusionConfig, n: int, k: int, num_experts: int
    ):
        """``n``, ``k``, ``num_experts``: the compiled problem's 2I, H and E
        (compile-time constants; T and P stay runtime values). ``config.last_n``:
        accumulator width of the last N tile; when smaller than the tile N, that
        tile runs a narrower WGMMA instead of computing padded columns.

        A (2, 1) cluster pairs two adjacent M-tile CTAs and TMA-multicasts B when
        both tiles belong to the same expert (same-expert tiles are adjacent in
        the contiguous-grouped layout). When the pair spans an expert boundary,
        each CTA loads its own B (both halves, self mask). Validity is per
        cluster: if only the pair's first tile is active, the second CTA still
        runs the full pipeline with zero valid rows (gather predicated off,
        expert borrowed from the peer), because the cluster's empty-barrier
        arrivals are static. A is loaded per CTA by cp.async (never multicast).
        """
        tile_shape_mn = TILE_SHAPE_MN
        self.static_nkl = (n, k, num_experts)
        # h = act(gate) * up: half the accumulator columns.
        self.out_n_factor = 2
        self.activation_type = normalize_activation_type(config.activation_type)
        self.acc_dtype = cutlass.Float32
        self.topk = config.topk
        self.cluster_shape_mn = CLUSTER_SHAPE_MN
        self.swizzle_size = SWIZZLE_SIZE
        self.raster_along_m = False
        self.enable_pdl = config.enable_pdl
        self.last_n = config.last_n
        if self.last_n % 64 != 0 or not (0 < self.last_n <= tile_shape_mn[1]):
            raise ValueError(
                f"last_n={self.last_n} must be a multiple of 64 in (0, tile N]"
            )
        self.has_last = self.last_n != tile_shape_mn[1]
        self.tile_shape_mnk = (*tile_shape_mn, 1)
        # Two consumer warpgroups split the 128 M rows.
        self.atom_layout_mnk = (2, 1, 1)
        self.tiled_mma = None

        self.occupancy = 1
        self.num_dma_warp_groups = 1
        self.num_mma_warp_groups = math.prod(self.atom_layout_mnk)
        self.num_warps_per_warp_group = 4
        self.num_threads_per_warp_group = self.num_warps_per_warp_group * 32
        self.threads_per_cta = (
            self.num_dma_warp_groups + self.num_mma_warp_groups
        ) * self.num_threads_per_warp_group
        self.load_warp_id = 0  # TMA-B warp within the producer warpgroup
        # WGMMA groups in flight before the previous stage is released.
        self.k_pipe_mmas = 1
        # Register budgets must fit the 64K-register file: 128 producer threads x 40 +
        # 256 consumer threads x 232 = 64,512 <= 65,536.
        self.load_register_requirement = 40
        self.mma_register_requirement = 232
        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_90")

        self.ab_stage = None

        self.a_smem_layout_staged = None
        self.b_smem_layout_staged = None

        self.buffer_align_bytes = 1024

        self.num_mma_threads = (
            self.num_mma_warp_groups * self.num_threads_per_warp_group
        )
        # Warps 1..3 gather A; warp 0 independently supplies B.
        self.num_gather_threads = 96
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.num_mma_threads
        )

    def _setup_attributes(self):
        """Derive the tiled MMA, SMEM layouts, copy atoms and stage counts."""
        self.tiled_mma = sm90_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_layout.sm90_mma_major_mode(),
            self.b_layout.sm90_mma_major_mode(),
            self.acc_dtype,
            self.atom_layout_mnk,
            tiler_mn=(64, self.tile_shape_mnk[1]),
        )
        self.tiled_mma_last = self.tiled_mma
        if self.has_last:
            self.tiled_mma_last = sm90_utils.make_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_layout.sm90_mma_major_mode(),
                self.b_layout.sm90_mma_major_mode(),
                self.acc_dtype,
                self.atom_layout_mnk,
                tiler_mn=(64, self.last_n),
            )
        mma_inst_shape_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.tile_shape_mnk = (
            self.tile_shape_mnk[0],
            self.tile_shape_mnk[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        # The gather loader moves 128 B per row per K-tile: 128 FP8 elements.
        if self.tile_shape_mnk[2] * self.a_dtype.width != 1024:
            raise ValueError("the gather loader assumes a K-tile of 128 bytes per row")

        self.cta_layout_mnk = cute.make_layout((*self.cluster_shape_mn, 1))

        # C tile: half the accumulator columns for gated activations.
        self.cta_tile_shape_c = (
            self.tile_shape_mnk[0],
            self.tile_shape_mnk[1] // self.out_n_factor,
        )

        # Epilogue subtile: all tile rows by 32 columns (the up/gate interleave
        # granularity).
        self.epi_tile = (self.tile_shape_mnk[0], 32)

        # Row scales (tile_m) + column scales (tile_n), FP32, single buffer.
        self.scale_smem_elems = self.tile_shape_mnk[0] + self.tile_shape_mnk[1]
        self.ab_stage = self._compute_stages(
            self.tile_shape_mnk,
            self.a_dtype,
            self.b_dtype,
            self.smem_capacity,
            self.occupancy,
            extra_bytes=self.scale_smem_elems * 4,
        )

        # h is stored from registers: the helper's epilogue SMEM layout (one stage) is
        # not used.
        (
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            _,
        ) = make_smem_layouts(
            self.tile_shape_mnk,
            self.epi_tile,
            self.a_dtype,
            self.a_layout,
            self.b_dtype,
            self.b_layout,
            self.ab_stage,
            self.c_dtype,
            self.c_layout,
            1,
        )

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        tile_idx_to_expert_idx: cute.Tensor,
        tile_idx_to_mn_limit: cute.Tensor,
        token_id_mapping: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        x_scale: cute.Tensor,
        w13_scale: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Tensor entry: derives the layouts and stage counts, builds B's TMA atom
        and launches the kernel.

        :param a: Unpermuted token activations (orig_m, K, 1), K-major.
        :param b: Expert weights (N, K, E), K-major; up/gate interleaved at 32
            columns along N (N = 2I).
        :param c: Output h (permuted_m, N / 2, 1), N-major.
        :param tile_idx_to_expert_idx: (permuted_m / 128,) Int32 local expert of
            each active M tile.
        :param tile_idx_to_mn_limit: (permuted_m / 128,) Int32 end (exclusive) of
            each active tile's valid rows, as a permuted row index.
        :param token_id_mapping: (permuted_m,) Int32
            ``permuted_idx_to_expanded_idx`` (garbage on padding rows).
        :param num_non_exiting_tiles: (1,) Int32 number of active M tiles.
        :param x_scale: (orig_m,) Float32 per-token scale of A.
        :param w13_scale: (N, E) Float32 per-(weight row, expert) scale of B,
            interleaved like B.
        :param max_active_clusters: Maximum number of clusters in the persistent
            grid.
        :param stream: CUDA stream of the launch.
        """
        self.a_dtype = a.element_type
        self.b_dtype = b.element_type
        self.c_dtype = c.element_type
        self.a_layout = utils.LayoutEnum.from_tensor(a)
        self.b_layout = utils.LayoutEnum.from_tensor(b)
        self.c_layout = utils.LayoutEnum.from_tensor(c)

        if cutlass.const_expr(
            self.a_dtype != cutlass.Float8E4M3FN or self.b_dtype != self.a_dtype
        ):
            raise TypeError("this kernel supports float8_e4m3fn A/B only")

        self._setup_attributes()

        # A is gathered with cp.async — no TMA atom for A.
        tma_atom_b, tma_tensor_b = make_tma_atoms_and_tensors(
            b,
            self.b_smem_layout_staged,
            (self.tile_shape_mnk[1], self.tile_shape_mnk[2]),
            self.cluster_shape_mn[0],
        )

        tile_sched_params, grid = self._compute_grid(
            c,
            self.cta_tile_shape_c,
            self.cluster_shape_mn,
            self.swizzle_size,
            self.raster_along_m,
            max_active_clusters,
        )

        @cute.struct
        class SharedStorage:
            a_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            b_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, self.ab_stage * 2]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            # [0, tile_m) row scales, [tile_m, tile_m + tile_n) column scales.
            sScale: cute.struct.MemRange[cutlass.Float32, self.scale_smem_elems]

        self.shared_storage = SharedStorage

        self.kernel(
            a,
            tma_atom_b,
            tma_tensor_b,
            c,
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            token_id_mapping,
            num_non_exiting_tiles,
            x_scale,
            w13_scale,
            c.iterator.toint(),
            self.tiled_mma,
            self.tiled_mma_last,
            self.cta_layout_mnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )
        return

    @cute.kernel
    def kernel(
        self,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        mC_mnl: cute.Tensor,
        tile_idx_to_expert_idx: cute.Tensor,
        tile_idx_to_mn_limit: cute.Tensor,
        token_id_mapping: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        x_scale: cute.Tensor,
        w13_scale: cute.Tensor,
        h_addr: cutlass.Int64,
        tiled_mma: cute.TiledMma,
        tiled_mma_last: cute.TiledMma,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        tile_sched_params: utils.PersistentTileSchedulerParams,
    ):
        """Persistent warp-specialized gather GEMM with the fused activation
        epilogue."""
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        if warp_idx == 0:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)

        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)
        # B multicast masks: full = both M-pair CTAs, self = local-only through the
        # multicast atom.
        b_full_mask = cute.make_layout_image_mask(
            cta_layout_mnk, cluster_coord_mnk, mode=0
        )
        b_self_mask = cutlass.Int16(1) << cta_rank_in_cluster

        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, 0))
        b_copy_bytes = cute.size_in_bytes(self.b_dtype, b_smem_layout)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # A pipeline: cp.async gather producers (96 threads, warps 1-3), WGMMA
        # consumers.
        a_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.num_gather_threads
        )
        a_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, self.num_mma_threads
        )
        a_pipeline = pipeline.PipelineCpAsync.create(
            barrier_storage=storage.a_pipeline_array_ptr.data_ptr(),
            num_stages=self.ab_stage,
            producer_group=a_producer_group,
            consumer_group=a_consumer_group,
            defer_sync=True,
        )

        # B pipeline: TMA producer (1 thread), per-warp consumer arrives
        # (scaled by the B multicast size across the cluster M pair).
        b_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        b_consumer_arrive_cnt = (
            self.cluster_shape_mn[0]
            * self.num_mma_warp_groups
            * self.num_warps_per_warp_group
        )
        b_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, b_consumer_arrive_cnt
        )
        b_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.b_pipeline_array_ptr.data_ptr(),
            num_stages=self.ab_stage,
            producer_group=b_producer_group,
            consumer_group=b_consumer_group,
            tx_count=b_copy_bytes,
            cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)),
            defer_sync=True,
        )

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sScale = storage.sScale.get_tensor(cute.make_layout((self.scale_smem_elems,)))

        # (bN, bK, RestN, RestK, RestL=E)
        gB_nkl = cute.local_tile(
            mB_nkl,
            cute.slice_(self.tile_shape_mnk, (0, None, None)),
            (None, None, None),
        )
        # Token-id map tiled per M-tile.
        gToken_ml = cute.local_tile(
            token_id_mapping,
            (self.tile_shape_mnk[0],),
            (None,),
        )

        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        rank_m = cluster_coord_mnk[0]
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_b,
            rank_m,
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )
        # Peer-share partition: in the unshared (different experts) case each
        # CTA also issues the peer's share of the split tile locally.
        tBsB_peer, tBgB_peer = cute.nvgpu.cpasync.tma_partition(
            tma_atom_b,
            1 - rank_m,
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nkl, 0, 2),
        )

        warp_group_idx = cute.arch.make_warp_uniform(
            tidx // self.num_threads_per_warp_group
        )
        mma_warp_group_thread_layout = cute.make_layout(
            self.num_mma_warp_groups, stride=self.num_threads_per_warp_group
        )
        thr_mma = tiled_mma.get_slice(
            mma_warp_group_thread_layout(warp_group_idx - self.num_dma_warp_groups)
        )

        tCsA = thr_mma.partition_A(sA)
        tCsB = thr_mma.partition_B(sB)
        tCrA = tiled_mma.make_fragment_A(tCsA)
        tCrB = tiled_mma.make_fragment_B(tCsB)

        # Accumulator over the full (tile_m, tile_n) acc tile. Partitioning C
        # geometry cannot be used here (C has N/2 cols); shape the accumulator
        # from an acc-tile-sized coordinate tensor instead.
        acc_tile_coords = cute.make_identity_tensor(
            (self.tile_shape_mnk[0], self.tile_shape_mnk[1], 1)
        )
        tCgAcc = thr_mma.partition_C(acc_tile_coords)
        accumulators = cute.make_rmem_tensor(tCgAcc.shape[:3], self.acc_dtype)
        # Last N tile (narrower WGMMA): B operand = the first last_n rows of the same
        # staged sB (by-mode sub-layout, same swizzle); accumulator = its own fragment
        # acc_last, whose element order is the prefix (v2 < last_n / 8) of the 256-wide
        # fragment.
        tCrA_last = tCrA
        tCrB_last = tCrB
        acc_last = accumulators
        if cutlass.const_expr(self.has_last):
            thr_mma_last = tiled_mma_last.get_slice(
                mma_warp_group_thread_layout(warp_group_idx - self.num_dma_warp_groups)
            )
            b_outer_last = cute.composition(
                b_smem_layout_staged.outer,
                (
                    cute.make_layout(self.last_n),
                    cute.make_layout(self.tile_shape_mnk[2]),
                    cute.make_layout(self.ab_stage),
                ),
            )
            sB_last = storage.sB.get_tensor(
                b_outer_last, swizzle=b_smem_layout_staged.inner
            )
            tCrA_last = tiled_mma_last.make_fragment_A(thr_mma_last.partition_A(sA))
            tCrB_last = tiled_mma_last.make_fragment_B(
                thr_mma_last.partition_B(sB_last)
            )
            acc_last_coords = cute.make_identity_tensor(
                (self.tile_shape_mnk[0], self.last_n, 1)
            )
            acc_last = cute.make_rmem_tensor(
                thr_mma_last.partition_C(acc_last_coords).shape[:3], self.acc_dtype
            )
        num_n_tiles = cute.size(gB_nkl, mode=[2])

        k_tile_cnt = cutlass.Int32(cute.size(gB_nkl, mode=[3]))

        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        # PDL: everything above is descriptor prefetch, SMEM/pipeline setup,
        # and address arithmetic; the moe_sort outputs (num_non_exiting_tiles,
        # tile maps, token_id_mapping) must not be read before this wait.
        cute.arch.griddepcontrol_wait()
        # PDL: the row quantization may launch early; it waits for this grid before
        # reading h.
        cute.arch.griddepcontrol_launch_dependents()

        num_valid_tiles = num_non_exiting_tiles[0]
        # With cluster (2, 1) and an odd map-tile count, the last pair's second CTA
        # has a tile index one past the maps' last entry: it runs with zero valid
        # rows, and its map reads are clamped to the last entry (values unused).
        last_map_tile = cute.size(tile_idx_to_expert_idx, mode=[0]) - 1

        # Gather geometry: 96 threads (warps 1-3; warp 0 issues B's TMA). Thread t
        # covers row t // 8 of each 12-row pass and the 16-byte chunk t % 8;
        # ceil(tile_m / 12) passes per K-tile (128 bytes = 128 FP8 elements per row).
        gather_tid = cutlass.max(tidx % 128 - 32, 0)
        gather_row = gather_tid // 8
        gather_chunk = gather_tid % 8
        gather_passes = (
            self.tile_shape_mnk[0] + GATHER_ROWS_PER_PASS - 1
        ) // GATHER_ROWS_PER_PASS
        # One 128-bit cp.async chunk: 16 FP8 elements.
        elems_per_chunk = 128 // self.a_dtype.width
        # For a partial K tile, clamp out-of-range A chunks to the last 16 bytes of
        # the row. TMA zero-fills B beyond K, so those extra products contribute
        # zero for finite A (the op requires finite inputs).
        k_last_chunk = cute.size(mA_mkl, mode=[1]) - elems_per_chunk

        a_atom_copy = cute.make_copy_atom(
            cpasync.CopyG2SOp(cache_mode=cute.nvgpu.LoadCacheMode.GLOBAL),
            mA_mkl.element_type,
            num_bits_per_copy=128,
        )
        a_thr_layout = cute.make_layout((GATHER_ROWS_PER_PASS, 8), stride=(8, 1))
        a_val_layout = cute.make_layout(
            (1, elems_per_chunk), stride=(elems_per_chunk, 1)
        )
        a_tiled_copy = cute.make_tiled_copy_tv(a_atom_copy, a_thr_layout, a_val_layout)
        a_thr_copy = a_tiled_copy.get_slice(gather_tid)
        # (V, RestM, RestK = 1, STAGE)
        tAsA_gather = a_thr_copy.partition_D(sA)

        # Independent producer warps: TMA B on warp zero, cp.async A on warps 1..3.
        is_dma_warp_group = warp_group_idx < self.num_dma_warp_groups
        if is_dma_warp_group:
            cute.arch.setmaxregister_decrease(self.load_register_requirement)
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()
            if warp_idx == self.load_warp_id:
                b_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage
                )
                while work_tile.is_valid_tile:
                    tile_coord_mnl = work_tile.tile_idx
                    m_tile_idx = tile_coord_mnl[0]
                    base_tile_idx = m_tile_idx - rank_m
                    if base_tile_idx < num_valid_tiles:
                        self_valid = m_tile_idx < num_valid_tiles
                        safe_tile_idx = m_tile_idx if self_valid else base_tile_idx
                        expert_idx = tile_idx_to_expert_idx[safe_tile_idx]
                        peer_tile_idx = base_tile_idx + 1
                        peer_valid = peer_tile_idx < num_valid_tiles
                        same_expert = peer_valid & (
                            tile_idx_to_expert_idx[base_tile_idx]
                            == tile_idx_to_expert_idx[
                                cutlass.min(peer_tile_idx, last_map_tile)
                            ]
                        )
                        tBgB_nkl = tBgB[(None, tile_coord_mnl[1], None, expert_idx)]
                        tBgB_peer_nkl = tBgB_peer[
                            (None, tile_coord_mnl[1], None, expert_idx)
                        ]
                        b_producer_state.reset_count()
                        for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            b_pipeline.producer_acquire(b_producer_state)
                            tBgB_k = tBgB_nkl[(None, b_producer_state.count)]
                            tBsB_pipe = tBsB[(None, b_producer_state.index)]
                            if same_expert:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_k,
                                    tBsB_pipe,
                                    tma_bar_ptr=b_pipeline.producer_get_barrier(
                                        b_producer_state
                                    ),
                                    mcast_mask=b_full_mask,
                                )
                            else:
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_k,
                                    tBsB_pipe,
                                    tma_bar_ptr=b_pipeline.producer_get_barrier(
                                        b_producer_state
                                    ),
                                    mcast_mask=b_self_mask,
                                )
                                tBgB_peer_k = tBgB_peer_nkl[
                                    (None, b_producer_state.count)
                                ]
                                tBsB_peer_pipe = tBsB_peer[
                                    (None, b_producer_state.index)
                                ]
                                cute.copy(
                                    tma_atom_b,
                                    tBgB_peer_k,
                                    tBsB_peer_pipe,
                                    tma_bar_ptr=b_pipeline.producer_get_barrier(
                                        b_producer_state
                                    ),
                                    mcast_mask=b_self_mask,
                                )
                            b_pipeline.producer_commit(b_producer_state)
                            b_producer_state.advance()
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                b_pipeline.producer_tail(b_producer_state)
            else:
                a_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.ab_stage
                )
                token_offset = cute.make_rmem_tensor(
                    cute.make_layout((gather_passes,)), cutlass.Int32
                )
                row_pred = cute.make_rmem_tensor(
                    cute.make_layout((gather_passes,)), cutlass.Boolean
                )
                while work_tile.is_valid_tile:
                    tile_coord_mnl = work_tile.tile_idx
                    m_tile_idx = tile_coord_mnl[0]
                    base_tile_idx = m_tile_idx - rank_m
                    if base_tile_idx < num_valid_tiles:
                        self_valid = m_tile_idx < num_valid_tiles
                        mn_limit = (
                            tile_idx_to_mn_limit[cutlass.min(m_tile_idx, last_map_tile)]
                            if self_valid
                            else m_tile_idx * self.tile_shape_mnk[0]
                        )
                        gToken_tile = gToken_ml[
                            (None, cutlass.min(m_tile_idx, last_map_tile))
                        ]
                        for i in cutlass.range_constexpr(gather_passes):
                            row_in_tile = gather_row + i * GATHER_ROWS_PER_PASS
                            row_global = (
                                m_tile_idx * self.tile_shape_mnk[0] + row_in_tile
                            )
                            valid = (row_in_tile < self.tile_shape_mnk[0]) & (
                                row_global < mn_limit
                            )
                            row_pred[i] = valid
                            token_offset[i] = (
                                gToken_tile[
                                    cutlass.min(row_in_tile, self.tile_shape_mnk[0] - 1)
                                ]
                                // self.topk
                                if valid
                                else 0
                            )
                        a_producer_state.reset_count()
                        for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                            a_pipeline.producer_acquire(a_producer_state)
                            k_base = a_producer_state.count * self.tile_shape_mnk[2]
                            k_col = cutlass.min(
                                k_base + gather_chunk * elems_per_chunk, k_last_chunk
                            )
                            for i in cutlass.range_constexpr(gather_passes):
                                # Source: token row in the unpermuted activations.
                                src_off = cute.assume(
                                    token_offset[i] * mA_mkl.layout[0].stride,
                                    divby=elems_per_chunk,
                                ) + cute.assume(k_col, divby=elems_per_chunk)
                                tAgA_slice = cute.make_tensor(
                                    mA_mkl.iterator + src_off,
                                    layout=cute.make_layout((elems_per_chunk,)),
                                )
                                # Destination: partitioned slice of the swizzled
                                # sA (addressing handled by the copy lowering).
                                tAsA_slice = tAsA_gather[
                                    (None, i, 0, a_producer_state.index)
                                ]
                                if (
                                    gather_row + i * GATHER_ROWS_PER_PASS
                                    < self.tile_shape_mnk[0]
                                ):
                                    pred = cute.make_rmem_tensor(
                                        cute.make_layout((1,)), cutlass.Boolean
                                    )
                                    pred[0] = row_pred[i]
                                    cute.copy_atom_call(
                                        a_atom_copy, tAgA_slice, tAsA_slice, pred=pred
                                    )

                            a_pipeline.producer_commit(a_producer_state)
                            a_producer_state.advance()
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                a_pipeline.producer_tail(a_producer_state)

        # ------------------------------------------------------------------
        # MMA warpgroups: WGMMA mainloop + fused-activation epilogue.
        # ------------------------------------------------------------------
        if not is_dma_warp_group:
            cute.arch.setmaxregister_increase(self.mma_register_requirement)
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            a_read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            a_release_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            b_read_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )
            b_release_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.ab_stage
            )

            consumer_tid = (
                tidx - self.num_dma_warp_groups * self.num_threads_per_warp_group
            )
            # The h epilogue reads the accumulators in WGMMA fragment order: each
            # 32-column subtile holds 16 values per thread (2 rows x 2 columns x 4
            # column blocks of 8), so up/gate pair s is elements [32 s, 32 s + 16) (up)
            # and [32 s + 16, 32 s + 32) (gate); tRS_rD is the per-subtile scratch.
            tRS_rAcc = accumulators
            tRS_rAcc_last = acc_last
            size_tRS_rD = 16
            tRS_rD = cute.make_rmem_tensor((size_tRS_rD,), self.acc_dtype)

            # FP8 scales are applied to the accumulator in place, before the
            # epilogue. Tile coordinates of accumulator element i follow the SM90
            # WGMMA C fragment (CUTLASS CLayout_64xN: thread (lane % 4, lane / 4,
            # warp) x value (2 cols, 2 rows, N/8 col blocks)):
            #   row = 64 * wg + lane / 4 + 16 * warp + 8 * v1
            #   col = 2 * (lane % 4) + v0 + 8 * v2
            # The fragment of an N-wide atom is the prefix (v2 < N / 8) of the
            # 256-wide one.
            acc_lane = consumer_tid % 32
            acc_warp = (consumer_tid % self.num_threads_per_warp_group) // 32
            acc_wg = consumer_tid // self.num_threads_per_warp_group
            acc_n8 = self.tile_shape_mnk[1] // 8
            assert self.tile_shape_mnk[0] == 64 * self.num_mma_warp_groups, (
                "one M=64 WGMMA atom per warpgroup"
            )
            assert cute.size(accumulators) == 4 * acc_n8, (
                "unexpected WGMMA accumulator fragment size"
            )
            acc_row_base = 64 * acc_wg + acc_lane // 4 + 16 * acc_warp
            acc_col_base = 2 * (acc_lane % 4)
            # Column scales: consumer thread c loads columns c, c + #consumers, ...
            n_col_iters = (
                self.tile_shape_mnk[1] + self.num_mma_threads - 1
            ) // self.num_mma_threads
            col_scale_reg = cute.make_rmem_tensor(
                cute.make_layout((n_col_iters,)), cutlass.Float32
            )
            row_scale_reg = cute.make_rmem_tensor(
                cute.make_layout((1,)), cutlass.Float32
            )
            n_w13 = cute.size(w13_scale, mode=[0])
            s_row_scale = cute.make_tensor(
                sScale.iterator, cute.make_layout((self.tile_shape_mnk[0],))
            )
            s_col_scale = cute.make_tensor(
                sScale.iterator + self.tile_shape_mnk[0],
                cute.make_layout((self.tile_shape_mnk[1],)),
            )

            prologue_mma_cnt = cutlass.min(self.k_pipe_mmas, k_tile_cnt)

            # Epilogue subtiles: 32 h columns (one up/gate pair of 32-col accumulator
            # blocks) x tile_m rows; the full tile has n_subs_c of them, the narrow last
            # tile n_subs_c_last (every one of them is inside I: the last tile's width
            # is exactly what remains of 2I).
            n_subs_c = self.tile_shape_mnk[1] // 64
            n_subs_c_last = self.last_n // 64
            n_rows_p = cute.size(mC_mnl, mode=[0])
            h_cols = cutlass.Int64(cute.size(mC_mnl, mode=[1]))

            while work_tile.is_valid_tile:
                tile_coord_mnl = work_tile.tile_idx
                m_tile_idx = tile_coord_mnl[0]
                if (m_tile_idx - rank_m) < num_valid_tiles:
                    # Prefetch this tile's scales into registers; they are published to
                    # SMEM after the mainloop. Cluster-aware validity as in the
                    # producer: an invalid second member borrows its peer's expert and
                    # has no valid rows.
                    self_valid = m_tile_idx < num_valid_tiles
                    base_tile_idx = m_tile_idx - rank_m
                    safe_tile_idx = m_tile_idx if self_valid else base_tile_idx
                    scale_expert_idx = tile_idx_to_expert_idx[safe_tile_idx]
                    scale_mn_limit = (
                        tile_idx_to_mn_limit[cutlass.min(m_tile_idx, last_map_tile)]
                        if self_valid
                        else m_tile_idx * self.tile_shape_mnk[0]
                    )
                    scale_n0 = tile_coord_mnl[1] * self.tile_shape_mnk[1]
                    for j in cutlass.range_constexpr(n_col_iters):
                        c = consumer_tid + j * self.num_mma_threads
                        col = scale_n0 + c
                        col_ok = (c < self.tile_shape_mnk[1]) & (col < n_w13)
                        safe_col = cutlass.min(col, n_w13 - 1)
                        w_s = w13_scale[(safe_col, scale_expert_idx)]
                        if cutlass.const_expr(
                            self.activation_type == ActivationType.GegluTanh.value
                        ):
                            # GeGLU-tanh: up columns (first 32 of every 64) carry the
                            # GELU's 0.5 (exact power-of-two scaling):
                            # h = (0.5 u) * (g + g tanh(.)).
                            w_s = w_s * cutlass.Float32(0.5) if (c % 64) < 32 else w_s
                        col_scale_reg[j] = w_s if col_ok else cutlass.Float32(0.0)
                    # Row scale: x_scale of the row's token; padding rows (and consumer
                    # threads past tile_m) get 0 and never index x_scale with a garbage
                    # map entry.
                    r = cutlass.min(consumer_tid, self.tile_shape_mnk[0] - 1)
                    row_global = m_tile_idx * self.tile_shape_mnk[0] + r
                    row_ok = (consumer_tid < self.tile_shape_mnk[0]) & (
                        row_global < scale_mn_limit
                    )
                    expanded_idx = gToken_ml[
                        (r, cutlass.min(m_tile_idx, last_map_tile))
                    ]
                    tok = (cutlass.max(expanded_idx, 0) // self.topk) * cutlass.Int32(
                        row_ok
                    )
                    x_s = x_scale[tok]
                    row_scale_reg[0] = x_s if row_ok else cutlass.Float32(0.0)

                    h_g0 = m_tile_idx * self.tile_shape_mnk[0] + acc_row_base
                    # h rows exist only below P. The test is CTA-uniform:
                    # h_g0 = 128 m + row with row <= 119 and P % 128 == 0, so both
                    # rows of the thread pass iff m < P / 128. Only the second CTA
                    # of the last pair of an odd tile count fails it.
                    h_rows_ok = cutlass.Int32(h_g0 < n_rows_p)
                    h_col0 = cutlass.Int64(tile_coord_mnl[1] * self.cta_tile_shape_c[1])
                    h_row0 = h_addr + (cutlass.Int64(h_g0) * h_cols + h_col0) * 2
                    h_row1 = h_row0 + cutlass.Int64(8) * h_cols * 2
                    a_read_state.reset_count()
                    a_release_state.reset_count()
                    b_read_state.reset_count()
                    b_release_state.reset_count()
                    is_last_n = tile_coord_mnl[1] == num_n_tiles - 1
                    if cutlass.const_expr(not self.has_last):
                        is_last_n = cutlass.Boolean(False)
                    if is_last_n:
                        # Narrow last N tile: its own accumulator (last_n wide).
                        (
                            a_read_state,
                            a_release_state,
                            b_read_state,
                            b_release_state,
                        ) = self._mma_tile(
                            tiled_mma_last,
                            acc_last,
                            tCrA_last,
                            tCrB_last,
                            a_pipeline,
                            b_pipeline,
                            a_read_state,
                            a_release_state,
                            b_read_state,
                            b_release_state,
                            k_tile_cnt,
                            prologue_mma_cnt,
                        )
                        self._publish_scales(
                            consumer_tid,
                            s_row_scale,
                            s_col_scale,
                            row_scale_reg,
                            col_scale_reg,
                            n_col_iters,
                        )
                        _dequant_acc(
                            acc_last,
                            s_row_scale,
                            s_col_scale,
                            acc_row_base,
                            acc_col_base,
                            self.last_n // 8,
                        )
                        if h_rows_ok != 0:
                            _act_store(
                                self.activation_type,
                                tRS_rAcc_last,
                                n_subs_c_last,
                                size_tRS_rD,
                                tRS_rD,
                                acc_lane,
                                h_row0,
                                h_row1,
                            )
                    else:
                        # Full-width N tile.
                        (
                            a_read_state,
                            a_release_state,
                            b_read_state,
                            b_release_state,
                        ) = self._mma_tile(
                            tiled_mma,
                            accumulators,
                            tCrA,
                            tCrB,
                            a_pipeline,
                            b_pipeline,
                            a_read_state,
                            a_release_state,
                            b_read_state,
                            b_release_state,
                            k_tile_cnt,
                            prologue_mma_cnt,
                        )
                        self._publish_scales(
                            consumer_tid,
                            s_row_scale,
                            s_col_scale,
                            row_scale_reg,
                            col_scale_reg,
                            n_col_iters,
                        )
                        _dequant_acc(
                            accumulators,
                            s_row_scale,
                            s_col_scale,
                            acc_row_base,
                            acc_col_base,
                            acc_n8,
                        )
                        if h_rows_ok != 0:
                            _act_store(
                                self.activation_type,
                                tRS_rAcc,
                                n_subs_c,
                                size_tRS_rD,
                                tRS_rD,
                                acc_lane,
                                h_row0,
                                h_row1,
                            )

                    # All consumers have finished reading this tile's scales before the
                    # next tile stages its own.
                    self.epilog_sync_barrier.arrive_and_wait()

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

    @cute.jit
    def _mma_tile(
        self,
        tiled_mma,
        acc,
        tCrA,
        tCrB,
        a_pipeline,
        b_pipeline,
        a_read_state,
        a_release_state,
        b_read_state,
        b_release_state,
        k_tile_cnt,
        prologue_mma_cnt,
    ):
        """WGMMA mainloop of one tile into ``acc``, for the full-width operands or
        for those of the narrow last N tile. After the first k-tile, each
        iteration commits its MMA group, waits until at most ``k_pipe_mmas``
        groups are in flight (the previous k-tile's group has completed) and then
        releases the previous k-tile's stage; the last stage is released after
        all groups have completed. Returns the advanced pipeline states, which
        the caller must rebind."""
        num_k_blocks = cute.size(tCrA, mode=[2])
        acc.fill(0.0)
        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, True)
        cute.nvgpu.warpgroup.fence()
        for _k_tile in cutlass.range(0, prologue_mma_cnt, 1, unroll=1):
            a_pipeline.consumer_wait(a_read_state)
            b_pipeline.consumer_wait(b_read_state)
            for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                k_block_coord = (
                    None,
                    None,
                    k_block_idx,
                    a_read_state.index,
                )
                cute.gemm(
                    tiled_mma,
                    acc,
                    tCrA[k_block_coord],
                    tCrB[k_block_coord],
                    acc,
                )
            cute.nvgpu.warpgroup.commit_group()
            a_read_state.advance()
            b_read_state.advance()
        for _k_tile in cutlass.range(prologue_mma_cnt, k_tile_cnt, 1, unroll=1):
            a_pipeline.consumer_wait(a_read_state)
            b_pipeline.consumer_wait(b_read_state)
            for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                k_block_coord = (
                    None,
                    None,
                    k_block_idx,
                    a_read_state.index,
                )
                cute.gemm(
                    tiled_mma,
                    acc,
                    tCrA[k_block_coord],
                    tCrB[k_block_coord],
                    acc,
                )
            cute.nvgpu.warpgroup.commit_group()
            cute.nvgpu.warpgroup.wait_group(self.k_pipe_mmas)
            a_pipeline.consumer_release(a_release_state)
            b_pipeline.consumer_release(b_release_state)
            a_release_state.advance()
            b_release_state.advance()
            a_read_state.advance()
            b_read_state.advance()
        cute.nvgpu.warpgroup.wait_group(0)
        for _k_tile in cutlass.range(0, prologue_mma_cnt, 1, unroll=1):
            a_pipeline.consumer_release(a_release_state)
            b_pipeline.consumer_release(b_release_state)
            a_release_state.advance()
            b_release_state.advance()
        return a_read_state, a_release_state, b_read_state, b_release_state

    @cute.jit
    def _publish_scales(
        self,
        consumer_tid,
        s_row_scale,
        s_col_scale,
        row_scale_reg,
        col_scale_reg,
        n_col_iters: cutlass.Constexpr,
    ):
        """Write this thread's row and column scales to SMEM, then wait until every
        consumer thread has written its own. Call only after the previous tile's
        end-of-tile barrier, when no thread still reads the old scales."""
        if consumer_tid < self.tile_shape_mnk[0]:
            s_row_scale[consumer_tid] = row_scale_reg[0]
        for j in cutlass.range_constexpr(n_col_iters):
            c = consumer_tid + j * self.num_mma_threads
            if c < self.tile_shape_mnk[1]:
                s_col_scale[c] = col_scale_reg[j]
        self.epilog_sync_barrier.arrive_and_wait()

    @cute.jit
    def wrapper(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        tile_idx_to_expert_idx_ptr: cute.Pointer,
        tile_idx_to_mn_limit_ptr: cute.Pointer,
        token_id_mapping_ptr: cute.Pointer,
        num_non_exiting_tiles_ptr: cute.Pointer,
        x_scale_ptr: cute.Pointer,
        w13_scale_ptr: cute.Pointer,
        orig_m: cutlass.Int64,
        m: cutlass.Int64,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Pointer entry: T and P are runtime values; N, K, E, the dtypes and the
        tactic are compile-time.

        :param orig_m: Unpermuted token count (rows of A).
        :param m: Padded permuted row count (``max_num_tiles * tile_m``).
        :param x_scale_ptr: Float32 [orig_m].
        :param w13_scale_ptr: Float32 [l, n], n = 2I weight rows per expert
            (interleaved up+gate); C (h) gets ``n // 2`` columns.
        """
        n, k, l = self.static_nkl  # noqa: E741
        num_tiles = m // self.tile_shape_mnk[0]
        a = cute.make_tensor(
            a_ptr, layout=cute.make_ordered_layout((orig_m, k, 1), order=(1, 0, 2))
        )
        b = cute.make_tensor(
            b_ptr, layout=cute.make_ordered_layout((n, k, l), order=(1, 0, 2))
        )
        c = cute.make_tensor(
            c_ptr,
            layout=cute.make_ordered_layout(
                (m, n // self.out_n_factor, 1), order=(1, 0, 2)
            ),
        )
        tile_idx_to_expert_idx = cute.make_tensor(
            tile_idx_to_expert_idx_ptr, layout=cute.make_layout((num_tiles,))
        )
        tile_idx_to_mn_limit = cute.make_tensor(
            tile_idx_to_mn_limit_ptr, layout=cute.make_layout((num_tiles,))
        )
        token_id_mapping = cute.make_tensor(
            token_id_mapping_ptr, layout=cute.make_layout((m,))
        )
        num_non_exiting_tiles = cute.make_tensor(
            num_non_exiting_tiles_ptr, layout=cute.make_layout((1,))
        )
        x_scale = cute.make_tensor(x_scale_ptr, layout=cute.make_layout((orig_m,)))
        # torch [l, n] row-major -> (n, l) with n contiguous.
        w13_scale = cute.make_tensor(
            w13_scale_ptr, layout=cute.make_ordered_layout((n, l), order=(0, 1))
        )
        return self(
            a,
            b,
            c,
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            token_id_mapping,
            num_non_exiting_tiles,
            x_scale,
            w13_scale,
            max_active_clusters=max_active_clusters,
            stream=stream,
        )

    @staticmethod
    def _compute_stages(
        tile_shape_mnk: tuple[int, int, int],
        a_dtype: type[cutlass.Numeric],
        b_dtype: type[cutlass.Numeric],
        smem_capacity: int,
        occupancy: int,
        extra_bytes: int = 0,
    ) -> int:
        """A/B stage count from the SMEM left after the pipelines' barriers and
        ``extra_bytes`` of other buffers (the FP8 scale buffer)."""
        a_shape = cute.slice_(tile_shape_mnk, (None, 0, None))
        b_shape = cute.slice_(tile_shape_mnk, (0, None, None))
        ab_bytes_per_stage = (
            cute.size(a_shape) * a_dtype.width // 8
            + cute.size(b_shape) * b_dtype.width // 8
        )
        # Two pipelines' mbarrier arrays + slack.
        mbar_helpers_bytes = 1024

        ab_stage = (
            smem_capacity // occupancy - (mbar_helpers_bytes + extra_bytes)
        ) // ab_bytes_per_stage
        return ab_stage

    @staticmethod
    def _compute_grid(
        c: cute.Tensor,
        cta_tile_shape_c: tuple[int, int],
        cluster_shape_mn: tuple[int, int],
        swizzle_size: int,
        raster_along_m: bool,
        max_active_clusters: cutlass.Constexpr,
    ):
        """Static persistent grid over C's padded (max) tile extent."""
        gc = cute.zipped_divide(c, tiler=cta_tile_shape_c)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)

        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl,
            cluster_shape_mnl,
            swizzle_size,
            raster_along_m,
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )
        return tile_sched_params, grid


class Sm90Fp8PermutedRowQuantKernel:
    """FP8 quantization of h for the second MoE GEMM, one scale per permuted row:
    ``a2_scale = max(max(abs(h)) / 448, 1 / (448 * 512))`` and
    ``a2 = e4m3(h * rcp_approx(a2_scale))`` (round to nearest even, saturating).
    Padding rows (tile >= num_tiles or row >= mn_limit) do not read h and get
    0 / 0.

    A 128-row ``moe_sort`` tile is split over ``ctas_per_tile`` CTAs of
    ``rows_per_pass * passes_per_cta`` rows. A row is spread over
    ``threads_per_row`` threads (8 to 512), each holding at most four 16-byte
    chunks of 8 BF16. BF16 magnitudes are reduced with a masked unsigned warp
    maximum; rows spanning multiple warps combine the warp maxima in shared
    memory. The row is then converted from registers in one pass.

    Launched with PDL after GEMM1: ``use_pdl=True`` covers the GEMM1 -> row
    quantization dependency and is independent of GEMM1's own ``enable_pdl``.
    Every CTA waits for GEMM1 before it reads h."""

    def __init__(self, n_cols: int):
        """``n_cols``: columns of h (I), a compile-time constant."""
        self.n_cols = n_cols
        n_chunks = n_cols // 8
        threads_per_row = 8
        while threads_per_row < 512 and threads_per_row * 4 < n_chunks:
            threads_per_row *= 2
        self.threads_per_row = threads_per_row
        self.chunks_per_thread = (n_chunks + threads_per_row - 1) // threads_per_row
        self.block = max(256, threads_per_row)
        self.rows_per_pass = self.block // threads_per_row
        # At most MAX_PASSES_PER_CTA passes per CTA: a tile is split over several CTAs
        # (more CTAs in flight).
        self.passes_per_cta = min(
            MAX_PASSES_PER_CTA, MOE_SORT_TILE // self.rows_per_pass
        )
        self.ctas_per_tile = MOE_SORT_TILE // (self.rows_per_pass * self.passes_per_cta)
        self.warps_per_row = max(1, threads_per_row // 32)

    @cute.kernel
    def kernel(
        self,
        h_addr: cutlass.Int64,
        a2_addr: cutlass.Int64,
        a2_scale_addr: cutlass.Int64,
        mn_limit_addr: cutlass.Int64,
        num_tiles_addr: cutlass.Int64,
    ):
        """Quantize ``rows_per_pass * passes_per_cta`` rows of one M tile. The
        arguments are global-memory byte addresses: h (BF16 [P, I]), a2 (E4M3
        [P, I]), a2_scale (Float32 [P]), ``tile_idx_to_mn_limit`` and
        ``num_non_exiting_tiles`` (Int32)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tile = bidx // self.ctas_per_tile
        row0 = tile * MOE_SORT_TILE + (bidx % self.ctas_per_tile) * (
            self.rows_per_pass * self.passes_per_cta
        )
        lane = tidx % 32
        slot = tidx // self.threads_per_row
        t = tidx % self.threads_per_row
        warp_in_row = t // 32
        n_chunks = self.n_cols // 8
        smem = cutlass.utils.SmemAllocator()
        red = smem.allocate(self.storage).red.get_tensor(
            cute.make_layout((self.rows_per_pass * self.warps_per_row,))
        )
        # PDL: h (and the routing maps GEMM1 depends on) are complete and visible after
        # this wait.
        cute.arch.griddepcontrol_wait()
        num_tiles = _ld_global_s32(num_tiles_addr)
        lim = _ld_global_s32(mn_limit_addr + cutlass.Int64(tile) * 4)
        active = tile < num_tiles  # Inactive tiles do not read h.
        floor = fdiv_rn(cutlass.Float32(1.0), cutlass.Float32(FLOAT8_E4M3_MAX * 512.0))
        bufs = cute.make_rmem_tensor(
            cute.make_layout((self.passes_per_cta * 4 * self.chunks_per_thread,)),
            cutlass.Int32,
        )
        for p in cutlass.range_constexpr(self.passes_per_cta):
            row = row0 + p * self.rows_per_pass + slot
            valid = active & (row < lim)
            src = h_addr + cutlass.Int64(row) * self.n_cols * 2
            for j in cutlass.range_constexpr(self.chunks_per_thread):
                c = cutlass.min(t + j * self.threads_per_row, n_chunks - 1)
                w0, w1, w2, w3 = _ld_global_cg_v4_pred(
                    src + cutlass.Int64(c) * 16, cutlass.Int32(valid)
                )
                base = (p * self.chunks_per_thread + j) * 4
                bufs[base] = w0
                bufs[base + 1] = w1
                bufs[base + 2] = w2
                bufs[base + 3] = w3
        for p in cutlass.range_constexpr(self.passes_per_cta):
            row = row0 + p * self.rows_per_pass + slot
            valid = active & (row < lim)
            packed_amax = cutlass.Int32(0)
            for j in cutlass.range_constexpr(self.chunks_per_thread):
                base = (p * self.chunks_per_thread + j) * 4
                packed_amax = _packed_bf16x8_absmax(
                    packed_amax,
                    bufs[base],
                    bufs[base + 1],
                    bufs[base + 2],
                    bufs[base + 3],
                )
            subgroup = min(self.threads_per_row, 32)
            group_mask = cutlass.Int32(
                -1 if subgroup == 32 else (1 << subgroup) - 1
            ) << ((lane // subgroup) * subgroup)
            amax = _packed_bf16_warp_max(packed_amax, group_mask)
            if cutlass.const_expr(self.threads_per_row > 32):
                if lane == 0:
                    red[slot * self.warps_per_row + warp_in_row] = amax
                cute.arch.sync_threads()
                amax = red[slot * self.warps_per_row]
                for k in cutlass.range_constexpr(1, self.warps_per_row):
                    amax = cute.arch.fmax(amax, red[slot * self.warps_per_row + k])
                cute.arch.sync_threads()
            s = cute.arch.fmax(fdiv_rn(amax, cutlass.Float32(FLOAT8_E4M3_MAX)), floor)
            inv = cute.arch.rcp_approx(s)
            if t == 0:
                _st_global_f32(
                    a2_scale_addr + cutlass.Int64(row) * 4,
                    s if valid else cutlass.Float32(0.0),
                )
            dst = a2_addr + cutlass.Int64(row) * self.n_cols
            for j in cutlass.range_constexpr(self.chunks_per_thread):
                c = t + j * self.threads_per_row
                if c < n_chunks:
                    lo, hi = _quantize_bf16x8_to_e4m3x8(
                        bufs[(p * self.chunks_per_thread + j) * 4],
                        bufs[(p * self.chunks_per_thread + j) * 4 + 1],
                        bufs[(p * self.chunks_per_thread + j) * 4 + 2],
                        bufs[(p * self.chunks_per_thread + j) * 4 + 3],
                        inv,
                    )
                    _st_global_v2_b32(
                        dst + cutlass.Int64(c) * 8,
                        lo if valid else cutlass.Int32(0),
                        hi if valid else cutlass.Int32(0),
                    )

    @cute.jit
    def __call__(
        self,
        h_addr: cutlass.Int64,
        a2_addr: cutlass.Int64,
        a2_scale_addr: cutlass.Int64,
        mn_limit_addr: cutlass.Int64,
        num_tiles_addr: cutlass.Int64,
        num_m_tiles: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        """Launch on ``num_m_tiles * ctas_per_tile`` CTAs with PDL; the addresses are
        those of ``kernel``."""

        @cute.struct
        class Storage:
            red: cute.struct.MemRange[
                cutlass.Float32, self.rows_per_pass * self.warps_per_row
            ]

        self.storage = Storage
        self.kernel(
            h_addr,
            a2_addr,
            a2_scale_addr,
            mn_limit_addr,
            num_tiles_addr,
        ).launch(
            grid=[num_m_tiles * self.ctas_per_tile, 1, 1],
            block=[self.block, 1, 1],
            stream=stream,
            use_pdl=True,
        )
