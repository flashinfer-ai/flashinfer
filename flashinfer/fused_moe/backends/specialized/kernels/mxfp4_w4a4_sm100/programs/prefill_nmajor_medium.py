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
# mypy: ignore-errors
# (CuTe DSL kernel bodies: DSL scalar types such as Int32 annotate traced parameters.)

"""Blocked pipeline for full-local intermediate sizes 256 to 1023 at 8192 to 32767 assignments: GEMM2 visits 128-column blocks N-major and a PDL-overlapped persistent finalizer consumes each completed column block.

MXFP4 x MXFP4 (W4A4) routed MoE (SwiGLU) for SM100/SM103 in CuTe DSL.

Pipeline (one @cute.jit host function, six launches):
  1. route_quant : per token: MXFP4-quantise the BF16 row (pinned FlashInfer rule) into a compact
                   buffer; DeepSeek-V3 routing (mode 0) or read precomputed ids (mode 2); per local
                   assignment take a slot in its expert with an atomic counter.
  2. scan        : per-expert 128-row padded segments, tile -> expert map, counter reset.
  3. scatter     : copy each token's packed row + scales to its expert-sorted rows (scales written in
                   the tcgen05 SF atom layout).
  4. gemm1       : grouped block-scaled tcgen05 GEMM (kind::mxf4, UE8M0 / 32), W13 rows interleaved
                   [64 up | 64 gate] per 128-wide N tile; epilogue = SwiGLU + MXFP4 re-quantisation.
  5. gemm2       : grouped block-scaled GEMM with W2, BF16 per-assignment rows.
  6. finalize    : per token, fp32 routing-weighted sum of its K rows -> BF16 output.
"""

import functools
import threading

import torch

from ._plan import Plan
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu import OperandMajorMode
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

F32 = cutlass.Float32
I32 = cutlass.Int32
U32 = cutlass.Uint32
U8 = cutlass.Uint8
BF16 = cutlass.BFloat16
FP4 = cutlass.Float4E2M1FN
SF_T = cutlass.Float8E8M0FNU

INV6_BITS = 0x3E2AAAAB  # float32(1/6)
LOG2E = 1.4426950408889634
BIG_TILE_MIN_ASSIGN = 65536  # T * top_k at/above which 128x256 GEMM tiles are used
USE_PDL = True
# gather mode at/above this many assignments: the quantise/scan CTAs store the token-major rows /
# scales before the routing wait (overlapping routing); below it the earlier GEMM1 release wins
QS_PRE_WRITE_MIN_ASSIGN = 20480
QS_PRE_WRITE = False  # set per compiled instance by setup
# Held by _build from setting QS_PRE_WRITE until the trace that reads it is
# done: groups of other geometries may be prepared on other threads.
_BUILD_LOCK = threading.Lock()
G2_EARLY_B = (
    True  # GEMM2: first tile's W2/SFB TMA loads issued before the dependency wait
)
GEMM1_WIDE_MIN_ASSIGN = 8192  # T * top_k at/above which GEMM1 uses 128x256 tiles
USE_FUSED = False
USE_DEP_OVERLAP = False  # per-m-tile GEMM1 -> GEMM2 overlap (per-tile acquire polling)
USE_PARTIAL_A = False
BLOCKED_WEIGHTS = True
PF_DIST = [0, 0]
ACC_STAGES = [2, 2]  # TMEM accumulator stages of GEMM2 / GEMM1 (128-wide tiles)
SKIP_DEAD_WARPS = False  # epilogue warps with no valid rows skip TMEM load + epilogue
PARTIAL_A = [True, True]  # GEMM1 / GEMM2 load only the valid 32-row boxes of A
NEW_PROLOGUE = (
    True  # CTA-aggregated routing slots (one global atomic per CTA and expert)
)
FUSED_SCAN = (
    True  # quant-scatter CTAs scan the expert counts themselves (no scan kernel)
)
QSCAN_TPC = 4  # tokens quantised by each fused-scan CTA
EPI8_G2 = True  # GEMM2 (128-wide tiles): 8 epilogue warps, each a 64-column half of a TMEM quadrant
A_WARPS = 4  # cp.async A-gather producer warps in GEMM1
GATHER_A1 = (
    True  # GEMM1 gathers A rows (TMA tile::gather4) from a token-major quantised buffer
)
# instead of reading top_k scattered copies of every token
GATHER_SFA1 = (
    True  # GEMM1 gather warps also cp.async the activation scales (token-major), so the
)
# quantise kernel writes them once per token instead of per assignment row
G1_EARLY_PF = (
    True  # GEMM1 CTAs L2-prefetch the W13 slab of their (guessed) first tile pre-wait
)
QS2 = False  # 4-group quantise/scatter items (one group per thread instead)
QS_TPC = 8  # tokens per quantise/scatter CTA
WEIGHT_L2_POLICY = (
    0x12F0000000000000  # TMA cache hint EVICT_FIRST (createpolicy encoding)
)
A1_KEEP_MAX_BYTES = 96 << 20
C2_L2_KEEP = (
    True  # GEMM2 rows stored evict_last; the finalize discards each consumed line
)
SMALL_T = 4  # T at/below which routing+scan+quant run as one single-CTA kernel
# GEMM2 walks its tiles N-block-major and publishes per-128-column-block completion counters;
# a persistent finalize (PDL, co-resident with GEMM2) combines each column block as soon as
# every m-tile of it is stored, so the BF16 GEMM2 rows are consumed (and discarded) from L2.
NMAJOR_FIN = True
NM_OVERLAP_FIN = True
NM_MIN_I = 1024
NM_MIN_ASSIGN = 2048  # T * top_k: below it the GEMM2 rows are few and stay in L2 anyway
NM_MID_I_MIN = 256
NM_MID_ASSIGN_MIN = 8192
NM_MID_ASSIGN_MAX = 32768
# N-major GEMM2 maps tiles with the reciprocal division at every assignment count; above this
# many assignments (I > 256) the finalizer takes two token passes per item to keep up with it
FAST_DIV_MAX_ASSIGN = 16384
# medium-I N-major at/above this many assignments: GEMM2 stores row (t, k) at C2 row t*K+k
# (token-major) and the overlapped finalize reads it without a row lookup
TM_MIN_ASSIGN = (
    12288  # the whole medium window: token-major also wins at 16K assignments
)
FIN_TM_ROUNDS = (
    1  # token passes per token-major finalize item (all loads issued together)
)
FIN_TM_THREADS = 256
NM_C2_EVICT_LAST = (
    True  # N-major: retain C2 rows until the overlapped finalizer consumes them
)
NM_PUB_BLOCKS = 2  # column blocks per completion-publish group
SIG_TILES_PER_PUB = 2  # target tiles per completion publish (one GPU-scope fence each)
FIN_NM_THREADS = 128
FIN_NM_ROUNDS = (
    2  # token passes per finalize item (loads of all passes issued together)
)
FIN_CNT_STRIDE = 32  # one 128 B line per counter
FIN_CNT0 = 64  # dep[0]: GEMM2-started flag;
# dep[FIN_CNT0 + FIN_CNT_STRIDE * b]: m-tiles stored of column block b
SIG_STAGES = 8  # GEMM2 epilogue -> signal warp tile-completion ring


# ----------------------------------------------------------------------------------------------
# small PTX helpers
# ----------------------------------------------------------------------------------------------
@dsl_user_op
def i32_as_f32(x, *, loc=None, ip=None):
    return F32(
        llvm.inline_asm(
            T.f32(),
            [I32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def f32_as_i32(x, *, loc=None, ip=None):
    return I32(
        llvm.inline_asm(
            T.i32(),
            [F32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def cvt_e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
    """8 fp32 -> 8 E2M1 codes packed in a u32 (element 0 in the lowest nibble), RNE + satfinite."""
    args = [F32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3, v4, v5, v6, v7)]
    return I32(
        llvm.inline_asm(
            T.i32(),
            args,
            "{\n"
            ".reg .b8 b0, b1, b2, b3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;\n"
            "mov.b32 $0, {b0, b1, b2, b3};\n"
            "}",
            "=r,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def bulk_prefetch_l2(gaddr, nbytes: int, *, loc=None, ip=None):
    """cp.async.bulk.prefetch.L2: pull a contiguous global range into L2 (no smem, no barrier)."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip)],
        f"cp.async.bulk.prefetch.L2.global [$0], {nbytes};",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def st_global_v4_evict_last(ptr, a, b, c, d, *, loc=None, ip=None):
    """16 B store with an L2 evict_last policy (keeps GEMM2 rows resident for the finalize)."""
    llvm.inline_asm(
        None,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)]
        + [U32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "{\n"
        ".reg .b64 pol;\n"
        "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n"
        "st.global.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, pol;\n"
        "}",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def st_global_v4_plain(ptr, a, b, c, d, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)]
        + [U32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def discard_l2_line(ptr, *, loc=None, ip=None):
    """discard.global.L2: drop a fully consumed 128 B line without writing it back to DRAM."""
    llvm.inline_asm(
        None,
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "discard.global.L2 [$0], 128;",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def ld_acquire_gpu_i32(ptr, *, loc=None, ip=None):
    """ld.acquire.gpu.global.b32 (plain acquire load; no RMW traffic while polling)."""
    return I32(
        llvm.inline_asm(
            T.i32(),
            [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def ld_relaxed_gpu_i32(ptr, *, loc=None, ip=None):
    """ld.relaxed.gpu.global.b32: coherent poll that does not invalidate the SM's L1"""
    return I32(
        llvm.inline_asm(
            T.i32(),
            [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def ld_global_cg_v4(ptr, *, loc=None, ip=None):
    """16 B L2-only load (ld.global.cg): data produced by a concurrently running grid."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return [I32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def nanosleep_ns(ns: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        f"nanosleep.u32 {ns};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def tma_gather4(saddr, tmap_addr, col, r0, r1, r2, r3, mbar, *, loc=None, ip=None):
    """cp.async.bulk.tensor.2d tile::gather4: rows r0..r3 (box = one 128 B row each) of a
    global-memory tensor map -> 4 consecutive smem rows, complete_tx on an mbarrier."""
    llvm.inline_asm(
        None,
        [
            I32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(tmap_addr).ir_value(loc=loc, ip=ip),
        ]
        + [I32(v).ir_value(loc=loc, ip=ip) for v in (col, r0, r1, r2, r3)]
        + [I32(mbar).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4.mbarrier::complete_tx::bytes"
        " [$0], [$1, {$2, $3, $4, $5, $6}], [$7];",
        "r,l,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def cp_async_16(saddr, gaddr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            I32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def cp_async_4(saddr, gaddr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            I32(saddr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gaddr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def cp_async_mbar_arrive_noinc(mbar, *, loc=None, ip=None):
    """arrive on the mbarrier once all prior cp.async of this thread have completed"""
    llvm.inline_asm(
        None,
        [I32(mbar).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def mx_scale_exp(amax: F32):
    """UE8M0 exponent of the pinned rule: ceil(log2(amax * f32(1/6))) clamped to [-127, 127]."""
    sf = amax * i32_as_f32(I32(INV6_BITS))
    b = f32_as_i32(sf)
    ex = (b >> 23) & 0xFF
    man = b & 0x7FFFFF
    e = ex - 126
    if man == 0:
        e = ex - 127
    if ex == 0:
        e = I32(-127)
        if man > 0x400000:
            e = I32(-126)
    if e > 127:
        e = I32(127)
    return e


@cute.jit
def pow2_neg(e: I32):
    """2^-e as fp32 (exact) for e in [-127, 127]."""
    bits = (127 - e) << 23
    if e == 127:
        bits = I32(0x400000)
    return i32_as_f32(bits)


@cute.jit
def sf_atom_offset(row: I32, col: I32, num_k_atoms: cutlass.Constexpr):
    """Byte offset of scale (row, col) in the tcgen05 SF atom layout (128 rows x 4 cols / 512 B)."""
    return (
        (row >> 7) * (num_k_atoms * 512)
        + (col >> 2) * 512
        + (row & 31) * 16
        + ((row >> 5) & 3) * 4
        + (col & 3)
    )


@cute.jit
def fin_group_slot(nb: I32, nb_total: cutlass.Constexpr):
    """Counter slot for a two-column finalize publication group; keep the final two columns
    independent so their short tail can start as soon as each column is complete."""
    group = nb
    if nb < nb_total - 2:
        group = nb - nb % 2
    return group


@cute.jit
def fin_group_width(group: I32, nb_total: cutlass.Constexpr):
    """Number of physical column blocks represented by a publication counter slot."""
    width = I32(1)
    if group < nb_total - 2:
        if group + 1 < nb_total - 2:
            width = I32(2)
    return width


# ----------------------------------------------------------------------------------------------
# Grouped block-scaled GEMM (A: expert-sorted rows, padded per expert to 128; B: [EL, N, K]).
# Persistent: each CTA walks tiles bid, bid + grid, ... over (valid m tile, n tile); TMA warp,
# MMA warp and 4 epilogue warps run decoupled through an AB smem ring and a 2-deep TMEM
# accumulator ring, so one tile's epilogue overlaps the next tile's loads/MMAs.
# ----------------------------------------------------------------------------------------------
class GroupedMxf4Gemm:
    def __init__(
        self,
        N,
        K,
        EL,
        swiglu,
        tile_n=128,
        pf_dist=0,
        partial_a=False,
        pa_rows=32,
        balance_g1=False,
    ):
        self.pf_dist = pf_dist if BLOCKED_WEIGHTS else 0
        self.w_evict_first = False
        self.discard_a = False
        self.balance_g1 = balance_g1
        # partial A: rows are loaded in pa_rows-row boxes (a multiple of the 8-row swizzle atom),
        # only as many boxes as the tile has valid rows
        self.pa_rows = pa_rows
        self.N = N
        self.K = K
        self.EL = EL
        self.swiglu = swiglu
        self.tile_m = 128
        self.tile_n = tile_n
        self.epi_n = 128
        self.n_epi = tile_n // self.epi_n
        self.tile_k = 256 if K % 256 == 0 else 128
        self.mma_inst_tile_k = self.tile_k // 64
        stage_bytes = (
            self.tile_m * self.tile_k // 2
            + self.tile_n * self.tile_k // 2
            + self.tile_m * self.tile_k // 32
            + max(self.tile_n, 128) * self.tile_k // 32
        )
        smem_cap = 232448 - 4096
        self.c_stage_bytes = 0 if swiglu else self.tile_m * self.epi_n * 2
        self.num_ab_stage = max(
            2, min(10, (smem_cap - self.c_stage_bytes) // stage_bytes)
        )
        self.epi_warps = (0, 1, 2, 3)
        self.mma_warp = 4
        self.tma_warp = 5
        self.threads = 192
        self.num_tmem_cols = 512
        self.num_sfa_cols = (self.tile_m // 32) * self.mma_inst_tile_k
        self.num_sfb_cols = (max(self.tile_n, 128) // 32) * self.mma_inst_tile_k
        self.num_sf_cols = self.num_sfa_cols + self.num_sfb_cols
        # N=256: two logical accumulators at columns 0 and 256 - sf_cols overlap by sf_cols columns
        # (SF lives in the last sf_cols columns); the epilogue reads the overlapped half first and
        # releases the accumulator before reading the other half.
        self.overlap = tile_n == 256
        nacc = ACC_STAGES[1 if swiglu else 0]
        if (not self.overlap) and nacc * self.tile_n + self.num_sf_cols > 512:
            nacc = 2
        self.num_acc_stage = 1 if self.overlap else nacc
        self.acc_stride_cols = (256 - self.num_sf_cols) if self.overlap else self.tile_n
        self.num_acc_cols = (
            (512 - self.num_sf_cols) if self.overlap else nacc * self.tile_n
        )
        self.n_tiles = N // self.tile_n
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=self.threads
        )
        self.dep_mode = (
            0  # 0: plain, 1: GEMM1 publishing dep[], 2: GEMM2 waiting on dep[]
        )
        self.partial_a = partial_a
        self.gather_a = (
            False  # A rows gathered by token id (row_tok) from a token-major buffer
        )
        self.gather_sfa = False  # A scales gathered by token id from token-major scales
        self.a_warp0 = 6
        self.early_pf = False
        self.epi8 = False
        self.nmajor = False  # tiles N-block-major (GEMM2)
        self.fast_div = (
            False  # N-major tile -> (m, n) via reciprocal division (see div_mt)
        )
        self.nm_sig = (
            False  # per-column-block completion counters + signal warp (GEMM2)
        )
        self.c2_evict_last = True
        self.c2_tm = False  # GEMM2: C2 rows scattered token-major (row_tok holds t*K+k)
        self.tok_div = 1  # GEMM1 gather: token id = row_tok // tok_div
        # B stored [N/128][EL][K/tile_k][128][tile_k] (setup re-layout): N-block-major tile order
        # then streams one contiguous region (all experts' slabs of a column block)
        self.b_nblock_major = False

    def enable_epi8(self):
        """8 epilogue warps (two per TMEM lane quadrant, each owning 64 of the 128 columns)."""
        self.epi8 = True
        self.epi_warps = (0, 1, 2, 3, 4, 5, 6, 7)
        self.mma_warp = 8
        self.tma_warp = 9
        self.threads = 320
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=self.threads
        )

    def enable_signal(self):
        """one extra warp publishes per-column-block completion (fence + release add) so the
        epilogue warps never stall on a GPU-scope fence"""
        self.sig_warp = self.threads // 32
        self.threads = self.threads + 32
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=self.threads
        )

    def enable_gather(self):
        self.gather_a = True
        self.gather_sfa = GATHER_SFA1 and self.tile_k == 256
        self.threads = 32 * (self.a_warp0 + A_WARPS)
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=self.threads
        )

    def launch(
        self,
        a_u8,
        sfa_u8,
        b_u8,
        sfb_u8,
        tile_expert,
        ntiles,
        ecnt,
        ebase,
        o0,
        o1,
        grid_x,
        stream,
        dep=None,
        dep_target=0,
        g_tmap=None,
        row_tok=None,
    ):
        """Called while tracing the outer @cute.jit function."""
        M_pad = a_u8.shape[0]
        N, K, EL = self.N, self.K, self.EL
        a_ptr = cute.recast_ptr(a_u8.iterator, dtype=FP4)
        b_ptr = cute.recast_ptr(b_u8.iterator, dtype=FP4)
        sfa_ptr = cute.recast_ptr(sfa_u8.iterator, dtype=SF_T)
        sfb_ptr = cute.recast_ptr(sfb_u8.iterator, dtype=SF_T)
        a_tensor = cute.make_tensor(
            a_ptr,
            cute.make_ordered_layout((cute.assume(M_pad, 128), K, 1), order=(1, 0, 2)),
        )
        if cutlass.const_expr(BLOCKED_WEIGHTS and self.b_nblock_major):
            KT = K // self.tile_k
            NT = N // 128
            b_tensor = cute.make_tensor(
                b_ptr,
                cute.make_layout(
                    ((128, NT), (self.tile_k, KT), EL),
                    stride=(
                        (self.tile_k, EL * K * 128),
                        (1, 128 * self.tile_k),
                        K * 128,
                    ),
                ),
            )
            b_sf_shape = (N, K, EL)
        elif cutlass.const_expr(BLOCKED_WEIGHTS):
            # weights pre-blocked in setup: (128-row block, k-step) chunks are contiguous
            KT = K // self.tile_k
            b_tensor = cute.make_tensor(
                b_ptr,
                cute.make_layout(
                    (N, (self.tile_k, KT), EL),
                    stride=(self.tile_k, (1, N * self.tile_k), N * K),
                ),
            )
            b_sf_shape = (N, K, EL)
        else:
            b_tensor = cute.make_tensor(
                b_ptr, cute.make_ordered_layout((N, K, EL), order=(1, 0, 2))
            )
            b_sf_shape = b_tensor.shape
        sfa_tensor = cute.make_tensor(
            sfa_ptr, blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, 32)
        )
        if cutlass.const_expr(self.b_nblock_major):
            # scale atoms stored [N/128][EL][K/128 atoms] (setup re-layout), like B itself
            sfb_tensor = cute.make_tensor(
                sfb_ptr,
                cute.tile_to_shape(
                    blockscaled_utils.BlockScaledBasicChunk(32).layout,
                    b_sf_shape,
                    (3, 1, 2),
                ),
            )
        else:
            sfb_tensor = cute.make_tensor(
                sfb_ptr, blockscaled_utils.tile_atom_to_shape_SF(b_sf_shape, 32)
            )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            FP4,
            FP4,
            OperandMajorMode.K,
            OperandMajorMode.K,
            SF_T,
            32,
            tcgen05.CtaGroup.ONE,
            (self.tile_m, self.tile_n),
        )
        self.mma_tiler = (self.tile_m, self.tile_n, self.tile_k)
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, FP4, self.num_ab_stage
        )
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, FP4, self.num_ab_stage
        )
        sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, 32, self.num_ab_stage
        )
        sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, 32, self.num_ab_stage
        )
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(sfa_smem_layout_staged, (None, None, None, 0))
        sfb_smem_layout = cute.slice_(sfb_smem_layout_staged, (None, None, None, 0))

        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), tiled_mma.thr_id)
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB((1, 1), tiled_mma.thr_id)
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a_tensor,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_tensor,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa_tensor,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.num_tma_load_bytes = (
            cute.size_in_bytes(FP4, a_smem_layout)
            + cute.size_in_bytes(FP4, b_smem_layout)
            + cute.size_in_bytes(SF_T, sfa_smem_layout)
            + cute.size_in_bytes(SF_T, sfb_smem_layout)
        )
        # A rows are loaded in 32-row boxes, only as many as the tile has valid rows; the
        # pipeline's base transaction count then excludes A (added per stage via expect_tx).
        PR = self.pa_rows
        a32_layout = cute.make_composed_layout(
            a_smem_layout_staged.inner,
            0,
            cute.make_layout((PR, self.tile_k), stride=(self.tile_k, 1)),
        )
        tma_atom_a32, tma_tensor_a32 = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), a_tensor, a32_layout, (PR, self.tile_k)
        )
        self.a_chunk_bytes = PR * self.tile_k // 2
        if self.partial_a:
            self.num_tma_load_bytes = self.num_tma_load_bytes - cute.size_in_bytes(
                FP4, a_smem_layout
            )
        if self.gather_sfa:
            self.num_tma_load_bytes = self.num_tma_load_bytes - cute.size_in_bytes(
                SF_T, sfa_smem_layout
            )

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            a_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(a_smem_layout_staged.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(b_smem_layout_staged.outer)], 1024
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfa_smem_layout_staged)], 1024
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfb_smem_layout_staged)], 1024
            ]

        @cute.struct
        class SharedStorageC:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(a_smem_layout_staged.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(b_smem_layout_staged.outer)], 1024
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfa_smem_layout_staged)], 1024
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfb_smem_layout_staged)], 1024
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[U32, self.tile_m * self.epi_n // 2], 1024
            ]
            sig_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, SIG_STAGES]
            sig_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, SIG_STAGES]

        self.shared_storage = SharedStorage if self.swiglu else SharedStorageC

        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
            tile_expert,
            ntiles,
            ecnt,
            ebase,
            o0,
            o1,
            dep,
            dep_target,
            tma_atom_a32,
            tma_tensor_a32,
            b_u8,
            g_tmap,
            row_tok,
            sfa_u8,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tile_expert: cute.Tensor,
        ntiles: cute.Tensor,
        ecnt: cute.Tensor,
        ebase: cute.Tensor,
        o0: cute.Tensor,
        o1: cute.Tensor,
        dep: cute.Tensor,
        dep_target: cutlass.Constexpr,
        tma_atom_a32: cute.CopyAtom,
        mA32: cute.Tensor,
        b_raw: cute.Tensor,
        g_tmap: cute.Tensor,
        row_tok: cute.Tensor,
        xs_raw: cute.Tensor,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        # with G2_EARLY_B, GEMM1 releases GEMM2 only after its own dependency wait, so GEMM2's
        # pre-wait reads of the tile map see the completed prologue
        if cutlass.const_expr(self.dep_mode != 1 and not (self.swiglu and G2_EARLY_B)):
            cute.arch.griddepcontrol_launch_dependents()

        if warp_idx == self.tma_warp:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            if cutlass.const_expr(self.early_pf and BLOCKED_WEIGHTS):
                # weights are setup-time constants: before the grid-dependency wait (the routing
                # prologue is still running, DRAM mostly idle) pull this CTA's first tile's W13
                # slab into L2, guessing one m-tile per expert in tile order
                lane_pf = tidx % 32
                kt_n = self.K // self.tile_k
                e_g = bidx // self.n_tiles
                n_g = bidx - e_g * self.n_tiles
                if e_g < self.EL:
                    kb = self.tile_k // 2
                    for kt in cutlass.range(lane_pf, kt_n, 32, unroll=1):
                        off = (
                            cutlass.Int64(e_g) * (self.N * (self.K // 2))
                            + cutlass.Int64(kt) * (self.N * kb)
                            + cutlass.Int64(n_g) * (self.tile_n * kb)
                        )
                        bulk_prefetch_l2(b_raw.iterator.toint() + off, self.tile_n * kb)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )

        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 256 if self.epi8 else 128
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epi_warps[0],
        )
        if cutlass.const_expr(self.gather_a):
            if tidx == 0:
                for st_i in cutlass.range_constexpr(self.num_ab_stage):
                    cute.arch.mbarrier_init(
                        storage.a_full_mbar_ptr.data_ptr() + st_i, 32 * A_WARPS
                    )
                cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.nm_sig):
            if tidx == 0:
                for st_i in cutlass.range_constexpr(SIG_STAGES):
                    cute.arch.mbarrier_init(
                        storage.sig_full_mbar_ptr.data_ptr() + st_i, len(self.epi_warps)
                    )
                    cute.arch.mbarrier_init(
                        storage.sig_empty_mbar_ptr.data_ptr() + st_i, 1
                    )
                cute.arch.mbarrier_init_fence()
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sC = None
        if cutlass.const_expr(not self.swiglu):
            sC = storage.sC.get_tensor(
                cute.make_layout(
                    (self.tile_m, self.epi_n // 2), stride=(self.epi_n // 2, 1)
                )
            )

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gSFB_nkl = cute.local_tile(
            mSFB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        thr_mma = tiled_mma.get_slice(0)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma.partition_B(gSFB_nkl)

        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            0,
            cute.make_layout(1),
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb,
            0,
            cute.make_layout(1),
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)
        # 32-row A boxes: smem view (32, K, chunk, stage) over the same swizzled A buffer
        sA32 = cute.make_tensor(
            sA.iterator,
            cute.make_layout(
                (
                    self.pa_rows,
                    self.tile_k,
                    self.tile_m // self.pa_rows,
                    self.num_ab_stage,
                ),
                stride=(
                    self.tile_k,
                    1,
                    self.pa_rows * self.tile_k,
                    self.tile_m * self.tile_k,
                ),
            ),
        )
        gA32 = cute.local_tile(mA32, (self.pa_rows, self.tile_k), (None, None, None))
        tAsA32, tAgA32 = cpasync.tma_partition(
            tma_atom_a32,
            0,
            cute.make_layout(1),
            cute.group_modes(sA32, 0, 2),
            cute.group_modes(gA32, 0, 2),
        )

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(acc_shape, 2 if self.overlap else self.num_acc_stage)
        )
        if cutlass.const_expr(self.overlap):
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        self.acc_stride_cols * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )

        pipeline_init_wait(cluster_shape_mn=(1, 1))

        # TMEM: warp 0 allocates, every thread of the CTA syncs on the same barrier instruction
        tmem.allocate(self.num_tmem_cols)
        tmem.wait_for_alloc()
        acc_tmem_ptr = tmem.retrieve_ptr(F32)
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

        # PDL: everything above overlapped the previous kernel; its outputs are read below.
        # dep_mode 1 (GEMM1 producing for a dep-waiting GEMM2): release the dependent grid only
        # once the prologue's outputs are complete. dep_mode 2 (GEMM2): no grid-level wait; A2
        # readiness is tracked per m-tile through dep[] (prologue outputs are complete because
        # GEMM1 released us only after its own wait).
        n_pre = min(self.K // self.tile_k, self.num_ab_stage)
        if cutlass.const_expr((not self.swiglu) and G2_EARLY_B and self.dep_mode == 0):
            # W2 / SFB are setup constants and the tile -> expert map was completed before GEMM1
            # released this grid: issue the first tile's B loads now; A2 / SFA2 follow after the
            # wait on the same stage barriers (each stage still expects all of its bytes)
            if warp_idx == self.tma_warp:
                ntl0 = ld_acquire_gpu_i32(ntiles.iterator)
                if bidx < ntl0 * self.n_tiles:
                    m0 = self.m_of(bidx, ntl0)
                    n0 = self.n_of(bidx, ntl0)
                    ex0 = ld_acquire_gpu_i32(tile_expert.iterator + m0) & 0xFFFF
                    pre_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer, self.num_ab_stage
                    )
                    tBgB_0 = tBgB[(None, n0, None, ex0)]
                    tBgSFB_0 = tBgSFB[(None, n0, None, ex0)]
                    for kp in cutlass.range_constexpr(n_pre):
                        ab_pipeline.producer_acquire(pre_state)
                        bar0 = ab_pipeline.producer_get_barrier(pre_state)
                        cute.copy(
                            tma_atom_b,
                            tBgB_0[(None, kp)],
                            tBsB[(None, pre_state.index)],
                            tma_bar_ptr=bar0,
                            cache_policy=self.w_policy(),
                        )
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB_0[(None, kp)],
                            tBsSFB[(None, pre_state.index)],
                            tma_bar_ptr=bar0,
                            cache_policy=self.w_policy(),
                        )
                        pre_state.advance()
        if cutlass.const_expr(self.dep_mode != 2):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.dep_mode == 1 or (self.swiglu and G2_EARLY_B)):
            cute.arch.griddepcontrol_launch_dependents()
        mt_total = ntiles[0]
        total_tiles = mt_total * self.n_tiles
        gstride = nblk
        g0 = bidx
        if cutlass.const_expr(self.balance_g1):
            per_cta = (total_tiles + nblk - 1) // nblk
            if per_cta > 0:
                gstride = (total_tiles + per_cta - 1) // per_cta
            if bidx >= gstride:
                g0 = total_tiles
        if cutlass.const_expr(self.nm_sig):
            # the prologue's outputs are complete: release the co-resident finalize
            if bidx == 0:
                if tidx == 0:
                    cute.arch.atomic_add(
                        dep.iterator, I32(1), sem="release", scope="gpu"
                    )
        if cutlass.const_expr(self.discard_a):
            # GEMM1 is complete: its evict_last A rows (o1) are dead; drop them from L2 without a
            # write-back so they neither cost DRAM bandwidth nor crowd out the GEMM2 rows
            if warp_idx < self.mma_warp:
                lines = ntiles[0] * self.tile_m * (o1.shape[1] // 128)
                NE = 32 * len(self.epi_warps)
                for li in cutlass.range(bidx * NE + tidx, lines, nblk * NE, unroll=1):
                    discard_l2_line(o1.iterator + cutlass.Int64(li) * 128)

        # ---------------- TMA producer warp ----------------
        if warp_idx == self.tma_warp:
            sa_base = storage.sA.data_ptr().toint()  # noqa: F841
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            info_next = I32(0)
            if g0 < total_tiles:
                info_next = tile_expert[self.m_of(g0, mt_total)]
            # L2 prefetch cursor running pf_dist k-steps ahead of the TMA loads (blocked weights:
            # every (expert, n tile, k step) B box is one contiguous range)
            pf_tile = g0
            pf_k = I32(0)
            pf_exp = info_next & 0xFFFF
            b_base = b_raw.iterator.toint()
            if cutlass.const_expr(self.pf_dist > 0):
                for _j in cutlass.range(self.pf_dist, unroll=1):
                    if pf_tile < total_tiles:
                        self.prefetch_b(b_base, pf_exp, pf_tile, pf_k)
                    pf_k = pf_k + 1
                    if pf_k == k_tile_cnt:
                        pf_k = I32(0)
                        pf_tile = pf_tile + gstride
                        if pf_tile < total_tiles:
                            pf_exp = tile_expert[pf_tile // self.n_tiles] & 0xFFFF
            for tile in cutlass.range(g0, total_tiles, gstride, unroll=1):
                m_tile = self.m_of(tile, mt_total)
                n_tile = self.n_of(tile, mt_total)
                info = info_next
                if tile + gstride < total_tiles:
                    info_next = tile_expert[self.m_of(tile + gstride, mt_total)]
                expert = info & 0xFFFF
                if cutlass.const_expr(self.dep_mode == 2):
                    if tidx % 32 == 0:
                        spins = I32(0)
                        while ld_acquire_gpu_i32(dep.iterator + m_tile) < dep_target:
                            spins = spins + 1
                    cute.arch.sync_warp()
                    cute.arch.fence_proxy("async.global")
                tAgA_s = tAgA[(None, m_tile, None, 0)]
                tBgB_s = tBgB[(None, n_tile, None, expert)]
                tAgSFA_s = tAgSFA[(None, m_tile, None, 0)]
                tBgSFB_s = tBgSFB[(None, n_tile, None, expert)]
                n_a32 = ((info >> 16) + (self.pa_rows - 1)) // self.pa_rows
                n_g = ((info >> 16) + 3) // 4
                gl = tidx % 32  # noqa: F841
                gr0 = I32(0)  # noqa: F841
                gr1 = I32(0)  # noqa: F841
                gr2 = I32(0)  # noqa: F841
                gr3 = I32(0)  # noqa: F841
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    full_k = cutlass.Boolean(
                        True
                    )  # False: stage acquired + B/SFB issued pre-wait
                    if cutlass.const_expr(
                        (not self.swiglu) and G2_EARLY_B and self.dep_mode == 0
                    ):
                        full_k = (tile != bidx) | (k_tile >= n_pre)
                    if full_k:
                        ab_pipeline.producer_acquire(ab_producer_state)
                    bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    if cutlass.const_expr(self.gather_a):
                        pass  # A rows are gathered by the cp.async producer warps
                    elif cutlass.const_expr(self.partial_a):
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_expect_tx(
                                bar, n_a32 * self.a_chunk_bytes
                            )
                        for c in cutlass.range(n_a32, unroll=1):
                            cute.copy(
                                tma_atom_a32,
                                tAgA32[
                                    (
                                        None,
                                        m_tile * (self.tile_m // self.pa_rows) + c,
                                        k_tile,
                                        0,
                                    )
                                ],
                                tAsA32[(None, c, ab_producer_state.index)],
                                tma_bar_ptr=bar,
                            )
                    else:
                        cute.copy(
                            tma_atom_a,
                            tAgA_s[(None, k_tile)],
                            tAsA[(None, ab_producer_state.index)],
                            tma_bar_ptr=bar,
                        )
                    if full_k:
                        cute.copy(
                            tma_atom_b,
                            tBgB_s[(None, k_tile)],
                            tBsB[(None, ab_producer_state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=self.w_policy(),
                        )
                    if cutlass.const_expr(not self.gather_sfa):
                        cute.copy(
                            tma_atom_sfa,
                            tAgSFA_s[(None, k_tile)],
                            tAsSFA[(None, ab_producer_state.index)],
                            tma_bar_ptr=bar,
                        )
                    if full_k:
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB_s[(None, k_tile)],
                            tBsSFB[(None, ab_producer_state.index)],
                            tma_bar_ptr=bar,
                            cache_policy=self.w_policy(),
                        )
                    ab_producer_state.advance()
                    if cutlass.const_expr(self.pf_dist > 0):
                        if pf_tile < total_tiles:
                            self.prefetch_b(b_base, pf_exp, pf_tile, pf_k)
                        pf_k = pf_k + 1
                        if pf_k == k_tile_cnt:
                            pf_k = I32(0)
                            pf_tile = pf_tile + gstride
                            if pf_tile < total_tiles:
                                pf_exp = tile_expert[pf_tile // self.n_tiles] & 0xFFFF
            ab_pipeline.producer_tail(ab_producer_state)

        # ---------------- MMA warp ----------------
        if warp_idx == self.mma_warp:
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.num_acc_cols, dtype=SF_T)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                32,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_acc_cols + self.num_sfa_cols, dtype=SF_T
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                32,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

            copy_atom_s2t = cute.make_copy_atom(
                tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), SF_T
            )
            tCsSFA_compact = cute.filter_zeros(sSFA)
            tCtSFA_compact = cute.filter_zeros(tCtSFA)
            tiled_copy_s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_compact)
            thr_copy_s2t_sfa = tiled_copy_s2t_sfa.get_slice(0)
            tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(
                tiled_copy_s2t_sfa, thr_copy_s2t_sfa.partition_S(tCsSFA_compact)
            )
            tCtSFA_s2t = thr_copy_s2t_sfa.partition_D(tCtSFA_compact)

            tCsSFB_compact = cute.filter_zeros(sSFB)
            tCtSFB_compact = cute.filter_zeros(tCtSFB)
            tiled_copy_s2t_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_compact)
            thr_copy_s2t_sfb = tiled_copy_s2t_sfb.get_slice(0)
            tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(
                tiled_copy_s2t_sfb, thr_copy_s2t_sfb.partition_S(tCsSFB_compact)
            )
            tCtSFB_s2t = thr_copy_s2t_sfb.partition_D(tCtSFB_compact)

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            for tile in cutlass.range(g0, total_tiles, gstride, unroll=1):  # noqa: B007
                acc_pipeline.producer_acquire(acc_producer_state)
                acc_buf = acc_producer_state.index
                if cutlass.const_expr(self.overlap):
                    acc_buf = acc_producer_state.phase ^ 1
                tCtAcc = tCtAcc_base[(None, None, None, acc_buf)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):  # noqa: B007
                    ab_pipeline.consumer_wait(ab_consumer_state)
                    if cutlass.const_expr(self.gather_a):
                        cute.arch.mbarrier_wait(
                            storage.a_full_mbar_ptr.data_ptr()
                            + ab_consumer_state.index,
                            ab_consumer_state.phase,
                        )
                    s2t_coord = (None, None, None, None, ab_consumer_state.index)
                    cute.copy(tiled_copy_s2t_sfa, tCsSFA_s2t[s2t_coord], tCtSFA_s2t)
                    cute.copy(tiled_copy_s2t_sfb, tCsSFB_s2t[s2t_coord], tCtSFB_s2t)
                    tile_crd = (None, None, None, ab_consumer_state.index)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        [tCrA[tile_crd], tCtSFA],
                        [tCrB[tile_crd], tCtSFB],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        # ---------------- A gather producer warps (cp.async) ----------------
        if cutlass.const_expr(self.gather_a):
            if warp_idx >= self.a_warp0:
                at = tidx - self.a_warp0 * 32
                ac = at % 8  # 16 B chunk of a 128 B row slice
                arg = at // 8  # row group: rows arg + RG j (row % 8 == arg % 8)
                RG = 4 * A_WARPS
                RB = self.tile_k // 2  # bytes per row per k-step (128)
                a_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_ab_stage
                )
                # K-major SW128 A tile: row r at r * 128 B, 16 B chunk c at (c ^ (r % 8)) * 16
                sa0 = storage.sA.data_ptr().toint() + arg * RB + ((ac ^ (arg % 8)) * 16)
                xq_base = (
                    g_tmap.iterator.toint()
                )  # token-major quantised rows (GEMM1 gather)
                row_bytes = self.K // 2
                # A scales: token-major [T, K/32] bytes; lane pairs share a row (one 4 B word of
                # each of the stage's two 128-row x 4-col SF atoms, so both hit one line), this
                # thread fills rows sr and sr + 64: byte (r % 32) * 16 + (r / 32) * 4 of atom sa
                xs_base = xs_raw.iterator.toint()
                sf_row_bytes = self.K // 32
                sfa_stage_bytes = (
                    self.tile_m * self.tile_k // 32
                )  # cosize of one SFA stage
                sa_atom = at % 2
                sr = at // 2
                ssf0 = (
                    storage.sSFA.data_ptr().toint()
                    + sa_atom * 512
                    + (sr % 32) * 16
                    + ((sr // 32) % 4) * 4
                )
                for tile in cutlass.range(g0, total_tiles, gstride, unroll=1):
                    m_tile = tile // self.n_tiles
                    valid = tile_expert[m_tile] >> 16
                    toks = cute.make_rmem_tensor((self.tile_m // RG,), I32)
                    for j in cutlass.range_constexpr(self.tile_m // RG):
                        r = arg + RG * j
                        tv = I32(0)
                        if r < valid:
                            tv = row_tok[m_tile * self.tile_m + r]
                            if cutlass.const_expr(self.tok_div > 1):
                                tv = tv // self.tok_div
                        toks[j] = tv
                    tok_s0 = I32(0)
                    tok_s1 = I32(0)
                    if cutlass.const_expr(self.gather_sfa):
                        if sr < valid:
                            tok_s0 = row_tok[m_tile * self.tile_m + sr]
                            if cutlass.const_expr(self.tok_div > 1):
                                tok_s0 = tok_s0 // self.tok_div
                        if sr + 64 < valid:
                            tok_s1 = row_tok[m_tile * self.tile_m + sr + 64]
                            if cutlass.const_expr(self.tok_div > 1):
                                tok_s1 = tok_s1 // self.tok_div
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        ab_pipeline.sync_object_empty.wait(a_state.index, a_state.phase)
                        dst = sa0 + a_state.index * (self.tile_m * RB)
                        src0 = xq_base + k_tile * RB + ac * 16
                        for j in cutlass.range_constexpr(self.tile_m // RG):
                            if arg + RG * j < valid:
                                cp_async_16(
                                    dst + j * (RG * RB),
                                    src0 + cutlass.Int64(toks[j]) * row_bytes,
                                )
                        if cutlass.const_expr(self.gather_sfa):
                            sdst = ssf0 + a_state.index * sfa_stage_bytes
                            soff = k_tile * (self.tile_k // 32) + sa_atom * 4
                            if sr < valid:
                                cp_async_4(
                                    sdst,
                                    xs_base
                                    + cutlass.Int64(tok_s0) * sf_row_bytes
                                    + soff,
                                )
                            if sr + 64 < valid:
                                # row sr + 64: same lane slot, row group (r / 32) + 2
                                cp_async_4(
                                    sdst + 8,
                                    xs_base
                                    + cutlass.Int64(tok_s1) * sf_row_bytes
                                    + soff,
                                )
                        cp_async_mbar_arrive_noinc(
                            (storage.a_full_mbar_ptr.data_ptr() + a_state.index).toint()
                        )
                        a_state.advance()

        # ---------------- epilogue warps (8-warp half-column variant) ----------------
        if cutlass.const_expr(self.epi8):
            if warp_idx < self.mma_warp:
                HC = self.epi_n // 2
                copy_atom_h = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition.x64, tcgen05.Pack.NONE), F32
                )
                tiled_mma_h = sm100_utils.make_blockscaled_trivial_tiled_mma(
                    FP4,
                    FP4,
                    OperandMajorMode.K,
                    OperandMajorMode.K,
                    SF_T,
                    32,
                    tcgen05.CtaGroup.ONE,
                    (self.tile_m, HC),
                )
                h_acc_layout = tiled_mma_h.make_fragment_C(
                    tiled_mma_h.partition_shape_C((self.tile_m, HC))
                ).layout
                tiled_copy_h = tcgen05.make_tmem_copy(
                    copy_atom_h, cute.make_tensor(acc_tmem_ptr, h_acc_layout)
                )
                trow = tidx % 128
                half = tidx // 128
                thr_copy_h = tiled_copy_h.get_slice(trow)
                cH = cute.make_identity_tensor((self.tile_m, HC))
                tTR_cH = thr_copy_h.partition_D(
                    tiled_mma_h.get_slice(0).partition_C(cH)
                )
                tTR_rH = cute.make_rmem_tensor(tTR_cH.shape, F32)
                acch = cute.make_tensor(tTR_rH.iterator, cute.make_layout(HC))
                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )
                info_next = I32(0)
                sig_j = I32(0)
                if g0 < total_tiles:
                    info_next = tile_expert[self.m_of(g0, mt_total)]
                NDR = (HC // 8) if cutlass.const_expr(self.c2_tm) else 1
                dst_next = cute.make_rmem_tensor((NDR,), I32)
                dst_cur = cute.make_rmem_tensor((NDR,), I32)
                if cutlass.const_expr(self.c2_tm):
                    # token-major C2 destinations, loaded one tile ahead (rows past the valid
                    # count read stale ids that the guarded stores never use)
                    if g0 < total_tiles:
                        self.load_dst_rows(
                            row_tok, self.m_of(g0, mt_total), trow, dst_next
                        )
                for tile in cutlass.range(g0, total_tiles, gstride, unroll=1):
                    m_tile = self.m_of(tile, mt_total)
                    n_tile = self.n_of(tile, mt_total)
                    info = info_next
                    if tile + gstride < total_tiles:
                        info_next = tile_expert[self.m_of(tile + gstride, mt_total)]
                    if cutlass.const_expr(self.c2_tm):
                        for q in cutlass.range_constexpr(NDR):
                            dst_cur[q] = dst_next[q]
                        if tile + gstride < total_tiles:
                            self.load_dst_rows(
                                row_tok,
                                self.m_of(tile + gstride, mt_total),
                                trow,
                                dst_next,
                            )
                    valid_rows = info >> 16
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    t_src = thr_copy_h.partition_S(
                        cute.make_tensor(
                            acc_tmem_ptr
                            + (
                                acc_consumer_state.index * self.acc_stride_cols
                                + half * HC
                            ),
                            h_acc_layout,
                        )
                    )
                    cute.copy(tiled_copy_h, t_src, tTR_rH)
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    self.epilogue_store_half(
                        acch, trow, half, m_tile, n_tile, valid_rows, o0, sC, dst_cur
                    )
                    if cutlass.const_expr(self.nm_sig):
                        self.sig_arrive(
                            storage.sig_full_mbar_ptr.data_ptr(),
                            storage.sig_empty_mbar_ptr.data_ptr(),
                            sig_j,
                        )
                        sig_j = sig_j + 1

        # ---------------- epilogue warps ----------------
        if (not self.epi8) and warp_idx < self.mma_warp:
            copy_atom_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x128, tcgen05.Pack.NONE), F32
            )
            # 128x128 fp32 accumulator view (lane = row, column = col) at a TMEM column offset
            tiled_mma_epi = sm100_utils.make_blockscaled_trivial_tiled_mma(
                FP4,
                FP4,
                OperandMajorMode.K,
                OperandMajorMode.K,
                SF_T,
                32,
                tcgen05.CtaGroup.ONE,
                (self.tile_m, self.epi_n),
            )
            epi_acc_layout = tiled_mma_epi.make_fragment_C(
                tiled_mma_epi.partition_shape_C((self.tile_m, self.epi_n))
            ).layout
            tiled_copy_t2r = tcgen05.make_tmem_copy(
                copy_atom_t2r, cute.make_tensor(acc_tmem_ptr, epi_acc_layout)
            )
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            cC = cute.make_identity_tensor((self.tile_m, self.epi_n))
            tTR_cC = thr_copy_t2r.partition_D(
                tiled_mma_epi.get_slice(0).partition_C(cC)
            )
            tTR_rAcc = cute.make_rmem_tensor(tTR_cC.shape, F32)
            acc = cute.make_tensor(tTR_rAcc.iterator, cute.make_layout(self.epi_n))

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            info_next = I32(0)
            sig_j = I32(0)
            if g0 < total_tiles:
                info_next = tile_expert[self.m_of(g0, mt_total)]
            for tile in cutlass.range(g0, total_tiles, gstride, unroll=1):
                m_tile = self.m_of(tile, mt_total)
                n_tile = self.n_of(tile, mt_total)
                info = info_next
                if tile + gstride < total_tiles:
                    info_next = tile_expert[self.m_of(tile + gstride, mt_total)]
                valid_rows = info >> 16
                acc_pipeline.consumer_wait(acc_consumer_state)
                if cutlass.const_expr(self.overlap):
                    buf = acc_consumer_state.phase
                    first = 1 - buf
                    t_src = thr_copy_t2r.partition_S(
                        cute.make_tensor(
                            acc_tmem_ptr
                            + (buf * self.acc_stride_cols + first * self.epi_n),
                            epi_acc_layout,
                        )
                    )
                    cute.copy(tiled_copy_t2r, t_src, tTR_rAcc)
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    self.epilogue_block(
                        acc,
                        tidx,
                        m_tile,
                        n_tile * 2 + first,
                        valid_rows,
                        o0,
                        o1,
                        sC,
                        dep,
                    )
                    t_src2 = thr_copy_t2r.partition_S(
                        cute.make_tensor(
                            acc_tmem_ptr
                            + (buf * self.acc_stride_cols + buf * self.epi_n),
                            epi_acc_layout,
                        )
                    )
                    cute.copy(tiled_copy_t2r, t_src2, tTR_rAcc)
                    self.epilogue_block(
                        acc, tidx, m_tile, n_tile * 2 + buf, valid_rows, o0, o1, sC, dep
                    )
                else:
                    # warps whose 32 rows are all padding skip the TMEM load and the epilogue
                    live = warp_idx * 32 < valid_rows
                    if cutlass.const_expr((not SKIP_DEAD_WARPS) or self.dep_mode == 1):
                        live = cutlass.Boolean(True)
                    if live:
                        t_src = thr_copy_t2r.partition_S(
                            cute.make_tensor(
                                acc_tmem_ptr
                                + acc_consumer_state.index * self.acc_stride_cols,
                                epi_acc_layout,
                            )
                        )
                        cute.copy(tiled_copy_t2r, t_src, tTR_rAcc)
                        cute.arch.fence_view_async_tmem_load()
                    acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                    if live:
                        self.epilogue_block(
                            acc, tidx, m_tile, n_tile, valid_rows, o0, o1, sC, dep
                        )
                if cutlass.const_expr(self.nm_sig):
                    self.sig_arrive(
                        storage.sig_full_mbar_ptr.data_ptr(),
                        storage.sig_empty_mbar_ptr.data_ptr(),
                        sig_j,
                    )
                    sig_j = sig_j + 1

        # ---------------- signal warp (N-block-major GEMM2) ----------------
        if cutlass.const_expr(self.nm_sig):
            if warp_idx == self.sig_warp:
                lane_s = tidx % 32
                full_p = storage.sig_full_mbar_ptr.data_ptr()
                empty_p = storage.sig_empty_mbar_ptr.data_ptr()
                NBK = self.n_tiles
                j = I32(0)
                pub = I32(0)
                for tile in cutlass.range(bidx, total_tiles, nblk, unroll=1):
                    cute.arch.mbarrier_wait(
                        full_p + j % SIG_STAGES, (j // SIG_STAGES) & 1
                    )
                    if lane_s == 0:
                        cute.arch.mbarrier_arrive(empty_p + j % SIG_STAGES)
                    n_tile = self.n_of(tile, mt_total)
                    group = fin_group_slot(n_tile, NBK)
                    nxt = tile + nblk
                    flush = I32(0)
                    if nxt >= total_tiles:
                        flush = I32(1)
                    else:
                        n_nxt = self.n_of(nxt, mt_total)
                        if fin_group_slot(n_nxt, NBK) != group:
                            flush = I32(1)
                    if flush != 0:
                        if lane_s == 0:
                            cute.arch.fence_acq_rel_gpu()
                            self.publish_group(dep, group, j - pub + 1)
                        pub = j + 1
                    j = j + 1

        # all roles done (MMA warp's producer_tail waited for the last accumulator release)
        cute.arch.barrier()
        if warp_idx == self.epi_warps[0]:
            tmem.relinquish_alloc_permit()
            tmem.free(acc_tmem_ptr)
        if cutlass.const_expr(self.dep_mode == 2):
            cute.arch.griddepcontrol_wait()  # keep completion order transitive for later kernels

    def m_of(self, tile, mt):
        """m-tile of a linear tile index (m-major, or N-block-major when nmajor); traced inline."""
        if self.nmajor:
            if self.fast_div:
                return tile - self.div_mt(tile, mt) * mt
            return tile - (tile // mt) * mt
        return tile // self.n_tiles

    def n_of(self, tile, mt):
        if self.nmajor:
            if self.fast_div:
                return self.div_mt(tile, mt)
            return tile // mt
        return tile - (tile // self.n_tiles) * self.n_tiles

    def div_mt(self, tile, mt):
        """tile // mt for 0 <= tile < 2^24, mt >= 1: reciprocal estimate (off by at most one)
        plus an exact integer correction, instead of the long integer-division sequence."""
        q = I32(F32(tile) * cute.arch.rcp_approx(F32(mt)))
        r = tile - q * mt
        q = q - I32(cutlass.select_(r < 0, I32(1), I32(0)))
        q = q + I32(cutlass.select_(r >= mt, I32(1), I32(0)))
        return q

    @cute.jit
    def publish_group(self, dep: cute.Tensor, group: I32, cnt: I32):
        """cnt more GEMM2 tiles of a column group are stored (caller issued the release fence:
        fence.acq_rel.gpu + relaxed add is a release pattern)"""
        cute.arch.atomic_add(
            dep.iterator + (FIN_CNT0 + FIN_CNT_STRIDE * group),
            cnt,
            sem="relaxed",
            scope="gpu",
        )

    @cute.jit
    def sig_arrive(self, full_p, empty_p, j: I32):
        """this warp's stores of its j-th tile are issued: hand the tile to the signal warp"""
        slot = j % SIG_STAGES
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_wait(empty_p + slot, ((j // SIG_STAGES) & 1) ^ 1)
            cute.arch.mbarrier_arrive(full_p + slot)

    @cute.jit
    def prefetch_b(self, b_base, expert: I32, tile: I32, k: I32):
        # blocked B: [EL][K / tile_k][N][tile_k / 2] bytes; box (n tile, k step) = tile_n rows
        kb = self.tile_k // 2
        n_tile = tile - (tile // self.n_tiles) * self.n_tiles
        off = (
            cutlass.Int64(expert) * (self.N * (self.K // 2))
            + cutlass.Int64(k) * (self.N * kb)
            + cutlass.Int64(n_tile) * (self.tile_n * kb)
        )
        with cute.arch.elect_one():
            bulk_prefetch_l2(b_base + off, self.tile_n * kb)

    def w_policy(self):
        """L2 policy of the streamed weights: evict-first when each weight tile is read about
        once per call (keeps the A rows and GEMM2 rows resident instead)."""
        if self.w_evict_first:
            return cutlass.Int64(WEIGHT_L2_POLICY)
        return None

    @cute.jit
    def epilogue_block(
        self,
        acc: cute.Tensor,
        tidx: I32,
        m_tile: I32,
        nb: I32,
        valid_rows: I32,
        o0: cute.Tensor,
        o1: cute.Tensor,
        sC,
        dep=None,
    ):
        # nb = index of the 128-wide output column block held in acc
        if cutlass.const_expr(self.swiglu):
            if tidx < valid_rows:
                self.epilogue_swiglu_quant(acc, m_tile * self.tile_m + tidx, nb, o0, o1)
            if cutlass.const_expr(self.dep_mode == 1):
                # publish this warp's rows of (m_tile, nb) to the dep-waiting GEMM2
                cute.arch.fence_proxy("async.global")
                cute.arch.sync_warp()
                if tidx % 32 == 0:
                    cute.arch.fence_acq_rel_gpu()
                    cute.arch.atomic_add(
                        dep.iterator + m_tile, I32(1), sem="release", scope="gpu"
                    )
        else:
            self.epilogue_store_bf16_staged(acc, tidx, m_tile, nb, valid_rows, o0, sC)

    @cute.jit
    def epilogue_swiglu_quant(
        self,
        acc: cute.Tensor,
        row: I32,
        n_tile: I32,
        a2: cute.Tensor,
        sfa2: cute.Tensor,
    ):
        # acc[0:64] = up rows, acc[64:128] = gate rows of intermediate cols [64*n_tile, 64*n_tile+64)
        half = self.epi_n // 2
        act = cute.make_rmem_tensor((half,), F32)
        for c in cutlass.range_constexpr(half):
            g = acc[half + c]
            u = acc[c]
            act[c] = (
                g * cute.arch.rcp_approx(F32(1.0) + cute.arch.exp2(g * F32(-LOG2E))) * u
            )
        I_half = a2.shape[1]  # bytes per row = I / 2
        words_per_row = I_half // 4
        a2_u32 = cute.make_tensor(
            cute.recast_ptr(a2.iterator, dtype=U32),
            cute.make_layout((a2.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        sf_flat = cute.make_tensor(
            sfa2.iterator, cute.make_layout(sfa2.shape[0] * sfa2.shape[1])
        )
        num_k_atoms = (self.N // 2) // 128  # I/32 scale cols per row / 4
        for gi in cutlass.range_constexpr(half // 32):
            amax = F32(0.0)
            for i in cutlass.range_constexpr(32):
                v = act[gi * 32 + i]
                amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
            e = mx_scale_exp(amax)
            inv = pow2_neg(e)
            words = cute.make_rmem_tensor((4,), U32)
            for w in cutlass.range_constexpr(4):
                base = gi * 32 + w * 8
                words[w] = U32(
                    cvt_e2m1x8(
                        act[base + 0] * inv,
                        act[base + 1] * inv,
                        act[base + 2] * inv,
                        act[base + 3] * inv,
                        act[base + 4] * inv,
                        act[base + 5] * inv,
                        act[base + 6] * inv,
                        act[base + 7] * inv,
                    )
                )
            col_chunk = n_tile * (half // 32) + gi
            dst = cute.local_tile(a2_u32[(row, None)], (4,), (col_chunk,))
            cute.autovec_copy(words, dst)
            sf_flat[sf_atom_offset(row, col_chunk, num_k_atoms)] = U8(e + 127)

    @cute.jit
    def load_dst_rows(
        self, row_tok: cute.Tensor, m_tile: I32, trow: I32, dst: cute.Tensor
    ):
        """Token-major C2 row ids (t*K+k) of the tile rows this lane stores in
        epilogue_store_half (rows wq*32 + it*rpi + lane//nchunk)."""
        nchunk = (self.epi_n // 2) // 8
        rpi = 32 // nchunk
        lane_d = trow % 32
        wq_d = trow // 32
        for it in cutlass.range_constexpr(32 // rpi):
            dst[it] = row_tok[
                m_tile * self.tile_m + wq_d * 32 + it * rpi + lane_d // nchunk
            ]

    @cute.jit
    def epilogue_store_half(
        self,
        acc: cute.Tensor,
        trow: I32,
        half: I32,
        m_tile: I32,
        n_tile: I32,
        valid_rows: I32,
        c2: cute.Tensor,
        sC: cute.Tensor,
        dst_rows=None,
    ):
        # thread owns tile row trow, columns [64 half, 64 half + 64): stage them (bf16) in smem
        # with a 16 B-chunk XOR swizzle inside the half, then each warp writes its 32 rows' half
        # back four rows per instruction (128 B per row)
        HC = self.epi_n // 2
        nchunk = HC // 8  # 8 chunks of 16 B
        outv = cute.make_rmem_tensor((HC,), BF16)
        outv.store(acc.load().to(BF16))
        outw = cute.recast_tensor(outv, U32)
        srow = sC[(trow, None)]
        for j in cutlass.range_constexpr(nchunk):
            cute.autovec_copy(
                cute.local_tile(outw, (4,), (j,)),
                cute.local_tile(
                    srow, (4,), (half * nchunk + (j ^ (trow & (nchunk - 1))),)
                ),
            )
        cute.arch.sync_warp()
        lane = trow % 32
        wq = trow // 32
        words_per_row = c2.shape[1] // 2
        c2_u32 = cute.make_tensor(
            cute.recast_ptr(c2.iterator, dtype=U32),
            cute.make_layout((c2.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        rows_per_it = 32 // nchunk
        chunk = lane % nchunk
        for it in cutlass.range_constexpr(32 // rows_per_it):
            rl = wq * 32 + it * rows_per_it + lane // nchunk
            if rl < valid_rows:
                buf = cute.make_rmem_tensor((4,), U32)
                cute.autovec_copy(
                    cute.local_tile(
                        sC[(rl, None)],
                        (4,),
                        (half * nchunk + (chunk ^ (rl & (nchunk - 1))),),
                    ),
                    buf,
                )
                drow = m_tile * self.tile_m + rl
                if cutlass.const_expr(self.c2_tm):
                    drow = dst_rows[it]
                off = (
                    cutlass.Int64(drow) * words_per_row
                    + (n_tile * (2 * nchunk) + half * nchunk + chunk) * 4
                )
                if cutlass.const_expr(self.c2_evict_last):
                    st_global_v4_evict_last(
                        c2_u32.iterator + off, buf[0], buf[1], buf[2], buf[3]
                    )
                else:
                    st_global_v4_plain(
                        c2_u32.iterator + off, buf[0], buf[1], buf[2], buf[3]
                    )
        cute.arch.sync_warp()

    @cute.jit
    def epilogue_store_bf16_staged(
        self,
        acc: cute.Tensor,
        tidx: I32,
        m_tile: I32,
        n_tile: I32,
        valid_rows: I32,
        c2: cute.Tensor,
        sC: cute.Tensor,
    ):
        # thread tidx owns tile row tidx: stage it (bf16) in smem with a 16B-chunk XOR swizzle, then
        # each warp writes its own 32 rows back two rows per instruction (full 128B lines).
        nchunk = self.epi_n // 8  # 16B chunks per row
        outv = cute.make_rmem_tensor((self.epi_n,), BF16)
        outv.store(acc.load().to(BF16))
        outw = cute.recast_tensor(outv, U32)
        srow = sC[(tidx, None)]
        for j in cutlass.range_constexpr(nchunk):
            cute.autovec_copy(
                cute.local_tile(outw, (4,), (j,)),
                cute.local_tile(srow, (4,), (j ^ (tidx & (nchunk - 1)),)),
            )
        cute.arch.sync_warp()
        lane = tidx % 32
        warp = tidx // 32
        words_per_row = c2.shape[1] // 2
        c2_u32 = cute.make_tensor(
            cute.recast_ptr(c2.iterator, dtype=U32),
            cute.make_layout((c2.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        rows_per_it = 32 // nchunk
        chunk = lane % nchunk
        for it in cutlass.range_constexpr(32 // rows_per_it):
            rl = warp * 32 + it * rows_per_it + lane // nchunk
            if rl < valid_rows:
                buf = cute.make_rmem_tensor((4,), U32)
                cute.autovec_copy(
                    cute.local_tile(
                        sC[(rl, None)], (4,), (chunk ^ (rl & (nchunk - 1)),)
                    ),
                    buf,
                )
                if cutlass.const_expr(C2_L2_KEEP):
                    off = (
                        cutlass.Int64(m_tile * self.tile_m + rl) * words_per_row
                        + (n_tile * nchunk + chunk) * 4
                    )
                    if cutlass.const_expr(self.c2_evict_last):
                        st_global_v4_evict_last(
                            c2_u32.iterator + off, buf[0], buf[1], buf[2], buf[3]
                        )
                    else:
                        st_global_v4_plain(
                            c2_u32.iterator + off, buf[0], buf[1], buf[2], buf[3]
                        )
                else:
                    cute.autovec_copy(
                        buf,
                        cute.local_tile(
                            c2_u32[(m_tile * self.tile_m + rl, None)],
                            (4,),
                            (n_tile * nchunk + chunk,),
                        ),
                    )
        cute.arch.sync_warp()


# ----------------------------------------------------------------------------------------------
# Fused GEMM1 + GEMM2 persistent kernel (128x128x256 tiles for both GEMMs).
# Work list: all GEMM1 tiles (m-major), then all GEMM2 tiles. A GEMM2 tile of m-tile m starts
# once every GEMM1 epilogue thread of m-tile m has published its SwiGLU/MXFP4 rows (dep[m]
# counter, release/acquire + async-proxy fence before the TMA reads them). Every CTA finishes its
# GEMM1 tiles before any of its GEMM2 tiles, so the wait cannot deadlock; it removes the GEMM1
# tail imbalance and the kernel boundary between the two GEMMs.
# ----------------------------------------------------------------------------------------------
class FusedMoEGemm(GroupedMxf4Gemm):
    def __init__(self, H, I, EL):
        super().__init__(H, I, EL, swiglu=False, tile_n=128)
        assert H % 256 == 0 and I % 256 == 0
        self.H, self.I = H, I
        self.k1 = H // 256
        self.k2 = I // 256
        self.nt1 = (2 * I) // 128
        self.nt2 = H // 128
        self.N = (
            2 * I
        )  # GEMM1 output width (used by the swiglu epilogue for the SF layout)

    def _make_ab(
        self,
        a_u8,
        sfa_u8,
        b_u8,
        sfb_u8,
        N,
        K,
        tiled_mma,
        cluster_layout_vmnk,
        a_smem_layout,
        b_smem_layout,
        sfa_smem_layout,
        sfb_smem_layout,
    ):
        M_pad = a_u8.shape[0]
        a_tensor = cute.make_tensor(
            cute.recast_ptr(a_u8.iterator, dtype=FP4),
            cute.make_ordered_layout((cute.assume(M_pad, 128), K, 1), order=(1, 0, 2)),
        )
        b_tensor = cute.make_tensor(
            cute.recast_ptr(b_u8.iterator, dtype=FP4),
            cute.make_ordered_layout((N, K, self.EL), order=(1, 0, 2)),
        )
        sfa_tensor = cute.make_tensor(
            cute.recast_ptr(sfa_u8.iterator, dtype=SF_T),
            blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, 32),
        )
        sfb_tensor = cute.make_tensor(
            cute.recast_ptr(sfb_u8.iterator, dtype=SF_T),
            blockscaled_utils.tile_atom_to_shape_SF(b_tensor.shape, 32),
        )
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), tiled_mma.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), tiled_mma.thr_id)
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB((1, 1), tiled_mma.thr_id)
        ta = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a_tensor,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tb = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_tensor,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tsa = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa_tensor,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        tsb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb_tensor,
            sfb_smem_layout,
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        return ta, tb, tsa, tsb

    def launch_fused(
        self,
        a1,
        sfa1,
        w1,
        sf1,
        a2,
        sfa2,
        w2,
        sf2,
        tile_info,
        ntiles,
        dep,
        c2,
        grid_x,
        stream,
    ):
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            FP4,
            FP4,
            OperandMajorMode.K,
            OperandMajorMode.K,
            SF_T,
            32,
            tcgen05.CtaGroup.ONE,
            (self.tile_m, self.tile_n),
        )
        self.mma_tiler = (self.tile_m, self.tile_n, self.tile_k)
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        a_sl = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, FP4, self.num_ab_stage
        )
        b_sl = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, FP4, self.num_ab_stage
        )
        sfa_sl = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, 32, self.num_ab_stage
        )
        sfb_sl = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, 32, self.num_ab_stage
        )
        a1s = cute.slice_(a_sl, (None, None, None, 0))
        b1s = cute.slice_(b_sl, (None, None, None, 0))
        sfa1s = cute.slice_(sfa_sl, (None, None, None, 0))
        sfb1s = cute.slice_(sfb_sl, (None, None, None, 0))
        g1 = self._make_ab(
            a1,
            sfa1,
            w1,
            sf1,
            2 * self.I,
            self.H,
            tiled_mma,
            cluster_layout_vmnk,
            a1s,
            b1s,
            sfa1s,
            sfb1s,
        )
        g2 = self._make_ab(
            a2,
            sfa2,
            w2,
            sf2,
            self.H,
            self.I,
            tiled_mma,
            cluster_layout_vmnk,
            a1s,
            b1s,
            sfa1s,
            sfb1s,
        )
        self.num_tma_load_bytes = (
            cute.size_in_bytes(FP4, a1s)
            + cute.size_in_bytes(FP4, b1s)
            + cute.size_in_bytes(SF_T, sfa1s)
            + cute.size_in_bytes(SF_T, sfb1s)
        )

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            a_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(a_sl.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[FP4, cute.cosize(b_sl.outer)], 1024
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfa_sl)], 1024
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[SF_T, cute.cosize(sfb_sl)], 1024
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[U32, self.tile_m * self.epi_n // 2], 1024
            ]

        self.shared_storage = SharedStorage
        self.fused_kernel(
            tiled_mma,
            g1[0][0],
            g1[0][1],
            g1[1][0],
            g1[1][1],
            g1[2][0],
            g1[2][1],
            g1[3][0],
            g1[3][1],
            g2[0][0],
            g2[0][1],
            g2[1][0],
            g2[1][1],
            g2[2][0],
            g2[2][1],
            g2[3][0],
            g2[3][1],
            a_sl,
            b_sl,
            sfa_sl,
            sfb_sl,
            tile_info,
            ntiles,
            dep,
            a2,
            sfa2,
            c2,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=USE_PDL,
        )

    @cute.kernel
    def fused_kernel(
        self,
        tiled_mma: cute.TiledMma,
        ta1: cute.CopyAtom,
        mA1: cute.Tensor,
        tb1: cute.CopyAtom,
        mB1: cute.Tensor,
        tsa1: cute.CopyAtom,
        mSFA1: cute.Tensor,
        tsb1: cute.CopyAtom,
        mSFB1: cute.Tensor,
        ta2: cute.CopyAtom,
        mA2: cute.Tensor,
        tb2: cute.CopyAtom,
        mB2: cute.Tensor,
        tsa2: cute.CopyAtom,
        mSFA2: cute.Tensor,
        tsb2: cute.CopyAtom,
        mSFB2: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tile_info: cute.Tensor,
        ntiles: cute.Tensor,
        dep: cute.Tensor,
        a2_out: cute.Tensor,
        sfa2_out: cute.Tensor,
        c2: cute.Tensor,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        cute.arch.griddepcontrol_launch_dependents()
        nt1 = self.nt1
        nt2 = self.nt2

        if warp_idx == self.tma_warp:
            for atom in (ta1, tb1, tsa1, tsb1, ta2, tb2, tsa2, tsb2):
                cpasync.prefetch_descriptor(atom)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epi_warps[0],
        )
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sC = storage.sC.get_tensor(
            cute.make_layout(
                (self.tile_m, self.epi_n // 2), stride=(self.epi_n // 2, 1)
            )
        )
        thr_mma = tiled_mma.get_slice(0)

        def partition(ta, mA, tb, mB, tsa, mSFA, tsb, mSFB):
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gB = cute.local_tile(
                mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            gSFA = cute.local_tile(
                mSFA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gSFB = cute.local_tile(
                mSFB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            tAsA, tAgA = cpasync.tma_partition(
                ta,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(thr_mma.partition_A(gA), 0, 3),
            )
            tBsB, tBgB = cpasync.tma_partition(
                tb,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gB), 0, 3),
            )
            tAsSFA, tAgSFA = cpasync.tma_partition(
                tsa,
                0,
                cute.make_layout(1),
                cute.group_modes(sSFA, 0, 3),
                cute.group_modes(thr_mma.partition_A(gSFA), 0, 3),
            )
            tBsSFB, tBgSFB = cpasync.tma_partition(
                tsb,
                0,
                cute.make_layout(1),
                cute.group_modes(sSFB, 0, 3),
                cute.group_modes(thr_mma.partition_B(gSFB), 0, 3),
            )
            return (
                tAsA,
                tAgA,
                tBsB,
                tBgB,
                cute.filter_zeros(tAsSFA),
                cute.filter_zeros(tAgSFA),
                cute.filter_zeros(tBsSFB),
                cute.filter_zeros(tBgSFB),
            )

        p1 = partition(ta1, mA1, tb1, mB1, tsa1, mSFA1, tsb1, mSFB1)
        p2 = partition(ta2, mA2, tb2, mB2, tsa2, mSFA2, tsb2, mSFB2)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))

        pipeline_init_wait(cluster_shape_mn=(1, 1))
        tmem.allocate(self.num_tmem_cols)
        tmem.wait_for_alloc()
        acc_tmem_ptr = tmem.retrieve_ptr(F32)
        tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

        cute.arch.griddepcontrol_wait()
        m_cnt = ntiles[0]
        T1 = m_cnt * nt1
        total_tiles = T1 + m_cnt * nt2
        dep_target = 4 * nt1  # one arrival per epilogue warp per GEMM1 n-tile

        # ---------------- TMA producer warp ----------------
        if warp_idx == self.tma_warp:
            lane_p = tidx % 32
            st = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            for tile in cutlass.range(bidx, total_tiles, nblk, unroll=1):
                m_tile = tile // nt1
                n_tile = tile - m_tile * nt1
                kc = I32(self.k1)
                is_g1 = tile < T1
                if tile >= T1:
                    t2 = tile - T1
                    m_tile = t2 // nt2
                    n_tile = t2 - m_tile * nt2
                    kc = I32(self.k2)
                    if lane_p == 0:
                        spins = I32(0)
                        while ld_acquire_gpu_i32(dep.iterator + m_tile) < dep_target:
                            spins = spins + 1
                    cute.arch.sync_warp()
                    cute.arch.fence_proxy("async.global")
                expert = tile_info[m_tile] & 0xFFFF
                a1g = p1[1][(None, m_tile, None, 0)]
                b1g = p1[3][(None, n_tile, None, expert)]
                sa1g = p1[5][(None, m_tile, None, 0)]
                sb1g = p1[7][(None, n_tile, None, expert)]
                a2g = p2[1][(None, m_tile, None, 0)]
                b2g = p2[3][(None, n_tile, None, expert)]
                sa2g = p2[5][(None, m_tile, None, 0)]
                sb2g = p2[7][(None, n_tile, None, expert)]
                for k_tile in cutlass.range(0, kc, 1, unroll=1):
                    ab_pipeline.producer_acquire(st)
                    bar = ab_pipeline.producer_get_barrier(st)
                    si = st.index
                    if is_g1:
                        cute.copy(
                            ta1, a1g[(None, k_tile)], p1[0][(None, si)], tma_bar_ptr=bar
                        )
                        cute.copy(
                            tb1, b1g[(None, k_tile)], p1[2][(None, si)], tma_bar_ptr=bar
                        )
                        cute.copy(
                            tsa1,
                            sa1g[(None, k_tile)],
                            p1[4][(None, si)],
                            tma_bar_ptr=bar,
                        )
                        cute.copy(
                            tsb1,
                            sb1g[(None, k_tile)],
                            p1[6][(None, si)],
                            tma_bar_ptr=bar,
                        )
                    else:
                        cute.copy(
                            ta2, a2g[(None, k_tile)], p2[0][(None, si)], tma_bar_ptr=bar
                        )
                        cute.copy(
                            tb2, b2g[(None, k_tile)], p2[2][(None, si)], tma_bar_ptr=bar
                        )
                        cute.copy(
                            tsa2,
                            sa2g[(None, k_tile)],
                            p2[4][(None, si)],
                            tma_bar_ptr=bar,
                        )
                        cute.copy(
                            tsb2,
                            sb2g[(None, k_tile)],
                            p2[6][(None, si)],
                            tma_bar_ptr=bar,
                        )
                    st.advance()
            ab_pipeline.producer_tail(st)

        # ---------------- MMA warp ----------------
        if warp_idx == self.mma_warp:
            sfa_tmem_ptr = cute.recast_ptr(acc_tmem_ptr + self.num_acc_cols, dtype=SF_T)
            tCtSFA = cute.make_tensor(
                sfa_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma,
                    self.mma_tiler,
                    32,
                    cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
                ),
            )
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_acc_cols + self.num_sfa_cols, dtype=SF_T
            )
            tCtSFB = cute.make_tensor(
                sfb_tmem_ptr,
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma,
                    self.mma_tiler,
                    32,
                    cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
                ),
            )
            copy_atom_s2t = cute.make_copy_atom(
                tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), SF_T
            )
            tCsSFA_c = cute.filter_zeros(sSFA)
            tCtSFA_c = cute.filter_zeros(tCtSFA)
            cp_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_c)
            thr_sfa = cp_sfa.get_slice(0)
            tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(
                cp_sfa, thr_sfa.partition_S(tCsSFA_c)
            )
            tCtSFA_s2t = thr_sfa.partition_D(tCtSFA_c)
            tCsSFB_c = cute.filter_zeros(sSFB)
            tCtSFB_c = cute.filter_zeros(tCtSFB)
            cp_sfb = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFB_c)
            thr_sfb = cp_sfb.get_slice(0)
            tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(
                cp_sfb, thr_sfb.partition_S(tCsSFB_c)
            )
            tCtSFB_s2t = thr_sfb.partition_D(tCtSFB_c)

            cs = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            ps = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            for tile in cutlass.range(bidx, total_tiles, nblk, unroll=1):
                kc = I32(self.k1)
                if tile >= T1:
                    kc = I32(self.k2)
                acc_pipeline.producer_acquire(ps)
                tCtAcc = tCtAcc_base[(None, None, None, ps.index)]
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in cutlass.range(0, kc, 1, unroll=1):  # noqa: B007
                    ab_pipeline.consumer_wait(cs)
                    s2t_coord = (None, None, None, None, cs.index)
                    cute.copy(cp_sfa, tCsSFA_s2t[s2t_coord], tCtSFA_s2t)
                    cute.copy(cp_sfb, tCsSFB_s2t[s2t_coord], tCtSFB_s2t)
                    tile_crd = (None, None, None, cs.index)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        [tCrA[tile_crd], tCtSFA],
                        [tCrB[tile_crd], tCtSFB],
                        tCtAcc,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    ab_pipeline.consumer_release(cs)
                    cs.advance()
                acc_pipeline.producer_commit(ps)
                ps.advance()
            acc_pipeline.producer_tail(ps)

        # ---------------- epilogue warps ----------------
        if warp_idx < self.mma_warp:
            copy_atom_t2r = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition.x128, tcgen05.Pack.NONE), F32
            )
            epi_acc_layout = tiled_mma.make_fragment_C(
                tiled_mma.partition_shape_C((self.tile_m, self.epi_n))
            ).layout
            tiled_copy_t2r = tcgen05.make_tmem_copy(
                copy_atom_t2r, cute.make_tensor(acc_tmem_ptr, epi_acc_layout)
            )
            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            cC = cute.make_identity_tensor((self.tile_m, self.epi_n))
            tTR_cC = thr_copy_t2r.partition_D(thr_mma.partition_C(cC))
            tTR_rAcc = cute.make_rmem_tensor(tTR_cC.shape, F32)
            acc = cute.make_tensor(tTR_rAcc.iterator, cute.make_layout(self.epi_n))
            cst = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            for tile in cutlass.range(bidx, total_tiles, nblk, unroll=1):
                m_tile = tile // nt1
                n_tile = tile - m_tile * nt1
                if tile >= T1:
                    t2 = tile - T1
                    m_tile = t2 // nt2
                    n_tile = t2 - m_tile * nt2
                valid_rows = tile_info[m_tile] >> 16
                acc_pipeline.consumer_wait(cst)
                t_src = thr_copy_t2r.partition_S(
                    cute.make_tensor(
                        acc_tmem_ptr + cst.index * self.acc_stride_cols, epi_acc_layout
                    )
                )
                cute.copy(tiled_copy_t2r, t_src, tTR_rAcc)
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(cst)
                cst.advance()
                if tile < T1:
                    if tidx < valid_rows:
                        self.epilogue_swiglu_quant(
                            acc, m_tile * self.tile_m + tidx, n_tile, a2_out, sfa2_out
                        )
                    # publish this warp's rows of (m_tile, n_tile) to the GEMM2 producers
                    cute.arch.fence_proxy("async.global")
                    cute.arch.sync_warp()
                    if tidx % 32 == 0:
                        cute.arch.fence_acq_rel_gpu()
                        cute.arch.atomic_add(
                            dep.iterator + m_tile, I32(1), sem="release", scope="gpu"
                        )
                else:
                    self.epilogue_store_bf16_staged(
                        acc, tidx, m_tile, n_tile, valid_rows, c2, sC
                    )

        cute.arch.barrier()
        if warp_idx == self.epi_warps[0]:
            tmem.relinquish_alloc_permit()
            tmem.free(acc_tmem_ptr)


# ----------------------------------------------------------------------------------------------
# The whole MoE forward
# ----------------------------------------------------------------------------------------------
class MoEForward:
    def __init__(
        self,
        H,
        I,
        E,
        EL,
        K,
        tn1=128,
        tn2=128,
        small=False,
        fused=False,
        fin_threads=128,
        mask=63,
        route_tpw=1,
        pa_rows=(32, 0),
        w_evict_first=False,
        a1_keep=False,
        w2_evict_first=False,
        nm=False,
        fin_tm_rounds=FIN_TM_ROUNDS,
        balance_g1=False,
    ):
        self.mask = mask
        self.fin_tm_rounds = fin_tm_rounds
        self.a1_keep = a1_keep
        self.H, self.I, self.E, self.EL, self.K = H, I, E, EL, K
        self.small = small
        self.fused = fused
        if fused:
            self.fgemm = FusedMoEGemm(H, I, EL)
        self.route_warps = 8
        self.route_tpw = route_tpw
        self.nj = (E + 31) // 32
        self.small_t = SMALL_T
        self.sp_threads = 512
        self.sp_ept = (EL + self.sp_threads - 1) // self.sp_threads
        self.qs_threads = min(256, max(32, ((H // 32 + 31) // 32) * 32))
        self.qs_tpc = max(1, self.qs_threads // (H // 128))
        self.fin_threads = fin_threads
        self.scan_threads = min(1024, max(32, ((EL + 31) // 32) * 32))
        assert EL <= 1024
        self.gemm1 = GroupedMxf4Gemm(
            2 * I,
            H,
            EL,
            swiglu=True,
            tile_n=tn1,
            pf_dist=PF_DIST[0],
            partial_a=pa_rows[0] > 0,
            pa_rows=max(8, pa_rows[0]),
            balance_g1=balance_g1,
        )
        self.gemm2 = GroupedMxf4Gemm(
            H,
            I,
            EL,
            swiglu=False,
            tile_n=tn2,
            pf_dist=PF_DIST[1],
            partial_a=pa_rows[1] > 0,
            pa_rows=max(8, pa_rows[1]),
        )
        self.gemm1.w_evict_first = w_evict_first
        self.gemm1.early_pf = G1_EARLY_PF
        self.gemm2.w_evict_first = w2_evict_first
        self.gather = (
            GATHER_A1
            and FUSED_SCAN
            and NEW_PROLOGUE
            and not small
            and not fused
            and pa_rows[0] > 0
            and self.gemm1.tile_k == 256
            and (H // 2) % 128 == 0
        )
        if self.gather:
            self.gemm1.enable_gather()
        self.gemm2.discard_a = a1_keep and not self.gather
        if (
            EPI8_G2
            and tn2 == 128
            and not self.gemm2.overlap
            and C2_L2_KEEP
            and not (USE_DEP_OVERLAP and USE_PDL and tn1 == 128 and tn2 == 128)
        ):
            self.gemm2.enable_epi8()
        self.dep_overlap = USE_DEP_OVERLAP and USE_PDL and tn1 == 128 and tn2 == 128
        if self.dep_overlap:
            self.gemm1.dep_mode = 1
            self.gemm2.dep_mode = 2
        self.nmajor = (
            nm
            and NMAJOR_FIN
            and USE_PDL
            and not small
            and not fused
            and not self.dep_overlap
            and H % 128 == 0
        )
        self.gemm2.nmajor = self.nmajor
        self.nm_fin = self.nmajor and NM_OVERLAP_FIN
        self.gemm2.nm_sig = self.nm_fin
        if self.nm_fin:
            self.gemm2.enable_signal()
        self.tm = (
            self.nm_fin and nm == 2 and self.gather and self.gemm2.epi8 and EL == E
        )
        if self.tm:
            self.gemm2.c2_tm = True
            self.gemm1.tok_div = K
        if self.nmajor:
            # W2 stays in the k-step-major blocked order every pipeline reads; only the GEMM2
            # tile order is N-block-major
            self.gemm2.b_nblock_major = False
            # each (expert, column block) W2 slab is read by that expert's m-tiles within one
            # pass, never again: stream it evict-first, keep A2 / C2 resident
            self.gemm2.w_evict_first = True
            self.gemm2.c2_evict_last = NM_C2_EVICT_LAST

    # ------------------------------------------------------------------ routing (warp per token)
    @cute.jit
    def route_token(
        self,
        t: I32,
        lane: I32,
        wslot: I32,
        logits: cute.Tensor,
        bias: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        s_vals: cute.Tensor,
        s_grp: cute.Tensor,
        n_group: I32,
        topk_group: I32,
        rsf: F32,
        rmode: I32,
        ids: cute.Tensor,
        wts: cute.Tensor,
    ):
        """One warp routes token t: ids[k] (global expert id), wts[k] (final weight), all lanes."""
        E, K = self.E, self.K
        NJ = self.nj
        neg_inf = F32(-float("inf"))
        if rmode == 0:
            sig = cute.make_rmem_tensor((NJ,), F32)
            sel = cute.make_rmem_tensor((NJ,), F32)
            ex = lane
            if cutlass.const_expr(E % 32 == 0):
                lgs = cute.make_rmem_tensor((NJ,), F32)
                bs = cute.make_rmem_tensor((NJ,), F32)
                for j in cutlass.range_constexpr(NJ):
                    lgs[j] = logits[(t, lane + 32 * j)]
                    bs[j] = bias[lane + 32 * j]
                for j in cutlass.range_constexpr(NJ):
                    s = F32(1.0) / (F32(1.0) + cute.math.exp(-lgs[j]))
                    sig[j] = s
                    sel[j] = s + bs[j]
            else:
                for j in cutlass.range_constexpr(NJ):
                    ex = lane + 32 * j
                    sig[j] = F32(0.0)
                    sel[j] = neg_inf
                    if ex < E:
                        lg = logits[(t, ex)]
                        s = F32(1.0) / (F32(1.0) + cute.math.exp(-lg))
                        sig[j] = s
                        sel[j] = s + bias[ex]
            if n_group > 1:
                gsz = E // n_group
                for j in cutlass.range_constexpr(NJ):
                    ex = lane + 32 * j
                    if ex < E:
                        s_vals[wslot * E + ex] = sel[j]
                cute.arch.sync_warp()
                for g in cutlass.range(lane, n_group, 32, unroll=1):
                    b1 = neg_inf
                    b2 = neg_inf
                    for i in cutlass.range(gsz, unroll=1):
                        v = s_vals[wslot * E + g * gsz + i]
                        if v > b1:
                            b2 = b1
                            b1 = v
                        else:
                            if v > b2:
                                b2 = v
                    s_grp[wslot * E + g] = b1 + b2
                cute.arch.sync_warp()
                for j in cutlass.range_constexpr(NJ):
                    ex = lane + 32 * j
                    if ex < E:
                        gg = ex // gsz
                        my = s_grp[wslot * E + gg]
                        rank = I32(0)
                        for h in cutlass.range(n_group, unroll=1):
                            o = s_grp[wslot * E + h]
                            if o > my:
                                rank = rank + 1
                            else:
                                if o == my:
                                    if h < gg:
                                        rank = rank + 1
                        if rank >= topk_group:
                            sel[j] = neg_inf
            ssum = F32(0.0)
            for k in cutlass.range_constexpr(K):
                bv = neg_inf
                bj = I32(0)
                for j in cutlass.range_constexpr(NJ):
                    if sel[j] > bv:
                        bv = sel[j]
                        bj = I32(j)
                bi = lane + 32 * bj
                # warp argmax (largest value, then lowest expert id) with two redux.sync ops
                mv = cute.arch.warp_redux_sync(bv, "fmax")
                cand = I32(0x7FFFFFFF)
                if bv == mv:
                    cand = bi
                bi = cute.arch.warp_redux_sync(cand, "min")
                wj = bi >> 5
                wl = bi & 31
                sv = F32(0.0)
                for j in cutlass.range_constexpr(NJ):
                    if wj == j:
                        sv = sig[j]
                        if lane == wl:
                            sel[j] = neg_inf
                sv = cute.arch.shuffle_sync(sv, wl)
                ids[k] = bi
                wts[k] = sv
                ssum = ssum + sv
            scale = rsf / (ssum + F32(1e-20))
            for k in cutlass.range_constexpr(K):
                wts[k] = wts[k] * scale
        else:
            for k in cutlass.range_constexpr(K):
                ids[k] = topk_ids[(t, k)]
                wts[k] = topk_w[(t, k)]

    @cute.kernel
    def route_kernel(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        counts: cute.Tensor,
        pair_eid: cute.Tensor,
        pair_rank: cute.Tensor,
        pair_w: cute.Tensor,
        local_off: I32,
        n_group: I32,
        topk_group: I32,
        rsf: F32,
        rmode: I32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        E, K, EL = self.E, self.K, self.EL
        NJ = self.nj  # noqa: F841
        WPB = self.route_warps
        lane = tidx % 32
        warp = tidx // 32
        t = bidx * WPB + warp
        Tn = pair_eid.shape[0]
        neg_inf = F32(-float("inf"))  # noqa: F841
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        smem = utils.SmemAllocator()
        s_vals = smem.allocate_tensor(F32, cute.make_layout(WPB * E), byte_alignment=16)
        s_grp = smem.allocate_tensor(F32, cute.make_layout(WPB * E), byte_alignment=16)

        if t < Tn:
            ids = cute.make_rmem_tensor((K,), I32)
            wts = cute.make_rmem_tensor((K,), F32)
            self.route_token(
                t,
                lane,
                warp,
                logits,
                bias,
                topk_ids,
                topk_w,
                s_vals,
                s_grp,
                n_group,
                topk_group,
                rsf,
                rmode,
                ids,
                wts,
            )
            myid = I32(0)
            myw = F32(0.0)
            for k in cutlass.range_constexpr(K):
                if lane == k:
                    myid = ids[k]
                    myw = wts[k]
            if lane < K:
                loc = myid - local_off
                if loc < 0:
                    loc = loc + I32(1 << 30)
                if loc < EL:
                    r = cute.arch.atomic_add(counts.iterator + loc, I32(1))
                    pair_eid[(t, lane)] = loc
                    pair_rank[(t, lane)] = r
                    pair_w[(t, lane)] = myw
                else:
                    pair_eid[(t, lane)] = I32(-1)
                    pair_rank[(t, lane)] = I32(0)
                    pair_w[(t, lane)] = F32(0.0)

    @cute.jit
    def quant_group32(self, hrow: cute.Tensor, g: I32, words: cute.Tensor):
        """MXFP4-quantise elements [32g, 32g+32) of a BF16 row: packed codes -> words[0:4], returns
        the UE8M0 scale byte (pinned rule)."""
        xb = cute.make_rmem_tensor((32,), BF16)
        cute.autovec_copy(cute.local_tile(hrow, (32,), (g,)), xb)
        return self.quant32_regs(xb, words)

    @cute.jit
    def quant32_regs(self, xb: cute.Tensor, words: cute.Tensor):
        """MXFP4-quantise 32 BF16 values held in registers (same rule as quant_group32)."""
        xf = cute.make_rmem_tensor((32,), F32)
        xf.store(xb.load().to(F32))
        amax = F32(0.0)
        for i in cutlass.range_constexpr(32):
            v = xf[i]
            amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
        e = mx_scale_exp(amax)
        inv = pow2_neg(e)
        for w in cutlass.range_constexpr(4):
            b = w * 8
            words[w] = U32(
                cvt_e2m1x8(
                    xf[b + 0] * inv,
                    xf[b + 1] * inv,
                    xf[b + 2] * inv,
                    xf[b + 3] * inv,
                    xf[b + 4] * inv,
                    xf[b + 5] * inv,
                    xf[b + 6] * inv,
                    xf[b + 7] * inv,
                )
            )
        return U8(e + 127)

    # ------------------------------------------------------------------ small-T fused prologue
    @cute.kernel
    def small_prologue_kernel(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        hidden: cute.Tensor,
        pair_row: cute.Tensor,
        pair_w: cute.Tensor,
        tile_info: cute.Tensor,
        ntiles: cute.Tensor,
        dep: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
        local_off: I32,
        n_group: I32,
        topk_group: I32,
        rsf: F32,
        rmode: I32,
    ):
        """One CTA does routing (smem expert counters), the per-expert scan and the MXFP4
        quantise + permute for all T (small) tokens."""
        tidx, _, _ = cute.arch.thread_idx()
        H, E, K, EL = self.H, self.E, self.K, self.EL
        NT = self.sp_threads
        RW = self.route_warps
        lane = tidx % 32
        warp = tidx // 32
        Tn = hidden.shape[0]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        smem = utils.SmemAllocator()
        s_vals = smem.allocate_tensor(F32, cute.make_layout(RW * E), byte_alignment=16)
        s_grp = smem.allocate_tensor(F32, cute.make_layout(RW * E), byte_alignment=16)
        s_cnt = smem.allocate_tensor(I32, cute.make_layout(EL), byte_alignment=16)
        s_base = smem.allocate_tensor(I32, cute.make_layout(EL), byte_alignment=16)
        s_eid = smem.allocate_tensor(
            I32, cute.make_layout(self.small_t * K), byte_alignment=16
        )
        s_rank = smem.allocate_tensor(
            I32, cute.make_layout(self.small_t * K), byte_alignment=16
        )
        s_tot = smem.allocate_tensor(I32, cute.make_layout(32), byte_alignment=16)

        for e in cutlass.range(tidx, EL, NT, unroll=1):
            s_cnt[e] = I32(0)
        cute.arch.barrier()

        # ---- routing: warps < RW, one token per warp at a time
        if warp < RW:
            for t in cutlass.range(warp, Tn, RW, unroll=1):
                ids = cute.make_rmem_tensor((K,), I32)
                wts = cute.make_rmem_tensor((K,), F32)
                self.route_token(
                    t,
                    lane,
                    warp,
                    logits,
                    bias,
                    topk_ids,
                    topk_w,
                    s_vals,
                    s_grp,
                    n_group,
                    topk_group,
                    rsf,
                    rmode,
                    ids,
                    wts,
                )
                myid = I32(0)
                myw = F32(0.0)
                for k in cutlass.range_constexpr(K):
                    if lane == k:
                        myid = ids[k]
                        myw = wts[k]
                if lane < K:
                    loc = myid - local_off
                    if loc < 0:
                        loc = loc + I32(1 << 30)
                    if loc < EL:
                        r = cute.arch.atomic_add(s_cnt.iterator + loc, I32(1))
                        s_eid[t * K + lane] = loc
                        s_rank[t * K + lane] = r
                        pair_w[(t, lane)] = myw
                    else:
                        s_eid[t * K + lane] = I32(-1)
                        s_rank[t * K + lane] = I32(0)
                        pair_w[(t, lane)] = F32(0.0)
        cute.arch.barrier()

        # ---- scan over experts: thread handles experts [EPT*tidx, EPT*tidx + EPT)
        EPT = self.sp_ept
        ntl = I32(0)
        for q in cutlass.range_constexpr(EPT):
            e = tidx * EPT + q
            if e < EL:
                ntl = ntl + ((s_cnt[e] + 127) >> 7)
        x = ntl
        for sh in cutlass.range_constexpr(5):
            off = 1 << sh
            y = cute.arch.shuffle_sync_up(x, off)
            if lane >= off:
                x = x + y
        if lane == 31:
            s_tot[warp] = x
        cute.arch.barrier()
        if warp == 0:
            v = I32(0)
            if lane < NT // 32:
                v = s_tot[lane]
            z = v
            for sh in cutlass.range_constexpr(5):
                off = 1 << sh
                y = cute.arch.shuffle_sync_up(z, off)
                if lane >= off:
                    z = z + y
            if lane < NT // 32:
                s_tot[lane] = z - v
        cute.arch.barrier()
        incl = x + s_tot[warp]
        tbase = incl - ntl
        for q in cutlass.range_constexpr(EPT):
            e = tidx * EPT + q
            if e < EL:
                c = s_cnt[e]
                nt = (c + 127) >> 7
                s_base[e] = tbase * 128
                for i in cutlass.range(nt, unroll=1):
                    vr = c - i * 128
                    if vr > 128:
                        vr = I32(128)
                    tile_info[tbase + i] = e | (vr << 16)
                tbase = tbase + nt
        if tidx == NT - 1:
            ntiles[0] = incl
        for i in cutlass.range(tidx, dep.shape[0], NT, unroll=1):
            dep[i] = I32(0)
        cute.arch.barrier()

        # ---- quantise + permute
        words_per_row = H // 8
        a1_u32 = cute.make_tensor(
            cute.recast_ptr(a1.iterator, dtype=U32),
            cute.make_layout((a1.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        sf_flat = cute.make_tensor(
            sfa1.iterator, cute.make_layout(sfa1.shape[0] * sfa1.shape[1])
        )
        num_k_atoms = H // 128
        for i in cutlass.range(tidx, Tn * K, NT, unroll=1):
            eid = s_eid[i]
            r = I32(-1)
            if eid >= 0:
                r = s_base[eid] + s_rank[i]
            pair_row[(i // K, i - (i // K) * K)] = r
        G = H // 32
        for item in cutlass.range(tidx, Tn * G, NT, unroll=1):
            t = item // G
            g = item - t * G
            words = cute.make_rmem_tensor((4,), U32)
            sfb = self.quant_group32(hidden[(t, None)], g, words)
            for k in cutlass.range_constexpr(K):
                eid = s_eid[t * K + k]
                if eid >= 0:
                    r = s_base[eid] + s_rank[t * K + k]
                    cute.autovec_copy(
                        words, cute.local_tile(a1_u32[(r, None)], (4,), (g,))
                    )
                    sf_flat[sf_atom_offset(r, g, num_k_atoms)] = sfb

    # ------------------------------------------------------------------ routing, CTA-aggregated
    @cute.kernel
    def route2_kernel(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        counts: cute.Tensor,
        pair_eid: cute.Tensor,
        pair_rank: cute.Tensor,
        pair_w: cute.Tensor,
        local_off: I32,
        n_group: I32,
        topk_group: I32,
        rsf: F32,
        rmode: I32,
    ):
        """8 warps x TPW tokens per CTA. Slots are taken per expert in shared memory first, then
        one global atomic per (CTA, expert) reserves the CTA's block of slots: hot experts see
        ~T/(8*TPW) global atomics instead of one per assignment."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        E, K, EL = self.E, self.K, self.EL
        WPB = self.route_warps
        TPW = self.route_tpw
        TPC = WPB * TPW
        NT = WPB * 32
        lane = tidx % 32
        warp = tidx // 32
        Tn = pair_eid.shape[0]
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        smem = utils.SmemAllocator()
        s_vals = smem.allocate_tensor(F32, cute.make_layout(WPB * E), byte_alignment=16)
        s_grp = smem.allocate_tensor(F32, cute.make_layout(WPB * E), byte_alignment=16)
        s_cnt = smem.allocate_tensor(I32, cute.make_layout(EL), byte_alignment=16)
        s_loc = smem.allocate_tensor(I32, cute.make_layout(TPC * K), byte_alignment=16)
        s_rl = smem.allocate_tensor(I32, cute.make_layout(TPC * K), byte_alignment=16)
        for e in cutlass.range(tidx, EL, NT, unroll=1):
            s_cnt[e] = I32(0)
        cute.arch.barrier()

        for j in cutlass.range(TPW, unroll=1):
            tl = j * WPB + warp
            t = bidx * TPC + tl
            if t < Tn:
                ids = cute.make_rmem_tensor((K,), I32)
                wts = cute.make_rmem_tensor((K,), F32)
                self.route_token(
                    t,
                    lane,
                    warp,
                    logits,
                    bias,
                    topk_ids,
                    topk_w,
                    s_vals,
                    s_grp,
                    n_group,
                    topk_group,
                    rsf,
                    rmode,
                    ids,
                    wts,
                )
                myid = I32(0)
                myw = F32(0.0)
                for k in cutlass.range_constexpr(K):
                    if lane == k:
                        myid = ids[k]
                        myw = wts[k]
                if lane < K:
                    loc = myid - local_off
                    if loc < 0:
                        loc = loc + I32(1 << 30)
                    if loc < EL:
                        s_rl[tl * K + lane] = cute.arch.atomic_add(
                            s_cnt.iterator + loc, I32(1)
                        )
                        s_loc[tl * K + lane] = loc
                        pair_w[(t, lane)] = myw
                    else:
                        s_loc[tl * K + lane] = I32(-1)
                        s_rl[tl * K + lane] = I32(0)
                        pair_w[(t, lane)] = F32(0.0)
        cute.arch.barrier()
        for e in cutlass.range(tidx, EL, NT, unroll=1):
            c = s_cnt[e]
            if c > 0:
                s_cnt[e] = cute.arch.atomic_add(counts.iterator + e, c)
        cute.arch.barrier()
        for i in cutlass.range(tidx, TPC * K, NT, unroll=1):
            tl = i // K
            k = i - tl * K
            t = bidx * TPC + tl
            if t < Tn:
                loc = s_loc[i]
                r = I32(0)
                if loc >= 0:
                    r = s_cnt[loc] + s_rl[i]
                pair_eid[(t, k)] = loc
                pair_rank[(t, k)] = r

    # ------------------------------------------------------------------ quantise + permute (quads)
    @cute.kernel
    def qs2_kernel(
        self,
        hidden: cute.Tensor,
        pair_eid: cute.Tensor,
        pair_rank: cute.Tensor,
        pair_row: cute.Tensor,
        ebase: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
    ):
        """QS_TPC tokens per CTA; a thread item = 4 consecutive 32-element groups of one token
        (256 B of BF16 in, 64 B of packed E2M1 + one 32-bit word of 4 UE8M0 scales out per
        destination row)."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        H, K = self.H, self.K
        NT = self.qs_threads
        Q = H // 128
        TPC = max(1, self.qs_threads // Q)
        Tn = hidden.shape[0]
        t0 = bidx * TPC
        words_per_row = H // 8
        a1_u32 = cute.make_tensor(
            cute.recast_ptr(a1.iterator, dtype=U32),
            cute.make_layout((a1.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        sf_u32 = cute.make_tensor(
            cute.recast_ptr(sfa1.iterator, dtype=U32),
            cute.make_layout((sfa1.shape[0] * sfa1.shape[1]) // 4),
        )
        num_k_atoms = H // 128
        smem = utils.SmemAllocator()
        s_rows = smem.allocate_tensor(I32, cute.make_layout(TPC * K), byte_alignment=16)
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        for i in cutlass.range(tidx, TPC * K, NT, unroll=1):
            tl = i // K
            k = i - tl * K
            t = t0 + tl
            r = I32(-1)
            if t < Tn:
                eid = pair_eid[(t, k)]
                if eid >= 0:
                    r = ebase[eid] + pair_rank[(t, k)]
                pair_row[(t, k)] = r
            s_rows[i] = r
        cute.arch.barrier()
        n_tok = Tn - t0
        if n_tok > TPC:
            n_tok = I32(TPC)
        for it in cutlass.range(tidx, n_tok * Q, NT, unroll=1):
            tl = it // Q
            q = it - tl * Q
            hrow = hidden[(t0 + tl, None)]
            xb = cute.make_rmem_tensor((128,), BF16)
            cute.autovec_copy(cute.local_tile(hrow, (128,), (q,)), xb)
            words = cute.make_rmem_tensor((16,), U32)
            sfw = U32(0)
            for gq in cutlass.range_constexpr(4):
                wq = cute.make_rmem_tensor((4,), U32)
                xg = cute.make_rmem_tensor((32,), BF16)
                xg.store(cute.local_tile(xb, (32,), (gq,)).load())
                sfb = self.quant32_regs(xg, wq)
                for w in cutlass.range_constexpr(4):
                    words[gq * 4 + w] = wq[w]
                sfw = sfw | (U32(sfb) << (8 * gq))
            for k in cutlass.range_constexpr(K):
                r = s_rows[tl * K + k]
                if r >= 0:
                    for v in cutlass.range_constexpr(4):
                        cute.autovec_copy(
                            cute.local_tile(words, (4,), (v,)),
                            cute.local_tile(a1_u32[(r, None)], (4,), (q * 4 + v,)),
                        )
                    sf_u32[sf_atom_offset(r, q * 4, num_k_atoms) // 4] = sfw

    # ------------------------------------------------------------------ quantise + permute
    @cute.kernel
    def quant_scatter_kernel(
        self,
        hidden: cute.Tensor,
        pair_eid: cute.Tensor,
        pair_rank: cute.Tensor,
        pair_row: cute.Tensor,
        ebase: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        t, _, _ = cute.arch.block_idx()
        H, K = self.H, self.K
        NT = self.qs_threads
        words_per_row = H // 8
        a1_u32 = cute.make_tensor(
            cute.recast_ptr(a1.iterator, dtype=U32),
            cute.make_layout((a1.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        num_k_atoms = H // 128
        G = H // 32
        lane = tidx % 32
        hrow = hidden[(t, None)]
        # hidden_states is a call input (complete before the routing kernel passed its own grid
        # wait), so the single-pass case loads its 32 values before this grid's dependency wait
        xb0 = cute.make_rmem_tensor((32,), BF16)
        if cutlass.const_expr(NT >= G):
            gpre = tidx
            if gpre > G - 1:
                gpre = G - 1
            cute.autovec_copy(cute.local_tile(hrow, (32,), (gpre,)), xb0)
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        rows = cute.make_rmem_tensor((K,), I32)
        for k in cutlass.range_constexpr(K):
            eid = pair_eid[(t, k)]
            r = I32(-1)
            if eid >= 0:
                r = ebase[eid] + pair_rank[(t, k)]
            rows[k] = r
            if tidx == k:
                pair_row[(t, k)] = r
        sf_i32 = cute.make_tensor(
            cute.recast_ptr(sfa1.iterator, dtype=I32),
            cute.make_layout((sfa1.shape[0] * sfa1.shape[1]) // 4),
        )
        # warp-uniform trip count: lanes 4j..4j+3 hold groups 4q..4q+3 (G % 4 == 0), so the
        # quad's four UE8M0 bytes are gathered with two shuffles and stored as one 32-bit word
        for g0 in cutlass.range(tidx - lane, G, NT, unroll=1):
            g = g0 + lane
            gq = g
            if gq > G - 1:
                gq = G - 1
            words = cute.make_rmem_tensor((4,), U32)
            sfb = U8(0)
            if cutlass.const_expr(NT >= G):
                sfb = self.quant32_regs(xb0, words)
            else:
                sfb = self.quant_group32(hrow, gq, words)
            sb = I32(sfb)
            w2 = sb | (cute.arch.shuffle_sync_down(sb, 1) << 8)
            w4 = w2 | (cute.arch.shuffle_sync_down(w2, 2) << 16)
            if g < G:
                for k in cutlass.range_constexpr(K):
                    r = rows[k]
                    if r >= 0:
                        if cutlass.const_expr(self.a1_keep):
                            st_global_v4_evict_last(
                                a1_u32.iterator
                                + (cutlass.Int64(r) * words_per_row + g * 4),
                                words[0],
                                words[1],
                                words[2],
                                words[3],
                            )
                        else:
                            cute.autovec_copy(
                                words, cute.local_tile(a1_u32[(r, None)], (4,), (g,))
                            )
                        if lane % 4 == 0:
                            sf_i32[sf_atom_offset(r, g, num_k_atoms) // 4] = w4

    @cute.kernel
    def qscan_kernel(
        self,
        hidden: cute.Tensor,
        pair_eid: cute.Tensor,
        pair_rank: cute.Tensor,
        pair_row: cute.Tensor,
        counts: cute.Tensor,
        ecnt: cute.Tensor,
        ebase: cute.Tensor,
        ntiles: cute.Tensor,
        tile_expert: cute.Tensor,
        dep: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
        xq: cute.Tensor,
        row_tok: cute.Tensor,
    ):
        """Quantise QSCAN_TPC tokens per CTA while folding in one expert prefix scan. CTA 0
        publishes the tile map; the finalize kernel resets the counters after all CTAs read them."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        H, K, EL = self.H, self.K, self.EL
        NT = self.qs_threads
        TPC = QSCAN_TPC
        Tn = hidden.shape[0]
        t0 = bidx * TPC
        PER = (EL + NT - 1) // NT
        words_per_row = H // 8
        a1_u32 = cute.make_tensor(
            cute.recast_ptr(a1.iterator, dtype=U32),
            cute.make_layout((a1.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        num_k_atoms = H // 128
        G = H // 32
        lane = tidx % 32
        warp = tidx // 32
        nw = (NT + 31) // 32
        smem = utils.SmemAllocator()
        s_base = smem.allocate_tensor(I32, cute.make_layout(EL), byte_alignment=16)
        s_tot = smem.allocate_tensor(I32, cute.make_layout(32), byte_alignment=16)
        s_rows = smem.allocate_tensor(I32, cute.make_layout(TPC * K), byte_alignment=16)
        # hidden_states is a call input: load and quantise both tokens before waiting for routing.
        sf_pre = cute.make_tensor(
            cute.recast_ptr(sfa1.iterator, dtype=I32),
            cute.make_layout((sfa1.shape[0] * sfa1.shape[1]) // 4),
        )
        xq_pre = cute.make_tensor(
            cute.recast_ptr(xq.iterator, dtype=U32),
            cute.make_layout((xq.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        words_pre = [cute.make_rmem_tensor((4,), U32) for _ in range(TPC)]
        w4_pre = [I32(0) for _ in range(TPC)]
        for j in cutlass.range_constexpr(TPC):
            item = tidx + j * NT
            itemc = item
            if itemc > TPC * G - 1:
                itemc = TPC * G - 1
            tl = itemc // G
            g = itemc - tl * G
            t = t0 + tl
            if t > Tn - 1:
                t = Tn - 1
            xb = cute.make_rmem_tensor((32,), BF16)
            cute.autovec_copy(cute.local_tile(hidden[(t, None)], (32,), (g,)), xb)
            sfb = self.quant32_regs(xb, words_pre[j])
            sb = I32(sfb)
            w2 = sb | (cute.arch.shuffle_sync_down(sb, 1) << 8)
            w4_pre[j] = w2 | (cute.arch.shuffle_sync_down(w2, 2) << 16)
            if cutlass.const_expr(self.gather and QS_PRE_WRITE):
                # the token-major rows / scales do not depend on routing: store them before the
                # dependency wait (the previous call finished before routing released this grid)
                if item < TPC * G:
                    if t0 + tl < Tn:
                        st_global_v4_evict_last(
                            xq_pre.iterator
                            + (cutlass.Int64(t) * words_per_row + g * 4),
                            words_pre[j][0],
                            words_pre[j][1],
                            words_pre[j][2],
                            words_pre[j][3],
                        )
                        if cutlass.const_expr(self.gemm1.gather_sfa):
                            if lane % 4 == 0:
                                sf_pre[t * (G // 4) + g // 4] = w4_pre[j]
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        # ---- exclusive prefix (in 128-row tiles) of the per-expert segments
        e0 = tidx * PER
        loc = I32(0)
        for i in cutlass.range_constexpr(PER):
            if e0 + i < EL:
                loc = loc + ((counts[e0 + i] + 127) >> 7)
        x = loc
        for sh in cutlass.range_constexpr(5):
            off = 1 << sh
            y = cute.arch.shuffle_sync_up(x, off)
            if lane >= off:
                x = x + y
        if lane == 31:
            s_tot[warp] = x
        cute.arch.barrier()
        if warp == 0:
            v = I32(0)
            if lane < nw:
                v = s_tot[lane]
            z = v
            for sh in cutlass.range_constexpr(5):
                off = 1 << sh
                y = cute.arch.shuffle_sync_up(z, off)
                if lane >= off:
                    z = z + y
            if lane < nw:
                s_tot[lane] = z - v
        cute.arch.barrier()
        run = x - loc + s_tot[warp]
        for i in cutlass.range_constexpr(PER):
            e = e0 + i
            if e < EL:
                c = counts[e]
                ntl = (c + 127) >> 7
                s_base[e] = run * 128
                if bidx == 0:
                    ebase[e] = run * 128
                    ecnt[e] = c
                    for j in cutlass.range(ntl, unroll=1):
                        vr = c - j * 128
                        if vr > 128:
                            vr = I32(128)
                        tile_expert[run + j] = e | (vr << 16)
                    if e == EL - 1:
                        ntiles[0] = run + ntl
                run = run + ntl
        if bidx == 0:
            for i in cutlass.range(tidx, dep.shape[0], NT, unroll=1):
                dep[i] = I32(0)
        cute.arch.barrier()
        if tidx < TPC * K:
            tl = tidx // K
            k = tidx - tl * K
            t = t0 + tl
            r = I32(-1)
            if t < Tn:
                eid = pair_eid[(t, k)]
                rk = pair_rank[(t, k)]
                if eid >= 0:
                    r = s_base[eid] + rk
                pair_row[(t, k)] = r
                if cutlass.const_expr(self.gather):
                    if r >= 0:
                        if cutlass.const_expr(self.tm):
                            row_tok[r] = t * K + k
                        else:
                            row_tok[r] = t
            s_rows[tidx] = r
        cute.arch.barrier()
        sf_i32 = cute.make_tensor(
            cute.recast_ptr(sfa1.iterator, dtype=I32),
            cute.make_layout((sfa1.shape[0] * sfa1.shape[1]) // 4),
        )
        xq_u32 = cute.make_tensor(
            cute.recast_ptr(xq.iterator, dtype=U32),
            cute.make_layout((xq.shape[0], words_per_row), stride=(words_per_row, 1)),
        )
        for j in cutlass.range_constexpr(TPC):
            item = tidx + j * NT
            if item < TPC * G:
                tl = item // G
                g = item - tl * G
                t = t0 + tl
                words = words_pre[j]
                w4 = w4_pre[j]
                if t < Tn:
                    if cutlass.const_expr(self.gather and not QS_PRE_WRITE):
                        # one token-major copy; GEMM1 gathers its rows by token id
                        st_global_v4_evict_last(
                            xq_u32.iterator
                            + (cutlass.Int64(t) * words_per_row + g * 4),
                            words[0],
                            words[1],
                            words[2],
                            words[3],
                        )
                    if cutlass.const_expr(
                        self.gather and self.gemm1.gather_sfa and not QS_PRE_WRITE
                    ):
                        # token-major scales (sfa1 used as a flat [T, H/32] buffer); GEMM1's
                        # gather warps copy them into the SF atom layout per row
                        if lane % 4 == 0:
                            sf_i32[t * (G // 4) + g // 4] = w4
                    for k in cutlass.range_constexpr(K):
                        r = s_rows[tl * K + k]
                        if r >= 0:
                            if cutlass.const_expr(not self.gather):
                                if cutlass.const_expr(self.a1_keep):
                                    st_global_v4_evict_last(
                                        a1_u32.iterator
                                        + (cutlass.Int64(r) * words_per_row + g * 4),
                                        words[0],
                                        words[1],
                                        words[2],
                                        words[3],
                                    )
                                else:
                                    cute.autovec_copy(
                                        words,
                                        cute.local_tile(a1_u32[(r, None)], (4,), (g,)),
                                    )
                            if cutlass.const_expr(
                                not (self.gather and self.gemm1.gather_sfa)
                            ):
                                if lane % 4 == 0:
                                    sf_i32[sf_atom_offset(r, g, num_k_atoms) // 4] = w4

    # ------------------------------------------------------------------ weighted combine
    @cute.kernel
    def finalize_kernel(
        self,
        c2: cute.Tensor,
        pair_row: cute.Tensor,
        pair_w: cute.Tensor,
        out: cute.Tensor,
        fin_split: I32,
        counts: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        t, hb, _ = cute.arch.block_idx()
        H, K = self.H, self.K
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(FUSED_SCAN and not self.small):
            # every quant-scatter CTA of this call has read the per-expert counters
            if t == 0:
                if hb == 0:
                    for e in cutlass.range(tidx, self.EL, self.fin_threads, unroll=1):
                        counts[e] = I32(0)
        rows = cute.make_rmem_tensor((K,), I32)
        wts = cute.make_rmem_tensor((K,), F32)
        for k in cutlass.range_constexpr(K):
            rows[k] = pair_row[(t, k)]
            wts[k] = pair_w[(t, k)]
        orow = out[(t, None)]
        for c in cutlass.range(
            hb * self.fin_threads + tidx, H // 8, self.fin_threads * fin_split, unroll=4
        ):
            accv = cute.make_rmem_tensor((8,), F32)
            accv.fill(0.0)
            vbs = [cute.make_rmem_tensor((8,), BF16) for _ in range(K)]
            for k in cutlass.range_constexpr(K):
                vbs[k].fill(0.0)
                if rows[k] >= 0:
                    cute.autovec_copy(
                        cute.local_tile(c2[(rows[k], None)], (8,), (c,)), vbs[k]
                    )
            for k in cutlass.range_constexpr(K):
                accv.store(accv.load() + vbs[k].load().to(F32) * wts[k])
            ob = cute.make_rmem_tensor((8,), BF16)
            ob.store(accv.load().to(BF16))
            cute.autovec_copy(ob, cute.local_tile(orow, (8,), (c,)))
            if cutlass.const_expr(C2_L2_KEEP and H % 256 == 0):
                # lanes holding chunks c..c+7 (one 128 B line of each row) are this lane and the
                # next 7 of the same warp (H % 256 == 0: equal trip counts); once all consumed
                # their loads, the line is dead and is dropped from L2 without a writeback
                cute.arch.sync_warp()
                if c % 8 == 0:
                    for k in cutlass.range_constexpr(K):
                        if rows[k] >= 0:
                            discard_l2_line(
                                c2.iterator + (cutlass.Int64(rows[k]) * H + c * 8)
                            )

    # ------------------------------------------------------------------ overlapped combine
    @cute.kernel
    def finalize_tm_kernel(
        self,
        c2: cute.Tensor,
        pair_w: cute.Tensor,
        out: cute.Tensor,
        counts: cute.Tensor,
        dep: cute.Tensor,
        ntiles: cute.Tensor,
    ):
        """Persistent combine over token-major C2 (row t*K+k), launched (PDL) while GEMM2 runs.
        Items = (128-column block, chunk of tokens), block-major like GEMM2's tile order; an item
        starts once every m-tile of its column block is stored. Each output element is the fp32
        sum over k (fixed order) of w[t, k] * C2[t*K+k], rounded to BF16; consumed C2 lines are
        discarded from L2. Row addresses need no lookup, so all loads of an item issue at once."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        H, K = self.H, self.K
        FT = FIN_TM_THREADS
        R = self.fin_tm_rounds
        TPP = FT // 16  # tokens per pass: 16 threads x 8 columns per token
        TCH = TPP * R  # tokens per item
        NB = H // 128
        Tn = out.shape[0]
        nch = (Tn + TCH - 1) // TCH
        n_items = nch * NB
        sub = tidx // 16
        ch = tidx % 16
        cute.arch.griddepcontrol_launch_dependents()
        if tidx == 0:
            while ld_relaxed_gpu_i32(dep.iterator) == 0:
                nanosleep_ns(500)
            ld_acquire_gpu_i32(dep.iterator)
        cute.arch.barrier()
        base_target = ntiles[0]
        if bidx == 0:
            for e in cutlass.range(tidx, self.EL, FT, unroll=1):
                counts[e] = I32(0)
        cur = I32(-1)
        for item in cutlass.range(bidx, n_items, nblk, unroll=1):
            nb = item // nch
            c = item - nb * nch
            wts = cute.make_rmem_tensor((R * K,), F32)
            for r in cutlass.range_constexpr(R):
                t = c * TCH + r * TPP + sub
                tc = t
                if tc > Tn - 1:
                    tc = Tn - 1
                for k in cutlass.range_constexpr(K):
                    wts[r * K + k] = pair_w[(tc, k)]
            group = fin_group_slot(nb, NB)
            target = base_target * fin_group_width(group, NB)
            if group != cur:
                if tidx == 0:
                    while (
                        ld_relaxed_gpu_i32(
                            dep.iterator + (FIN_CNT0 + FIN_CNT_STRIDE * group)
                        )
                        < target
                    ):
                        nanosleep_ns(200)
                    ld_acquire_gpu_i32(
                        dep.iterator + (FIN_CNT0 + FIN_CNT_STRIDE * group)
                    )
                cute.arch.barrier()
                cur = group
            col = nb * 128 + ch * 8
            vals = cute.make_rmem_tensor((R * K * 4,), I32)
            for r in cutlass.range_constexpr(R):
                t = c * TCH + r * TPP + sub
                tc = t
                if tc > Tn - 1:
                    tc = Tn - 1
                for k in cutlass.range_constexpr(K):
                    i = r * K + k
                    v0, v1, v2, v3 = ld_global_cg_v4(
                        c2.iterator + (cutlass.Int64(tc * K + k) * H + col)
                    )
                    vals[4 * i + 0] = v0
                    vals[4 * i + 1] = v1
                    vals[4 * i + 2] = v2
                    vals[4 * i + 3] = v3
            for r in cutlass.range_constexpr(R):
                t = c * TCH + r * TPP + sub
                accv = cute.make_rmem_tensor((8,), F32)
                accv.fill(0.0)
                for k in cutlass.range_constexpr(K):
                    i = r * K + k
                    w = wts[i]
                    for j in cutlass.range_constexpr(4):
                        u = vals[4 * i + j]
                        accv[2 * j] = accv[2 * j] + i32_as_f32(u << 16) * w
                        accv[2 * j + 1] = (
                            accv[2 * j + 1] + i32_as_f32(u & I32(-65536)) * w
                        )
                if t < Tn:
                    ob = cute.make_rmem_tensor((8,), BF16)
                    ob.store(accv.load().to(BF16))
                    cute.autovec_copy(
                        ob, cute.local_tile(out[(t, None)], (8,), (nb * 16 + ch,))
                    )
            cute.arch.sync_warp()
            if ch % 8 == 0:
                for r in cutlass.range_constexpr(R):
                    t = c * TCH + r * TPP + sub
                    if t < Tn:
                        for k in cutlass.range_constexpr(K):
                            discard_l2_line(
                                c2.iterator + (cutlass.Int64(t * K + k) * H + col)
                            )
        cute.arch.griddepcontrol_wait()  # keep completion order transitive (GEMM2 done)

    @cute.kernel
    def finalize_nm_kernel(
        self,
        c2: cute.Tensor,
        pair_row: cute.Tensor,
        pair_w: cute.Tensor,
        out: cute.Tensor,
        counts: cute.Tensor,
        dep: cute.Tensor,
        ntiles: cute.Tensor,
    ):
        """Persistent combine, launched (PDL) while GEMM2 runs. Items = (128-column block,
        chunk of tokens), block-major like GEMM2's tile order; an item starts once every m-tile
        of its column block is stored (dep[FIN_CNT0 + block] == arrivals * m-tiles). Each
        output element is the fp32 sum over k (fixed order) of w[t, k] * C2[row(t, k)], rounded
        to BF16; consumed C2 lines are discarded from L2."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        H, K = self.H, self.K
        FT = FIN_NM_THREADS
        R = FIN_NM_ROUNDS
        TPP = FT // 16  # tokens per pass: 16 threads x 8 columns per token
        TCH = TPP * R  # tokens per item
        NB = H // 128
        Tn = out.shape[0]
        nch = (Tn + TCH - 1) // TCH
        n_items = nch * NB
        sub = tidx // 16
        ch = tidx % 16
        cute.arch.griddepcontrol_launch_dependents()
        # GEMM2 passed its grid-dependency wait: routing / scan outputs of this call are final
        if tidx == 0:
            while ld_relaxed_gpu_i32(dep.iterator) == 0:
                nanosleep_ns(500)
            ld_acquire_gpu_i32(dep.iterator)
        cute.arch.barrier()
        base_target = ntiles[0]
        if bidx == 0:
            # every quant-scatter CTA of this call has read the per-expert counters
            for e in cutlass.range(tidx, self.EL, FT, unroll=1):
                counts[e] = I32(0)
        cur = I32(-1)
        for item in cutlass.range(bidx, n_items, nblk, unroll=1):
            nb = item // nch
            c = item - nb * nch
            rows = cute.make_rmem_tensor((R * K,), I32)
            wts = cute.make_rmem_tensor((R * K,), F32)
            for r in cutlass.range_constexpr(R):
                t = c * TCH + r * TPP + sub
                for k in cutlass.range_constexpr(K):
                    rw = I32(-1)
                    w = F32(0.0)
                    if t < Tn:
                        rw = pair_row[(t, k)]
                        w = pair_w[(t, k)]
                    rows[r * K + k] = rw
                    wts[r * K + k] = w
            group = fin_group_slot(nb, NB)
            target = base_target * fin_group_width(group, NB)
            if group != cur:
                if tidx == 0:
                    while (
                        ld_relaxed_gpu_i32(
                            dep.iterator + (FIN_CNT0 + FIN_CNT_STRIDE * group)
                        )
                        < target
                    ):
                        nanosleep_ns(200)
                    ld_acquire_gpu_i32(
                        dep.iterator + (FIN_CNT0 + FIN_CNT_STRIDE * group)
                    )
                cute.arch.barrier()
                cur = group
            col = nb * 128 + ch * 8
            vals = cute.make_rmem_tensor((R * K * 4,), I32)
            for i in cutlass.range_constexpr(R * K):
                v0 = I32(0)
                v1 = I32(0)
                v2 = I32(0)
                v3 = I32(0)
                if rows[i] >= 0:
                    v0, v1, v2, v3 = ld_global_cg_v4(
                        c2.iterator + (cutlass.Int64(rows[i]) * H + col)
                    )
                vals[4 * i + 0] = v0
                vals[4 * i + 1] = v1
                vals[4 * i + 2] = v2
                vals[4 * i + 3] = v3
            for r in cutlass.range_constexpr(R):
                t = c * TCH + r * TPP + sub
                accv = cute.make_rmem_tensor((8,), F32)
                accv.fill(0.0)
                for k in cutlass.range_constexpr(K):
                    i = r * K + k
                    w = wts[i]
                    for j in cutlass.range_constexpr(4):
                        u = vals[4 * i + j]
                        accv[2 * j] = accv[2 * j] + i32_as_f32(u << 16) * w
                        accv[2 * j + 1] = (
                            accv[2 * j + 1] + i32_as_f32(u & I32(-65536)) * w
                        )
                if t < Tn:
                    ob = cute.make_rmem_tensor((8,), BF16)
                    ob.store(accv.load().to(BF16))
                    cute.autovec_copy(
                        ob, cute.local_tile(out[(t, None)], (8,), (nb * 16 + ch,))
                    )
            # the 8 lanes holding chunks ch..ch+7 (one 128 B line of each row) have consumed
            # their loads: drop the dead lines from L2 without a write-back
            cute.arch.sync_warp()
            if ch % 8 == 0:
                for i in cutlass.range_constexpr(R * K):
                    if rows[i] >= 0:
                        discard_l2_line(
                            c2.iterator + (cutlass.Int64(rows[i]) * H + col)
                        )
        cute.arch.griddepcontrol_wait()  # keep completion order transitive (GEMM2 done)

    # ------------------------------------------------------------------ per-expert offsets
    @cute.kernel
    def scan_kernel(
        self,
        counts: cute.Tensor,
        ecnt: cute.Tensor,
        ebase: cute.Tensor,
        ntiles: cute.Tensor,
        tile_expert: cute.Tensor,
        dep: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        EL = self.EL
        nw = self.scan_threads // 32
        smem = utils.SmemAllocator()
        s_tot = smem.allocate_tensor(I32, cute.make_layout(32), byte_alignment=16)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        c = I32(0)
        if tidx < EL:
            c = counts[tidx]
        nt = (c + 127) >> 7
        x = nt
        for sh in cutlass.range_constexpr(5):
            off = 1 << sh
            y = cute.arch.shuffle_sync_up(x, off)
            if lane >= off:
                x = x + y
        if lane == 31:
            s_tot[warp] = x
        cute.arch.barrier()
        if warp == 0:
            v = I32(0)
            if lane < nw:
                v = s_tot[lane]
            z = v
            for sh in cutlass.range_constexpr(5):
                off = 1 << sh
                y = cute.arch.shuffle_sync_up(z, off)
                if lane >= off:
                    z = z + y
            if lane < nw:
                s_tot[lane] = z - v
        cute.arch.barrier()
        incl = x + s_tot[warp]
        excl = incl - nt
        if tidx < EL:
            ebase[tidx] = excl * 128
            ecnt[tidx] = c
            counts[tidx] = I32(0)
            for i in cutlass.range(nt, unroll=1):
                vr = c - i * 128
                if vr > 128:
                    vr = I32(128)
                tile_expert[excl + i] = tidx | (vr << 16)
        if tidx == EL - 1:
            ntiles[0] = incl
        for i in cutlass.range(tidx, dep.shape[0], self.scan_threads, unroll=1):
            dep[i] = I32(0)

    # ------------------------------------------------------------------ host
    def large_prologue(
        self,
        logits,
        bias,
        topk_ids,
        topk_w,
        hidden,
        counts,
        ecnt,
        ebase,
        ntiles,
        tile_expert,
        dep,
        pair_eid,
        pair_rank,
        pair_row,
        pair_w,
        a1,
        sfa1,
        local_off,
        n_group,
        topk_group,
        rsf,
        rmode,
        Tn,
        stream,
        xq=None,
        row_tok=None,
    ):
        smem_route = 2 * self.route_warps * self.E * 4 + 64
        if cutlass.const_expr(NEW_PROLOGUE):
            tpc = self.route_warps * self.route_tpw
            smem_r2 = (
                2 * self.route_warps * self.E * 4
                + self.EL * 4
                + 2 * tpc * self.K * 4
                + 4 * 64
            )
            if cutlass.const_expr(self.mask & 1):
                self.route2_kernel(
                    logits,
                    bias,
                    topk_ids,
                    topk_w,
                    counts,
                    pair_eid,
                    pair_rank,
                    pair_w,
                    local_off,
                    n_group,
                    topk_group,
                    rsf,
                    rmode,
                ).launch(
                    grid=((Tn + tpc - 1) // tpc, 1, 1),
                    block=(self.route_warps * 32, 1, 1),
                    smem=smem_r2,
                    stream=stream,
                    use_pdl=USE_PDL,
                )
            if cutlass.const_expr((self.mask & 16) and not FUSED_SCAN):
                self.scan_kernel(counts, ecnt, ebase, ntiles, tile_expert, dep).launch(
                    grid=(1, 1, 1),
                    block=(self.scan_threads, 1, 1),
                    smem=256,
                    stream=stream,
                    use_pdl=USE_PDL,
                )
            if cutlass.const_expr((self.mask & 32) and FUSED_SCAN):
                self.qscan_kernel(
                    hidden,
                    pair_eid,
                    pair_rank,
                    pair_row,
                    counts,
                    ecnt,
                    ebase,
                    ntiles,
                    tile_expert,
                    dep,
                    a1,
                    sfa1,
                    xq,
                    row_tok,
                ).launch(
                    grid=((Tn + QSCAN_TPC - 1) // QSCAN_TPC, 1, 1),
                    block=(self.qs_threads, 1, 1),
                    smem=(self.EL + 32 + QSCAN_TPC * self.K) * 4 + 64,
                    stream=stream,
                    use_pdl=USE_PDL,
                )
            if cutlass.const_expr((self.mask & 32) and QS2 and not FUSED_SCAN):
                self.qs2_kernel(
                    hidden, pair_eid, pair_rank, pair_row, ebase, a1, sfa1
                ).launch(
                    grid=((Tn + self.qs_tpc - 1) // self.qs_tpc, 1, 1),
                    block=(self.qs_threads, 1, 1),
                    smem=self.qs_tpc * self.K * 4 + 64,
                    stream=stream,
                    use_pdl=USE_PDL,
                )
            if cutlass.const_expr((self.mask & 32) and not QS2 and not FUSED_SCAN):
                self.quant_scatter_kernel(
                    hidden, pair_eid, pair_rank, pair_row, ebase, a1, sfa1
                ).launch(
                    grid=(Tn, 1, 1),
                    block=(self.qs_threads, 1, 1),
                    stream=stream,
                    use_pdl=USE_PDL,
                )
        else:
            if cutlass.const_expr(self.mask & 1):
                self.route_kernel(
                    logits,
                    bias,
                    topk_ids,
                    topk_w,
                    counts,
                    pair_eid,
                    pair_rank,
                    pair_w,
                    local_off,
                    n_group,
                    topk_group,
                    rsf,
                    rmode,
                ).launch(
                    grid=((Tn + self.route_warps - 1) // self.route_warps, 1, 1),
                    block=(self.route_warps * 32, 1, 1),
                    smem=smem_route,
                    stream=stream,
                    use_pdl=USE_PDL,
                )
            if cutlass.const_expr(self.mask & 16):
                self.scan_kernel(counts, ecnt, ebase, ntiles, tile_expert, dep).launch(
                    grid=(1, 1, 1),
                    block=(self.scan_threads, 1, 1),
                    smem=256,
                    stream=stream,
                    use_pdl=USE_PDL,
                )
            if cutlass.const_expr(self.mask & 32):
                self.quant_scatter_kernel(
                    hidden, pair_eid, pair_rank, pair_row, ebase, a1, sfa1
                ).launch(
                    grid=(Tn, 1, 1),
                    block=(self.qs_threads, 1, 1),
                    stream=stream,
                    use_pdl=USE_PDL,
                )

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        bias: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_w: cute.Tensor,
        hidden: cute.Tensor,
        w1: cute.Tensor,
        sf1: cute.Tensor,
        w2: cute.Tensor,
        sf2: cute.Tensor,
        counts: cute.Tensor,
        ecnt: cute.Tensor,
        ebase: cute.Tensor,
        ntiles: cute.Tensor,
        tile_expert: cute.Tensor,
        dep: cute.Tensor,
        pair_eid: cute.Tensor,
        pair_rank: cute.Tensor,
        pair_row: cute.Tensor,
        pair_w: cute.Tensor,
        a1: cute.Tensor,
        sfa1: cute.Tensor,
        a2: cute.Tensor,
        sfa2: cute.Tensor,
        c2: cute.Tensor,
        out: cute.Tensor,
        xq: cute.Tensor,
        row_tok: cute.Tensor,
        g_tmap: cute.Tensor,
        local_off: I32,
        n_group: I32,
        topk_group: I32,
        rsf: F32,
        rmode: I32,
        grid1: I32,
        grid2: I32,
        fin_split: I32,
        stream: cuda.CUstream,
    ):
        Tn = hidden.shape[0]
        if cutlass.const_expr((self.mask & 49) and self.small):
            smem_sp = (
                2 * self.route_warps * self.E * 4
                + 2 * self.EL * 4
                + 2 * self.small_t * self.K * 4
                + 128
                + 7 * 16
            )
            self.small_prologue_kernel(
                logits,
                bias,
                topk_ids,
                topk_w,
                hidden,
                pair_row,
                pair_w,
                tile_expert,
                ntiles,
                dep,
                a1,
                sfa1,
                local_off,
                n_group,
                topk_group,
                rsf,
                rmode,
            ).launch(
                grid=(1, 1, 1),
                block=(self.sp_threads, 1, 1),
                smem=smem_sp,
                stream=stream,
                use_pdl=USE_PDL,
            )
        if cutlass.const_expr((self.mask & 49) and not self.small):
            self.large_prologue(
                logits,
                bias,
                topk_ids,
                topk_w,
                hidden,
                counts,
                ecnt,
                ebase,
                ntiles,
                tile_expert,
                dep,
                pair_eid,
                pair_rank,
                pair_row,
                pair_w,
                a1,
                sfa1,
                local_off,
                n_group,
                topk_group,
                rsf,
                rmode,
                Tn,
                stream,
                xq,
                row_tok,
            )

        if cutlass.const_expr(self.fused):
            self.fgemm.launch_fused(
                a1,
                sfa1,
                w1,
                sf1,
                a2,
                sfa2,
                w2,
                sf2,
                tile_expert,
                ntiles,
                dep,
                c2,
                grid1,
                stream,
            )
        if cutlass.const_expr((self.mask & 2) and not self.fused):
            self.gemm1.launch(
                a1,
                sfa1,
                w1,
                sf1,
                tile_expert,
                ntiles,
                ecnt,
                ebase,
                a2,
                sfa2,
                grid1,
                stream,
                dep,
                0,
                xq if self.gather else g_tmap,
                row_tok,
            )
        if cutlass.const_expr((self.mask & 4) and not self.fused):
            # GEMM1 epilogue arrivals per m-tile: 4 warps x (number of 128-wide column blocks)
            self.gemm2.launch(
                a2,
                sfa2,
                w2,
                sf2,
                tile_expert,
                ntiles,
                ecnt,
                ebase,
                c2,
                a1 if self.a1_keep else c2,
                grid2,
                stream,
                dep,
                4 * (2 * self.I // 128),
                g_tmap,
                row_tok,
            )
        if cutlass.const_expr((self.mask & 8) and self.nm_fin and self.tm):
            self.finalize_tm_kernel(c2, pair_w, out, counts, dep, ntiles).launch(
                grid=(fin_split, 1, 1),
                block=(FIN_TM_THREADS, 1, 1),
                stream=stream,
                use_pdl=USE_PDL,
            )
        if cutlass.const_expr((self.mask & 8) and self.nm_fin and not self.tm):
            # fin_split carries the persistent grid size on this path
            self.finalize_nm_kernel(
                c2, pair_row, pair_w, out, counts, dep, ntiles
            ).launch(
                grid=(fin_split, 1, 1),
                block=(FIN_NM_THREADS, 1, 1),
                stream=stream,
                use_pdl=USE_PDL,
            )
        if cutlass.const_expr((self.mask & 8) and not self.nm_fin):
            self.finalize_kernel(c2, pair_row, pair_w, out, fin_split, counts).launch(
                grid=(Tn, fin_split, 1),
                block=(self.fin_threads, 1, 1),
                stream=stream,
                use_pdl=USE_PDL,
            )


# ----------------------------------------------------------------------------------------------
# host glue
# ----------------------------------------------------------------------------------------------
_COMPILED = {}


def _compile(
    H,
    I,
    E,
    EL,
    K,
    tn1=128,
    tn2=128,
    small=False,
    fused=False,
    fin_threads=128,
    mask=63,
    route_tpw=1,
    pa_rows=(32, 0),
    wef=False,
    a1k=False,
    wef2=False,
    nm=False,
    fdiv=False,
    fin_tm_rounds=FIN_TM_ROUNDS,
    balance_g1=False,
):
    key = (
        QS_PRE_WRITE,
        balance_g1,
        fdiv,
        nm,
        fin_tm_rounds,
        NMAJOR_FIN,
        NM_OVERLAP_FIN,
        SIG_TILES_PER_PUB,
        NM_C2_EVICT_LAST,
        FIN_NM_THREADS,
        FIN_TM_THREADS,
        FIN_NM_ROUNDS,
        SIG_STAGES,
        NM_PUB_BLOCKS,
        A_WARPS,
        EPI8_G2,
        GATHER_A1,
        G1_EARLY_PF,
        FUSED_SCAN,
        QSCAN_TPC,
        wef,
        wef2,
        a1k,
        C2_L2_KEEP,
        H,
        I,
        E,
        EL,
        K,
        tn1,
        tn2,
        small,
        fused,
        fin_threads,
        mask,
        route_tpw,
        pa_rows,
        NEW_PROLOGUE,
        QS2,
        tuple(PF_DIST),
        tuple(PARTIAL_A),
        USE_DEP_OVERLAP,
        tuple(ACC_STAGES),
        SKIP_DEAD_WARPS,
    )
    if key in _COMPILED:
        return _COMPILED[key]
    fwd = MoEForward(
        H,
        I,
        E,
        EL,
        K,
        tn1,
        tn2,
        small,
        fused,
        fin_threads,
        mask,
        route_tpw,
        pa_rows,
        wef,
        a1k,
        wef2,
        nm,
        fin_tm_rounds,
        balance_g1,
    )
    fwd.gemm2.fast_div = fdiv
    Ts = cute.sym_int()
    MTs = cute.sym_int()
    MPs = cute.sym_int(divisibility=128)
    rm = (1, 0)
    args = [
        make_fake_compact_tensor(
            F32, (Ts, E), stride_order=rm, assumed_align=16
        ),  # logits
        make_fake_compact_tensor(F32, (E,), assumed_align=16),  # bias
        make_fake_compact_tensor(
            I32, (Ts, K), stride_order=rm, assumed_align=4
        ),  # topk_ids
        make_fake_compact_tensor(
            F32, (Ts, K), stride_order=rm, assumed_align=4
        ),  # topk_w
        make_fake_compact_tensor(
            BF16, (Ts, H), stride_order=rm, assumed_align=16
        ),  # hidden
        make_fake_compact_tensor(
            U8, (EL, 2 * I, H // 2), stride_order=(2, 1, 0), assumed_align=128
        ),
        make_fake_compact_tensor(
            U8, (EL, 2 * I, H // 32), stride_order=(2, 1, 0), assumed_align=128
        ),
        make_fake_compact_tensor(
            U8, (EL, H, I // 2), stride_order=(2, 1, 0), assumed_align=128
        ),
        make_fake_compact_tensor(
            U8, (EL, H, I // 32), stride_order=(2, 1, 0), assumed_align=128
        ),
        make_fake_compact_tensor(I32, (EL,), assumed_align=16),  # counts
        make_fake_compact_tensor(I32, (EL,), assumed_align=16),  # ecnt
        make_fake_compact_tensor(I32, (EL,), assumed_align=16),  # ebase
        make_fake_compact_tensor(I32, (4,), assumed_align=16),  # ntiles
        make_fake_compact_tensor(I32, (MTs,), assumed_align=16),  # tile_expert
        make_fake_compact_tensor(I32, (MTs,), assumed_align=16),  # dep
        make_fake_compact_tensor(
            I32, (Ts, K), stride_order=rm, assumed_align=16
        ),  # pair_eid
        make_fake_compact_tensor(
            I32, (Ts, K), stride_order=rm, assumed_align=16
        ),  # pair_rank
        make_fake_compact_tensor(
            I32, (Ts, K), stride_order=rm, assumed_align=16
        ),  # pair_row
        make_fake_compact_tensor(
            F32, (Ts, K), stride_order=rm, assumed_align=16
        ),  # pair_w
        make_fake_compact_tensor(
            U8, (MPs, H // 2), stride_order=rm, assumed_align=128
        ),  # a1
        make_fake_compact_tensor(
            U8, (MPs, H // 32), stride_order=rm, assumed_align=128
        ),  # sfa1
        make_fake_compact_tensor(
            U8, (MPs, I // 2), stride_order=rm, assumed_align=128
        ),  # a2
        make_fake_compact_tensor(
            U8, (MPs, I // 32), stride_order=rm, assumed_align=128
        ),  # sfa2
        make_fake_compact_tensor(
            BF16, (MPs, H), stride_order=rm, assumed_align=128
        ),  # c2
        make_fake_compact_tensor(
            BF16, (Ts, H), stride_order=rm, assumed_align=16
        ),  # out
        make_fake_compact_tensor(
            U8, (cute.sym_int(), H // 2), stride_order=rm, assumed_align=128
        ),  # xq
        make_fake_compact_tensor(I32, (MPs,), assumed_align=16),  # row_tok
        make_fake_compact_tensor(U8, (128,), assumed_align=64),  # g_tmap
        I32(0),
        I32(1),
        I32(1),
        F32(1.0),
        I32(0),
        I32(1),
        I32(1),
        I32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
    ]
    compiled = cute.compile(fwd, *args, options="--enable-tvm-ffi")
    _COMPILED[key] = compiled
    return compiled


def _encode_gather_tmap(xq, dev):
    """2D UINT8 tensor map over the token-major quantised rows (box: one 128 B row, 128 B swizzle,
    i.e. the K-major SW128 A tile layout) for GEMM1's tile::gather4 A loads, stored in device
    memory (encoded once per workspace allocation)."""
    import ctypes

    R, W = xq.shape
    tm = torch.zeros(128, dtype=torch.uint8, device=dev)
    if W % 128 != 0:
        return tm
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        xq.data_ptr(),
        [cuda.cuuint64_t(W), cuda.cuuint64_t(R)],
        [cuda.cuuint64_t(W)],
        [cuda.cuuint32_t(128), cuda.cuuint32_t(1)],
        [cuda.cuuint32_t(1), cuda.cuuint32_t(1)],
        cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    raw = ctypes.string_at(tmap.getPtr(), 128)
    tm.copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
    return tm


def _max_mtiles(T, K, EL):
    tk = T * K
    return (tk + 127 * min(EL, tk)) // 128 + 1


def _nmajor(T, E, K, H, I, EL, tn2, fused):
    """N-block-major GEMM2 with the overlapped finalize: wide intermediates, plus the medium-I
    assignment window where ordinary finalize exposure dominates, with 128-wide GEMM2 tiles.
    Expert-parallel slices keep the ordinary order."""
    assignments = T * K
    wide_i = I >= NM_MIN_I and assignments >= NM_MIN_ASSIGN
    mid_i = (
        NM_MID_I_MIN <= I < NM_MIN_I
        and NM_MID_ASSIGN_MIN <= assignments < NM_MID_ASSIGN_MAX
    )
    ok = (
        NMAJOR_FIN
        and USE_PDL
        and T > SMALL_T
        and not fused
        and not USE_DEP_OVERLAP
        and EL == E
        and H % 128 == 0
        and tn2 == 128
        and (wide_i or mid_i)
    )
    if ok and mid_i and not wide_i and assignments >= TM_MIN_ASSIGN:
        return 2  # token-major C2 + direct-address finalize
    return ok


def _pa_rows(T, K):
    """Partial-A box heights (GEMM1, GEMM2; 0 = full 128-row loads): fine boxes while experts
    hold few rows. GEMM2 uses 64-row boxes through 16384 assignments and full-row loads above."""
    if T <= 512:
        g1_rows = 8
    elif T <= 1024:
        g1_rows = 16
    else:
        g1_rows = 32
    return (g1_rows, 64 if T * K < 32768 else 0)


def _workspace(T, K, H, I, EL):
    mt = _max_mtiles(T, K, EL)
    mp = mt * 128
    # dep doubles as the finalize sync area; it shares tile_expert's (symbolic) length
    mt_buf = max(mt, FIN_CNT0 + FIN_CNT_STRIDE * (H // 128))
    u8, i32, f32 = torch.uint8, torch.int32, torch.float32
    return {
        "counts": ((EL,), i32, 0),
        "ecnt": ((EL,), i32, 0),
        "ebase": ((EL,), i32, 0),
        "ntiles": ((4,), i32, 0),
        "tile_expert": ((mt_buf,), i32, 0),
        "dep": ((mt_buf,), i32, 0),
        "pair_eid": ((T, K), i32, 0),
        "pair_rank": ((T, K), i32, 0),
        "pair_row": ((T, K), i32, 0),
        "pair_w": ((T, K), f32, 0),
        "a1": ((mp, H // 2), u8, 0),
        "sfa1": ((mp, H // 32), u8, 0),
        "a2": ((mp, I // 2), u8, 0),
        "sfa2": ((mp, I // 32), u8, 0),
        "c2": ((mp, H), torch.bfloat16, 0),
        "xq": ((T, H // 2), u8, 0),
        "row_tok": ((mp,), i32, 0),
        "g_tmap": ((128,), u8, None),
    }


def derive_workspace(ws, dev):
    """The workspace tensors derived from others, given the views of the largest call."""
    return {"g_tmap": _encode_gather_tmap(ws["xq"], dev)}


def plan(T, E, K, H, I, EL, num_sms):
    """Launch plan of a ``T``-token call (see ``_plan.Plan``)."""
    fin_threads = 256 if 512 <= T <= 4099 else 128
    # two token passes per item above 16K assignments keep the finalizer abreast of the
    # reciprocal-division GEMM2; at/below it the one-pass items remain faster for I > 256
    fin_tm_rounds = 2 if (I <= 256 or T * K > FAST_DIV_MAX_ASSIGN) else FIN_TM_ROUNDS
    mt = _max_mtiles(T, K, EL)
    big = T * K >= BIG_TILE_MIN_ASSIGN
    tn1 = 256 if T * K >= GEMM1_WIDE_MIN_ASSIGN else 128
    tn2 = 256 if (big and H % 256 == 0) else 128
    fused = USE_FUSED and (not big) and H % 256 == 0 and I % 256 == 0
    grid1 = max(1, min(num_sms, mt * (2 * I // tn1)))
    grid2 = max(1, min(num_sms, mt * (H // tn2)))
    if fused:
        grid1 = max(1, min(num_sms, mt * (2 * I // 128 + H // 128)))
    hchunks = (H // 8 + fin_threads - 1) // fin_threads
    fin_split = max(1, min(hchunks, (4 * num_sms + T - 1) // T))
    nmajor = _nmajor(T, E, K, H, I, EL, tn2, fused)
    if nmajor and NM_OVERLAP_FIN:
        tch = (
            (FIN_TM_THREADS // 16) * fin_tm_rounds
            if nmajor == 2
            else (FIN_NM_THREADS // 16) * FIN_NM_ROUNDS
        )
        fin_split = max(1, min(num_sms, ((T + tch - 1) // tch) * (H // 128)))
    # Stage-specific streamed-weight hints from expected assignments per global expert.
    wef = (128 if I <= 256 else 64) * E >= T * K or (I <= 512 and T * K <= 256 * E)
    # scattered A rows stored evict_last (and discarded once GEMM1 is done) while they fit L2
    a1k = T * K * (H // 2) <= A1_KEEP_MAX_BYTES and T > SMALL_T
    options = dict(
        tn1=tn1,
        tn2=tn2,
        small=T <= SMALL_T,
        fused=fused,
        fin_threads=fin_threads,
        route_tpw=max(1, min(8, T // (num_sms * 8 * 8))),
        pa_rows=_pa_rows(T, K),
        wef=wef,
        a1k=a1k,
        wef2=T * K <= 64 * E,
        nm=nmajor,
        fdiv=True,
        fin_tm_rounds=fin_tm_rounds,
        balance_g1=I >= 512 and T * K >= 20000,
    )
    qs_pre_write = T * K >= QS_PRE_WRITE_MIN_ASSIGN
    key = (H, I, E, EL, K, qs_pre_write) + tuple(sorted(options.items()))
    params = {"grid1": grid1, "grid2": grid2, "fin_split": fin_split}
    return Plan(
        key,
        functools.partial(_build, qs_pre_write, H, I, E, EL, K, **options),
        _workspace(T, K, H, I, EL),
        params,
    )


def _build(qs_pre_write, *args, **options):
    # The quantise/scan prologue reads this switch when it is traced (and
    # _compile keys its cache on it), so one build sets it and traces under the
    # lock: a concurrent build of another plan cannot change it in between.
    global QS_PRE_WRITE
    with _BUILD_LOCK:
        QS_PRE_WRITE = qs_pre_write
        return _compile(*args, **options)


def launch(
    fn,
    ws,
    p,
    routing_logits,
    routing_bias,
    topk_ids,
    topk_weights,
    hidden_states,
    w13,
    sf13,
    w2,
    sf2,
    local_expert_offset,
    n_group,
    topk_group,
    routed_scaling_factor,
    routing_mode,
    output,
):
    """Launch one call planned by :func:`plan` (``fn``: its built program, ``ws``: its
    workspace views, ``p``: its launch parameters) into ``output``."""
    fn(
        routing_logits,
        routing_bias,
        topk_ids,
        topk_weights,
        hidden_states,
        w13,
        sf13,
        w2,
        sf2,
        ws["counts"],
        ws["ecnt"],
        ws["ebase"],
        ws["ntiles"],
        ws["tile_expert"],
        ws["dep"],
        ws["pair_eid"],
        ws["pair_rank"],
        ws["pair_row"],
        ws["pair_w"],
        ws["a1"],
        ws["sfa1"],
        ws["a2"],
        ws["sfa2"],
        ws["c2"],
        output,
        ws["xq"],
        ws["row_tok"],
        ws["g_tmap"],
        local_expert_offset,
        n_group,
        topk_group,
        routed_scaling_factor,
        routing_mode,
        p["grid1"],
        p["grid2"],
        p["fin_split"],
    )
