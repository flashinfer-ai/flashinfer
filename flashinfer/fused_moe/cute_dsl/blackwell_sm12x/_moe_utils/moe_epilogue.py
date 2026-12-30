# Copyright (c) 2025 by FlashInfer team.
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
"""SM120 epilogue: the sC contract and the three phases that touch it (R2S / S2R / R2G)."""

import abc
import dataclasses
import enum
from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .....cute_dsl.fp4_common import (
    cvt_f32_to_e4m3,
    cvt_fp32x2_to_e2m1x2,
    get_ptr_as_int64,
    get_smem_ptr_as_int32,
    ld_shared_v4_u32,
    nvfp4_compute_output_scale,
    rcp_approx_ftz,
    st_global_u32,
    st_global_v4_u32,
    st_shared_i32,
    st_shared_u8,
)
from .....cute_dsl.narrow_cvt import target_inline_asm
from .sm12x_blockscaled_layout import compute_padded_offset

MXFP8_MAX = 448.0


def compute_nvfp4_sf_offset(row, col, padded_cols):
    return (
        (col & 3)
        + (col >> 2) * 512
        + (row & 31) * 16
        + ((row & 127) >> 5) * 4
        + (row >> 7) * 128 * padded_cols
    )


class EpiMethod(enum.Enum):
    R2G_WG = enum.auto()
    STAGED_R2G = enum.auto()
    DIRECT_STG = enum.auto()
    WG_S2R_QUANT = enum.auto()
    WG_QUANT_R2S = enum.auto()
    WG_QUANT_SWAP = enum.auto()
    WG_SCATTER = enum.auto()


class QuantPoint(enum.Enum):
    AFTER_S2R = enum.auto()
    BEFORE_R2S = enum.auto()


class EpiConfig(abc.ABC):
    STG_BYTES = 16
    METHOD: Optional[EpiMethod] = None
    HAS_STORE_WARP: Optional[bool] = None
    QUANT_AT: Optional[QuantPoint] = None
    DRAINS_SC_IN_WG = False
    epi_stages = 1
    STORE_BITS: Optional[int] = None
    HAS_R2S = True
    S2R_BITS: Optional[int] = None
    S2G_BITS: Optional[int] = None
    _PERIOD_BYTES = {
        cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128: 128,
        cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW64: 64,
        cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW32: 32,
        cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_INTER: STG_BYTES,
        cute.nvgpu.warpgroup.SmemLayoutAtomKind.MN_SW128: 128,
        cute.nvgpu.warpgroup.SmemLayoutAtomKind.MN_SW64: 64,
        cute.nvgpu.warpgroup.SmemLayoutAtomKind.MN_SW32: 32,
        cute.nvgpu.warpgroup.SmemLayoutAtomKind.MN_INTER: STG_BYTES,
    }

    def __init__(self, out_dtype, mma_threads, store_threads=None):
        self.out_dtype = out_dtype
        self.mma_threads = mma_threads
        self.quant_at = self.QUANT_AT
        self._store_threads = mma_threads if store_threads is None else store_threads

    @classmethod
    def supports_tile(cls, tile):
        del tile
        return True

    @classmethod
    def supports_output(cls, output_n, element_bits):
        return cls.STORE_BITS is None or output_n * element_bits % cls.STORE_BITS == 0

    @property
    def store_bytes(self):
        assert self.STORE_BITS is not None
        return self.STORE_BITS // 8

    @property
    def store_elements(self):
        assert self.STORE_BITS is not None
        return self.STORE_BITS // self.out_dtype.width

    @classmethod
    def can_implement(cls, tile, output_n, element_bits):
        return cls.supports_tile(tile) and cls.supports_output(output_n, element_bits)

    def check_output(self, tile, out):
        if out.ndim != 2 or not out.is_contiguous():
            raise ValueError(
                f"{type(self).__name__}: output contract requires a contiguous matrix"
            )
        output_n = int(out.shape[1])
        element_bits = out.element_size() * 8
        if not type(self).can_implement(tile, output_n, element_bits):
            raise ValueError(
                f"{type(self).__name__}: output contract rejects N={output_n} "
                f"at {element_bits} bits for a {self.STORE_BITS}-bit store"
            )
        if self.STORE_BITS is not None and out.data_ptr() % self.store_bytes != 0:
            raise ValueError(
                f"{type(self).__name__}: output contract requires "
                f"{self.store_bytes}-byte base alignment"
            )

    @property
    def s2g_vec(self):
        vec = self.STG_BYTES * 8 // self.out_dtype.width
        assert vec >= 1 and vec & (vec - 1) == 0, (
            f"{self.out_dtype} gives {vec} elements per {self.STG_BYTES} B store; the swizzle's M "
            f"mode counts elements and needs a power of two"
        )
        return vec

    def smem_layout_atom_kind(self, tile):
        return sm90_utils.get_smem_layout_atom(
            cutlass.utils.LayoutEnum.ROW_MAJOR, self.out_dtype, self.epi_tile(tile)[1]
        )

    def epi_tile(self, tile):
        return tile[0], tile[1]

    def num_epi(self, tile):
        epi_m, epi_n = self.epi_tile(tile)
        return tile[0] // epi_m, tile[1] // epi_n

    @property
    @abc.abstractmethod
    def num_store_threads(self):
        pass

    @property
    def num_full_barriers(self):
        return self.epi_stages if self.HAS_STORE_WARP else 0

    @property
    def num_empty_barriers(self):
        return self.epi_stages

    @property
    def full_barrier_arrivals(self):
        return self.mma_threads

    @property
    def empty_barrier_arrivals(self):
        return self.num_store_threads

    def smem_bytes(self, tile):
        epi_m, epi_n = self.epi_tile(tile)
        return epi_m * epi_n * self.epi_stages * self.out_dtype.width // 8

    def aux_smem_bytes(self, tile):
        return 0

    def make_smem_layout(self, tile):
        epi_m, epi_n = self.epi_tile(tile)
        atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            self.smem_layout_atom_kind(tile), self.out_dtype
        )
        return cute.tile_to_shape(
            atom, (epi_m, epi_n, self.epi_stages), order=(0, 1, 2)
        )

    def s2g_threads_n(self, tile):
        return self._PERIOD_BYTES[self.smem_layout_atom_kind(tile)] // self.STG_BYTES

    def s2r_thr_layout(self, tile):
        threads_n = self.s2g_threads_n(tile)
        threads_m, rem = divmod(self.num_store_threads, threads_n)
        assert rem == 0, (
            f"{type(self).__name__}: {self.num_store_threads} draining threads do not split into "
            f"rows of {threads_n}; the S2G thread layout must cover the participating threads "
            f"exactly, or the threads left out write past their slice of gD"
        )
        return cute.make_layout((threads_m, threads_n), stride=(threads_n, 1))

    def make_tiled_r2s(self, tiled_mma):
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.out_dtype)
        return cute.make_tiled_copy_C(atom, tiled_mma)

    def s2r_value_layout(self):
        return cute.make_layout((1, self.s2g_vec))

    def make_tiled_s2r(self, tile):
        if self.S2R_BITS is None:
            atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.out_dtype)
        else:
            atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.out_dtype,
                num_bits_per_copy=self.S2R_BITS,
            )
        return cute.make_tiled_copy_tv(
            atom, self.s2r_thr_layout(tile), self.s2r_value_layout()
        )

    def make_s2g_atom(self):
        if self.S2G_BITS is None:
            return cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.out_dtype)
        return cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.out_dtype,
            num_bits_per_copy=self.S2G_BITS,
        )


class WgEpiConfig(EpiConfig):
    HAS_STORE_WARP = False
    DRAINS_SC_IN_WG = True

    @property
    def num_store_threads(self):
        return self._store_threads


class R2GWgEpiConfig(WgEpiConfig):
    METHOD = EpiMethod.R2G_WG
    STORE_BITS = 128
    S2R_BITS = 128
    S2G_BITS = 128

    def make_smem_layout(self, tile):
        if self.out_dtype.width != 16:
            return super().make_smem_layout(tile)
        epi_m, epi_n = self.epi_tile(tile)
        base = cute.make_layout((8, (8, 8)), stride=(8, (1, 64)))
        atom = cute.make_composed_layout(cute.make_swizzle(3, 3, 3), 0, base)
        return cute.tile_to_shape(
            atom, (epi_m, epi_n, self.epi_stages), order=(0, 1, 2)
        )


class StagedR2GEpiConfig(EpiConfig):
    METHOD = EpiMethod.STAGED_R2G
    HAS_STORE_WARP = True
    STORE_THREADS = 32
    epi_stages = 2
    STORE_BITS = 128
    S2R_BITS = 128
    S2G_BITS = 128

    @classmethod
    def supports_tile(cls, tile):
        return tile[0] in (64, 128) and tile[1] in (64, 128)

    def epi_tile(self, tile):
        del tile
        return 64, 32

    def smem_layout_atom_kind(self, tile):
        del tile
        return cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW64

    def make_tiled_r2s(self, tiled_mma):
        op = cute.nvgpu.warp.StMatrix8x8x16bOp(transpose=False, num_matrices=2)
        copy_atom_c = cute.make_copy_atom(op, cutlass.Float16)
        tiled_copy_c = cute.make_tiled_copy_C_atom(copy_atom_c, tiled_mma)
        copy_atom_r2s = cute.make_copy_atom(op, self.out_dtype)
        return cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_c)

    @property
    def num_store_threads(self):
        return self.STORE_THREADS


class DirectStgEpiConfig(EpiConfig):
    METHOD = EpiMethod.DIRECT_STG
    HAS_STORE_WARP = False
    HAS_R2S = False

    @property
    def num_store_threads(self):
        return self.mma_threads

    @property
    def num_empty_barriers(self):
        return 0

    def smem_bytes(self, tile):
        return 0


class WgS2rQuantEpiConfig(R2GWgEpiConfig):
    METHOD = EpiMethod.WG_S2R_QUANT
    QUANT_AT = QuantPoint.AFTER_S2R
    STORE_BITS = None
    S2R_BITS = None
    S2G_BITS = None


class WgQuantR2sEpiConfig(WgEpiConfig):
    METHOD = EpiMethod.WG_QUANT_R2S
    QUANT_AT = QuantPoint.BEFORE_R2S
    STORE_BITS = None
    S2R_BITS = None
    S2G_BITS = None


class WgQuantSwapEpiConfig(WgEpiConfig):
    METHOD = EpiMethod.WG_QUANT_SWAP
    QUANT_AT = QuantPoint.AFTER_S2R
    DRAINS_SC_IN_WG = False
    STORE_BITS = None
    S2R_BITS = None
    S2G_BITS = None

    @staticmethod
    def store_threads_for(out_dtype, tile):
        kind = sm90_utils.get_smem_layout_atom(
            cutlass.utils.LayoutEnum.COL_MAJOR, out_dtype, tile[0]
        )
        return EpiConfig._PERIOD_BYTES[kind] // EpiConfig.STG_BYTES * tile[1]

    def smem_layout_atom_kind(self, tile):
        return sm90_utils.get_smem_layout_atom(
            cutlass.utils.LayoutEnum.COL_MAJOR, self.out_dtype, self.epi_tile(tile)[0]
        )

    def s2r_thr_layout(self, tile):
        threads_m = self.s2g_threads_n(tile)
        epi_n = self.epi_tile(tile)[1]
        assert self.num_store_threads % cute.arch.WARP_SIZE == 0, (
            f"{self.num_store_threads} draining threads is not a whole number of warps, so the "
            f"guard around the reduction diverges inside a warp and the shuffle wedges"
        )
        threads_n, rem = divmod(self.num_store_threads, threads_m)
        assert rem == 0 and threads_n == epi_n, (
            f"{self.num_store_threads} draining threads do not split into {threads_m} along M by "
            f"{epi_n} along N; a column would be split across lane groups the reduce cannot cross"
        )
        return cute.make_layout((threads_m, threads_n), stride=(1, threads_m))

    def s2r_value_layout(self):
        return cute.make_layout((self.s2g_vec, 1))

    @property
    def num_empty_barriers(self):
        return 0


class WgScatterEpiConfig(R2GWgEpiConfig):
    METHOD = EpiMethod.WG_SCATTER
    STORE_BITS = 128
    S2G_BITS = None

    def __init__(self, out_dtype, mma_threads, store_threads=None, swap_ab=False):
        self.swap_ab = swap_ab
        self.DRAINS_SC_IN_WG = not swap_ab
        super().__init__(out_dtype, mma_threads, store_threads=store_threads)

    @staticmethod
    def store_threads_for(out_dtype, tile):
        kind = sm90_utils.get_smem_layout_atom(
            cutlass.utils.LayoutEnum.COL_MAJOR, out_dtype, tile[0]
        )
        return EpiConfig._PERIOD_BYTES[kind] // EpiConfig.STG_BYTES * tile[1]

    def smem_layout_atom_kind(self, tile):
        if self.swap_ab:
            return sm90_utils.get_smem_layout_atom(
                cutlass.utils.LayoutEnum.COL_MAJOR,
                self.out_dtype,
                self.epi_tile(tile)[0],
            )
        return super().smem_layout_atom_kind(tile)

    def make_smem_layout(self, tile):
        if not self.swap_ab:
            return super().make_smem_layout(tile)
        epi_m, epi_n = self.epi_tile(tile)
        atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            self.smem_layout_atom_kind(tile), self.out_dtype
        )
        return cute.tile_to_shape(
            atom, (epi_m, epi_n, self.epi_stages), order=(0, 1, 2)
        )

    def s2r_thr_layout(self, tile):
        if not self.swap_ab:
            return super().s2r_thr_layout(tile)
        threads_m = self.s2g_threads_n(tile)
        epi_n = self.epi_tile(tile)[1]
        assert self.num_store_threads % cute.arch.WARP_SIZE == 0
        threads_n, rem = divmod(self.num_store_threads, threads_m)
        assert rem == 0 and threads_n == epi_n
        return cute.make_layout((threads_m, threads_n), stride=(1, threads_m))

    def s2r_value_layout(self):
        if self.swap_ab:
            return cute.make_layout((self.s2g_vec, 1))
        return super().s2r_value_layout()

    @property
    def num_empty_barriers(self):
        return 0 if self.swap_ab else super().num_empty_barriers

    def aux_smem_bytes(self, tile):
        rows = tile[1] if self.swap_ab else tile[0]
        return (
            rows * self.epi_stages * (cutlass.Int32.width + cutlass.Float32.width) // 8
        )


EPI_CONFIGS = {
    EpiMethod.STAGED_R2G: StagedR2GEpiConfig,
    EpiMethod.R2G_WG: R2GWgEpiConfig,
    EpiMethod.DIRECT_STG: DirectStgEpiConfig,
    EpiMethod.WG_S2R_QUANT: WgS2rQuantEpiConfig,
    EpiMethod.WG_QUANT_R2S: WgQuantR2sEpiConfig,
    EpiMethod.WG_QUANT_SWAP: WgQuantSwapEpiConfig,
    EpiMethod.WG_SCATTER: WgScatterEpiConfig,
}


def convert_acc(acc, out_dtype):
    tD = cute.make_fragment_like(acc, out_dtype)
    tD.store(acc.load().to(out_dtype))
    return tD


@cute.jit
def rmem_to_smem(tD, thr_r2s, sC):
    cute.copy(thr_r2s, thr_r2s.retile(tD), thr_r2s.partition_D(sC))


@cute.jit
def smem_to_gmem_vector(
    atom,
    thr_s2r,
    sC,
    gD_tile,
    tile_mn,
    m_base,
    m_boundary,
    epi_empty,
    epi_bar_id,
    mma_threads,
):
    bm, bn = tile_mn
    coordinates = cute.make_identity_tensor((bm, bn))
    t_s = thr_s2r.partition_S(sC)
    t_d = thr_s2r.partition_D(gD_tile)
    t_c = thr_s2r.partition_S(coordinates)
    reg = cute.make_fragment_like(t_s)
    cute.autovec_copy(t_s, reg)
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    cute.arch.mbarrier_arrive(epi_empty)
    pred = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Boolean)
    for mi in cutlass.range_constexpr(cute.size(t_s, mode=[1])):
        for ni in cutlass.range_constexpr(cute.size(t_s, mode=[2])):
            pred[0] = m_base + t_c[0, mi, ni][0] < m_boundary
            cute.copy(atom, reg[None, mi, ni], t_d[None, mi, ni], pred=pred)


@cute.jit
def rmem_to_gmem(
    thr_mma, tDrD, gD_tile, tile_mn, m_base, n_base, m_boundary, n_boundary
):
    bm, bn = tile_mn
    cD = cute.make_identity_tensor((bm, bn))
    tDgD = thr_mma.partition_C(gD_tile)
    tDcD = thr_mma.partition_C(cD)
    for i in cutlass.range_constexpr(cute.size(tDrD)):
        mi, ni = tDcD[i]
        if m_base + mi < m_boundary and n_base + ni < n_boundary:
            tDgD[i] = tDrD[i]


@cute.jit
def staged_r2s_step(
    tD,
    thr_r2s,
    sC_stage,
    tile_mn,
    epi_mn,
    epi_coord,
    epi_full,
    epi_empty,
    epi_empty_phase,
    epi_bar_id,
    mma_threads,
):
    bm, bn = tile_mn
    epi_m, epi_n = epi_mn
    epi_m_idx, epi_n_idx = epi_coord
    t_r_epi = thr_r2s.retile(tD)
    t_s = thr_r2s.partition_D(sC_stage)
    t_r_layout = cute.make_layout(cute.shape(thr_r2s.partition_S(sC_stage)))
    t_r = cute.make_fragment_like(t_r_layout, tD.element_type)
    r2s_v = cute.size(t_r_epi, mode=[0])
    mma_tiles_m = cute.size(t_r_epi, mode=[1])
    mma_tiles_n = cute.size(t_r_epi, mode=[2])
    mma_tile_m = bm // mma_tiles_m
    mma_tile_n = bn // mma_tiles_n
    mma_m_per_epi = epi_m // mma_tile_m
    mma_n_per_epi = epi_n // mma_tile_n
    dst = 0
    for mma_n_in_epi in cutlass.range_constexpr(mma_n_per_epi):
        mma_n = epi_n_idx * mma_n_per_epi + mma_n_in_epi
        for mma_m_in_epi in cutlass.range_constexpr(mma_m_per_epi):
            mma_m = epi_m_idx * mma_m_per_epi + mma_m_in_epi
            for value_idx in cutlass.range_constexpr(r2s_v):
                t_r[dst] = t_r_epi[value_idx, mma_m, mma_n]
                dst += 1
    cute.arch.mbarrier_wait(epi_empty, epi_empty_phase)
    cute.copy(thr_r2s, t_r, t_s)
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    cute.arch.mbarrier_arrive(epi_full)


@cute.jit
def store_wg(
    epi_cfg,
    acc,
    thr_r2s,
    thr_s2r,
    sC,
    gD,
    tile,
    tile_mn,
    epi_empty,
    epi_bar_id,
    mma_threads,
):
    bm, bn = tile_mn
    s2g_atom = epi_cfg.make_s2g_atom()
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    rmem_to_smem(convert_acc(acc, epi_cfg.out_dtype), thr_r2s, sC)
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    gD_tile = cute.local_tile(
        cute.domain_offset((tile.m_offset, 0), gD),
        (bm, bn),
        (tile.m_block, tile.n_block),
    )
    smem_to_gmem_vector(
        s2g_atom,
        thr_s2r,
        sC,
        gD_tile,
        (bm, bn),
        tile.m_offset + tile.m_block * bm,
        tile.m_boundary,
        epi_empty,
        epi_bar_id,
        mma_threads,
    )


@dsl_user_op
def ptr_as_int64(tensor: cute.Tensor, offset, *, loc=None, ip=None) -> cutlass.Int64:
    return cutlass.Int64(
        llvm.ptrtoint(T.i64(), (tensor.iterator + offset).llvm_ptr, loc=loc, ip=ip)
    )


@dsl_user_op
def create_l2_evict_last_policy(*, loc=None, ip=None):
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "createpolicy.fractional.L2::evict_last.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def scatter_add_v4_bf16x2(
    addr,
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    *,
    evict_last=False,
    policy=None,
    loc=None,
    ip=None,
):
    prefix = "{ .reg .b32 p0,p1,p2,p3;"
    args = [cutlass.Int64(addr).ir_value(loc=loc, ip=ip)] + [
        v.ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3, v4, v5, v6, v7)
    ]
    constraints = "l,f,f,f,f,f,f,f,f"
    reduction = " red.global.add.noftz.v4.bf16x2 [$0], {p0, p1, p2, p3}; }"
    if evict_last and policy is not None:
        args.append(cutlass.Int64(policy).ir_value(loc=loc, ip=ip))
        constraints += ",l"
        reduction = (
            " red.global.add.noftz.L2::cache_hint.v4.bf16x2"
            " [$0], {p0, p1, p2, p3}, $9; }"
        )
    elif evict_last:
        prefix += " .reg .b64 policy;"
        reduction = (
            " createpolicy.fractional.L2::evict_last.b64 policy, 1.0;"
            " red.global.add.noftz.L2::cache_hint.v4.bf16x2 [$0], {p0, p1, p2, p3}, policy; }"
        )
    llvm.inline_asm(
        None,
        args,
        prefix + " cvt.rn.satfinite.bf16x2.f32 p0, $2, $1;"
        " cvt.rn.satfinite.bf16x2.f32 p1, $4, $3;"
        " cvt.rn.satfinite.bf16x2.f32 p2, $6, $5;"
        " cvt.rn.satfinite.bf16x2.f32 p3, $8, $7;" + reduction,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def emit_scatter(
    gOut,
    base,
    v0,
    v1,
    v2,
    v3,
    v4,
    v5,
    v6,
    v7,
    evict_last: cutlass.Constexpr = False,
    policy=None,
):
    scatter_add_v4_bf16x2(
        ptr_as_int64(gOut, base),
        v0,
        v1,
        v2,
        v3,
        v4,
        v5,
        v6,
        v7,
        evict_last=evict_last,
        policy=policy,
    )


@cute.jit
def stage_scatter_meta(sTok, sWt, gTok, gWt, m_base, m_valid, tidx, bm):
    i32 = cutlass.Int32
    if tidx < i32(bm):
        safe = min(tidx, max(m_valid - i32(1), i32(0)))
        keep = min(max(m_valid - tidx, i32(0)), i32(1))
        sTok[tidx] = gTok[m_base + safe]
        sWt[tidx] = gWt[m_base + safe] * keep.to(cutlass.Float32)


@cute.jit
def smem_to_gmem_scatter(
    thr_s2r,
    sC,
    sTok,
    sWt,
    gOut,
    tile_mn,
    n_base,
    hidden,
    m_valid,
    evict_last: cutlass.Constexpr = False,
    evict_last_policy=None,
):
    bm, bn = tile_mn
    f32 = cutlass.Float32
    tDsC = thr_s2r.partition_S(sC)
    tDcD = thr_s2r.partition_S(cute.make_identity_tensor((bm, bn)))
    m_iters, n_iters = cute.size(tDsC, mode=[1]), cute.size(tDsC, mode=[2])
    policy = evict_last_policy
    if cutlass.const_expr(evict_last and policy is None):
        policy = create_l2_evict_last_policy()
    for mi in cutlass.range_constexpr(m_iters):
        local = tDcD[0, mi, 0][0]
        if local < m_valid:
            tok = sTok[local].to(cutlass.Int64)
            w = sWt[local].to(f32)
            row_off = tok * hidden.to(cutlass.Int64)
            for ni in cutlass.range_constexpr(n_iters):
                src = tDsC[None, mi, ni]
                reg = cute.make_fragment_like(src)
                cute.autovec_copy(src, reg)
                col = n_base + tDcD[0, mi, ni][1]
                base = row_off + col.to(cutlass.Int64)
                v0, v1 = w * reg[0].to(f32), w * reg[1].to(f32)
                v2, v3 = w * reg[2].to(f32), w * reg[3].to(f32)
                v4, v5 = w * reg[4].to(f32), w * reg[5].to(f32)
                v6, v7 = w * reg[6].to(f32), w * reg[7].to(f32)
                emit_scatter(
                    gOut,
                    base,
                    v0,
                    v1,
                    v2,
                    v3,
                    v4,
                    v5,
                    v6,
                    v7,
                    evict_last=evict_last,
                    policy=policy,
                )


@cute.jit
def store_wg_scatter(
    acc,
    thr_r2s,
    thr_s2r,
    sC,
    sTok,
    sWt,
    gTok,
    gWt,
    gOut,
    tile,
    tile_mn,
    hidden,
    out_dtype,
    epi_empty,
    epi_bar_id,
    mma_threads,
    tidx,
    evict_last: cutlass.Constexpr = False,
    evict_last_policy=None,
):
    bm, bn = tile_mn
    assert bm <= mma_threads, (
        f"stage_scatter_meta requires bm={bm} <= mma_threads={mma_threads}"
    )
    i32 = cutlass.Int32
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    rmem_to_smem(convert_acc(acc, out_dtype), thr_r2s, sC)
    m_base = tile.m_offset + tile.m_block * bm
    m_valid = min(max(tile.m_boundary - m_base, i32(0)), i32(bm))
    stage_scatter_meta(sTok, sWt, gTok, gWt, m_base, m_valid, tidx, bm)
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    smem_to_gmem_scatter(
        thr_s2r,
        sC,
        sTok,
        sWt,
        gOut,
        (bm, bn),
        tile.n_block * bn,
        hidden,
        m_valid,
        evict_last=evict_last,
        evict_last_policy=evict_last_policy,
    )
    if cutlass.const_expr(epi_empty is not None):
        cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
        cute.arch.mbarrier_arrive(epi_empty)


@cute.jit
def smem_to_gmem_scatter_swap(
    thr_s2r,
    sC,
    sTok,
    sWt,
    gOut,
    tile_mn,
    n_base,
    hidden,
    m_valid,
    tidx,
    n_store,
    evict_last: cutlass.Constexpr = False,
):
    bm, bn = tile_mn
    f32 = cutlass.Float32
    tS = thr_s2r.partition_S(sC)
    tC = thr_s2r.partition_S(cute.make_identity_tensor((bm, bn)))
    if tidx < n_store:
        for mi in cutlass.range_constexpr(cute.size(tS, mode=[1])):
            for ni in cutlass.range_constexpr(cute.size(tS, mode=[2])):
                src = tS[None, mi, ni]
                reg = cute.make_fragment_like(src)
                cute.autovec_copy(src, reg)
                coord = tC[0, mi, ni]
                tok = sTok[coord[1]].to(cutlass.Int64)
                w = sWt[coord[1]].to(f32)
                col = n_base + coord[0]
                base = tok * hidden.to(cutlass.Int64) + col.to(cutlass.Int64)
                v0, v1 = w * reg[0].to(f32), w * reg[1].to(f32)
                v2, v3 = w * reg[2].to(f32), w * reg[3].to(f32)
                v4, v5 = w * reg[4].to(f32), w * reg[5].to(f32)
                v6, v7 = w * reg[6].to(f32), w * reg[7].to(f32)
                if coord[1] < m_valid:
                    emit_scatter(gOut, base, v0, v1, v2, v3, v4, v5, v6, v7, evict_last)


@cute.jit
def store_wg_scatter_swap(
    acc,
    thr_r2s,
    thr_s2r,
    sC,
    sTok,
    sWt,
    gTok,
    gWt,
    gOut,
    tile,
    tile_mn,
    hidden,
    out_dtype,
    epi_bar_id,
    mma_threads,
    tidx,
    n_store,
    evict_last: cutlass.Constexpr = False,
):
    bm, bn = tile_mn
    i32 = cutlass.Int32
    rmem_to_smem(convert_acc(acc, out_dtype), thr_r2s, sC)
    m_base = tile.m_offset + tile.n_block * bn
    m_valid = min(max(tile.m_boundary - m_base, i32(0)), i32(bn))
    stage_scatter_meta(sTok, sWt, gTok, gWt, m_base, m_valid, tidx, bn)
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    smem_to_gmem_scatter_swap(
        thr_s2r,
        sC,
        sTok,
        sWt,
        gOut,
        (bm, bn),
        tile.m_block * bm,
        hidden,
        m_valid,
        tidx,
        n_store,
        evict_last,
    )
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)


@cute.jit
def store_swap(acc, thr, gD_t, tile, tile_mn, n_total, out_dtype):
    bm, bn = tile_mn
    gD_tile = cute.local_tile(
        cute.domain_offset((0, tile.m_offset), gD_t),
        (bm, bn),
        (tile.m_block, tile.n_block),
    )
    rmem_to_gmem(
        thr,
        convert_acc(acc, out_dtype),
        gD_tile,
        (bm, bn),
        tile.m_block * bm,
        tile.m_offset + tile.n_block * bn,
        n_total,
        tile.m_boundary,
    )


@cute.jit
def staged_s2g_step(
    epi_cfg,
    thr_s2r,
    sC_stage,
    gD,
    tile,
    tile_mn,
    epi_mn,
    epi_coord,
    epi_full,
    epi_empty,
    epi_full_phase,
):
    bm, bn = tile_mn
    epi_m, epi_n = epi_mn
    epi_m_idx, epi_n_idx = epi_coord
    s2g_atom = epi_cfg.make_s2g_atom()
    cute.arch.mbarrier_wait(epi_full, epi_full_phase)
    t_s = thr_s2r.partition_S(sC_stage)
    reg = cute.make_fragment_like(t_s)
    cute.copy(thr_s2r, t_s, reg)
    cute.arch.sync_warp()
    cute.arch.mbarrier_arrive(epi_empty)

    gD_tile = cute.local_tile(
        cute.domain_offset((tile.m_offset, 0), gD),
        (bm, bn),
        (tile.m_block, tile.n_block),
    )
    gD_epi = cute.flat_divide(gD_tile, (epi_m, epi_n))
    cD_epi = cute.flat_divide(cute.make_identity_tensor((bm, bn)), (epi_m, epi_n))
    t_d = thr_s2r.partition_D(gD_epi[(None, None, epi_m_idx, epi_n_idx)])
    t_c = thr_s2r.partition_D(cD_epi[(None, None, epi_m_idx, epi_n_idx)])
    m_base = tile.m_offset + tile.m_block * bm
    pred = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Boolean)
    for mi in cutlass.range_constexpr(cute.size(t_d, mode=[1])):
        for ni in cutlass.range_constexpr(cute.size(t_d, mode=[2])):
            pred[0] = m_base + t_c[0, mi, ni][0] < tile.m_boundary
            cute.copy(s2g_atom, reg[None, mi, ni], t_d[None, mi, ni], pred=pred)


@dataclasses.dataclass(frozen=True)
class QuantConst:
    amax_floor: float = 1e-4
    sf_max: float = MXFP8_MAX
    is_ue8m0: bool = True


@cute.jit
def ue8m0_parts(sf):
    buf = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Float32)
    buf[0] = sf
    words = cute.recast_tensor(buf, cutlass.Int32)
    e = (words[0] + cutlass.Int32(0x7FFFFF)) >> cutlass.Int32(23)
    e = max(cutlass.Int32(1), min(cutlass.Int32(254), e))
    words[0] = e << cutlass.Int32(23)
    return buf[0], e


@cute.jit
def quant_row_parts(amax, cfg):
    sf = amax * cutlass.Float32(1.0 / cfg.sf_max)
    if cutlass.const_expr(cfg.is_ue8m0):
        return ue8m0_parts(sf)
    return sf, sf


@cute.jit
def quant_apply(vals, sf, cfg):
    if cutlass.const_expr(cfg.is_ue8m0):
        return vals * (cutlass.Float32(1.0) / sf)
    return vals / sf


@cute.jit
def sf_ctx_of(sf_col, block, pack_nsf, cfg):
    if cutlass.const_expr(cfg.is_ue8m0):
        return sf_col, block >> (pack_nsf.bit_length() - 1), block & (pack_nsf - 1)
    return sf_col, block


@cute.jit
def sf_store(gSF, ctx, row, sf_val, cfg):
    if cutlass.const_expr(cfg.is_ue8m0):
        col, pack, byte = ctx
        gSF[pack, col + row, byte] = sf_val.to(cutlass.Uint8)
    else:
        col, k_block = ctx
        gSF[k_block, col + row] = sf_val


@cute.jit
def epi_s2r_quant_stg(
    epi_cfg,
    thr_s2r,
    sC,
    gQ_tile,
    gSF,
    sf_ctx,
    cfg,
    tile_mn,
    m_base,
    m_boundary,
    threads_n,
):
    bm, bn = tile_mn
    q_s2g_atom = epi_cfg.make_s2g_atom()
    cD = cute.make_identity_tensor((bm, bn))
    tS = thr_s2r.partition_S(sC)
    tD = thr_s2r.partition_D(gQ_tile)
    tCc = thr_s2r.partition_S(cD)
    m_iters, n_iters = cute.size(tS, mode=[1]), cute.size(tS, mode=[2])
    for mi in cutlass.range_constexpr(m_iters):
        row = tCc[0, mi, 0][0]
        amax = cutlass.Float32(0.0)
        for ni in cutlass.range_constexpr(n_iters):
            vals = tS[None, mi, ni].load().to(cutlass.Float32)
            amax = cute.math.max(
                amax,
                cute.math.abs(vals).reduce(
                    cute.ReductionOp.MAX,
                    init_val=cutlass.Float32(0.0),
                    reduction_profile=0,
                ),
            )
        amax = cute.arch.warp_reduction_max(amax, threads_in_group=threads_n)
        amax = cute.math.max(amax, cutlass.Float32(cfg.amax_floor))
        sf, sf_val = quant_row_parts(amax, cfg)
        if m_base + row < m_boundary:
            sf_store(gSF, sf_ctx, row, sf_val, cfg)
            for ni in cutlass.range_constexpr(n_iters):
                src = tS[None, mi, ni]
                reg = cute.make_fragment_like(src)
                cute.autovec_copy(src, reg)
                frg = cute.make_fragment_like(src, gQ_tile.element_type)
                frg.store(
                    quant_apply(reg.load().to(cutlass.Float32), sf, cfg).to(
                        gQ_tile.element_type
                    )
                )
                cute.copy(q_s2g_atom, frg, tD[None, mi, ni])


@cute.jit
def store_wg_q1_after_s2r(
    epi_cfg,
    acc,
    thr_r2s,
    thr_s2r,
    sC,
    gQ,
    gSFQ,
    tile,
    tile_mn,
    sC_dtype,
    qcfg,
    epi_empty,
    epi_bar_id,
    mma_threads,
    sf_m_align,
    pack_nsf,
    threads_n,
):
    bm, bn = tile_mn
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    rmem_to_smem(convert_acc(acc, sC_dtype), thr_r2s, sC)
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    gQ_tile = cute.local_tile(
        cute.domain_offset((tile.m_offset, 0), gQ),
        (bm, bn),
        (tile.m_block, tile.n_block),
    )
    sf_col = (
        (tile.m_offset + tile.group * (sf_m_align - 1)) & -sf_m_align
    ) + tile.m_block * bm
    ctx = sf_ctx_of(sf_col, tile.n_block, pack_nsf, qcfg)
    epi_s2r_quant_stg(
        epi_cfg,
        thr_s2r,
        sC,
        gQ_tile,
        gSFQ,
        ctx,
        qcfg,
        (bm, bn),
        tile.m_offset + tile.m_block * bm,
        tile.m_boundary,
        threads_n,
    )
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    cute.arch.mbarrier_arrive(epi_empty)


@cute.jit
def epi_quant_s2r_stg(
    epi_cfg,
    thr_mma,
    thr_r2s,
    thr_s2r,
    tX_acc,
    sD,
    xchg,
    warp_n,
    num_warp_n,
    gQ_tile,
    gSF,
    sf_ctx,
    cfg,
    tile_mn,
    m_base,
    m_boundary,
    bar_id,
    bar_threads,
    sC_dtype,
):
    bm, bn = tile_mn
    s2g_atom = epi_cfg.make_s2g_atom()
    tX = convert_acc(tX_acc, sC_dtype)
    tC = thr_mma.partition_C(cute.make_identity_tensor((bm, bn)))
    mrows, n_ext = 2, 2
    scl = cute.make_rmem_tensor(cute.make_layout(mrows), cutlass.Float32)
    q_dtype = gQ_tile.element_type
    for r in cutlass.range_constexpr(mrows):
        vals = cute.slice_(tX, ((None, r), None, None)).load()
        a = cute.math.abs(vals).reduce(
            cute.ReductionOp.MAX, init_val=cutlass.Float32(0.0), reduction_profile=0
        )
        xchg[warp_n * bm + tC[r * n_ext][0]] = cute.arch.warp_reduction_max(
            a, threads_in_group=4
        )
    cute.arch.barrier(barrier_id=bar_id, number_of_threads=bar_threads)
    for r in cutlass.range_constexpr(mrows):
        row = tC[r * n_ext][0]
        amax = cutlass.Float32(cfg.amax_floor)
        for w in cutlass.range_constexpr(num_warp_n):
            amax = cute.math.max(amax, xchg[w * bm + row])
        sf, sf_val = quant_row_parts(amax, cfg)
        if m_base + row < m_boundary:
            sf_store(gSF, sf_ctx, row, sf_val, cfg)
        scl[r] = sf
    frg = cute.make_fragment_like(tX, q_dtype)
    for r in cutlass.range_constexpr(mrows):
        acc_src = cute.slice_(tX, ((None, r), None, None))
        acc_dst = cute.slice_(frg, ((None, r), None, None))
        acc_dst.store(
            quant_apply(acc_src.load().to(cutlass.Float32), scl[r], cfg).to(q_dtype)
        )
    rmem_to_smem(frg, thr_r2s, sD)
    cute.arch.barrier(barrier_id=bar_id, number_of_threads=bar_threads)
    cD = cute.make_identity_tensor((bm, bn))
    tS = thr_s2r.partition_S(sD)
    tD = thr_s2r.partition_D(gQ_tile)
    tCc = thr_s2r.partition_S(cD)
    m_iters, n_iters = cute.size(tS, mode=[1]), cute.size(tS, mode=[2])
    for mi in cutlass.range_constexpr(m_iters):
        if m_base + tCc[0, mi, 0][0] < m_boundary:
            for ni in cutlass.range_constexpr(n_iters):
                src = tS[None, mi, ni]
                reg = cute.make_fragment_like(src)
                cute.autovec_copy(src, reg)
                cute.copy(s2g_atom, reg, tD[None, mi, ni])


@cute.jit
def epi_swap_quant_stg(
    thr_s2r,
    sC,
    gQ_tile,
    gSF,
    sf_ctx,
    cfg,
    tile_mn,
    tok_base,
    tok_boundary,
    tidx,
    threads_m,
    n_store,
):
    bm, bn = tile_mn
    tS = thr_s2r.partition_S(sC)
    tD = thr_s2r.partition_D(gQ_tile)
    tCc = thr_s2r.partition_S(cute.make_identity_tensor((bm, bn)))
    reg = cute.make_fragment_like(tS)
    frg = cute.make_fragment_like(tS, gQ_tile.element_type)
    if tidx < n_store:
        cute.autovec_copy(tS, reg)
        a = cute.math.abs(reg.load().to(cutlass.Float32)).reduce(
            cute.ReductionOp.MAX, init_val=cutlass.Float32(0.0), reduction_profile=0
        )
        a = cute.arch.warp_reduction_max(a, threads_in_group=threads_m)
        amax = cute.math.max(a, cutlass.Float32(cfg.amax_floor))
        sf, sf_val = quant_row_parts(amax, cfg)
        frg.store(
            quant_apply(reg.load().to(cutlass.Float32), sf, cfg).to(
                gQ_tile.element_type
            )
        )
        if tok_base + tCc[0][1] < tok_boundary:
            cute.autovec_copy(frg, tD)
            if tCc[0][0] == 0:
                sf_store(gSF, sf_ctx, tCc[0][1], sf_val, cfg)


@cute.jit
def store_wg_q1_swap(
    acc,
    thr_r2s,
    thr_s2r,
    sC,
    gQ_t,
    gSFQ,
    tile,
    tile_mn,
    sC_dtype,
    qcfg,
    epi_bar_id,
    mma_threads,
    sf_m_align,
    pack_nsf,
    tidx,
    threads_m,
    n_store,
):
    bm, bn = tile_mn
    rmem_to_smem(convert_acc(acc, sC_dtype), thr_r2s, sC)
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    gQ_tile = cute.local_tile(
        cute.domain_offset((0, tile.m_offset), gQ_t),
        (bm, bn),
        (tile.m_block, tile.n_block),
    )
    sf_col = (
        (tile.m_offset + tile.group * (sf_m_align - 1)) & -sf_m_align
    ) + tile.n_block * bn
    ctx = sf_ctx_of(sf_col, tile.m_block, pack_nsf, qcfg)
    epi_swap_quant_stg(
        thr_s2r,
        sC,
        gQ_tile,
        gSFQ,
        ctx,
        qcfg,
        (bm, bn),
        tile.m_offset + tile.n_block * bn,
        tile.m_boundary,
        tidx,
        threads_m,
        n_store,
    )
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)


@cute.jit
def store_wg_q1_before_r2s(
    epi_cfg,
    acc,
    thr_mma,
    thr_r2s,
    thr_s2r,
    sD,
    xchg,
    warp_n,
    num_warp_n,
    gQ,
    gSFQ,
    tile,
    tile_mn,
    sC_dtype,
    qcfg,
    epi_empty,
    epi_bar_id,
    mma_threads,
    sf_m_align,
    pack_nsf,
):
    bm, bn = tile_mn
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    gQ_tile = cute.local_tile(
        cute.domain_offset((tile.m_offset, 0), gQ),
        (bm, bn),
        (tile.m_block, tile.n_block),
    )
    sf_col = (
        (tile.m_offset + tile.group * (sf_m_align - 1)) & -sf_m_align
    ) + tile.m_block * bm
    ctx = sf_ctx_of(sf_col, tile.n_block, pack_nsf, qcfg)
    epi_quant_s2r_stg(
        epi_cfg,
        thr_mma,
        thr_r2s,
        thr_s2r,
        acc,
        sD,
        xchg,
        warp_n,
        num_warp_n,
        gQ_tile,
        gSFQ,
        ctx,
        qcfg,
        (bm, bn),
        tile.m_offset + tile.m_block * bm,
        tile.m_boundary,
        epi_bar_id,
        mma_threads,
        sC_dtype,
    )
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    cute.arch.mbarrier_arrive(epi_empty)


@cute.jit
def read_expert_scale(scale: cute.Tensor, expert: cutlass.Int32) -> cutlass.Float32:
    idx = min(
        cutlass.Int32(expert),
        cutlass.Int32(cute.size(scale, mode=[0])) - cutlass.Int32(1),
    )
    return scale[idx].to(cutlass.Float32)


@cute.jit
def quantize_nvfp4_store(
    thr_s2r,
    sC,
    gQ_tile,
    gSF,
    global_scale,
    expert,
    sf_row_base,
    sf_col_base,
    m_base,
    m_boundary,
    padded_cols,
    tile_mn,
    swap,
):
    fp4, f32, u8 = cutlass.Float4E2M1FN, cutlass.Float32, cutlass.Uint8
    bm, bn = tile_mn
    coords = cute.make_identity_tensor((bm, bn))
    tS = thr_s2r.partition_S(sC)
    tD = thr_s2r.partition_D(gQ_tile)
    tC = thr_s2r.partition_S(coords)
    scale = read_expert_scale(global_scale, expert)
    for mi in cutlass.range_constexpr(cute.size(tS, mode=[1])):
        for ni in cutlass.range_constexpr(cute.size(tS, mode=[2])):
            src = tS[None, mi, ni]
            coord = tC[0, mi, ni]
            if cutlass.const_expr(swap):
                row, col = coord[1], coord[0] >> 4
                owns_sf = (coord[0] & 15) == 0
            else:
                row, col = coord[0], coord[1] >> 4
                owns_sf = (coord[1] & 15) == 0
            valid = m_base + row < m_boundary
            values = cute.full_like(src, 0.0, f32)
            amax = f32(0.0)
            if valid:
                values = src.load().to(f32)
                amax = f32(
                    cute.math.abs(values).reduce(
                        cute.ReductionOp.MAX, init_val=f32(0.0), reduction_profile=0
                    )
                )
            amax = cute.arch.warp_reduction_max(amax, threads_in_group=2)
            if valid:
                sf_u32 = cvt_f32_to_e4m3(scale * (amax * f32(1.0 / 6.0)))
                encode = nvfp4_compute_output_scale(sf_u32, scale)
                frg = cute.make_fragment_like(src, fp4)
                frg.store((values * encode).to(fp4))
                cute.autovec_copy(frg, tD[None, mi, ni])
                if owns_sf:
                    index = compute_nvfp4_sf_offset(
                        sf_row_base + row, sf_col_base + col, padded_cols
                    )
                    gSF[index] = u8(sf_u32 & cutlass.Uint32(0xFF))


@dsl_user_op
def _nvfp4_encode_from_fp8_rcp(
    fp8_val: cutlass.Uint32, rcp_global_scale: cutlass.Float32, *, loc=None, ip=None
) -> cutlass.Float32:
    """Compute rcp_approx(float(fp8_val) * rcp_global_scale) using a hoisted rcp_global_scale."""
    return cutlass.Float32(
        target_inline_asm(
            T.f32(),
            [
                cutlass.Uint32(fp8_val).ir_value(loc=loc, ip=ip),
                cutlass.Float32(rcp_global_scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred p_zero;
                .reg .b16 fp8_pair;
                .reg .b32 h2_32;
                .reg .b16 h_lo, h_hi;
                .reg .f32 scale_f32, product, result;

                cvt.u16.u32 fp8_pair, $1;
                cvt.rn.f16x2.e4m3x2 h2_32, fp8_pair;
                mov.b32 {h_lo, h_hi}, h2_32;
                cvt.f32.f16 scale_f32, h_lo;

                mul.f32 product, scale_f32, $2;
                rcp.approx.ftz.f32 result, product;

                setp.eq.f32 p_zero, scale_f32, 0f00000000;
                selp.f32 $0, 0f00000000, result, p_zero;
            }
            """,
            "=f,r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def shfl_bfly_u32(val: cutlass.Uint32, offset: int) -> cutlass.Uint32:
    return cutlass.Uint32(
        cute.arch.shuffle_sync_bfly(cutlass.Int32(val), offset=offset)
    )


@cute.jit
def sf_word_byte_offset(
    scale_row: cutlass.Int32, col_group: cutlass.Int32, padded_sf_cols: cutlass.Int32
) -> cutlass.Int64:
    return (
        cutlass.Int64(col_group) * cutlass.Int64(512)
        + cutlass.Int64(scale_row & cutlass.Int32(31)) * cutlass.Int64(16)
        + cutlass.Int64((scale_row & cutlass.Int32(127)) >> cutlass.Int32(5))
        * cutlass.Int64(4)
        + cutlass.Int64(scale_row >> cutlass.Int32(7))
        * cutlass.Int64(128)
        * cutlass.Int64(padded_sf_cols)
    )


def nvfp4_q1_smem_bytes(tile_mn, num_warp_n: int) -> int:
    """SMEM bytes for compact NVFP4 Q1 epilogue: sQ + sSF (+ sAmax when num_warp_n == 4)."""
    bm, bn = tile_mn
    assert bm in (32, 64, 128) and bn in (64, 128)
    assert num_warp_n in (2, 4)
    total = bm * (bn // 2) + bm * (bn // 16)
    if num_warp_n == 4:
        total += bm * (bn // 8) * 4
    return total


@cute.jit
def store_wg_nvfp4_q1(
    acc,
    thr_mma,
    sQ_u32,
    sSF_u8,
    sAmax_f32,
    gQ_u8,
    gSF_u8,
    global_scale,
    tile,
    tile_mn,
    n_total,
    sfq_cols,
    epi_bar_id,
    mma_threads,
    tidx,
    num_warp_n: cutlass.Constexpr[int],
):
    """Direct FP32-register -> NVFP4 quantization through compact sQ+sSF SMEM with STG.128/STG.32."""
    i32, i64, f32, u8, u32 = (
        cutlass.Int32,
        cutlass.Int64,
        cutlass.Float32,
        cutlass.Uint8,
        cutlass.Uint32,
    )
    bm, bn = tile_mn
    assert bm in (32, 64, 128) and bn in (64, 128) and mma_threads == 256
    assert num_warp_n in (2, 4)

    q_words_per_row = bn // 8
    q_vecs_per_row = bn // 32
    swiz_mask = q_vecs_per_row - 1
    sf_cols_per_row = bn // 16
    sf_words_per_row = bn // 64
    half_cols_per_row = bn // 8

    tC = thr_mma.partition_C(cute.make_identity_tensor((bm, bn)))
    scale = read_expert_scale(global_scale, tile.group)
    scale_over_6 = scale * f32(1.0 / 6.0)
    rcp_scale = rcp_approx_ftz(scale)

    lane = tidx & i32(31)
    is_group_leader = (lane & i32(3)) == i32(0)

    sQ_base = get_smem_ptr_as_int32(sQ_u32, i32(0))
    sSF_base = get_smem_ptr_as_int32(sSF_u8, i32(0))
    sSF_u32 = cute.recast_tensor(sSF_u8, u32)

    m_reps = cute.size(acc, mode=[1])
    n_reps = cute.size(acc, mode=[2])

    # Guard sQ/sSF(/sAmax) against prior tile's S2G readers (safe even when k_tile_count < ab_stage).
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)

    if cutlass.const_expr(num_warp_n == 2):
        for mi in cutlass.range_constexpr(m_reps):
            for r in cutlass.range_constexpr(2):
                row = i32(tC[((0, r), mi, 0)][0])
                row_swiz = row & i32(swiz_mask)
                for gj in cutlass.range_constexpr(n_reps // 2):
                    ni0 = 2 * gj
                    ni1 = 2 * gj + 1
                    col0 = i32(tC[((0, r), mi, ni0)][1])
                    sf_col = col0 >> i32(4)

                    v0 = acc[((0, r), mi, ni0)]
                    v1 = acc[((1, r), mi, ni0)]
                    v2 = acc[((0, r), mi, ni1)]
                    v3 = acc[((1, r), mi, ni1)]

                    am01 = cute.arch.fmax(
                        cute.arch.fmax(v0, -v0), cute.arch.fmax(v1, -v1)
                    )
                    am23 = cute.arch.fmax(
                        cute.arch.fmax(v2, -v2), cute.arch.fmax(v3, -v3)
                    )
                    amax = cute.arch.fmax(am01, am23)
                    amax = cute.arch.warp_reduction_max(amax, threads_in_group=4)

                    sf_u32 = cvt_f32_to_e4m3(amax * scale_over_6)
                    enc = _nvfp4_encode_from_fp8_rcp(sf_u32, rcp_scale)

                    b_lo = cvt_fp32x2_to_e2m1x2(v0 * enc, v1 * enc)
                    b_hi = cvt_fp32x2_to_e2m1x2(v2 * enc, v3 * enc)

                    lo_1 = shfl_bfly_u32(b_lo, 1)
                    hi_1 = shfl_bfly_u32(b_hi, 1)
                    lo_01 = b_lo | (lo_1 << u32(8))
                    hi_01 = b_hi | (hi_1 << u32(8))
                    lo_23 = shfl_bfly_u32(lo_01, 2)
                    hi_23 = shfl_bfly_u32(hi_01, 2)

                    if is_group_leader:
                        word_lo = lo_01 | (lo_23 << u32(16))
                        word_hi = hi_01 | (hi_23 << u32(16))
                        vec_idx = (sf_col >> i32(1)) ^ row_swiz
                        sub_pair = (sf_col & i32(1)) << i32(1)
                        sq_off_u32 = (
                            row * i32(q_words_per_row) + (vec_idx << i32(2)) + sub_pair
                        )
                        st_shared_i32(sQ_base + sq_off_u32 * i32(4), i32(word_lo))
                        st_shared_i32(
                            sQ_base + (sq_off_u32 + i32(1)) * i32(4), i32(word_hi)
                        )
                        st_shared_u8(
                            sSF_base + row * i32(sf_cols_per_row) + sf_col,
                            u8(sf_u32 & u32(0xFF)),
                        )
    else:
        # num_warp_n == 4 (bm == 32): each 16-elem NVFP4 group spans 2 N-warps (8 cols each).
        for mi in cutlass.range_constexpr(m_reps):
            for r in cutlass.range_constexpr(2):
                row = i32(tC[((0, r), mi, 0)][0])
                for ni in cutlass.range_constexpr(n_reps):
                    col0 = i32(tC[((0, r), mi, ni)][1])
                    half_idx = col0 >> i32(3)
                    v0 = acc[((0, r), mi, ni)]
                    v1 = acc[((1, r), mi, ni)]
                    half_am = cute.arch.fmax(
                        cute.arch.fmax(v0, -v0), cute.arch.fmax(v1, -v1)
                    )
                    half_am = cute.arch.warp_reduction_max(half_am, threads_in_group=4)
                    if is_group_leader:
                        sAmax_f32[row * i32(half_cols_per_row) + half_idx] = half_am

        cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)

        for mi in cutlass.range_constexpr(m_reps):
            for r in cutlass.range_constexpr(2):
                row = i32(tC[((0, r), mi, 0)][0])
                row_swiz = row & i32(swiz_mask)
                for ni in cutlass.range_constexpr(n_reps):
                    col0 = i32(tC[((0, r), mi, ni)][1])
                    sf_col = col0 >> i32(4)
                    half_bit = (col0 >> i32(3)) & i32(1)
                    half_idx = col0 >> i32(3)
                    partner_idx = half_idx ^ i32(1)
                    amax = cute.arch.fmax(
                        sAmax_f32[row * i32(half_cols_per_row) + half_idx],
                        sAmax_f32[row * i32(half_cols_per_row) + partner_idx],
                    )
                    sf_u32 = cvt_f32_to_e4m3(amax * scale_over_6)
                    enc = _nvfp4_encode_from_fp8_rcp(sf_u32, rcp_scale)

                    v0 = acc[((0, r), mi, ni)]
                    v1 = acc[((1, r), mi, ni)]
                    b = cvt_fp32x2_to_e2m1x2(v0 * enc, v1 * enc)
                    b1 = shfl_bfly_u32(b, 1)
                    b01 = b | (b1 << u32(8))
                    b23 = shfl_bfly_u32(b01, 2)
                    if is_group_leader:
                        word = b01 | (b23 << u32(16))
                        vec_idx = (sf_col >> i32(1)) ^ row_swiz
                        sub_word = ((sf_col & i32(1)) << i32(1)) + half_bit
                        sq_off_u32 = (
                            row * i32(q_words_per_row) + (vec_idx << i32(2)) + sub_word
                        )
                        st_shared_i32(sQ_base + sq_off_u32 * i32(4), i32(word))
                        if half_bit == i32(0):
                            st_shared_u8(
                                sSF_base + row * i32(sf_cols_per_row) + sf_col,
                                u8(sf_u32 & u32(0xFF)),
                            )

    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)

    m_base = tile.m_offset + tile.m_block * i32(bm)
    q_row_bytes = i64(n_total >> i32(1))
    q_n_off = i64(tile.n_block) * i64(bn // 2)

    vec_shift = 2 if bn == 128 else 1
    rows_per_pass = 256 >> vec_shift
    q_iters = max(1, bm // rows_per_pass)
    col_vec = tidx & i32(q_vecs_per_row - 1)
    row_base_q = tidx >> i32(vec_shift)
    for qi in cutlass.range_constexpr(q_iters):
        rq = row_base_q + i32(qi * rows_per_pass)
        if cutlass.const_expr(bm >= rows_per_pass) or rq < i32(bm):
            if m_base + rq < tile.m_boundary:
                v_swiz = col_vec ^ (rq & i32(swiz_mask))
                smem_off = (rq * i32(q_words_per_row) + (v_swiz << i32(2))) * i32(4)
                w0, w1, w2, w3 = ld_shared_v4_u32(sQ_base + smem_off)
                g_off = (
                    i64(m_base + rq) * q_row_bytes + q_n_off + i64(col_vec) * i64(16)
                )
                st_global_v4_u32(get_ptr_as_int64(gQ_u8, g_off), w0, w1, w2, w3)

    sf_row_base = compute_padded_offset(
        tile.m_offset, tile.group, i32(128)
    ) + tile.m_block * i32(bm)
    sf_cg_base = tile.n_block * i32(sf_words_per_row)
    sf_shift = 1 if bn == 128 else 0
    row_sf = tidx >> i32(sf_shift)
    cg_local = tidx & i32(sf_words_per_row - 1)
    if row_sf < i32(bm):
        if m_base + row_sf < tile.m_boundary:
            sf_word = sSF_u32[row_sf * i32(sf_words_per_row) + cg_local]
            sf_off = sf_word_byte_offset(
                sf_row_base + row_sf, sf_cg_base + cg_local, sfq_cols
            )
            st_global_u32(get_ptr_as_int64(gSF_u8, sf_off), sf_word)


@cute.jit
def store_wg_nvfp4_q1_swap(
    acc,
    thr_r2s,
    thr_s2r,
    sC,
    gQ_t,
    gSF,
    global_scale,
    tile,
    tile_mn,
    padded_cols,
    epi_bar_id,
    mma_threads,
    tidx,
    n_store,
):
    bm, bn = tile_mn
    rmem_to_smem(convert_acc(acc, cutlass.BFloat16), thr_r2s, sC)
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
    if tidx < n_store:
        gQ_tile = cute.local_tile(
            cute.domain_offset((0, tile.m_offset), gQ_t),
            (bm, bn),
            (tile.m_block, tile.n_block),
        )
        sf_row_base = (
            compute_padded_offset(tile.m_offset, tile.group, cutlass.Int32(128))
            + tile.n_block * bn
        )
        sf_col_base = tile.m_block * (bm >> 4)
        m_base = tile.m_offset + tile.n_block * bn
        quantize_nvfp4_store(
            thr_s2r,
            sC,
            gQ_tile,
            gSF,
            global_scale,
            tile.group,
            sf_row_base,
            sf_col_base,
            m_base,
            tile.m_boundary,
            padded_cols,
            (bm, bn),
            True,
        )
    cute.arch.barrier(barrier_id=epi_bar_id, number_of_threads=mma_threads)
