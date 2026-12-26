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
"""mx fc1_gate_up + SiLU + mxfp8 quantization in one kernel: the activation never reaches gmem."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.warp.mma as warp_mma
import cutlass.utils
import torch
from cutlass.cute.nvgpu import cpasync, warp
from cutlass.cute.runtime import from_dlpack

from ....tllm_enums import (
    DEFAULT_SITU_BETA as SITU_BETA,
)
from ....tllm_enums import (
    DEFAULT_SITU_LINEAR_BETA as SITU_LINEAR_BETA,
)
from ....utils import ceil_div
from ._moe_utils import moe_activation, moe_epilogue, moe_scheduler
from ._moe_utils.moe_copy import (
    fence_smem_read_release,
    fence_smem_refill_acquire,
    gmem_to_smem_gather4,
    gmem_to_smem_tokens,
    make_gather4_tma_atom,
    partition_gather4,
)
from ._moe_utils.moe_epilogue import (
    EPI_CONFIGS,
    EpiMethod,
    QuantConst,
    QuantPoint,
    WgQuantSwapEpiConfig,
    epi_swap_quant_stg,
    sf_ctx_of,
    store_wg_q1_after_s2r,
    store_wg_q1_before_r2s,
)
from ._moe_utils.moe_kernel_builder import LoadABConfig, MmaConfig, Sm12xGatedGemmConfig
from ._moe_utils.sm12x_blockscaled_layout import (
    SF_M_ALIGN,
    UE8M0_PACK_NUM,
    Sm120SfConfigMxfp8Mxfp4,
)

GRANK_A, GRANK_B = 128, 32


ATOM_MNK = (16, 8, 32)


def is_swapab(tile):
    return ATOM_MNK[0] > tile[0]


QUANT_EPIS = (EpiMethod.WG_S2R_QUANT, EpiMethod.WG_QUANT_R2S)
REG_PROD_BY_TACTIC = {
    (64, 128, EpiMethod.WG_S2R_QUANT): 88,
    (64, 128, EpiMethod.WG_QUANT_R2S): 88,
    (32, 128, EpiMethod.WG_S2R_QUANT): 88,
    (32, 128, EpiMethod.WG_QUANT_R2S): 88,
    (8, 128, EpiMethod.WG_QUANT_SWAP): 120,
}


def make_cfg(
    tile,
    ab_stage,
    epi=EpiMethod.WG_S2R_QUANT,
    *,
    activation,
    fastmath=False,
    enable_pdl=False,
    swiglu_limit=None,
    situ_beta=SITU_BETA,
    situ_linear_beta=SITU_LINEAR_BETA,
):
    e4m3, fp4, f32, bf16, i8, ue8m0 = (
        cutlass.Float8E4M3FN,
        cutlass.Float4E2M1FN,
        cutlass.Float32,
        cutlass.BFloat16,
        cutlass.Int8,
        cutlass.Float8E8M0FNU,
    )
    num_math_warps = 8
    bm, bn, bk = tile
    swap = is_swapab(tile)
    grank_a = GRANK_A
    tactic = (bm, bn, EpiMethod.WG_QUANT_SWAP if swap else epi)
    if swap:
        bm, bn = bn, bm
        a_dtype, b_dtype = fp4, e4m3
        unpack = dict(a_smem_dtype=i8, a_tma_internal=i8, a_unpack_bits=4)
        grank_a, grank_b = GRANK_B, grank_a
        epi = EpiMethod.WG_QUANT_SWAP
    else:
        assert epi in QUANT_EPIS, f"{epi} is not implemented here; sC aliases A/B"
        a_dtype, b_dtype = e4m3, fp4
        unpack = dict(b_smem_dtype=i8, b_tma_internal=i8, b_unpack_bits=4)
        grank_b = GRANK_B
    tile = (bm, bn, bk)
    store_threads = (
        WgQuantSwapEpiConfig.store_threads_for(bf16, tile[:2])
        if swap
        else num_math_warps * 32
    )
    return Sm12xGatedGemmConfig(
        MmaConfig(
            warp_mma.MmaMXF8F6F4Op(a_dtype, b_dtype, f32, ue8m0),
            tile[:2],
            num_math_warps,
            swap_ab=swap,
        ),
        LoadABConfig(tile, ab_stage, a_dtype, b_dtype, **unpack),
        Sm120SfConfigMxfp8Mxfp4(grank_a, grank_b),
        EPI_CONFIGS[epi](bf16, num_math_warps * 32, store_threads=store_threads),
        ab_stage,
        tile,
        epi_bar_id=3,
        union_smem=not swap,
        reg_prod=REG_PROD_BY_TACTIC[tactic],
        activation=moe_activation.make_gated_activation(
            activation, fastmath, swiglu_limit, situ_beta, situ_linear_beta
        ),
        enable_pdl=enable_pdl,
    )


@cute.jit
def gmem_to_smem_token_sf(atom, gSF, gMap, target, begin, rows, pack):
    lane = cute.arch.lane_idx()
    packs = cute.size(gSF, mode=[0])
    source_pack = cutlass.Int32(0)
    if pack < packs:
        source_pack = pack
    pred = cute.make_rmem_tensor(cute.make_layout(1), cutlass.Boolean)
    for part in cutlass.range_constexpr(ceil_div(cute.size(target), 32)):
        row = lane + part * 32
        if row < cute.size(target):
            token = cutlass.Int32(0)
            if row < rows:
                token = gMap[begin + row]
            source = cute.make_tensor(
                gSF.iterator
                + cutlass.Int64(source_pack) * cute.size(gSF, mode=[1])
                + token,
                cute.make_layout(1),
            )
            destination = cute.make_tensor(
                target.iterator + cute.crd2idx((row,), target.layout),
                cute.make_layout(1),
            )
            pred[0] = (row < rows) & (pack < packs)
            cute.copy(atom, source, destination, pred=pred)


@cute.jit
def load_tokens(
    atom_a,
    atom_sf,
    tiled_copy,
    gA,
    gSF,
    gMap,
    sA,
    sSF,
    tile_mnk,
    tile,
    full,
    empty,
    cycles,
    sf_stages,
    kt_per_pack,
    stages,
    phase,
    swap: cutlass.Constexpr,
    tma_atom=None,
    tma_tensor=None,
):
    extent = tile_mnk[1] if swap else tile_mnk[0]
    block = tile.n_block if cutlass.const_expr(swap) else tile.m_block
    begin = tile.m_offset + block * extent
    rows = max(cutlass.Int32(0), min(tile.m_boundary - begin, cutlass.Int32(extent)))
    if cutlass.const_expr(tma_atom is not None):
        tAsA, tAgA, tAgI = partition_gather4(
            tma_atom, tma_tensor, gMap, sA, begin, tile_mnk[2]
        )
    else:
        target = tiled_copy.get_slice(cute.arch.lane_idx()).partition_D(sA)
    assert kt_per_pack == 4
    for kt in cutlass.range(0, cycles * sf_stages * kt_per_pack, unroll=1):
        stage = kt & (stages - 1)
        pack = kt >> 2
        sf_stage = pack & (sf_stages - 1)
        cute.arch.mbarrier_wait(empty + stage, phase)
        cute.arch.sync_warp()
        if cutlass.const_expr(tma_atom is not None):
            fence_smem_refill_acquire()
            gmem_to_smem_gather4(
                tma_atom,
                tAgA,
                tAgI,
                tAsA,
                kt,
                stage,
                full + stage,
                tile_mnk[2],
                rows,
                cute.size(gA, mode=[0]),
            )
        else:
            gmem_to_smem_tokens(
                atom_a, gA, gMap, target[None, None, 0, stage], begin, rows, kt
            )
        if (kt & 3) == 0:
            gmem_to_smem_token_sf(
                atom_sf, gSF, gMap, sSF[None, 0, sf_stage], begin, rows, pack
            )
        cute.arch.sync_warp()
        cute.arch.cp_async_mbarrier_arrive_noinc(full + stage)
        # One cp.async group per stage, so copies into a reused stage never share a group.
        cute.arch.cp_async_commit_group()
        if stage == stages - 1:
            phase ^= 1
    return phase


@cute.jit
def load_a_sfa(
    tma_atom_a,
    tma_atom_sfa,
    tma_tensor_a,
    tma_tensor_sfa,
    sA,
    sSFA,
    tile_mnk,
    tile,
    a_full,
    a_empty,
    a_bytes,
    sfa_bytes,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    a_phase,
):
    i32 = cutlass.Int32
    cluster = cute.make_layout((1, 1, 1))
    multicast = cute.make_layout(cute.slice_(cluster, (0, None, 0)).shape)
    mA = cute.domain_offset((tile.m_offset, 0), tma_tensor_a)
    gA_mkl = cute.local_tile(mA, cute.slice_(tile_mnk, (None, 0, None)), (None, None))
    tAsA, tAgA = cpasync.tma_partition(
        tma_atom_a,
        i32(0),
        multicast,
        cute.group_modes(sA, 0, 2),
        cute.group_modes(gA_mkl, 0, 2),
    )
    sf_m_off = (tile.m_offset + tile.group * i32(SF_M_ALIGN - 1)) & i32(-SF_M_ALIGN)
    mSFA = cute.domain_offset((sf_m_off, 0, 0), tma_tensor_sfa)
    gSFA_ml = cute.local_tile(mSFA, (tile_mnk[0], 1), (None, None, None))
    tAsSFA, tAgSFA = cpasync.tma_partition(
        tma_atom_sfa,
        i32(0),
        multicast,
        cute.group_modes(sSFA, 0, 2),
        cute.group_modes(gSFA_ml, 0, 2),
    )
    for sf_cycle in cutlass.range(num_sf_cycles):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            global_sf_stage = sf_cycle * sf_stages + sf_stage
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                local_k_tile = sf_stage * kt_per_pack + k_in_sf
                global_k_tile = sf_cycle * sf_stages * kt_per_pack + local_k_tile
                stage = local_k_tile & (ab_stages - 1)
                cute.arch.mbarrier_wait(a_empty + stage, a_phase)
                fence_smem_refill_acquire()
                tx_bytes = a_bytes
                if cutlass.const_expr(k_in_sf == 0):
                    tx_bytes += sfa_bytes
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(a_full + stage, tx_bytes)
                if cutlass.const_expr(k_in_sf == 0):
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA[(None, tile.m_block, global_sf_stage, 0)],
                        tAsSFA[(None, sf_stage)],
                        tma_bar_ptr=a_full + stage,
                    )
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, tile.m_block, global_k_tile)],
                    tAsA[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                if cutlass.const_expr(stage == ab_stages - 1):
                    a_phase ^= 1
    return a_phase


@cute.jit
def load_b_sfb(
    tma_atom_b,
    tma_atom_sfb,
    tma_tensor_b,
    tma_tensor_sfb,
    sU,
    sG,
    sSFU,
    sSFG,
    tile_mnk,
    tile,
    n_gate_off,
    b_full,
    b_empty,
    b_bytes,
    sfb_bytes,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    b_phase,
):
    i32 = cutlass.Int32
    cluster = cute.make_layout((1, 1, 1))
    multicast = cute.make_layout(cute.slice_(cluster, (0, None, 0)).shape)
    gU_nkl = cute.local_tile(
        tma_tensor_b, cute.slice_(tile_mnk, (0, None, None)), (None, None, None)
    )
    mG = cute.domain_offset((n_gate_off, 0, 0), tma_tensor_b)
    gG_nkl = cute.local_tile(
        mG, cute.slice_(tile_mnk, (0, None, None)), (None, None, None)
    )
    tUsU, tUgU = cpasync.tma_partition(
        tma_atom_b,
        i32(0),
        multicast,
        cute.group_modes(sU, 0, 2),
        cute.group_modes(gU_nkl, 0, 2),
    )
    tGsG, tGgG = cpasync.tma_partition(
        tma_atom_b,
        i32(0),
        multicast,
        cute.group_modes(sG, 0, 2),
        cute.group_modes(gG_nkl, 0, 2),
    )
    gSFU_nl = cute.local_tile(tma_tensor_sfb, (tile_mnk[1], 1), (None, None, None))
    mSFG = cute.domain_offset((n_gate_off, 0, 0), tma_tensor_sfb)
    gSFG_nl = cute.local_tile(mSFG, (tile_mnk[1], 1), (None, None, None))
    tUsSFU, tUgSFU = cpasync.tma_partition(
        tma_atom_sfb,
        i32(0),
        multicast,
        cute.group_modes(sSFU, 0, 2),
        cute.group_modes(gSFU_nl, 0, 2),
    )
    tGsSFG, tGgSFG = cpasync.tma_partition(
        tma_atom_sfb,
        i32(0),
        multicast,
        cute.group_modes(sSFG, 0, 2),
        cute.group_modes(gSFG_nl, 0, 2),
    )
    for sf_cycle in cutlass.range(num_sf_cycles, unroll=1):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                local_k_tile = sf_stage * kt_per_pack + k_in_sf
                global_k_tile = sf_cycle * sf_stages * kt_per_pack + local_k_tile
                stage = local_k_tile & (ab_stages - 1)
                cute.arch.mbarrier_wait(b_empty + stage, b_phase)
                fence_smem_refill_acquire()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        b_full + stage, b_bytes + sfb_bytes
                    )
                cute.copy(
                    tma_atom_b,
                    tUgU[(None, tile.n_block, global_k_tile, tile.group)],
                    tUsU[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
                cute.copy(
                    tma_atom_b,
                    tGgG[(None, tile.n_block, global_k_tile, tile.group)],
                    tGsG[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
                cute.copy(
                    tma_atom_sfb,
                    tUgSFU[(None, tile.n_block, global_k_tile, tile.group)],
                    tUsSFU[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
                cute.copy(
                    tma_atom_sfb,
                    tGgSFG[(None, tile.n_block, global_k_tile, tile.group)],
                    tGsSFG[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
                if cutlass.const_expr(stage == ab_stages - 1):
                    b_phase ^= 1
    return b_phase


@cute.jit
def load_a_sfa_swap(
    tma_atom_a,
    tma_atom_sfa,
    tma_tensor_a,
    tma_tensor_sfa,
    sU,
    sG,
    sSFU,
    sSFG,
    tile_mnk,
    tile,
    n_gate_off,
    a_full,
    a_empty,
    a_bytes,
    sfa_bytes,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    a_phase,
):
    i32 = cutlass.Int32
    cluster = cute.make_layout((1, 1, 1))
    multicast = cute.make_layout(cute.slice_(cluster, (0, None, 0)).shape)
    gU_mkl = cute.local_tile(
        tma_tensor_a, cute.slice_(tile_mnk, (None, 0, None)), (None, None, None)
    )
    mG = cute.domain_offset((n_gate_off, 0, 0), tma_tensor_a)
    gG_mkl = cute.local_tile(
        mG, cute.slice_(tile_mnk, (None, 0, None)), (None, None, None)
    )
    tUsU, tUgU = cpasync.tma_partition(
        tma_atom_a,
        i32(0),
        multicast,
        cute.group_modes(sU, 0, 2),
        cute.group_modes(gU_mkl, 0, 2),
    )
    tGsG, tGgG = cpasync.tma_partition(
        tma_atom_a,
        i32(0),
        multicast,
        cute.group_modes(sG, 0, 2),
        cute.group_modes(gG_mkl, 0, 2),
    )
    gSFU_ml = cute.local_tile(tma_tensor_sfa, (tile_mnk[0], 1), (None, None, None))
    mSFG = cute.domain_offset((n_gate_off, 0, 0), tma_tensor_sfa)
    gSFG_ml = cute.local_tile(mSFG, (tile_mnk[0], 1), (None, None, None))
    tUsSFU, tUgSFU = cpasync.tma_partition(
        tma_atom_sfa,
        i32(0),
        multicast,
        cute.group_modes(sSFU, 0, 2),
        cute.group_modes(gSFU_ml, 0, 2),
    )
    tGsSFG, tGgSFG = cpasync.tma_partition(
        tma_atom_sfa,
        i32(0),
        multicast,
        cute.group_modes(sSFG, 0, 2),
        cute.group_modes(gSFG_ml, 0, 2),
    )
    for sf_cycle in cutlass.range(num_sf_cycles, unroll=1):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                local_k_tile = sf_stage * kt_per_pack + k_in_sf
                global_k_tile = sf_cycle * sf_stages * kt_per_pack + local_k_tile
                stage = local_k_tile & (ab_stages - 1)
                cute.arch.mbarrier_wait(a_empty + stage, a_phase)
                fence_smem_refill_acquire()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        a_full + stage, a_bytes + sfa_bytes
                    )
                cute.copy(
                    tma_atom_a,
                    tUgU[(None, tile.m_block, global_k_tile, tile.group)],
                    tUsU[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                cute.copy(
                    tma_atom_a,
                    tGgG[(None, tile.m_block, global_k_tile, tile.group)],
                    tGsG[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                cute.copy(
                    tma_atom_sfa,
                    tUgSFU[(None, tile.m_block, global_k_tile, tile.group)],
                    tUsSFU[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                cute.copy(
                    tma_atom_sfa,
                    tGgSFG[(None, tile.m_block, global_k_tile, tile.group)],
                    tGsSFG[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                )
                if cutlass.const_expr(stage == ab_stages - 1):
                    a_phase ^= 1
    return a_phase


@cute.jit
def load_b_sfb_swap(
    tma_atom_b,
    tma_atom_sfb,
    tma_tensor_b,
    tma_tensor_sfb,
    sB,
    sSFB,
    tile_mnk,
    tile,
    b_full,
    b_empty,
    b_bytes,
    sfb_bytes,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    b_phase,
):
    i32 = cutlass.Int32
    cluster = cute.make_layout((1, 1, 1))
    multicast = cute.make_layout(cute.slice_(cluster, (0, None, 0)).shape)
    mB = cute.domain_offset((tile.m_offset, 0), tma_tensor_b)
    gB_nkl = cute.local_tile(mB, cute.slice_(tile_mnk, (0, None, None)), (None, None))
    tBsB, tBgB = cpasync.tma_partition(
        tma_atom_b,
        i32(0),
        multicast,
        cute.group_modes(sB, 0, 2),
        cute.group_modes(gB_nkl, 0, 2),
    )
    sf_m_off = (tile.m_offset + tile.group * i32(SF_M_ALIGN - 1)) & i32(-SF_M_ALIGN)
    mSFB = cute.domain_offset((sf_m_off, 0, 0), tma_tensor_sfb)
    gSFB_nl = cute.local_tile(mSFB, (tile_mnk[1], 1), (None, None, None))
    tBsSFB, tBgSFB = cpasync.tma_partition(
        tma_atom_sfb,
        i32(0),
        multicast,
        cute.group_modes(sSFB, 0, 2),
        cute.group_modes(gSFB_nl, 0, 2),
    )
    for sf_cycle in cutlass.range(num_sf_cycles):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            global_sf_stage = sf_cycle * sf_stages + sf_stage
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                local_k_tile = sf_stage * kt_per_pack + k_in_sf
                global_k_tile = sf_cycle * sf_stages * kt_per_pack + local_k_tile
                stage = local_k_tile & (ab_stages - 1)
                cute.arch.mbarrier_wait(b_empty + stage, b_phase)
                fence_smem_refill_acquire()
                tx_bytes = b_bytes
                if cutlass.const_expr(k_in_sf == 0):
                    tx_bytes += sfb_bytes
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(b_full + stage, tx_bytes)
                if cutlass.const_expr(k_in_sf == 0):
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB[(None, tile.n_block, global_sf_stage, 0)],
                        tBsSFB[(None, sf_stage)],
                        tma_bar_ptr=b_full + stage,
                    )
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, tile.n_block, global_k_tile)],
                    tBsB[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
                if cutlass.const_expr(stage == ab_stages - 1):
                    b_phase ^= 1
    return b_phase


@cute.jit
def unpack(frg):
    words = cute.recast_tensor(frg, cutlass.Uint32)
    words.store(words.load() * cutlass.Uint32(4))


@cute.jit
def mma(
    tiledmma,
    mma_cfg,
    sf_cfg,
    activation,
    sA,
    sU,
    sG,
    sSFA,
    sSFU,
    sSFG,
    tile_mn,
    bk,
    acc_dtype,
    a_dtype,
    b_dtype,
    a_is_m_major,
    unpack_bits,
    tidx,
    a_full,
    a_empty,
    b_full,
    b_empty,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    a_phase,
    b_phase,
):
    bm, bn = tile_mn
    thr = tiledmma.get_slice(tidx)
    tCrA = tiledmma.make_fragment_A(thr.partition_A(sA)[None, None, None, 0])
    tCrU = tiledmma.make_fragment_B(thr.partition_B(sU)[None, None, None, 0])
    tCrG = tiledmma.make_fragment_B(thr.partition_B(sG)[None, None, None, 0])
    shape_c = tiledmma.partition_shape_C((bm, bn))
    acc_u = cute.make_rmem_tensor(shape_c, acc_dtype)
    acc_g = cute.make_rmem_tensor(shape_c, acc_dtype)
    s2r_a = mma_cfg.make_s2r_a(tiledmma, a_dtype, a_is_m_major)
    s2r_b = mma_cfg.make_s2r_b(tiledmma, b_dtype, False, unpack_bits)
    thr_a, thr_b = s2r_a.get_slice(tidx), s2r_b.get_slice(tidx)
    tCrA_v, tCrU_v, tCrG_v = thr_a.retile(tCrA), thr_b.retile(tCrU), thr_b.retile(tCrG)
    s2r_sfa = sf_cfg.make_s2r_sf(
        sf_cfg.get_layoutSFA_TV(tiledmma), (cute.size(tiledmma.permutation_mnk[0]), 1)
    )
    s2r_sfb = sf_cfg.make_s2r_sf(
        sf_cfg.get_layoutSFB_TV(tiledmma), (cute.size(tiledmma.permutation_mnk[1]), 1)
    )
    thr_sfa, thr_sfb = s2r_sfa.get_slice(tidx), s2r_sfb.get_slice(tidx)
    tCrSFA = sf_cfg.partition_fragment_SFA(
        cute.slice_(sSFA, (None, None, 0)), thr, tidx
    )
    tCrSFA_frg = sf_cfg.make_sfa_ue8m0_view(tCrSFA, bk)
    tCrSFU = sf_cfg.partition_fragment_SFB(
        cute.slice_(sSFU, (None, None, 0)), thr, tidx
    )
    tCrSFU_frg = sf_cfg.make_sfb_ue8m0_view(tCrSFU, bk)
    tCrSFG = sf_cfg.partition_fragment_SFB(
        cute.slice_(sSFG, (None, None, 0)), thr, tidx
    )
    tCrSFG_frg = sf_cfg.make_sfb_ue8m0_view(tCrSFG, bk)
    k_blocks = cute.size(tCrA_v, mode=[2])

    acc_u.fill(0.0)
    acc_g.fill(0.0)
    for _sf_cycle in cutlass.range(0, num_sf_cycles):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                s = (sf_stage * kt_per_pack + k_in_sf) & (ab_stages - 1)
                cute.arch.mbarrier_wait(a_full + s, a_phase)
                if cutlass.const_expr(k_in_sf == 0):
                    cute.copy(
                        s2r_sfa,
                        thr_sfa.partition_S(cute.slice_(sSFA, (None, None, sf_stage))),
                        thr_sfa.retile(tCrSFA),
                    )
                cute.arch.mbarrier_wait(b_full + s, b_phase)
                cute.copy(
                    s2r_sfb,
                    thr_sfb.partition_S(cute.slice_(sSFU, (None, None, s))),
                    thr_sfb.retile(tCrSFU),
                )
                cute.copy(
                    s2r_sfb,
                    thr_sfb.partition_S(cute.slice_(sSFG, (None, None, s))),
                    thr_sfb.retile(tCrSFG),
                )
                tAsA_s = thr_a.partition_S(sA)[None, None, None, s]
                tUsU_s = thr_b.partition_S(sU)[None, None, None, s]
                tGsG_s = thr_b.partition_S(sG)[None, None, None, s]
                for k in cutlass.range_constexpr(0, k_blocks):
                    cute.copy(s2r_a, tAsA_s[None, None, k], tCrA_v[None, None, k])
                    cute.copy(s2r_b, tUsU_s[None, None, k], tCrU_v[None, None, k])
                    cute.copy(s2r_b, tGsG_s[None, None, k], tCrG_v[None, None, k])
                unpack(tCrU)
                unpack(tCrG)
                for k_block in cutlass.range_constexpr(0, k_blocks):
                    cute.gemm(
                        tiledmma,
                        acc_u,
                        [
                            tCrA[None, None, k_block],
                            tCrSFA_frg[None, None, k_block, k_in_sf],
                        ],
                        [tCrU[None, None, k_block], tCrSFU_frg[None, None, k_block, 0]],
                        acc_u,
                    )
                    cute.gemm(
                        tiledmma,
                        acc_g,
                        [
                            tCrA[None, None, k_block],
                            tCrSFA_frg[None, None, k_block, k_in_sf],
                        ],
                        [tCrG[None, None, k_block], tCrSFG_frg[None, None, k_block, 0]],
                        acc_g,
                    )
                fence_smem_read_release()
                cute.arch.mbarrier_arrive(a_empty + s)
                cute.arch.mbarrier_arrive(b_empty + s)
                if cutlass.const_expr(s == ab_stages - 1):
                    a_phase ^= 1
                    b_phase ^= 1

    activation(acc_u, acc_g)
    return acc_u, a_phase, b_phase


@cute.jit
def mma_swap(
    tiledmma,
    mma_cfg,
    sf_cfg,
    activation,
    sU,
    sG,
    sB,
    sSFU,
    sSFG,
    sSFB,
    tile_mn,
    bk,
    acc_dtype,
    a_dtype,
    b_dtype,
    unpack_bits,
    tidx,
    a_full,
    a_empty,
    b_full,
    b_empty,
    num_sf_cycles,
    sf_stages,
    kt_per_pack,
    ab_stages,
    a_phase,
    b_phase,
):
    bm, bn = tile_mn
    thr = tiledmma.get_slice(tidx)
    tCrU = tiledmma.make_fragment_A(thr.partition_A(sU)[None, None, None, 0])
    tCrG = tiledmma.make_fragment_A(thr.partition_A(sG)[None, None, None, 0])
    tCrB = tiledmma.make_fragment_B(thr.partition_B(sB)[None, None, None, 0])
    shape_c = tiledmma.partition_shape_C((bm, bn))
    acc_u = cute.make_rmem_tensor(shape_c, acc_dtype)
    acc_g = cute.make_rmem_tensor(shape_c, acc_dtype)
    s2r_a = mma_cfg.make_s2r_a(tiledmma, a_dtype, False, unpack_bits)
    s2r_b = mma_cfg.make_s2r_b(tiledmma, b_dtype, False)
    thr_a, thr_b = s2r_a.get_slice(tidx), s2r_b.get_slice(tidx)
    tCrU_v, tCrG_v, tCrB_v = thr_a.retile(tCrU), thr_a.retile(tCrG), thr_b.retile(tCrB)
    s2r_sfa = sf_cfg.make_s2r_sf(
        sf_cfg.get_layoutSFA_TV(tiledmma), (cute.size(tiledmma.permutation_mnk[0]), 1)
    )
    s2r_sfb = sf_cfg.make_s2r_sf(
        sf_cfg.get_layoutSFB_TV(tiledmma), (cute.size(tiledmma.permutation_mnk[1]), 1)
    )
    thr_sfa, thr_sfb = s2r_sfa.get_slice(tidx), s2r_sfb.get_slice(tidx)
    tCrSFU = sf_cfg.partition_fragment_SFA(
        cute.slice_(sSFU, (None, None, 0)), thr, tidx
    )
    tCrSFU_frg = sf_cfg.make_sfa_ue8m0_view(tCrSFU, bk)
    tCrSFG = sf_cfg.partition_fragment_SFA(
        cute.slice_(sSFG, (None, None, 0)), thr, tidx
    )
    tCrSFG_frg = sf_cfg.make_sfa_ue8m0_view(tCrSFG, bk)
    tCrSFB = sf_cfg.partition_fragment_SFB(
        cute.slice_(sSFB, (None, None, 0)), thr, tidx
    )
    tCrSFB_frg = sf_cfg.make_sfb_ue8m0_view(tCrSFB, bk)
    k_blocks = cute.size(tCrU_v, mode=[2])

    acc_u.fill(0.0)
    acc_g.fill(0.0)
    for _sf_cycle in cutlass.range(0, num_sf_cycles):
        for sf_stage in cutlass.range_constexpr(sf_stages):
            for k_in_sf in cutlass.range_constexpr(kt_per_pack):
                s = (sf_stage * kt_per_pack + k_in_sf) & (ab_stages - 1)
                cute.arch.mbarrier_wait(a_full + s, a_phase)
                cute.copy(
                    s2r_sfa,
                    thr_sfa.partition_S(cute.slice_(sSFU, (None, None, s))),
                    thr_sfa.retile(tCrSFU),
                )
                cute.copy(
                    s2r_sfa,
                    thr_sfa.partition_S(cute.slice_(sSFG, (None, None, s))),
                    thr_sfa.retile(tCrSFG),
                )
                cute.arch.mbarrier_wait(b_full + s, b_phase)
                if cutlass.const_expr(k_in_sf == 0):
                    cute.copy(
                        s2r_sfb,
                        thr_sfb.partition_S(cute.slice_(sSFB, (None, None, sf_stage))),
                        thr_sfb.retile(tCrSFB),
                    )
                tUsU_s = thr_a.partition_S(sU)[None, None, None, s]
                tGsG_s = thr_a.partition_S(sG)[None, None, None, s]
                tBsB_s = thr_b.partition_S(sB)[None, None, None, s]
                for k in cutlass.range_constexpr(0, k_blocks):
                    cute.copy(s2r_a, tUsU_s[None, None, k], tCrU_v[None, None, k])
                    cute.copy(s2r_a, tGsG_s[None, None, k], tCrG_v[None, None, k])
                    cute.copy(s2r_b, tBsB_s[None, None, k], tCrB_v[None, None, k])
                unpack(tCrU)
                unpack(tCrG)
                for k_block in cutlass.range_constexpr(0, k_blocks):
                    cute.gemm(
                        tiledmma,
                        acc_u,
                        [tCrU[None, None, k_block], tCrSFU_frg[None, None, k_block, 0]],
                        [
                            tCrB[None, None, k_block],
                            tCrSFB_frg[None, None, k_block, k_in_sf],
                        ],
                        acc_u,
                    )
                    cute.gemm(
                        tiledmma,
                        acc_g,
                        [tCrG[None, None, k_block], tCrSFG_frg[None, None, k_block, 0]],
                        [
                            tCrB[None, None, k_block],
                            tCrSFB_frg[None, None, k_block, k_in_sf],
                        ],
                        acc_g,
                    )
                fence_smem_read_release()
                cute.arch.mbarrier_arrive(a_empty + s)
                cute.arch.mbarrier_arrive(b_empty + s)
                if cutlass.const_expr(s == ab_stages - 1):
                    a_phase ^= 1
                    b_phase ^= 1

    activation(acc_u, acc_g)
    return acc_u, a_phase, b_phase


_DEFAULT_QCFG = QuantConst()


class CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1:
    def __init__(self, cfg, grid_x, qcfg=_DEFAULT_QCFG, *, use_tma_gather4=False):
        self.cfg = cfg
        self.grid_x = grid_x
        self.qcfg = qcfg
        self.use_tma_gather4 = use_tma_gather4
        self.epi_q = EPI_CONFIGS[cfg.epi.METHOD](
            cutlass.Float8E4M3FN,
            cfg.mma_threads,
            store_threads=cfg.epi.num_store_threads,
        )
        self.mma = cfg.mma
        self.sf = cfg.load_sf
        bk = cfg.TILE[2]
        swap = cfg.mma.swap_ab
        group_extent = cfg.TILE[0] if swap else cfg.TILE[1]
        assert group_extent == GRANK_A, (
            f"{'bm' if swap else 'bn'} {group_extent} != grank_a {GRANK_A}: one work item must own "
            f"a whole quant group, or amax would have to reduce across CTAs"
        )
        atoms_m = cfg.TILE[0] // cfg.mma.num_warp_m // ATOM_MNK[0]
        assert atoms_m == 1, (
            f"bm {cfg.TILE[0]} over {cfg.mma.num_warp_m} M-warps gives {atoms_m} atoms per thread in "
            f"M; epi_quant_s2r_stg's mrows=2 slices one atom, so two rows would fold into one amax"
        )
        kt_fine = (
            self.sf.k_tiles_per_pack_a(bk) if swap else self.sf.k_tiles_per_pack_b(bk)
        )
        assert kt_fine == 1, (
            f"tile-K {bk} puts {kt_fine} k-tiles in one fine-side SF pack; that side shares the A/B "
            f"ring and needs exactly one"
        )
        kt_per_coarse_cycle = (
            self.sf.sfb_stages(cfg.ab_stage, bk) * self.sf.k_tiles_per_pack_b(bk)
            if swap
            else self.sf.sfa_stages(cfg.ab_stage, bk) * self.sf.k_tiles_per_pack_a(bk)
        )
        assert kt_per_coarse_cycle % cfg.ab_stage == 0, (
            f"the A/B ring of {cfg.ab_stage} does not divide the {kt_per_coarse_cycle} k-tiles of one "
            f"coarse-SF cycle; every stage index in the k-loop is a trace-time constant that has to "
            f"repeat with that cycle"
        )

    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gB_u8: cute.Tensor,
        gSFA_u8: cute.Tensor,
        gSFB_u8: cute.Tensor,
        gD: cute.Tensor,
        gSFQ_u8: cute.Tensor,
        offsets: cute.Tensor,
        stream,
        gMap=None,
    ):
        cfg = self.cfg
        tiledmma = cfg.mma.make_tiled_mma(cfg.TILE)
        tiled_r2s = cfg.epi.make_tiled_r2s(tiledmma)
        tiled_r2s_q = self.epi_q.make_tiled_r2s(tiledmma)
        gB_e = cute.recast_tensor(gB_u8, cutlass.Float4E2M1FN)
        E, N2, K = (
            cute.size(gB_e, mode=[0]),
            cute.size(gB_e, mode=[1]),
            cute.size(gB_e, mode=[2]),
        )
        # b carries both projections: [0,N2/2) is up, [N2/2,N2) is gate
        gW = cute.make_tensor(
            gB_e.iterator, cute.make_layout((N2, K, E), stride=(K, 1, N2 * K))
        )
        sf_dtype = cfg.load_sf.sf_dtype
        # Size the packed scale extent in the TMA operand's element units.
        m_padded_sf = cute.size(cute.recast_tensor(gSFA_u8, sf_dtype), mode=[1])
        swap = cfg.mma.swap_ab
        gather = gMap is not None
        # A is the slot, not the tensor: swapping puts the weights (and their fine SF) on A
        t_a, t_b = (gW, gA) if swap else (gA, gW)
        tok_ptr = cute.recast_ptr(gSFA_u8.iterator, dtype=sf_dtype)
        wgt_ptr = cute.recast_ptr(gSFB_u8.iterator, dtype=sf_dtype)
        if cutlass.const_expr(swap):
            gSFA = cute.make_tensor(wgt_ptr, self.sf.deduce_sfa_layout(N2, K, E))
            gSFB = (
                gSFA_u8
                if cutlass.const_expr(gather)
                else cute.make_tensor(
                    tok_ptr, self.sf.deduce_sfb_layout(m_padded_sf, K, 1)
                )
            )
        else:
            gSFA = (
                gSFA_u8
                if cutlass.const_expr(gather)
                else cute.make_tensor(
                    tok_ptr, self.sf.deduce_sfa_layout(m_padded_sf, K, 1)
                )
            )
            gSFB = cute.make_tensor(wgt_ptr, self.sf.deduce_sfb_layout(N2, K, E))
        a_layout = cutlass.utils.LayoutEnum.from_tensor(t_a)
        b_layout = cutlass.utils.LayoutEnum.from_tensor(t_b)
        assert a_layout.is_k_major_a() and b_layout.is_k_major_b(), (
            "LoadABConfig is k-major only"
        )
        a_smem = cfg.load_ab.make_smem_layout_a()
        b_smem = cfg.load_ab.make_smem_layout_b()
        epi_smem = cfg.epi.make_smem_layout(cfg.TILE)
        epi_q_smem = self.epi_q.make_smem_layout(cfg.TILE)
        self.a_is_m_major = a_layout.is_m_major_a()

        bm, bn, bk = cfg.TILE[0], cfg.TILE[1], cfg.TILE[2]
        sfa_stages = cfg.load_sf.sfa_stages(cfg.ab_stage, bk)
        sfb_stages = cfg.load_sf.sfb_stages(cfg.ab_stage, bk)
        sfa_smem = cfg.load_sf.make_smem_layout_sfa(bm, sfa_stages)
        sfb_smem = cfg.load_sf.make_smem_layout_sfb(bn, sfb_stages)

        tma_atom_a, tma_tensor_a, tma_atom_sfa, tma_tensor_sfa = None, None, None, None
        tma_atom_b, tma_tensor_b, tma_atom_sfb, tma_tensor_sfb = None, None, None, None
        if cutlass.const_expr(not gather or swap):
            tma_atom_a, tma_tensor_a = cfg.load_ab.make_tma_atom_a(t_a, a_smem)
            tma_atom_sfa, tma_tensor_sfa = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                gSFA,
                cute.slice_(sfa_smem, (None, None, 0)),
                (bm, 1),
                num_multicast=1,
            )
        if cutlass.const_expr(not gather or not swap):
            tma_atom_b, tma_tensor_b = cfg.load_ab.make_tma_atom_b(t_b, b_smem)
            tma_atom_sfb, tma_tensor_sfb = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                gSFB,
                cute.slice_(sfb_smem, (None, None, 0)),
                (bn, 1),
                num_multicast=1,
            )
        gather_a, gather_copy, gather_sf = None, None, None
        if cutlass.const_expr(gather):
            if cutlass.const_expr(self.use_tma_gather4):
                tma_atom_a, tma_tensor_a = make_gather4_tma_atom(gA, gMap, a_smem, bk)
            else:
                gather_a = cute.make_copy_atom(
                    cpasync.CopyG2SOp(), cutlass.Float8E4M3FN, num_bits_per_copy=128
                )
                gather_copy = cute.make_tiled_copy_tv(
                    gather_a,
                    cute.make_ordered_layout((4, 8), order=(1, 0)),
                    cute.make_layout((1, 16)),
                )
            gather_sf = cute.make_copy_atom(
                cpasync.CopyG2SOp(), cutlass.Int32, num_bits_per_copy=32
            )

        # the gated side is whichever one carries the problem's N; the other is the shared tokens
        gate_smem = a_smem if cutlass.const_expr(swap) else b_smem
        gate_sf_smem = sfa_smem if cutlass.const_expr(swap) else sfb_smem
        solo_smem = b_smem if cutlass.const_expr(swap) else a_smem
        gate_dtype = (
            cfg.load_ab.a_smem_dtype
            if cutlass.const_expr(swap)
            else cfg.load_ab.b_smem_dtype
        )
        solo_dtype = (
            cfg.load_ab.b_smem_dtype
            if cutlass.const_expr(swap)
            else cfg.load_ab.a_smem_dtype
        )
        coarse_sf_smem = sfb_smem if cutlass.const_expr(swap) else sfa_smem
        gate_sf_bytes = cute.size_in_bytes(
            sf_dtype, cute.slice_(gate_sf_smem, (None, None, 0))
        )
        coarse_sf_bytes = cute.size_in_bytes(
            sf_dtype, cute.slice_(coarse_sf_smem, (None, None, 0))
        )
        self.a_bytes = (
            2 * cfg.load_ab.tma_bytes_a
            if cutlass.const_expr(swap)
            else cfg.load_ab.tma_bytes_a
        )
        self.sfa_bytes = (
            2 * gate_sf_bytes if cutlass.const_expr(swap) else coarse_sf_bytes
        )
        self.b_bytes = (
            cfg.load_ab.tma_bytes_b
            if cutlass.const_expr(swap)
            else 2 * cfg.load_ab.tma_bytes_b
        )
        self.sfb_bytes = (
            coarse_sf_bytes if cutlass.const_expr(swap) else 2 * gate_sf_bytes
        )

        # what the store method does not use is not allocated
        epi_empty_bars = cfg.epi.num_empty_barriers
        epi_elems = cute.cosize(epi_smem) if cfg.owns_epi_smem else 0
        # one f32 per row per N-warp: a quant group is split across warps, which shfl cannot cross
        xchg_elems = (
            cfg.TILE[0] * cfg.mma.num_warp_n
            if self.epi_q.quant_at is QuantPoint.BEFORE_R2S
            else 0
        )

        @cute.struct
        class SharedStorage:
            xchg: cute.struct.MemRange[cfg.ACC, xchg_elems]
            a_full: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            a_empty: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            b_full: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            b_empty: cute.struct.MemRange[cfg.I64, cfg.ab_stage]
            epi_empty: cute.struct.MemRange[cfg.I64, epi_empty_bars]
            sfull: cute.struct.MemRange[cfg.I64, cfg.sched_stages]
            sempty: cute.struct.MemRange[cfg.I64, cfg.sched_stages]
            work: cute.struct.MemRange[cfg.I32, cfg.sched_stages * cfg.fields]
            sA: cute.struct.Align[
                cute.struct.MemRange[solo_dtype, cute.cosize(solo_smem)], 128
            ]
            sU: cute.struct.Align[
                cute.struct.MemRange[gate_dtype, cute.cosize(gate_smem)], 128
            ]
            sG: cute.struct.Align[
                cute.struct.MemRange[gate_dtype, cute.cosize(gate_smem)], 128
            ]
            sSFU: cute.struct.Align[
                cute.struct.MemRange[cfg.load_sf.sf_dtype, cute.cosize(gate_sf_smem)],
                128,
            ]
            sSFG: cute.struct.Align[
                cute.struct.MemRange[cfg.load_sf.sf_dtype, cute.cosize(gate_sf_smem)],
                128,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cfg.load_sf.sf_dtype, cute.cosize(coarse_sf_smem)],
                128,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[cfg.epi.out_dtype, epi_elems], 128
            ]

        # keep the analytic cost model honest against the struct the kernel really allocates
        smem_size = SharedStorage.size_in_bytes()  # type: ignore[attr-defined]
        assert cfg.smem_bytes <= smem_size <= cfg.smem_bytes + cfg.MBAR_RESERVE, (
            f"smem model {cfg.smem_bytes} B vs allocated {smem_size} B"
        )

        self.storage = SharedStorage
        self.kernel(
            tiledmma,
            tiled_r2s,
            tiled_r2s_q,
            tma_atom_a,
            tma_atom_b,
            tma_atom_sfa,
            tma_atom_sfb,
            tma_tensor_a,
            tma_tensor_b,
            tma_tensor_sfa,
            tma_tensor_sfb,
            gD,
            gSFQ_u8,
            offsets,
            a_smem,
            b_smem,
            sfa_smem,
            sfb_smem,
            epi_smem,
            epi_q_smem,
            gA,
            gSFA_u8,
            gMap,
            gather_a,
            gather_copy,
            gather_sf,
        ).launch(
            grid=[self.grid_x, 1, 1],
            block=[cfg.threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=cfg.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiledmma,
        tiled_r2s,
        tiled_r2s_q,
        tma_atom_a,
        tma_atom_b,
        tma_atom_sfa,
        tma_atom_sfb,
        tma_tensor_a,
        tma_tensor_b,
        tma_tensor_sfa,
        tma_tensor_sfb,
        gD: cute.Tensor,
        gSFQ_u8: cute.Tensor,
        offsets: cute.Tensor,
        a_smem,
        b_smem,
        sfa_smem,
        sfb_smem,
        epi_smem,
        epi_q_smem,
        gA,
        gSF,
        gMap,
        gather_a,
        gather_copy,
        gather_sf,
    ):
        cfg = self.cfg
        epi_empty_bars = cfg.epi.num_empty_barriers
        i32 = cutlass.Int32
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        bm, bn, bk = cfg.TILE[0], cfg.TILE[1], cfg.TILE[2]
        swap = cfg.mma.swap_ab
        gather = gMap is not None
        # the scheduler and gD stay in problem space; only the buffers and the MMA are swapped
        pm, pn = (bn, bm) if cutlass.const_expr(swap) else (bm, bn)
        M, N = cute.size(gD, mode=[0]), cute.size(gD, mode=[1])
        # the packed SFA is int32 [pack, token]; addressing its bytes needs the third mode explicit
        sfq_m_padded = cute.size(gSFQ_u8, mode=[1]) // UE8M0_PACK_NUM
        gSFQ = cute.make_tensor(
            gSFQ_u8.iterator,
            cute.make_layout(
                (cute.size(gSFQ_u8, mode=[0]), sfq_m_padded, UE8M0_PACK_NUM),
                stride=(UE8M0_PACK_NUM * sfq_m_padded, UE8M0_PACK_NUM, 1),
            ),
        )
        K = cute.size(gA, mode=[1])
        num_groups = cute.size(offsets, mode=[0]) - 1
        num_n_blocks = ceil_div(N, pn)
        if cutlass.const_expr(swap):
            # the mirror itself: no data moves, D is just read as its own transpose
            gD_t = cute.make_tensor(
                gD.iterator, cute.make_layout((N, M), stride=(1, N))
            )
        # the coarse SF side owns the outer cycle, and the swap is what decides which side that is
        grank_c = self.sf.grank_b if cutlass.const_expr(swap) else self.sf.grank_a
        kt_per_pack_c = (
            self.sf.k_tiles_per_pack_b(bk)
            if cutlass.const_expr(swap)
            else self.sf.k_tiles_per_pack_a(bk)
        )
        sf_stages = (
            self.sf.sfb_stages(cfg.ab_stage, bk)
            if cutlass.const_expr(swap)
            else self.sf.sfa_stages(cfg.ab_stage, bk)
        )
        # whole cycles only, so a short final one never leaves the consumer waiting
        num_sf_cycles = ceil_div(K, grank_c * self.sf.PACK_NSF * sf_stages)

        smem = cutlass.utils.SmemAllocator()
        stg = smem.allocate(self.storage)
        gate_smem = a_smem if cutlass.const_expr(swap) else b_smem
        solo_smem = b_smem if cutlass.const_expr(swap) else a_smem
        gate_sf_smem = sfa_smem if cutlass.const_expr(swap) else sfb_smem
        coarse_sf_smem = sfb_smem if cutlass.const_expr(swap) else sfa_smem
        sA = stg.sA.get_tensor(solo_smem.outer, swizzle=solo_smem.inner)
        sU = stg.sU.get_tensor(gate_smem.outer, swizzle=gate_smem.inner)
        sG = stg.sG.get_tensor(gate_smem.outer, swizzle=gate_smem.inner)
        sSFU = stg.sSFU.get_tensor(gate_sf_smem)
        sSFG = stg.sSFG.get_tensor(gate_sf_smem)
        sSFA = stg.sSFA.get_tensor(coarse_sf_smem)
        if cutlass.const_expr(cfg.epi.HAS_R2S):
            if cutlass.const_expr(cfg.union_smem):
                sC_stages = cute.make_tensor(
                    cute.recast_ptr(stg.sA.data_ptr(), dtype=cfg.epi.out_dtype),
                    epi_smem,
                )
            else:
                sC_stages = stg.sC.get_tensor(epi_smem.outer, swizzle=epi_smem.inner)
            # one epilogue stage today; the index rotates once there are more
            sC = cute.slice_(sC_stages, (None, None, 0))
        if cutlass.const_expr(self.epi_q.quant_at is QuantPoint.BEFORE_R2S):
            sD = cute.slice_(
                cute.make_tensor(
                    cute.recast_ptr(stg.sA.data_ptr(), dtype=cutlass.Float8E4M3FN),
                    epi_q_smem,
                ),
                (None, None, 0),
            )
            xchg = stg.xchg.get_tensor(cute.make_layout(bm * cfg.mma.num_warp_n))
        a_full, a_empty = stg.a_full.data_ptr(), stg.a_empty.data_ptr()
        b_full, b_empty = stg.b_full.data_ptr(), stg.b_empty.data_ptr()
        # a zero-length MemRange yields the next field's address, so an unused handle stays None
        epi_empty = (
            stg.epi_empty.data_ptr() if cutlass.const_expr(epi_empty_bars > 0) else None
        )
        sfull, sempty = stg.sfull.data_ptr(), stg.sempty.data_ptr()
        sWork = stg.work.get_tensor(cute.make_layout((cfg.sched_stages, cfg.fields)))

        if warp_idx == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(cfg.ab_stage):
                    cute.arch.mbarrier_init(
                        a_full + s, 32 if cutlass.const_expr(gather and not swap) else 1
                    )
                    cute.arch.mbarrier_init(a_empty + s, cfg.mma_threads)
                    cute.arch.mbarrier_init(
                        b_full + s, 32 if cutlass.const_expr(gather and swap) else 1
                    )
                    cute.arch.mbarrier_init(b_empty + s, cfg.mma_threads)
                for s in cutlass.range_constexpr(epi_empty_bars):
                    cute.arch.mbarrier_init(
                        epi_empty + s, cfg.epi.empty_barrier_arrivals
                    )
                for s in cutlass.range_constexpr(cfg.sched_stages):
                    cute.arch.mbarrier_init(sfull + s, 1)
                    cute.arch.mbarrier_init(sempty + s, cfg.num_sched_consumers)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        swap_threads_m = cfg.epi.s2g_threads_n(cfg.TILE)
        swap_n_store = cfg.epi.num_store_threads
        quant_threads_n = self.epi_q.s2g_threads_n(cfg.TILE)
        # Build tiled S2R before runtime role branches so EpiConfig never becomes a carried Meta value.
        tiled_s2r = cfg.epi.make_tiled_s2r(cfg.TILE)
        tiled_s2r_q = self.epi_q.make_tiled_s2r(cfg.TILE)

        if cfg.is_prod_wg(warp_idx):
            cute.arch.setmaxregister_decrease(cfg.reg_prod)

            if warp_idx == cfg.sched_warp:
                sched = moe_scheduler.MoeTileScheduler.create(
                    pm, num_groups, num_n_blocks, self.grid_x, bidx, offsets
                )
                prod = moe_scheduler.MoeSchedProducer.create(cfg.sched_stages)
                has, e, m_tile, n_tile, m_off, m_bnd = sched.get_next_block(offsets)
                while has:
                    # published in the kernel's own axes, so no consumer carries a swap of its own
                    if cutlass.const_expr(swap):
                        m_tile, n_tile = n_tile, m_tile
                    prod.publish(
                        sWork,
                        sfull,
                        sempty,
                        moe_scheduler.MoeWorkTile(
                            m_tile, n_tile, e, m_off, m_bnd, i32(1)
                        ),
                    )
                    has, e, m_tile, n_tile, m_off, m_bnd = sched.get_next_block(offsets)
                prod.publish_sentinel(sWork, sfull, sempty)

            if warp_idx == cfg.load_warp_0:
                if cutlass.const_expr(cfg.enable_pdl and not swap):
                    cute.arch.griddepcontrol_wait()
                cons = moe_scheduler.MoeSchedConsumer.create(cfg.sched_stages)
                tile = cons.get_next_tile(sWork, sfull, sempty)
                a_phase, epi_empty_phase = i32(1), i32(1)
                while tile.valid != i32(0):
                    if cutlass.const_expr(cfg.union_smem):
                        cute.arch.mbarrier_wait(epi_empty, epi_empty_phase)
                        epi_empty_phase ^= 1
                    if cutlass.const_expr(swap):
                        a_phase = load_a_sfa_swap(
                            tma_atom_a,
                            tma_atom_sfa,
                            tma_tensor_a,
                            tma_tensor_sfa,
                            sU,
                            sG,
                            sSFU,
                            sSFG,
                            cfg.TILE,
                            tile,
                            N,
                            a_full,
                            a_empty,
                            self.a_bytes,
                            self.sfa_bytes,
                            num_sf_cycles,
                            sf_stages,
                            kt_per_pack_c,
                            cfg.ab_stage,
                            a_phase,
                        )
                    elif cutlass.const_expr(gather):
                        a_phase = load_tokens(
                            gather_a,
                            gather_sf,
                            gather_copy,
                            gA,
                            gSF,
                            gMap,
                            sA,
                            sSFA,
                            cfg.TILE,
                            tile,
                            a_full,
                            a_empty,
                            num_sf_cycles,
                            sf_stages,
                            kt_per_pack_c,
                            cfg.ab_stage,
                            a_phase,
                            False,
                            tma_atom_a if self.use_tma_gather4 else None,
                            tma_tensor_a if self.use_tma_gather4 else None,
                        )
                    else:
                        a_phase = load_a_sfa(
                            tma_atom_a,
                            tma_atom_sfa,
                            tma_tensor_a,
                            tma_tensor_sfa,
                            sA,
                            sSFA,
                            cfg.TILE,
                            tile,
                            a_full,
                            a_empty,
                            self.a_bytes,
                            self.sfa_bytes,
                            num_sf_cycles,
                            sf_stages,
                            kt_per_pack_c,
                            cfg.ab_stage,
                            a_phase,
                        )
                    tile = cons.get_next_tile(sWork, sfull, sempty)
                # Retire this warp's own cp.async copies before it exits: they complete only through
                # cp.async.mbarrier.arrive.noinc, and exiting with copies in flight is undefined in PTX.
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)

            if warp_idx == cfg.load_warp_1:
                if cutlass.const_expr(cfg.enable_pdl and swap):
                    cute.arch.griddepcontrol_wait()
                cons = moe_scheduler.MoeSchedConsumer.create(cfg.sched_stages)
                tile = cons.get_next_tile(sWork, sfull, sempty)
                b_phase, epi_empty_phase = i32(1), i32(1)
                while tile.valid != i32(0):
                    if cutlass.const_expr(cfg.union_smem):
                        cute.arch.mbarrier_wait(epi_empty, epi_empty_phase)
                        epi_empty_phase ^= 1
                    if cutlass.const_expr(swap):
                        if cutlass.const_expr(gather):
                            b_phase = load_tokens(
                                gather_a,
                                gather_sf,
                                gather_copy,
                                gA,
                                gSF,
                                gMap,
                                sA,
                                sSFA,
                                cfg.TILE,
                                tile,
                                b_full,
                                b_empty,
                                num_sf_cycles,
                                sf_stages,
                                kt_per_pack_c,
                                cfg.ab_stage,
                                b_phase,
                                True,
                            )
                        else:
                            b_phase = load_b_sfb_swap(
                                tma_atom_b,
                                tma_atom_sfb,
                                tma_tensor_b,
                                tma_tensor_sfb,
                                sA,
                                sSFA,
                                cfg.TILE,
                                tile,
                                b_full,
                                b_empty,
                                self.b_bytes,
                                self.sfb_bytes,
                                num_sf_cycles,
                                sf_stages,
                                kt_per_pack_c,
                                cfg.ab_stage,
                                b_phase,
                            )
                    else:
                        b_phase = load_b_sfb(
                            tma_atom_b,
                            tma_atom_sfb,
                            tma_tensor_b,
                            tma_tensor_sfb,
                            sU,
                            sG,
                            sSFU,
                            sSFG,
                            cfg.TILE,
                            tile,
                            N,
                            b_full,
                            b_empty,
                            self.b_bytes,
                            self.sfb_bytes,
                            num_sf_cycles,
                            sf_stages,
                            kt_per_pack_c,
                            cfg.ab_stage,
                            b_phase,
                        )
                    tile = cons.get_next_tile(sWork, sfull, sempty)
                # Retire this warp's own cp.async copies before it exits: they complete only through
                # cp.async.mbarrier.arrive.noinc, and exiting with copies in flight is undefined in PTX.
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)

        else:
            cute.arch.setmaxregister_increase(cfg.reg_math)
            thr = tiledmma.get_slice(tidx)
            thr_r2s = tiled_r2s.get_slice(tidx)
            thr_r2s_q = tiled_r2s_q.get_slice(tidx)
            if cutlass.const_expr(cfg.epi.HAS_R2S):
                thr_s2r = tiled_s2r.get_slice(tidx)
                thr_s2r_q = tiled_s2r_q.get_slice(tidx)
            warp_n = (tidx // 32) // cfg.mma.num_warp_m
            if cutlass.const_expr(cfg.enable_pdl):
                cute.arch.griddepcontrol_wait()
            a_phase, b_phase = i32(0), i32(0)
            cons = moe_scheduler.MoeSchedConsumer.create(cfg.sched_stages)
            tile = cons.get_next_tile(sWork, sfull, sempty)
            while tile.valid != i32(0):
                if cutlass.const_expr(swap):
                    acc, a_phase, b_phase = mma_swap(
                        tiledmma,
                        self.mma,
                        self.sf,
                        cfg.activation,
                        sU,
                        sG,
                        sA,
                        sSFU,
                        sSFG,
                        sSFA,
                        (bm, bn),
                        bk,
                        cfg.ACC,
                        cfg.load_ab.a_smem_dtype,
                        cfg.load_ab.b_dtype,
                        cfg.load_ab.a_unpack_bits,
                        tidx,
                        a_full,
                        a_empty,
                        b_full,
                        b_empty,
                        num_sf_cycles,
                        sf_stages,
                        kt_per_pack_c,
                        cfg.ab_stage,
                        a_phase,
                        b_phase,
                    )
                else:
                    acc, a_phase, b_phase = mma(
                        tiledmma,
                        self.mma,
                        self.sf,
                        cfg.activation,
                        sA,
                        sU,
                        sG,
                        sSFA,
                        sSFU,
                        sSFG,
                        (bm, bn),
                        bk,
                        cfg.ACC,
                        cfg.load_ab.a_dtype,
                        cfg.load_ab.b_smem_dtype,
                        self.a_is_m_major,
                        cfg.load_ab.b_unpack_bits,
                        tidx,
                        a_full,
                        a_empty,
                        b_full,
                        b_empty,
                        num_sf_cycles,
                        sf_stages,
                        kt_per_pack_c,
                        cfg.ab_stage,
                        a_phase,
                        b_phase,
                    )
                if cutlass.const_expr(cfg.enable_pdl):
                    next_tile = cons.get_next_tile(sWork, sfull, sempty)
                    if next_tile.valid == i32(0):
                        cute.arch.griddepcontrol_launch_dependents()
                if cutlass.const_expr(swap):
                    moe_epilogue.store_wg_q1_swap(
                        acc,
                        thr_r2s,
                        thr_s2r,
                        sC,
                        gD_t,
                        gSFQ,
                        tile,
                        (bm, bn),
                        cfg.epi.out_dtype,
                        self.qcfg,
                        cfg.epi_bar_id,
                        cfg.mma_threads,
                        SF_M_ALIGN,
                        UE8M0_PACK_NUM,
                        tidx,
                        swap_threads_m,
                        swap_n_store,
                    )
                else:
                    if cutlass.const_expr(self.epi_q.quant_at is QuantPoint.BEFORE_R2S):
                        store_wg_q1_before_r2s(
                            self.epi_q,
                            acc,
                            thr,
                            thr_r2s_q,
                            thr_s2r_q,
                            sD,
                            xchg,
                            warp_n,
                            cfg.mma.num_warp_n,
                            gD,
                            gSFQ,
                            tile,
                            (bm, bn),
                            cfg.epi.out_dtype,
                            self.qcfg,
                            epi_empty,
                            cfg.epi_bar_id,
                            cfg.mma_threads,
                            SF_M_ALIGN,
                            UE8M0_PACK_NUM,
                        )
                    else:
                        store_wg_q1_after_s2r(
                            self.epi_q,
                            acc,
                            thr_r2s,
                            thr_s2r,
                            sC,
                            gD,
                            gSFQ,
                            tile,
                            (bm, bn),
                            cfg.epi.out_dtype,
                            self.qcfg,
                            epi_empty,
                            cfg.epi_bar_id,
                            cfg.mma_threads,
                            SF_M_ALIGN,
                            UE8M0_PACK_NUM,
                            quant_threads_n,
                        )
                if cutlass.const_expr(cfg.enable_pdl):
                    tile = next_tile
                else:
                    tile = cons.get_next_tile(sWork, sfull, sempty)


class CuteDslSm120MoeMxfp8Mxfp4Fc1ActQ1SplitK:
    def __init__(self, activation):
        self.activation = activation
        self.TILE = (32, 8, 128)
        self.epi_tile = (128, 8, 128)
        self.ab_stage, self.split_k = 2, 2
        self.num_warp_m, self.num_warp_k = 2, 4
        self.threads = 32 * self.num_warp_m * self.num_warp_k
        self.swizzle_a, self.swizzle_b = (2, 4, 3), (3, 4, 3)
        self.copy_bits_a, self.copy_bits_b, self.copy_bits_sf = 128, 32, 32
        self.a_copy_threads = ceil_div(
            self.TILE[0] * (self.TILE[2] >> 1), self.copy_bits_a >> 3
        )
        store_threads = WgQuantSwapEpiConfig.store_threads_for(
            cutlass.BFloat16, self.epi_tile
        )
        self.epi = WgQuantSwapEpiConfig(
            cutlass.BFloat16, self.threads, store_threads=store_threads
        )
        self.qcfg = QuantConst()

    def make_tiled_mma(self):
        op = warp.MmaMXF8F6F4Op(
            cutlass.Float4E2M1FN,
            cutlass.Float8E4M3FN,
            cutlass.Float32,
            cutlass.Float8E8M0FNU,
        )
        warp_layout = cute.make_ordered_layout(
            (self.num_warp_m, 1, self.num_warp_k), order=(0, 1, 2)
        )
        return cute.make_tiled_mma(op, warp_layout, permutation_mnk=self.TILE)

    def make_smem_layouts(self):
        bm, bn, bk = self.TILE
        packed_k = bk >> 1
        a_smem = cute.make_composed_layout(
            cute.make_swizzle(*self.swizzle_a),
            0,
            cute.make_layout(
                (bm, packed_k, self.ab_stage), stride=(packed_k, 1, bm * packed_k)
            ),
        )
        b_smem = cute.make_composed_layout(
            cute.make_swizzle(*self.swizzle_b),
            0,
            cute.make_layout((bn, bk, self.ab_stage), stride=(bk, 1, bn * bk)),
        )
        sfa_smem = cute.make_layout((bm, 1, self.ab_stage))
        sfb_smem = cute.make_layout((bn, self.ab_stage))
        partial_smem = cute.make_layout((bm, self.num_warp_k, 2))
        assert cute.size_in_bytes(cutlass.Float32, partial_smem) <= cute.size_in_bytes(
            cutlass.Uint8, a_smem.outer
        )
        return a_smem, b_smem, sfa_smem, sfb_smem, partial_smem

    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gB_u8: cute.Tensor,
        gSFA: cute.Tensor,
        gSFB: cute.Tensor,
        gD: cute.Tensor,
        gSFQ: cute.Tensor,
        offsets: cute.Tensor,
        gMap: cute.Tensor,
        gP: cute.Tensor,
        stream,
    ):
        a_smem, b_smem, sfa_smem, sfb_smem, partial_smem = self.make_smem_layouts()
        epi_smem = self.epi.make_smem_layout(self.epi_tile)

        @cute.struct
        class PartialStorage:
            sU: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, cute.cosize(a_smem.outer)], 128
            ]
            sG: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, cute.cosize(a_smem.outer)], 128
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, cute.cosize(b_smem.outer)],
                128,
            ]
            sSFU: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, cute.cosize(sfa_smem)], 128
            ]
            sSFG: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, cute.cosize(sfa_smem)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, cute.cosize(sfb_smem)], 128
            ]

        @cute.struct
        class ReductionStorage:
            sC: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(epi_smem)], 128
            ]

        self.storage, self.reduction_storage = PartialStorage, ReductionStorage
        tiledmma = self.make_tiled_mma()
        tiled_s2r = self.epi.make_tiled_s2r(self.epi_tile)
        R, N = cute.size(gD, mode=[0]), cute.size(gD, mode=[1])
        self.splitK(
            gB_u8,
            gA,
            gSFB,
            gSFA,
            offsets,
            gMap,
            gP,
            tiledmma,
            a_smem,
            b_smem,
            sfa_smem,
            sfb_smem,
            partial_smem,
        ).launch(
            grid=(R * ceil_div(N, self.TILE[0]) * self.split_k, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )
        self.reduceK(gP, gD, gSFQ, offsets, tiled_s2r, epi_smem).launch(
            grid=(R * ceil_div(N, self.epi_tile[0]), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def make_smem_view(self, base, layout, dtype: cutlass.Constexpr):
        view = cute.recast_tensor(cute.make_tensor(base, layout.outer), dtype)
        return cute.make_tensor(
            cute.recast_ptr(view.iterator, swizzle_=layout.inner), view.layout
        )

    @cute.jit
    def unpack(self, packed):
        layout = cute.make_layout((cute.size(packed, mode=[0]) << 2, 1), stride=(1, 0))
        expanded = cute.make_rmem_tensor(layout, cutlass.Uint8)
        for vi in cutlass.range_constexpr(cute.size(expanded)):
            code = (packed[vi >> 2, 0] >> ((vi & 3) << 2)) & cutlass.Uint16(15)
            expanded[vi, 0] = code.to(cutlass.Uint8) * cutlass.Uint8(4)
        return expanded

    @cute.jit
    def find_expert(self, offsets, route):
        lo, hi = cutlass.Int32(0), cutlass.Int32(cute.size(offsets, mode=[0]))
        while lo < hi:
            middle = (lo + hi) >> 1
            if offsets[middle] <= route:
                lo = middle + 1
            else:
                hi = middle
        return lo - 1

    @cute.jit
    def gmem_to_smem(
        self,
        gA_u8,
        gB,
        gSFA,
        gSFB,
        sU,
        sG,
        sB,
        sSFU,
        sSFG,
        sSFB,
        copy_a,
        copy_b,
        copy_sf,
        tidx,
        stage,
        k_tile,
        valid,
    ):
        bm, bn, bk = self.TILE
        K, N2 = cute.size(gB, mode=[1]), cute.size(gA_u8, mode=[0])
        packed_k = bk >> 1
        vec_a, vec_b = self.copy_bits_a >> 3, self.copy_bits_b >> 3
        # Keep Boolean storage conversion local to this staged copy region.
        valid = cutlass.Boolean(valid)
        p_copy = cute.make_rmem_tensor(1, cutlass.Boolean)
        p_copy[0] = valid
        a_pred = cute.make_tensor(p_copy.iterator, cute.make_layout(vec_a, stride=0))
        if tidx < self.a_copy_threads:
            byte = tidx * vec_a
            row, col = byte >> 6, byte & (packed_k - 1)
            up_addr = (
                gA_u8.iterator + cutlass.Int64(row) * (K >> 1) + k_tile * packed_k + col
            )
            gate_addr = (
                gA_u8.iterator
                + cutlass.Int64(row + (N2 >> 1)) * (K >> 1)
                + k_tile * packed_k
                + col
            )
            up_ptr = cute.make_ptr(
                cutlass.Uint8,
                up_addr.toint(),
                cute.AddressSpace.gmem,
                assumed_align=vec_a,
            )
            gate_ptr = cute.make_ptr(
                cutlass.Uint8,
                gate_addr.toint(),
                cute.AddressSpace.gmem,
                assumed_align=vec_a,
            )
            up_dst = sU.iterator + cute.crd2idx((row, col, stage), sU.layout)
            gate_dst = sG.iterator + cute.crd2idx((row, col, stage), sG.layout)
            up_dst_ptr = cute.make_ptr(
                cutlass.Uint8,
                up_dst.toint(),
                cute.AddressSpace.smem,
                assumed_align=vec_a,
                swizzle_=cute.make_swizzle(*self.swizzle_a),
            )
            gate_dst_ptr = cute.make_ptr(
                cutlass.Uint8,
                gate_dst.toint(),
                cute.AddressSpace.smem,
                assumed_align=vec_a,
                swizzle_=cute.make_swizzle(*self.swizzle_a),
            )
            cute.copy(
                copy_a,
                cute.make_tensor(up_ptr, cute.make_layout(vec_a)),
                cute.make_tensor(up_dst_ptr, cute.make_layout(vec_a)),
                pred=a_pred,
            )
            cute.copy(
                copy_a,
                cute.make_tensor(gate_ptr, cute.make_layout(vec_a)),
                cute.make_tensor(gate_dst_ptr, cute.make_layout(vec_a)),
                pred=a_pred,
            )
        byte = tidx * vec_b
        row, col = byte >> 7, byte & (bk - 1)
        src = cute.make_ptr(
            cutlass.Float8E4M3FN,
            (gB.iterator + k_tile * bk + col).toint(),
            cute.AddressSpace.gmem,
            assumed_align=vec_b,
        )
        dst = cute.make_ptr(
            cutlass.Float8E4M3FN,
            (sB.iterator + cute.crd2idx((row, col, stage), sB.layout)).toint(),
            cute.AddressSpace.smem,
            assumed_align=vec_b,
            swizzle_=cute.make_swizzle(*self.swizzle_b),
        )
        p_copy[0] = valid & (row == 0)
        row_pred = cute.make_tensor(p_copy.iterator, cute.make_layout(vec_b, stride=0))
        cute.copy(
            copy_b,
            cute.make_tensor(src, cute.make_layout(vec_b)),
            cute.make_tensor(dst, cute.make_layout(vec_b)),
            pred=row_pred,
        )
        p_copy[0] = valid
        if tidx < bm:
            source = gSFA.iterator + cutlass.Int64(k_tile) * N2 + tidx
            cute.copy(
                copy_sf,
                cute.make_tensor(source, cute.make_layout(1)),
                cute.make_tensor(
                    sSFU.iterator + stage * bm + tidx, cute.make_layout(1)
                ),
                pred=p_copy,
            )
            cute.copy(
                copy_sf,
                cute.make_tensor(source + (N2 >> 1), cute.make_layout(1)),
                cute.make_tensor(
                    sSFG.iterator + stage * bm + tidx, cute.make_layout(1)
                ),
                pred=p_copy,
            )
        if tidx < bn:
            source = gSFB.iterator + cutlass.Int64(k_tile >> 2) * cute.size(
                gSFB, mode=[1]
            )
            p_copy[0] = valid & (tidx == 0)
            cute.copy(
                copy_sf,
                cute.make_tensor(source, cute.make_layout(1)),
                cute.make_tensor(
                    sSFB.iterator + stage * bn + tidx, cute.make_layout(1)
                ),
                pred=p_copy,
            )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def reduce_k_slices(self, acc_u, acc_g, sPartial, tCrC_coords, tidx):
        for vi in cutlass.range_constexpr(cute.size(acc_u)):
            coord = tCrC_coords[vi]
            if coord[1] == 0:
                sPartial[coord[0], tidx >> 6, 0] = acc_u[vi]
                sPartial[coord[0], tidx >> 6, 1] = acc_g[vi]
        cute.arch.barrier()
        acc = cute.make_rmem_tensor(2, cutlass.Float32)
        acc.fill(0.0)
        if tidx < self.TILE[0]:
            acc[0] = sPartial[tidx, 0, 0]
            acc[1] = sPartial[tidx, 0, 1]
            for k_slice in cutlass.range_constexpr(1, self.num_warp_k):
                acc[0] += sPartial[tidx, k_slice, 0]
                acc[1] += sPartial[tidx, k_slice, 1]
        return acc

    @cute.jit
    def rmem_to_gmem(self, acc, gP, split, route, n_block, tidx):
        if tidx < self.TILE[0]:
            channel = n_block * self.TILE[0] + tidx
            gP[0, split, route, channel] = acc[0]
            gP[1, split, route, channel] = acc[1]

    @cute.kernel
    def splitK(
        self,
        gA_u8: cute.Tensor,
        gB: cute.Tensor,
        gSFA: cute.Tensor,
        gSFB: cute.Tensor,
        offsets: cute.Tensor,
        gMap: cute.Tensor,
        gP: cute.Tensor,
        tiledmma,
        a_smem,
        b_smem,
        sfa_smem,
        sfb_smem,
        partial_smem,
    ):
        tidx, bidx = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        N, R = cute.size(gP, mode=[3]), cute.size(gP, mode=[2])
        num_n_tiles = ceil_div(N, self.TILE[0])
        num_tasks = R * num_n_tiles
        split, task = bidx // num_tasks, bidx % num_tasks
        route, n_block = task // num_n_tiles, task % num_n_tiles
        valid_rows = offsets[cute.size(offsets, mode=[0]) - 1]
        valid = route < valid_rows
        bm, _, bk = self.TILE
        K, T = cute.size(gB, mode=[1]), cute.size(gB, mode=[0])
        expert, token = cutlass.Int32(0), cutlass.Int32(0)
        if valid:
            expert, token = self.find_expert(offsets, route), gMap[route]
        num_k_tiles = ceil_div(K, bk)
        k_begin = (num_k_tiles * split) >> 1
        k_end = (num_k_tiles * (split + 1)) >> 1
        gB_tile = cute.make_tensor(
            gB.iterator + cutlass.Int64(token) * K,
            cute.make_layout((1, K), stride=(K, 1)),
        )
        gA_tile_u8 = cute.make_tensor(
            gA_u8.iterator
            + (cutlass.Int64(expert) * (2 * N) + n_block * bm) * (K >> 1),
            cute.make_layout((2 * N, K >> 1), stride=(K >> 1, 1)),
        )
        gSFA_tile = cute.make_tensor(
            gSFA.iterator
            + cutlass.Int64(expert) * ceil_div(K, bk) * (2 * N)
            + n_block * bm,
            cute.make_layout((ceil_div(K, bk), 2 * N), stride=(2 * N, 1)),
        )
        gSFB_tile = cute.make_tensor(
            gSFB.iterator + token,
            cute.make_layout((ceil_div(K, bk * UE8M0_PACK_NUM), T), stride=(T, 1)),
        )
        storage = cutlass.utils.SmemAllocator().allocate(self.storage)
        acc_u, acc_g, tCrC_coords = self.mma(
            tiledmma,
            gA_tile_u8,
            gB_tile,
            gSFA_tile,
            gSFB_tile,
            storage,
            a_smem,
            b_smem,
            sfa_smem,
            sfb_smem,
            tidx,
            k_begin,
            k_end - k_begin,
            valid,
        )
        sPartial = cute.make_tensor(
            cute.recast_ptr(storage.sU.data_ptr(), dtype=cutlass.Float32), partial_smem
        )
        acc = self.reduce_k_slices(acc_u, acc_g, sPartial, tCrC_coords, tidx)
        if valid:
            self.rmem_to_gmem(acc, gP, split, route, n_block, tidx)

    @cute.jit
    def mma(
        self,
        tiledmma,
        gA_u8,
        gB,
        gSFA,
        gSFB,
        storage,
        a_smem,
        b_smem,
        sfa_smem,
        sfb_smem,
        tidx,
        k_begin,
        num_k_tiles,
        valid,
    ):
        bm, bn, bk = self.TILE
        sU = self.make_smem_view(storage.sU.data_ptr(), a_smem, cutlass.Uint8)
        sG = self.make_smem_view(storage.sG.data_ptr(), a_smem, cutlass.Uint8)
        sB = self.make_smem_view(storage.sB.data_ptr(), b_smem, cutlass.Float8E4M3FN)
        sU16 = self.make_smem_view(storage.sU.data_ptr(), a_smem, cutlass.Uint16)
        sG16 = self.make_smem_view(storage.sG.data_ptr(), a_smem, cutlass.Uint16)
        sB32 = self.make_smem_view(storage.sB.data_ptr(), b_smem, cutlass.Uint32)
        sSFU = storage.sSFU.get_tensor(sfa_smem)
        sSFG = storage.sSFG.get_tensor(sfa_smem)
        sSFB = storage.sSFB.get_tensor(sfb_smem)
        copy_a = cute.make_copy_atom(
            cpasync.CopyG2SOp(), cutlass.Uint8, num_bits_per_copy=self.copy_bits_a
        )
        copy_b = cute.make_copy_atom(
            cpasync.CopyG2SOp(),
            cutlass.Float8E4M3FN,
            num_bits_per_copy=self.copy_bits_b,
        )
        copy_sf = cute.make_copy_atom(
            cpasync.CopyG2SOp(), cutlass.Int32, num_bits_per_copy=self.copy_bits_sf
        )
        thr = tiledmma.get_slice(tidx)
        tCrA_coords = thr.partition_A(cute.make_identity_tensor((bm, bk)))
        tCrB_coords = thr.partition_B(cute.make_identity_tensor((bn, bk)))
        tCrC_coords = thr.partition_C(cute.make_identity_tensor((bm, bn)))
        proxy_a = cute.make_tensor(storage.sU.data_ptr(), cute.make_layout((bm, bk)))
        proxy_b = cute.make_tensor(storage.sB.data_ptr(), cute.make_layout((bn, bk)))
        tCrU = tiledmma.make_fragment_A(thr.partition_A(proxy_a))
        tCrG = tiledmma.make_fragment_A(thr.partition_A(proxy_a))
        tCrB = tiledmma.make_fragment_B(thr.partition_B(proxy_b))
        tCrU_u8, tCrG_u8 = (
            cute.recast_tensor(tCrU, cutlass.Uint8),
            cute.recast_tensor(tCrG, cutlass.Uint8),
        )
        tCrB_u32 = cute.recast_tensor(tCrB, cutlass.Uint32)
        packed_u = cute.make_rmem_tensor((4, 1), cutlass.Uint16)
        packed_g = cute.make_rmem_tensor((4, 1), cutlass.Uint16)
        tCrSFU, tCrSFG, tCrSFB = (
            cute.make_rmem_tensor(1, cutlass.Uint8),
            cute.make_rmem_tensor(1, cutlass.Uint8),
            cute.make_rmem_tensor(1, cutlass.Uint8),
        )
        sf_layout = cute.make_layout(32, stride=0)
        tCrSFU_frg = cute.make_tensor(
            cute.recast_ptr(tCrSFU.iterator, dtype=cutlass.Float8E8M0FNU), sf_layout
        )
        tCrSFG_frg = cute.make_tensor(
            cute.recast_ptr(tCrSFG.iterator, dtype=cutlass.Float8E8M0FNU), sf_layout
        )
        tCrSFB_frg = cute.make_tensor(
            cute.recast_ptr(tCrSFB.iterator, dtype=cutlass.Float8E8M0FNU), sf_layout
        )
        acc_u = cute.make_rmem_tensor(
            tiledmma.partition_shape_C((bm, bn)), cutlass.Float32
        )
        acc_g = cute.make_rmem_tensor_like(acc_u)
        acc_u.fill(0.0)
        acc_g.fill(0.0)
        for stage in cutlass.range_constexpr(self.ab_stage):
            if stage < num_k_tiles:
                self.gmem_to_smem(
                    gA_u8,
                    gB,
                    gSFA,
                    gSFB,
                    sU,
                    sG,
                    sB,
                    sSFU,
                    sSFG,
                    sSFB,
                    copy_a,
                    copy_b,
                    copy_sf,
                    tidx,
                    stage,
                    k_begin + stage,
                    valid,
                )
        for k_tile in cutlass.range(num_k_tiles):
            if k_tile + self.ab_stage <= num_k_tiles:
                cute.arch.cp_async_wait_group(self.ab_stage - 1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.barrier()
            stage = k_tile & (self.ab_stage - 1)
            for word in cutlass.range_constexpr(2):
                coord = tCrB_coords[word * 4, 0, 0]
                tCrB_u32[word, 0, 0] = sB32[coord[0], coord[1] >> 2, stage]
            global_k = (k_begin + k_tile) * bk + tCrB_coords[0, 0, 0][1]
            shift_b = (((global_k >> 7) & 3) << 3).to(cutlass.Uint32)
            tCrSFB[0] = (
                sSFB[(tidx >> 2) & 7, stage].bitcast(cutlass.Uint32) >> shift_b
            ).to(cutlass.Uint8)
            for group in cutlass.range_constexpr(4):
                coord = tCrA_coords[group * 4, 0, 0]
                packed_u[group, 0] = sU16[coord[0], coord[1] >> 2, stage]
                packed_g[group, 0] = sG16[coord[0], coord[1] >> 2, stage]
            expanded_u, expanded_g = self.unpack(packed_u), self.unpack(packed_g)
            for vi in cutlass.range_constexpr(16):
                tCrU_u8[vi, 0, 0] = expanded_u[vi, 0]
                tCrG_u8[vi, 0, 0] = expanded_g[vi, 0]
            coord = tCrA_coords[0, 0, 0]
            sf_row = coord[0] + ((tidx & 1) << 3)
            global_k = (k_begin + k_tile) * bk + coord[1]
            shift_a = (((global_k >> 5) & 3) << 3).to(cutlass.Uint32)
            tCrSFU[0] = (sSFU[sf_row, 0, stage].bitcast(cutlass.Uint32) >> shift_a).to(
                cutlass.Uint8
            )
            tCrSFG[0] = (sSFG[sf_row, 0, stage].bitcast(cutlass.Uint32) >> shift_a).to(
                cutlass.Uint8
            )
            cute.gemm(
                tiledmma,
                acc_u[None, 0, 0],
                [tCrU[None, 0, 0], tCrSFU_frg],
                [tCrB[None, 0, 0], tCrSFB_frg],
                acc_u[None, 0, 0],
            )
            cute.gemm(
                tiledmma,
                acc_g[None, 0, 0],
                [tCrG[None, 0, 0], tCrSFG_frg],
                [tCrB[None, 0, 0], tCrSFB_frg],
                acc_g[None, 0, 0],
            )
            # Release operand reads before refill or scratch reuse.
            cute.arch.barrier()
            if k_tile + self.ab_stage < num_k_tiles:
                self.gmem_to_smem(
                    gA_u8,
                    gB,
                    gSFA,
                    gSFB,
                    sU,
                    sG,
                    sB,
                    sSFU,
                    sSFG,
                    sSFB,
                    copy_a,
                    copy_b,
                    copy_sf,
                    tidx,
                    stage,
                    k_begin + k_tile + self.ab_stage,
                    valid,
                )
        cute.arch.cp_async_wait_group(0)
        return acc_u, acc_g, tCrC_coords

    @cute.kernel
    def reduceK(
        self,
        gP: cute.Tensor,
        gD: cute.Tensor,
        gSFQ: cute.Tensor,
        offsets: cute.Tensor,
        tiled_s2r,
        epi_smem,
    ):
        tidx, bidx = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
        N = cute.size(gD, mode=[1])
        bm, bn, _ = self.epi_tile
        route, n_block = bidx // ceil_div(N, bm), bidx % ceil_div(N, bm)
        valid_rows = offsets[cute.size(offsets, mode=[0]) - 1]
        if route < valid_rows:
            expert = self.find_expert(offsets, route)
            storage = cutlass.utils.SmemAllocator().allocate(self.reduction_storage)
            sC = cute.slice_(storage.sC.get_tensor(epi_smem), (None, None, 0))
            for part in cutlass.range_constexpr(ceil_div(bm * bn, self.threads)):
                index = tidx + part * self.threads
                sC[index >> 3, index & (bn - 1)] = cutlass.BFloat16(0)
            cute.arch.barrier()
            if tidx < bm:
                acc_u = cute.make_rmem_tensor(1, cutlass.Float32)
                acc_g = cute.make_rmem_tensor(1, cutlass.Float32)
                acc_u[0], acc_g[0] = cutlass.Float32(0), cutlass.Float32(0)
                for split in cutlass.range_constexpr(self.split_k):
                    acc_u[0] += gP[0, split, route, n_block * bm + tidx]
                    acc_g[0] += gP[1, split, route, n_block * bm + tidx]
                self.activation(acc_u, acc_g)
                sC[tidx, 0] = acc_u[0].to(cutlass.BFloat16)
            cute.arch.barrier()
            self.store_q1(
                tiled_s2r, sC, gD, gSFQ, offsets, expert, route, n_block, tidx
            )
            cute.arch.barrier()

    @cute.jit
    def store_q1(self, tiled_s2r, sC, gD, gSFQ, offsets, expert, route, n_block, tidx):
        N = cute.size(gD, mode=[1])
        bm, bn, _ = self.epi_tile
        gQt = cute.make_tensor(
            gD.iterator, cute.make_layout((N, cute.size(gD, mode=[0])), stride=(1, N))
        )
        gQ_tile = cute.local_tile(
            cute.domain_offset((0, route), gQt), (bm, bn), (n_block, 0)
        )
        sf_rows = cute.size(gSFQ, mode=[1]) >> 2
        gSF = cute.make_tensor(
            gSFQ.iterator,
            cute.make_layout(
                (cute.size(gSFQ, mode=[0]), sf_rows, UE8M0_PACK_NUM),
                stride=(UE8M0_PACK_NUM * sf_rows, UE8M0_PACK_NUM, 1),
            ),
        )
        base = offsets[expert]
        sf_col = ((base + expert * (SF_M_ALIGN - 1)) & -SF_M_ALIGN) + route - base
        ctx = sf_ctx_of(sf_col, n_block, UE8M0_PACK_NUM, self.qcfg)
        epi_swap_quant_stg(
            tiled_s2r.get_slice(tidx),
            sC,
            gQ_tile,
            gSF,
            ctx,
            self.qcfg,
            (bm, bn),
            route,
            route + 1,
            tidx,
            self.epi.s2g_threads_n(self.epi_tile),
            self.epi.num_store_threads,
        )


def _stream():
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def make_args(
    a_q,
    a_scale,
    b_q,
    b_scale,
    out_q,
    out_sf,
    m_indptr,
    epi_cfg,
    tile,
    *,
    token_map=None,
):
    sf = lambda t: from_dlpack(t.contiguous(), assumed_align=16).mark_layout_dynamic()
    epi_cfg.check_output(tile, out_q)
    # out_q carries assumed_align: without it fp8 stores are capped at 8 bit
    args = (
        from_dlpack(a_q).mark_layout_dynamic(),
        from_dlpack(b_q).mark_layout_dynamic(),
        sf(a_scale),
        sf(b_scale),
        from_dlpack(out_q, assumed_align=16).mark_layout_dynamic(),
        sf(out_sf),
        from_dlpack(m_indptr).mark_layout_dynamic(),
        _stream(),
    )
    if token_map is not None:
        args += (from_dlpack(token_map, assumed_align=4).mark_layout_dynamic(),)
    return args
