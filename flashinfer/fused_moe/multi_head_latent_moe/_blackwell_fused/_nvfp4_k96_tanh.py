# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM103 native mixed K=96/K=64 NVFP4 grouped expert kernel with hardware tanh SwiGLU-OAI.

Uses SM103 (``sm_103a``) 2-CTA ``tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16``
with ``4x96 + 2x64 = 512`` on FC1 and ``20x96 + 2x64 = 2048`` on FC2 (zero weight repack,
zero padding scale atoms, ``z_tmem=6`` TMEM strips + ``2`` SMEM strips, ``stages=7`` weight ring,
and ``tcgen05.ld.red`` clamp-bypass / INT8-b64 epilogue).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute  # noqa: PLR0402 - Repository CuTe import convention.
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from ._combine import (
    INT8_OUT_ROW_BYTES,
    read_16rows_maxabs_sm103,
    write_pair_oai_int8_b64_bf16_sm103,
)
from ._primitives import (
    _A_BYTES,
    _DEFAULT_PAYLOAD,
    _EVICT_LAST,
    _K_BYTES,
    _META_SLOTS,
    _SF_BYTES,
    _SW128_DESC,
    _acquire_smem,
    _asm,
    _bar_address,
    _cluster_acquire,
    _done,
    _ld_shared_v4_s32,
    _notify,
    _read_16rows,
    _release_smem,
    _take,
    _tcgen05_gemm,
    _transfer,
    _write_pair_oai_streamed,
    arrive_cluster_barrier,
    pack_grouped_n256,
    shared_address,
    st_shared_v4_u32,
    tcgen05_fence_after,
    tcgen05_fence_before,
)

# SM103 K=96 SMEM descriptor base: 128B swizzle + bit 52 (leading-dimension absolute byte address mode).
_SW128_WIDE_DESC = _SW128_DESC | (1 << 52)
# Precomputed SMEM scale descriptor upper flags (sbo=128B, version=1, swizzle=0).
_SF_DESC_FLAGS = (1 << 46) | ((128 >> 4) << 32)


@dsl_user_op
def _wait(barrier, phase, *, loc=None, ip=None):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(barrier),
        Int32(phase),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _queue_wait(barrier, phase, *, loc=None, ip=None):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(barrier),
        Int32(phase),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _spin_then_cluster_acquire(barrier, phase, *, loc=None, ip=None):
    """Spin with relaxed cluster wait, then issue one cluster-acquire wait on completion."""
    _asm(
        "{ .reg .pred done; "
        "L_rel: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 done, [$0], $1; "
        "@!done bra L_rel; "
        "L_acq: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 done, [$0], $1; "
        "@!done bra L_acq; }",
        "r,r",
        shared_address(barrier),
        Int32(phase),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _copy_sf_desc(tmem, desc, *, loc=None, ip=None):
    _asm(
        "tcgen05.cp.cta_group::2.32x128b.warpx4 [$0], $1;",
        "r,l",
        Int32(tmem),
        Int64(desc),
        loc=loc,
        ip=ip,
    )


def _build_k96_groups(k_elems: int):
    """Precompute 2-MMA K=96 groups mapping each MMA to its (left_strip, right_strip, off_16b, atoms, retire)."""
    n_mma = (k_elems + 95) // 96
    assert n_mma % 2 == 0
    n_strips = k_elems // 256
    groups = []
    loaded = 0
    for g in range(n_mma // 2):
        j0, j1 = 2 * g, 2 * g + 1
        a0, a1, a2 = 3 * g, 3 * g + 1, 3 * g + 2
        b0 = j0 * 48
        left0 = b0 // 128
        off0 = (b0 % 128) // 16
        right0 = (b0 + 47) // 128
        b1 = j1 * 48
        left1 = b1 // 128
        off1 = (b1 % 128) // 16
        right1 = (b1 + 47) // 128
        need = max(right0, right1) + 1
        new_strips = tuple(range(loaded, min(need, n_strips)))
        loaded = max(loaded, min(need, n_strips))
        next_b0 = (j1 + 1) * 48 if (j1 + 1) < n_mma else (n_strips * 128)
        next_left = next_b0 // 128
        retire0 = left0 if left1 > left0 else -1
        retire1 = left1 if (next_left > left1 or (j1 + 1 == n_mma)) else -1
        groups.append(
            (
                g,
                j0,
                j1,
                a0,
                a1,
                a2,
                left0,
                right0,
                off0,
                left1,
                right1,
                off1,
                new_strips,
                retire0,
                retire1,
            )
        )
    return tuple(groups)


_FC2_K96_GROUPS = _build_k96_groups(2048)


class GroupedNvfp4K96Tanh:
    """Base SM103 mixed K=96/K=64 NVFP4 grouped expert kernel (D=512, I=2048, N=256)."""

    def __init__(
        self,
        dim: int = 512,
        inter_dim: int = 2048,
        *,
        out_int8: bool = False,
    ):
        if (dim, inter_dim) != (512, 2048):
            raise ValueError("GroupedNvfp4K96Tanh requires D=512, I=2048")
        if not isinstance(out_int8, bool):
            raise ValueError("out_int8 must be a bool")

        self.dim = dim
        self.inter_dim = inter_dim
        self.out_int8 = out_int8
        self.use_ldred_int8 = out_int8
        self.defer_tmem_st_wait = True
        self.use_shfl_rcp = False

        self.cluster = 2
        self.pack = 2
        self.block = 16
        self.atoms = 4
        self.k = _K_BYTES * self.pack  # 256
        self.n = 256
        self.half = 128
        self.sf_n = 2
        self.fc1_steps = 16
        self.fc2_steps = 2
        self.xt = 2
        self.zt = 8
        self.z_tmem = 6
        self.z_smem_strips = self.zt - self.z_tmem  # 2
        self.z_bars = 2
        self.x_atoms = 8
        self.b1 = self.fc1_steps * self.xt  # 32
        self.b2 = self.fc2_steps * self.zt  # 16
        self.b_bytes = self.half * _K_BYTES  # 16 KiB
        self.bs_bytes = self.sf_n * self.atoms * _SF_BYTES  # 4 KiB
        self.stages = 7
        self.b_ring = 7
        self.consumer_groups = 4
        self.weight_warp = 16
        self.mma_warp = 17
        self.work_warp = 18
        self.threads = 19 * 32
        self.weight_hint = _EVICT_LAST

        self.sfa_col_fc1 = 256
        self.sfb_col_fc1 = 296
        self.sfb_col_fc1_4 = 288
        self.sfa_col_fc2 = 256
        self.sfb_col_fc2 = 272
        self.z_tmem_col = 320
        self.fc2_sfa_banks = 1
        self.fc2_sfb_banks = 2
        if self.sfa_col_fc1 + self.x_atoms * 4 > self.sfb_col_fc1_4:
            raise ValueError("FC1 SFA overlaps 4-slot SFB region")
        if self.sfb_col_fc1_4 + 4 * 8 > self.z_tmem_col:
            raise ValueError("FC1 4-slot SFB region overlaps Z_tmem")

        # SMEM layout (224 KiB <= 225 KiB; all A/Z/B tiles 1024B-aligned).
        self.x_base = 0
        self.z_base = self.xt * _A_BYTES
        self.b_base = self.z_base + self.z_smem_strips * _A_BYTES
        self.xs_base = self.b_base + self.stages * self.b_bytes
        self.zs_base = self.xs_base + self.x_atoms * _SF_BYTES
        self.bs_base = self.zs_base + self.zt * self.atoms * _SF_BYTES
        self.storage = self.bs_base + self.stages * self.bs_bytes
        if self.storage > _DEFAULT_PAYLOAD:
            raise ValueError(
                f"SMEM payload {self.storage} B exceeds {_DEFAULT_PAYLOAD} B"
            )

        arrivals: list[int] = []

        def reserve(*counts: int) -> int:
            offset = len(arrivals)
            arrivals.extend(counts)
            return offset

        self.sender_mask = 3
        self.all_mask = 3
        self.b_ready = reserve(*([2] * self.b_ring))
        self.b_free = reserve(*([1] * self.b_ring))
        self.p_ready = reserve(2)
        self.p_free = reserve(1)
        self.z_ready = reserve(*([32] * self.z_bars))
        self.acc_ready = reserve(1, 1)
        self.acc_free = reserve(32)
        self.q_ready = reserve(*([1] * _META_SLOTS))
        self.claim_ready = reserve(1)
        self.claim_free = reserve(1)
        self.counts = tuple(arrivals)
        self.meta_stride = 4
        self.meta_words = _META_SLOTS * self.meta_stride

    @cute.jit
    def _weights(self, mB, mS):
        weight_shape = (_K_BYTES, self.n, cute.size(mB) // (self.n * 32))
        target = (_K_BYTES, self.half, 1)
        view = cute.make_tensor(
            cute.recast_ptr(mB.iterator, dtype=cutlass.Uint8),
            cute.make_layout(weight_shape),
        )
        dest = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(target)
        )
        op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        b, _ = cpasync.make_tiled_tma_atom(op, view, dest, target)
        sf_view = cute.make_tensor(
            cute.recast_ptr(mS.iterator, dtype=cutlass.Uint8),
            cute.make_layout((128, cute.size(mS) // 32)),
        )
        sf_tile = (128, self.sf_n * self.atoms * 4)
        sf, _ = cpasync.make_tiled_tma_atom(
            op, sf_view, cute.make_layout(sf_tile), sf_tile
        )
        return b, sf

    @cute.jit
    def _claim(self, counter, bar, meta, rank, lane, epoch, count):
        ticket = Int32(0)
        if lane == 0:
            if rank == 0:
                _cluster_acquire(bar + self.claim_free, (epoch & 1) ^ 1)
                ticket = _take(counter.iterator.toint(), count)
                addr = _bar_address(meta.iterator + self.meta_words, Int32(1))
                ack = _bar_address(bar + self.claim_ready, Int32(1))
                _asm(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [$0], $1, [$2];",
                    "r,r,r",
                    addr,
                    ticket,
                    ack,
                )
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(bar + self.claim_ready, 4)
                _cluster_acquire(bar + self.claim_ready, epoch & 1)
                ticket = meta[self.meta_words]
                arrive_cluster_barrier(bar + self.claim_free, Int32(0))
        return cute.arch.shuffle_sync(ticket, offset=0)

    @cute.jit
    def _publish(self, bar, meta, seq, expert, begin, valid):
        with cute.arch.elect_one():
            slot = seq % _META_SLOTS
            st_shared_v4_u32(
                shared_address(meta.iterator) + slot * 16,
                Uint32(expert),
                Uint32(begin),
                Uint32(valid),
                Uint32(0),
            )
            cute.arch.mbarrier_arrive(bar + self.q_ready + slot)

    @cute.jit
    def _read_item(self, bar, meta, seq):
        slot = seq % _META_SLOTS
        _queue_wait(bar + self.q_ready + slot, (seq // _META_SLOTS) & 1)
        e, b, v, _ = _ld_shared_v4_s32(shared_address(meta.iterator) + slot * 16)
        return e, b, v

    @cute.jit
    def _fetch_ring(
        self, b, s, base, bar, rank, slot, phase, begin, count: cutlass.Constexpr
    ):
        for i in cutlass.range(count, unroll=1):
            _wait(bar + self.b_free + slot, phase ^ 1)
            ready = _bar_address(bar + self.b_ready + slot, Int32(0))
            idx = begin + i
            dst = base + self.b_base + slot * self.b_bytes
            if rank == 0:
                sf = base + self.bs_base + slot * self.bs_bytes
                _transfer(
                    sf,
                    s,
                    (0, idx * (self.bs_bytes // 128)),
                    ready,
                    self.all_mask,
                    self.weight_hint,
                )
            _transfer(dst, b, (0, rank * self.half, idx), ready, None, self.weight_hint)
            expected = self.b_bytes + Int32(rank == 0) * (2 * self.bs_bytes)
            _asm(
                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                "r,r",
                ready,
                expected,
            )
            slot += 1
            if slot == self.b_ring:
                slot = Int32(0)
                phase = phase ^ 1
        return slot, phase

    @cute.jit
    def _load_weights(self, b1, s1, b2, s2, base, bar, meta, rank):
        seq = Int32(0)
        slot = Int32(0)
        phase = Int32(0)
        expert, _, _ = self._read_item(bar, meta, seq)
        while expert >= 0:
            slot, phase = self._fetch_ring(
                b1, s1, base, bar, rank, slot, phase, expert * self.b1, self.b1
            )
            slot, phase = self._fetch_ring(
                b2, s2, base, bar, rank, slot, phase, expert * self.b2, self.b2
            )
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

    @cute.jit
    def _step_ring(self, slot, phase):
        slot = slot + 1
        if slot == self.b_ring:
            slot = Int32(0)
            phase = phase ^ 1
        return slot, phase

    @cute.jit
    def _copy_sfb_atom_d(
        self,
        tbase,
        sfb_col: cutlass.Constexpr,
        dst_slot: cutlass.Constexpr,
        bs_desc_base,
        slot,
        atom_in_strip: cutlass.Constexpr,
    ):
        sd = bs_desc_base + Int64(slot * (self.bs_bytes >> 4))
        for side in cutlass.range_constexpr(self.sf_n):
            _copy_sf_desc(
                tbase + sfb_col + 8 * dst_slot + 4 * side,
                sd + Int64((side * self.atoms + atom_in_strip) * (_SF_BYTES >> 4)),
            )

    @cute.jit
    def _wait_z_ready(self, bar, seq, panel, strip: cutlass.Constexpr):
        if panel == 0:
            if cutlass.const_expr(strip == 0):
                _wait(bar + self.z_ready, seq & 1)
                _acquire_smem()
                tcgen05_fence_after()
            elif cutlass.const_expr(strip == 7):
                _wait(bar + self.z_ready + 1, seq & 1)
                _acquire_smem()
                tcgen05_fence_after()

    @cute.jit
    def _wide_desc(self, lo, hi, off_16b: cutlass.Constexpr):
        return (
            Int64(((lo >> 4) & 0x3FFF) + off_16b)
            | (Int64((hi >> 4) & 0x3FFF) << 16)
            | Int64(_SW128_WIDE_DESC)
        )

    @cute.jit
    def _wide_ring_same(self, bd_wide_base, slot):
        step = Int64((self.b_bytes >> 4) | ((self.b_bytes >> 4) << 16))
        return bd_wide_base + Int64(slot) * step

    @cute.jit
    def _wide_ring_cross(self, bd_wide_base, sl_lo, sl_hi, off_16b: cutlass.Constexpr):
        return (
            bd_wide_base
            + Int64(sl_lo * (self.b_bytes >> 4) + off_16b)
            + (Int64(sl_hi * (self.b_bytes >> 4)) << 16)
        )

    @cute.jit
    def _compute_fc1_panel(
        self,
        tbase,
        bar,
        mask,
        s0,
        ph0,
        s1,
        ph1,
        panel_par,
        ad_x0,
        ad_x1,
        ad_x01,
        ad_x1_k64,
        bd_wide_base,
        bd_base,
        bs_desc_base,
        sfb_mode: cutlass.Constexpr = 2,
    ):
        """Issue one FC1 panel: 4x K=96 + 2x K=64 exact tail with split b_ready waits.

        ``sfb_mode`` selects the SFB TMEM bank schedule:
        - ``2``: 3-bank borrowing dead Z_tmem[4] ([448..471]) + Z_tmem[5] ([480..503]) (panels 0..7)
        - ``4``: Z_tmem[5] ([480..503]) + 4-slot [288..319] preloading G2[0]->312 (panels 8..9)
        - ``3``: 4-slot [288..319] preloading G1[2]->312 (panels 10..15)
        """
        sfb0 = (
            self.sfb_col_fc1_4
            if cutlass.const_expr(sfb_mode in (3, 4))
            else self.sfb_col_fc1
        )
        # Split s0/s1 waits so G0 (s0 atoms 0..2) and Z5 s0[3] UTCCPs overlap with s1 TMA arrival.
        _wait(bar + self.b_ready + s0, ph0)
        tcgen05_fence_after()
        self._copy_sfb_atom_d(tbase, sfb0, 0, bs_desc_base, s0, 0)
        self._copy_sfb_atom_d(tbase, sfb0, 1, bs_desc_base, s0, 1)
        self._copy_sfb_atom_d(tbase, sfb0, 2, bs_desc_base, s0, 2)
        if cutlass.const_expr(sfb_mode in (2, 4)):
            self._copy_sfb_atom_d(tbase, 480, 0, bs_desc_base, s0, 3)
        bd_w0 = self._wide_ring_same(bd_wide_base, s0)

        _wait(bar + self.b_ready + s1, ph1)
        tcgen05_fence_after()
        if cutlass.const_expr(sfb_mode in (2, 4)):
            self._copy_sfb_atom_d(tbase, 480, 1, bs_desc_base, s1, 0)
            self._copy_sfb_atom_d(tbase, 480, 2, bs_desc_base, s1, 1)
        if cutlass.const_expr(sfb_mode == 2):
            self._copy_sfb_atom_d(tbase, 448, 0, bs_desc_base, s1, 2)
            self._copy_sfb_atom_d(tbase, 448, 1, bs_desc_base, s1, 3)
        elif cutlass.const_expr(sfb_mode == 3):
            self._copy_sfb_atom_d(tbase, sfb0, 3, bs_desc_base, s1, 1)
        elif cutlass.const_expr(sfb_mode == 4):
            self._copy_sfb_atom_d(tbase, sfb0, 3, bs_desc_base, s1, 2)

        bd_w1 = self._wide_ring_same(bd_wide_base, s1)
        bd_01 = self._wide_ring_cross(bd_wide_base, s0, s1, 6)

        _wait(bar + self.acc_free, panel_par ^ 1)
        tcgen05_fence_after()

        # Group 0: j=0 (atoms 0,1; byte=0) & j=1 (atoms 1,2; byte=2)
        sa0 = tbase + self.sfa_col_fc1
        sa1 = tbase + self.sfa_col_fc1 + 4
        _tcgen05_gemm(tbase, ad_x0, bd_w0, sa0, tbase + sfb0, 0, 0, self.n, True, True)
        _tcgen05_gemm(
            tbase,
            ad_x0 + Int64(3),
            bd_w0 + Int64(3),
            sa1,
            tbase + sfb0 + 8,
            1,
            2,
            self.n,
            True,
            True,
        )

        # Group 1 & Group 2 (exact 2x K=64 tail)
        sa2 = tbase + self.sfa_col_fc1 + 12
        sa3 = tbase + self.sfa_col_fc1 + 16
        sa4 = tbase + self.sfa_col_fc1 + 24
        sa5 = tbase + self.sfa_col_fc1 + 28
        bd_s1_k64 = bd_base + Int64(s1 * (self.b_bytes >> 4))

        if cutlass.const_expr(sfb_mode == 2):
            # Panels 0..7 (3-bank Z4+Z5): all 3 SFB groups preloaded -> 6 back-to-back MMAs.
            _tcgen05_gemm(
                tbase, ad_x01, bd_01, sa2, tbase + 480, 2, 0, self.n, True, True
            )
            _done(bar + self.b_free + s0, Int32(self.sender_mask))
            _tcgen05_gemm(
                tbase,
                ad_x1 + Int64(1),
                bd_w1 + Int64(1),
                sa3,
                tbase + 488,
                3,
                2,
                self.n,
                True,
                True,
            )
            _tcgen05_gemm(
                tbase,
                ad_x1_k64 + Int64(4),
                bd_s1_k64 + Int64(4),
                sa4,
                tbase + 448,
                4,
                0,
                self.n,
                True,
                False,
            )
            _tcgen05_gemm(
                tbase,
                ad_x1_k64 + Int64(6),
                bd_s1_k64 + Int64(6),
                sa5,
                tbase + 456,
                5,
                0,
                self.n,
                True,
                False,
            )
        elif cutlass.const_expr(sfb_mode == 4):
            # Panels 8..9: G1 in Z5 (480), G2[0]=s1[2] preloaded in slot 3 (312);
            # overlap only G2[1]=s1[3] into slot 0 (288) with j=2/3.
            _tcgen05_gemm(
                tbase, ad_x01, bd_01, sa2, tbase + 480, 2, 0, self.n, True, True
            )
            _done(bar + self.b_free + s0, Int32(self.sender_mask))
            self._copy_sfb_atom_d(tbase, sfb0, 0, bs_desc_base, s1, 3)
            _tcgen05_gemm(
                tbase,
                ad_x1 + Int64(1),
                bd_w1 + Int64(1),
                sa3,
                tbase + 488,
                3,
                2,
                self.n,
                True,
                True,
            )
            _tcgen05_gemm(
                tbase,
                ad_x1_k64 + Int64(4),
                bd_s1_k64 + Int64(4),
                sa4,
                tbase + sfb0 + 24,
                4,
                0,
                self.n,
                True,
                False,
            )
            _tcgen05_gemm(
                tbase,
                ad_x1_k64 + Int64(6),
                bd_s1_k64 + Int64(6),
                sa5,
                tbase + sfb0,
                5,
                0,
                self.n,
                True,
                False,
            )
        else:
            # Panels 10..15: 4-slot [288,296,304,312] with G1[2]=s1[1] preloaded in 312;
            # copy G1[0..1] into [296,304], then overlap G2[0]->288 with j=2 and G2[1]->296 with j=3.
            self._copy_sfb_atom_d(tbase, sfb0, 1, bs_desc_base, s0, 3)
            self._copy_sfb_atom_d(tbase, sfb0, 2, bs_desc_base, s1, 0)
            _tcgen05_gemm(
                tbase, ad_x01, bd_01, sa2, tbase + sfb0 + 8, 2, 0, self.n, True, True
            )
            _done(bar + self.b_free + s0, Int32(self.sender_mask))
            self._copy_sfb_atom_d(tbase, sfb0, 0, bs_desc_base, s1, 2)
            _tcgen05_gemm(
                tbase,
                ad_x1 + Int64(1),
                bd_w1 + Int64(1),
                sa3,
                tbase + sfb0 + 16,
                3,
                2,
                self.n,
                True,
                True,
            )
            self._copy_sfb_atom_d(tbase, sfb0, 1, bs_desc_base, s1, 3)
            _tcgen05_gemm(
                tbase,
                ad_x1_k64 + Int64(4),
                bd_s1_k64 + Int64(4),
                sa4,
                tbase + sfb0,
                4,
                0,
                self.n,
                True,
                False,
            )
            _tcgen05_gemm(
                tbase,
                ad_x1_k64 + Int64(6),
                bd_s1_k64 + Int64(6),
                sa5,
                tbase + sfb0 + 8,
                5,
                0,
                self.n,
                True,
                False,
            )

        _done(bar + self.b_free + s1, Int32(self.sender_mask))
        _done(bar + self.acc_ready + panel_par, mask)

    @cute.jit
    def _compute_fc2_panel(
        self,
        base,
        tbase,
        bar,
        mask,
        slot,
        phase,
        seq,
        panel,
        bd_wide_base,
        bd_base,
        zs_desc_base,
        bs_desc_base,
    ):
        """Issue one FC2 panel: 20x K=96 + 2x K=64 SMEM tail using a 2-strip sliding window."""
        sl_a, ph_a = slot, phase
        sl_b, ph_b = self._step_ring(sl_a, ph_a)

        self._wait_z_ready(bar, seq, panel, 0)
        self._wait_z_ready(bar, seq, panel, 1)
        _wait(bar + self.b_ready + sl_a, ph_a)
        tcgen05_fence_after()

        for k_a in cutlass.range_constexpr(3):
            _copy_sf_desc(
                tbase + self.sfa_col_fc2 + 4 * k_a,
                zs_desc_base + Int64(k_a * (_SF_BYTES >> 4)),
            )

        self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 0, bs_desc_base, sl_a, 0)
        self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 1, bs_desc_base, sl_a, 1)
        self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 2, bs_desc_base, sl_a, 2)
        self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 3, bs_desc_base, sl_a, 3)

        _wait(bar + self.b_ready + sl_b, ph_b)
        tcgen05_fence_after()
        self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 4, bs_desc_base, sl_b, 0)
        self._copy_sfb_atom_d(tbase, self.sfb_col_fc2, 5, bs_desc_base, sl_b, 1)

        _wait(bar + self.acc_free, (panel & 1) ^ 1)
        tcgen05_fence_after()

        # Zero-duplication 2-bank SFA on panel == 1: odd groups reuse dead Z_tmem[0] [320..331].
        sfa_odd_taddr = tbase + Int32(self.sfa_col_fc2) + (panel & 1) * Int32(64)

        for grp_idx in cutlass.range_constexpr(len(_FC2_K96_GROUPS)):
            (
                g,
                j0,
                j1,
                a0,
                a1,
                a2,
                left0,
                right0,
                off0_16b,
                left1,
                right1,
                off1_16b,
                new_strips,
                retire0,
                retire1,
            ) = _FC2_K96_GROUPS[grp_idx]

            for ns_i in cutlass.range_constexpr(len(new_strips)):
                ns = new_strips[ns_i]
                if cutlass.const_expr(ns >= 2):
                    self._wait_z_ready(bar, seq, panel, ns)
                    if cutlass.const_expr(ns == left0):
                        _wait(bar + self.b_ready + sl_a, ph_a)
                    else:
                        _wait(bar + self.b_ready + sl_b, ph_b)
                    tcgen05_fence_after()

            cur_sfa_taddr = (
                sfa_odd_taddr
                if cutlass.const_expr(g % 2 == 1)
                else (tbase + Int32(self.sfa_col_fc2))
            )
            sfb_base_slot = (g % self.fc2_sfb_banks) * 3
            if cutlass.const_expr(g == 10):
                # Group 10: exact 2x K=64 SMEM tail (atoms 30, 31 on strip 7).
                _copy_sf_desc(
                    cur_sfa_taddr, zs_desc_base + Int64(30 * (_SF_BYTES >> 4))
                )
                _copy_sf_desc(
                    cur_sfa_taddr + Int32(4),
                    zs_desc_base + Int64(31 * (_SF_BYTES >> 4)),
                )
                self._copy_sfb_atom_d(
                    tbase, self.sfb_col_fc2, sfb_base_slot + 0, bs_desc_base, sl_a, 2
                )
                self._copy_sfb_atom_d(
                    tbase, self.sfb_col_fc2, sfb_base_slot + 1, bs_desc_base, sl_a, 3
                )
                sa_0 = cur_sfa_taddr
                sa_1 = cur_sfa_taddr + Int32(4)
                sb_0 = tbase + self.sfb_col_fc2 + 8 * sfb_base_slot
                sb_1 = tbase + self.sfb_col_fc2 + 8 * (sfb_base_slot + 1)
                z7_smem = base + self.z_base + (7 - self.z_tmem) * _A_BYTES
                ad_z7_k64 = Int64((z7_smem >> 4) & 0x3FFF) | Int64(_SW128_DESC)
                bd_s7_k64 = bd_base + Int64(sl_a * (self.b_bytes >> 4))
                _tcgen05_gemm(
                    tbase,
                    ad_z7_k64 + Int64(4),
                    bd_s7_k64 + Int64(4),
                    sa_0,
                    sb_0,
                    20,
                    0,
                    self.n,
                    True,
                    False,
                )
                _tcgen05_gemm(
                    tbase,
                    ad_z7_k64 + Int64(6),
                    bd_s7_k64 + Int64(6),
                    sa_1,
                    sb_1,
                    21,
                    0,
                    self.n,
                    True,
                    False,
                )
                _done(bar + self.b_free + sl_a, Int32(self.sender_mask))
                sl_a, ph_a = sl_b, ph_b
            else:
                atoms3 = (a0, a1, a2)
                if cutlass.const_expr(g != 0):
                    for k_a in cutlass.range_constexpr(3):
                        atom_id = atoms3[k_a]
                        _copy_sf_desc(
                            cur_sfa_taddr + Int32(4 * k_a),
                            zs_desc_base + Int64(atom_id * (_SF_BYTES >> 4)),
                        )
                if cutlass.const_expr(g >= 2):
                    for k_a in cutlass.range_constexpr(3):
                        atom_id = atoms3[k_a]
                        st_idx = atom_id // 4
                        in_st = atom_id % 4
                        sc_sl = sl_a if cutlass.const_expr(st_idx == left0) else sl_b
                        self._copy_sfb_atom_d(
                            tbase,
                            self.sfb_col_fc2,
                            sfb_base_slot + k_a,
                            bs_desc_base,
                            sc_sl,
                            in_st,
                        )

                sa_0 = cur_sfa_taddr
                sa_1 = cur_sfa_taddr + Int32(4)
                sb_0 = tbase + self.sfb_col_fc2 + 8 * sfb_base_slot
                sb_1 = tbase + self.sfb_col_fc2 + 8 * (sfb_base_slot + 1)

                bd_0 = (
                    (self._wide_ring_same(bd_wide_base, sl_a) + Int64(off0_16b))
                    if cutlass.const_expr(right0 == left0)
                    else self._wide_ring_cross(bd_wide_base, sl_a, sl_b, off0_16b)
                )
                if cutlass.const_expr(left0 < self.z_tmem):
                    ad_tm0 = tbase + self.z_tmem_col + j0 * 12
                    _tcgen05_gemm(
                        tbase,
                        ad_tm0,
                        bd_0,
                        sa_0,
                        sb_0,
                        j0,
                        0,
                        self.n,
                        True,
                        True,
                        ts=True,
                    )
                else:
                    z_l0 = base + self.z_base + (left0 - self.z_tmem) * _A_BYTES
                    z_r0 = base + self.z_base + (right0 - self.z_tmem) * _A_BYTES
                    ad_0 = self._wide_desc(z_l0, z_r0, off0_16b)
                    _tcgen05_gemm(
                        tbase, ad_0, bd_0, sa_0, sb_0, j0, 0, self.n, True, True
                    )
                if cutlass.const_expr(retire0 >= 0):
                    _done(bar + self.b_free + sl_a, Int32(self.sender_mask))

                sl_l1 = sl_a if cutlass.const_expr(left1 == left0) else sl_b
                if cutlass.const_expr(right1 < self.zt and right1 != left1):
                    bd_1 = self._wide_ring_cross(bd_wide_base, sl_l1, sl_b, off1_16b)
                else:
                    bd_1 = self._wide_ring_same(bd_wide_base, sl_l1) + Int64(off1_16b)
                if cutlass.const_expr(left1 < self.z_tmem):
                    ad_tm1 = tbase + self.z_tmem_col + j1 * 12
                    _tcgen05_gemm(
                        tbase,
                        ad_tm1,
                        bd_1,
                        sa_1,
                        sb_1,
                        j1,
                        2,
                        self.n,
                        True,
                        True,
                        ts=True,
                    )
                else:
                    z_l1 = base + self.z_base + (left1 - self.z_tmem) * _A_BYTES
                    z_r1 = base + self.z_base + (right1 - self.z_tmem) * _A_BYTES
                    ad_1 = self._wide_desc(z_l1, z_r1, off1_16b)
                    _tcgen05_gemm(
                        tbase, ad_1, bd_1, sa_1, sb_1, j1, 2, self.n, True, True
                    )
                if cutlass.const_expr(retire1 >= 0):
                    _done(bar + self.b_free + sl_a, Int32(self.sender_mask))

                if cutlass.const_expr(retire0 >= 0 or retire1 >= 0):
                    sl_a, ph_a = sl_b, ph_b
                    sl_b, ph_b = self._step_ring(sl_a, ph_a)

        _done(bar + self.acc_ready + (panel & 1), mask)
        return sl_a, ph_a

    @cute.jit
    def _compute(self, base, tbase, bar, meta, mask):
        x0 = base
        x1 = base + _A_BYTES
        b_base_16b = ((base + self.b_base) >> 4) & 0x3FFF
        bd_base = Int64(b_base_16b) | Int64(_SW128_DESC)
        bd_wide_base = (
            Int64(b_base_16b) | (Int64(b_base_16b) << 16) | Int64(_SW128_WIDE_DESC)
        )
        sf_flags = Int64(_SF_DESC_FLAGS)
        xs_desc_base = Int64(((base + self.xs_base) >> 4) & 0x3FFF) | sf_flags
        zs_desc_base = Int64(((base + self.zs_base) >> 4) & 0x3FFF) | sf_flags
        bs_desc_base = Int64(((base + self.bs_base) >> 4) & 0x3FFF) | sf_flags

        ad_x0 = self._wide_desc(x0, x0, 0)
        ad_x1 = self._wide_desc(x1, x1, 0)
        ad_x01 = self._wide_desc(x0, x1, 6)
        ad_x1_k64 = Int64((x1 >> 4) & 0x3FFF) | Int64(_SW128_DESC)

        seq = Int32(0)
        slot = Int32(0)
        phase = Int32(0)
        expert, _, _ = self._read_item(bar, meta, seq)
        while expert >= 0:
            _wait(bar + self.p_ready, seq & 1)
            _acquire_smem()
            tcgen05_fence_after()
            for j in cutlass.range_constexpr(self.x_atoms):
                _copy_sf_desc(
                    tbase + self.sfa_col_fc1 + 4 * j,
                    xs_desc_base + Int64(j * (_SF_BYTES >> 4)),
                )

            # Panels 0..7 (4 even+odd pairs): 3-bank Z4 ([448..471]) + Z5 ([480..503]) + [296..319].
            for _ in cutlass.range(4, unroll=1):
                s0, ph0 = slot, phase
                s1, ph1 = self._step_ring(s0, ph0)
                slot, phase = self._step_ring(s1, ph1)
                self._compute_fc1_panel(
                    tbase,
                    bar,
                    mask,
                    s0,
                    ph0,
                    s1,
                    ph1,
                    Int32(0),
                    ad_x0,
                    ad_x1,
                    ad_x01,
                    ad_x1_k64,
                    bd_wide_base,
                    bd_base,
                    bs_desc_base,
                    2,
                )
                s0, ph0 = slot, phase
                s1, ph1 = self._step_ring(s0, ph0)
                slot, phase = self._step_ring(s1, ph1)
                self._compute_fc1_panel(
                    tbase,
                    bar,
                    mask,
                    s0,
                    ph0,
                    s1,
                    ph1,
                    Int32(1),
                    ad_x0,
                    ad_x1,
                    ad_x01,
                    ad_x1_k64,
                    bd_wide_base,
                    bd_base,
                    bs_desc_base,
                    2,
                )
            # Panels 8..9 (1 even+odd pair): Z5 ([480..503]) + 4-slot [288..319] (Z4 live from panel 8).
            s0, ph0 = slot, phase
            s1, ph1 = self._step_ring(s0, ph0)
            slot, phase = self._step_ring(s1, ph1)
            self._compute_fc1_panel(
                tbase,
                bar,
                mask,
                s0,
                ph0,
                s1,
                ph1,
                Int32(0),
                ad_x0,
                ad_x1,
                ad_x01,
                ad_x1_k64,
                bd_wide_base,
                bd_base,
                bs_desc_base,
                4,
            )
            s0, ph0 = slot, phase
            s1, ph1 = self._step_ring(s0, ph0)
            slot, phase = self._step_ring(s1, ph1)
            self._compute_fc1_panel(
                tbase,
                bar,
                mask,
                s0,
                ph0,
                s1,
                ph1,
                Int32(1),
                ad_x0,
                ad_x1,
                ad_x01,
                ad_x1_k64,
                bd_wide_base,
                bd_base,
                bs_desc_base,
                4,
            )
            # Panels 10..15 (3 even+odd pairs): 4-slot [288..319] (Z5 live from panel 10).
            for _ in cutlass.range(3, unroll=1):
                s0, ph0 = slot, phase
                s1, ph1 = self._step_ring(s0, ph0)
                slot, phase = self._step_ring(s1, ph1)
                self._compute_fc1_panel(
                    tbase,
                    bar,
                    mask,
                    s0,
                    ph0,
                    s1,
                    ph1,
                    Int32(0),
                    ad_x0,
                    ad_x1,
                    ad_x01,
                    ad_x1_k64,
                    bd_wide_base,
                    bd_base,
                    bs_desc_base,
                    3,
                )
                s0, ph0 = slot, phase
                s1, ph1 = self._step_ring(s0, ph0)
                slot, phase = self._step_ring(s1, ph1)
                self._compute_fc1_panel(
                    tbase,
                    bar,
                    mask,
                    s0,
                    ph0,
                    s1,
                    ph1,
                    Int32(1),
                    ad_x0,
                    ad_x1,
                    ad_x01,
                    ad_x1_k64,
                    bd_wide_base,
                    bd_base,
                    bs_desc_base,
                    3,
                )
            _done(bar + self.p_free, mask)

            for panel in cutlass.range(self.fc2_steps, unroll=1):
                slot, phase = self._compute_fc2_panel(
                    base,
                    tbase,
                    bar,
                    mask,
                    slot,
                    phase,
                    seq,
                    panel,
                    bd_wide_base,
                    bd_base,
                    zs_desc_base,
                    bs_desc_base,
                )
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

    @cute.jit
    def _epilogue_swiglu_lut(
        self, tm, dst, sc, gain, restore, free_addr, lut_reg, in_tmem: cutlass.Constexpr
    ):
        raise NotImplementedError("Subclasses must implement _epilogue_swiglu_lut")

    @cute.jit
    def _epilogue(self, mGain, mOut, base, tbase, bar, meta, warp, lane):
        from ._nvfp4_swiglu_pipe import _init_e4m3_lut_lane

        gain = mGain[0].to(Float32)
        restore = mGain[1].to(Float32)
        prob = restore * Float32(2.0**-15)
        lut_reg = (
            _init_e4m3_lut_lane(lane)
            if cutlass.const_expr(self.use_shfl_rcp)
            else Int32(0)
        )
        wg = warp // 4
        row0 = (warp % 4) * 32
        row = row0 + lane
        word = (row & 31) * 4 + (row >> 5)
        free_addr = _bar_address(bar + self.acc_free, Int32(0))
        tm = tbase + (row0 << 16) + wg * 64
        scale_base = (
            base + self.zs_base + word * 4 + (wg & 1) * 2 + (wg >> 1) * _SF_BYTES
        )
        tm_z_even = tbase + (row0 << 16) + self.z_tmem_col + wg * 4
        tm_z_odd = tm_z_even + 16
        sm_z_even = base + self.z_base + row * 128 + (wg ^ (row & 7)) * 16
        sm_z_odd = base + self.z_base + row * 128 + ((wg + 4) ^ (row & 7)) * 16
        first_row = row0 + (lane & 15)
        col0 = wg * 64 + (lane >> 4) * (32 if self.use_ldred_int8 else 16)
        out_base = mOut.iterator.toint()
        if cutlass.const_expr(self.out_int8):
            total_rows = Int64(cute.size(mOut)) // Int64(INT8_OUT_ROW_BYTES)
            out_sf_base = out_base + total_rows * Int64(self.dim)

        seq = Int32(0)
        expert, first, valid = self._read_item(bar, meta, seq)
        while expert >= 0:
            for tile in cutlass.range(self.z_tmem, unroll=1):
                phase = (seq ^ tile) & 1
                _wait(bar + self.acc_ready, phase)
                tcgen05_fence_after()
                sc0 = scale_base + tile * (4 * _SF_BYTES)
                self._epilogue_swiglu_lut(
                    tm,
                    tm_z_even + tile * 32,
                    sc0,
                    gain,
                    restore,
                    free_addr,
                    lut_reg,
                    True,
                )
                _wait(bar + self.acc_ready + 1, phase)
                tcgen05_fence_after()
                self._epilogue_swiglu_lut(
                    tm,
                    tm_z_odd + tile * 32,
                    sc0 + 2 * _SF_BYTES,
                    gain,
                    restore,
                    free_addr,
                    lut_reg,
                    True,
                )
            for tile_off in cutlass.range_constexpr(2):
                tile = self.z_tmem + tile_off
                phase = (seq ^ tile) & 1
                _wait(bar + self.acc_ready, phase)
                tcgen05_fence_after()
                sc0 = scale_base + tile * (4 * _SF_BYTES)
                self._epilogue_swiglu_lut(
                    tm,
                    sm_z_even + tile_off * _A_BYTES,
                    sc0,
                    gain,
                    restore,
                    free_addr,
                    lut_reg,
                    False,
                )
                _wait(bar + self.acc_ready + 1, phase)
                tcgen05_fence_after()
                self._epilogue_swiglu_lut(
                    tm,
                    sm_z_odd + tile_off * _A_BYTES,
                    sc0 + 2 * _SF_BYTES,
                    gain,
                    restore,
                    free_addr,
                    lut_reg,
                    False,
                )
                if cutlass.const_expr(self.defer_tmem_st_wait and tile_off == 0):
                    _asm(
                        "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;",
                        "",
                    )
                _release_smem()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    _notify(bar + self.z_ready + tile_off, Int32(0))

            _wait(bar + self.acc_ready, seq & 1)
            tcgen05_fence_after()
            if cutlass.const_expr(self.use_ldred_int8):
                v0, r0_0, r0_1 = read_16rows_maxabs_sm103(tm)
            else:
                v0 = _read_16rows(tm)
            tcgen05_fence_before()
            with cute.arch.elect_one():
                _notify(bar + self.acc_free, Int32(0))
            if row0 < valid:
                if cutlass.const_expr(self.use_ldred_int8):
                    r_idx = Int64(first + first_row)
                    write_pair_oai_int8_b64_bf16_sm103(
                        v0,
                        r0_0,
                        r0_1,
                        prob,
                        out_base + r_idx * self.dim + col0,
                        out_sf_base + r_idx * 16 + wg * 2,
                        valid - first_row,
                        self.dim,
                        lane,
                    )
                else:
                    out0 = out_base + (Int64(first + first_row) * self.dim + col0) * 2
                    _write_pair_oai_streamed(
                        v0, prob, out0, valid - first_row, self.dim
                    )
            n_exp, n_first, n_valid = self._read_item(bar, meta, seq + 1)
            _spin_then_cluster_acquire(bar + self.acc_ready + 1, seq & 1)
            tcgen05_fence_after()
            if cutlass.const_expr(self.use_ldred_int8):
                v1, r1_0, r1_1 = read_16rows_maxabs_sm103(tm)
            else:
                v1 = _read_16rows(tm)
            tcgen05_fence_before()
            with cute.arch.elect_one():
                _notify(bar + self.acc_free, Int32(0))
            if row0 < valid:
                if cutlass.const_expr(self.use_ldred_int8):
                    r_idx = Int64(first + first_row)
                    write_pair_oai_int8_b64_bf16_sm103(
                        v1,
                        r1_0,
                        r1_1,
                        prob,
                        out_base + r_idx * self.dim + (self.n + col0),
                        out_sf_base + r_idx * 16 + (4 + wg) * 2,
                        valid - first_row,
                        self.dim,
                        lane,
                    )
                else:
                    out1 = (
                        out_base
                        + (Int64(first + first_row) * self.dim + (self.n + col0)) * 2
                    )
                    _write_pair_oai_streamed(
                        v1, prob, out1, valid - first_row, self.dim
                    )
            seq += 1
            expert, first, valid = n_exp, n_first, n_valid


__all__ = ["GroupedNvfp4K96Tanh", "pack_grouped_n256"]
