# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""SM100 N=256 2-CTA NVFP4 grouped expert kernel using hardware tanh.approx.f32 SwiGLU-OAI."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute  # noqa: PLR0402 - Repository CuTe import convention.
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op

from ._combine import INT8_OUT_ROW_BYTES, write_pair_oai_int8_b64_bf16
from ._primitives import (
    _A_BYTES,
    _DEFAULT_PAYLOAD,
    _EVICT_FIRST,
    _EVICT_LAST,
    _K_BYTES,
    _M,
    _META_SLOTS,
    _SF_BYTES,
    _SW128_DESC,
    _acquire_smem,
    _asm,
    _bar_address,
    _descriptor,
    _done,
    _ld_shared_v4_s32,
    _load_words,
    _notify,
    _read_16rows,
    _release_smem,
    _take,
    _tcgen05_gemm,
    _transfer,
    _tree_max,
    _write_pair_oai_streamed,
    arrive_cluster_barrier,
    ld_shared_u32,
    shared_address,
    st_shared_v4_u32,
    tcgen05_fence_after,
    tcgen05_fence_before,
)

# Exact 512-column TMEM map: 256 acc + 32 SFA + 64 SFB (2-bank sf_n=2) + 160 Z_tmem (5 strips).
_SFA_COL = 256
_SFB_COL = 288
_Z_TMEM_COL = 352
_Z_TMEM_STRIPS = 5

_OAI_HALF_ALPHA_2P15_BITS = 0x37D9DB23  # 0.851 / 32768.0
_OAI_HALF_BITS = 0x3F000000  # 0.5
_OAI_LIMIT_2P15_BITS = 0x48600000  # 7.0 * 32768.0
_OAI_BIAS_2P15_BITS = 0x47000000  # 1.0 * 32768.0
_SF_DESC = (1 << 46) | (8 << 32)


@cute.jit
def _wait(bar, phase):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _queue_wait(bar, phase):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _cluster_acquire(bar, phase):
    _asm(
        "{ .reg .pred done; retry: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "done, [$0], $1; @!done bra retry; }",
        "r,r",
        shared_address(bar),
        Int32(phase),
    )


@cute.jit
def _copy_sf_desc(dst, desc):
    _asm("tcgen05.cp.cta_group::2.32x128b.warpx4 [$0], $1;", "r,l", dst, desc)


@dsl_user_op
def _swiglu_oai_x64_tanh(
    tm_addr,
    data,
    scale,
    gain,
    restore,
    release,
    *,
    static_z_in_tmem: bool,
    loc=None,
    ip=None,
):
    """x64 TMEM load + tanh.approx.f32 OAI SwiGLU + NVFP4 block-16 quant (cross_blk_ring1)."""
    slope_hi_lo = f"0x{_OAI_HALF_ALPHA_2P15_BITS:08x}{_OAI_HALF_ALPHA_2P15_BITS:08x}"
    half_hi_lo = f"0x{_OAI_HALF_BITS:08x}{_OAI_HALF_BITS:08x}"
    bias_hi_lo = f"0x{_OAI_BIAS_2P15_BITS:08x}{_OAI_BIAS_2P15_BITS:08x}"
    lim_f = f"0f{_OAI_LIMIT_2P15_BITS:08x}"

    code = [
        "{ .reg .f32 g<32>, u<32>, h<16>, peak<16>, fac, inv, aa, ab, ta, tb;",
        ".reg .b32 bits, p<4>, sf<2>;",
        ".reg .b64 pair, factor, gx2, ux2, ax2, px2, c_slope, c_half, c_bias, c_rest, c_gain;",
        ".reg .b16 halfw; .reg .b8 nibble<4>; .reg .pred is_unit;",
        "setp.eq.f32 is_unit, $4, 0f3f800000;",
        f"mov.b64 c_slope, {slope_hi_lo};",
        f"mov.b64 c_half,  {half_hi_lo};",
        f"mov.b64 c_bias,  {bias_hi_lo};",
        "mov.b64 c_rest,  {$4,$4};",
        "mov.b64 c_gain,  {$3,$3};",
    ]
    all64 = ",".join([f"g{i}" for i in range(32)] + [f"u{i}" for i in range(32)])
    code.append(f"tcgen05.ld.sync.aligned.32x32b.x64.b32 {{{all64}}}, [$2];")
    code.append("tcgen05.wait::ld.sync.aligned;")
    code.append(
        "{ .reg .pred issue; tcgen05.fence::before_thread_sync; "
        "elect.sync _|issue, 0xffffffff; "
        "@issue mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [$5]; }"
    )
    code.append("@is_unit bra.uni L_sw_start;")
    for i in range(0, 32, 2):
        code.append(
            f"mov.b64 gx2, {{g{i},g{i + 1}}}; mul.rn.f32x2 gx2, gx2, c_rest; mov.b64 {{g{i},g{i + 1}}}, gx2;"
            f" mov.b64 ux2, {{u{i},u{i + 1}}}; mul.rn.f32x2 ux2, ux2, c_rest; mov.b64 {{u{i},u{i + 1}}}, ux2;"
        )
    code.append("L_sw_start:")

    def start_tanh(gi: str, gj: str, ui: str, uj: str) -> str:
        return (
            f"min.f32 {gi}, {gi}, {lim_f}; min.f32 {gj}, {gj}, {lim_f};"
            f" mov.b64 gx2, {{{gi},{gj}}}; mul.rn.f32x2 ax2, gx2, c_slope;"
            f" mov.b64 {{aa,ab}}, ax2; tanh.approx.f32 ta, aa; tanh.approx.f32 tb, ab;"
            f" min.xorsign.abs.f32 {ui}, {ui}, {lim_f}; min.xorsign.abs.f32 {uj}, {uj}, {lim_f};"
            f" mov.b64 ux2, {{{ui},{uj}}}; add.rn.f32x2 ux2, ux2, c_bias; mov.b64 {{{ui},{uj}}}, ux2;"
        )

    def finish_pair(gi: str, gj: str, ui: str, uj: str, hi: str, hj: str) -> str:
        return (
            f"mov.b64 ax2, {{ta,tb}}; fma.rn.f32x2 ax2, ax2, c_half, c_half;"
            f" mov.b64 gx2, {{{gi},{gj}}}; mul.rn.f32x2 px2, gx2, ax2;"
            f" mov.b64 ux2, {{{ui},{uj}}}; mul.rn.f32x2 pair, px2, ux2;"
            f" mov.b64 {{{hi},{hj}}}, pair;"
        )

    def scale_and_inv(blk_id: int, peak_reg: str) -> list[str]:
        return [
            f"mul.rn.f32 fac, {peak_reg}, 0f31aaaaab;",
            "max.f32 fac, fac, 0f3c800000;",
            "cvt.rn.satfinite.e4m3x2.f32 halfw, 0f00000000, fac;",
            f"cvt.u32.u16 sf{blk_id}, halfw;",
            f"shl.b32 bits, sf{blk_id}, 20; add.u32 bits, bits, 0x48800000; mov.b32 fac, bits;",
            "rcp.approx.ftz.f32 inv, fac;",
            "mov.b64 factor, {inv,inv};",
        ]

    code.append(start_tanh("g0", "g1", "u0", "u1"))
    for p in range(8):
        i = 2 * p
        code.append(
            finish_pair(
                f"g{i}", f"g{i + 1}", f"u{i}", f"u{i + 1}", f"h{i}", f"h{i + 1}"
            )
        )
        ni = i + 2 if p + 1 < 8 else 16
        code.append(start_tanh(f"g{ni}", f"g{ni + 1}", f"u{ni}", f"u{ni + 1}"))
    code.append("@is_unit bra.uni L_swq_0;")
    for i in range(0, 16, 2):
        code.append(
            f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
        )
    code.append("L_swq_0:")
    ops0, peak0 = _tree_max([f"h{i}" for i in range(16)])
    code.extend(ops0)
    code.extend(scale_and_inv(0, peak0))
    for p in range(8):
        i = 2 * p
        gi, gj = f"g{16 + i}", f"g{17 + i}"
        ui, uj = f"u{16 + i}", f"u{17 + i}"
        code.append(
            f"mov.b64 pair, {{h{i},h{i + 1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i + 1}}}, pair;"
            f" cvt.rn.satfinite.e2m1x2.f32 nibble{p % 4}, h{i + 1}, h{i};"
        )
        if p == 3:
            code.append("mov.b32 p0, {nibble0,nibble1,nibble2,nibble3};")
        elif p == 7:
            code.append("mov.b32 p1, {nibble0,nibble1,nibble2,nibble3};")
        code.append(finish_pair(gi, gj, ui, uj, f"h{i}", f"h{i + 1}"))
        if p + 1 < 8:
            ni, nj = 16 + i + 2, 16 + i + 3
            code.append(start_tanh(f"g{ni}", f"g{nj}", f"u{ni}", f"u{nj}"))
    code.append("@is_unit bra.uni L_swq_1;")
    for i in range(0, 16, 2):
        code.append(
            f"mov.b64 ax2, {{h{i},h{i + 1}}}; mul.rn.f32x2 ax2, ax2, c_gain; mov.b64 {{h{i},h{i + 1}}}, ax2;"
        )
    code.append("L_swq_1:")
    ops1, peak1 = _tree_max([f"h{i}" for i in range(16)])
    code.extend(ops1)
    code.extend(scale_and_inv(1, peak1))
    for i in range(0, 16, 2):
        code.append(
            f"mov.b64 pair, {{h{i},h{i + 1}}}; mul.rn.f32x2 pair, pair, factor; mov.b64 {{h{i},h{i + 1}}}, pair;"
            f" cvt.rn.satfinite.e2m1x2.f32 nibble{(i // 2) % 4}, h{i + 1}, h{i};"
        )
        if i == 6:
            code.append("mov.b32 p2, {nibble0,nibble1,nibble2,nibble3};")
        elif i == 14:
            code.append("mov.b32 p3, {nibble0,nibble1,nibble2,nibble3};")

    code.append("shl.b32 sf1, sf1, 8; or.b32 sf0, sf0, sf1; st.shared.b16 [$1], sf0;")
    if static_z_in_tmem:
        code.extend(
            [
                "tcgen05.st.sync.aligned.32x32b.x4.b32 [$0], {p0,p1,p2,p3};",
                "tcgen05.wait::st.sync.aligned; tcgen05.fence::before_thread_sync;",
                "}",
            ]
        )
    else:
        code.extend(["st.shared.v4.b32 [$0], {p0,p1,p2,p3};", "}"])
    _asm(
        " ".join(code),
        "r,r,r,f,f,r",
        data,
        scale,
        tm_addr,
        gain,
        restore,
        release,
        loc=loc,
        ip=ip,
    )


class GroupedNvfp4N256Tanh:
    """SM100 NVFP4 D=512 I=2048 OAI SwiGLU expert using tanh.approx.f32 and N=256."""

    def __init__(
        self,
        dim: int = 512,
        inter_dim: int = 2048,
        *,
        int8_out: bool = False,
    ):
        if (dim, inter_dim) != (512, 2048):
            raise ValueError("GroupedNvfp4N256Tanh requires D=512, I=2048")
        self.dim = dim
        self.inter_dim = inter_dim
        self.int8_out = int8_out
        self.cluster = 2
        self.pack = 2
        self.block = 16
        self.atoms = 4
        self.n = 256
        self.half = 128
        self.sf_n = 2
        self.fc1_steps = 16
        self.fc2_steps = 2
        self.xt = 2
        self.zt = 8
        self.z_bars = 2
        self.z_tmem_col = _Z_TMEM_COL
        self.z_tmem = _Z_TMEM_STRIPS  # 5
        self.z_smem_strips = self.zt - self.z_tmem  # 3
        self.x_atoms = 8
        self.b1 = self.fc1_steps * self.xt  # 32
        self.b2 = self.fc2_steps * self.zt  # 16
        self.b_bytes = self.half * _K_BYTES  # 16 KiB
        self.bs_bytes = self.sf_n * self.atoms * _SF_BYTES  # 4 KiB
        self.stages = 6
        self.b_ring = 6
        self.weight_warp = 16
        self.mma_warp = 17
        self.work_warp = 18
        self.threads = 19 * 32
        self.weight_hint = _EVICT_LAST

        # SMEM offsets (220 KiB <= 225 KiB).
        self.x_base = 0
        self.z_base = self.xt * _A_BYTES
        self.b_base = self.z_base + self.z_smem_strips * _A_BYTES
        self.xs_base = self.b_base + self.stages * self.b_bytes
        self.zs_base = self.xs_base + self.x_atoms * _SF_BYTES
        self.bs_base = self.zs_base + self.zt * self.atoms * _SF_BYTES
        self.storage = self.bs_base + self.stages * self.bs_bytes
        assert self.storage <= _DEFAULT_PAYLOAD
        assert (self.storage >> 4) < 0x4000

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
        self.z_free = reserve(1)
        self.acc_ready = reserve(1, 1)
        self.acc_free = reserve(32)
        self.q_ready = reserve(*([1] * _META_SLOTS))
        self.claim_ready = reserve(1)
        self.claim_free = reserve(1)
        self.counts = tuple(arrivals)
        self.meta_stride = 4
        self.meta_words = _META_SLOTS * self.meta_stride

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mXS: cute.Tensor,
        mGain: cute.Tensor,
        mB1: cute.Tensor,
        mS1: cute.Tensor,
        mB2: cute.Tensor,
        mS2: cute.Tensor,
        mEnd: cute.Tensor,
        mCounter: cute.Tensor,
        mOut: cute.Tensor,
        sms: Int32,
        stream: cuda.CUstream,
    ):
        rows = Int32(cute.size(mXS) // (self.dim // (self.block * 4)))
        matrix = cute.make_tensor(
            cute.recast_ptr(mX.iterator, dtype=Uint8),
            cute.make_layout((self.dim // self.pack, rows)),
        )
        tile = (_K_BYTES, _M)
        dest = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(tile)
        )
        x_atom, _ = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO), matrix, dest, tile
        )
        b1, s1 = self._weights(mB1, mS1)
        b2, s2 = self._weights(mB2, mS2)
        self.kernel(x_atom, mXS, mGain, b1, s1, b2, s2, mEnd, mCounter, mOut).launch(
            grid=(sms, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(2, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _weights(self, mB, mS):
        weight_shape = (_K_BYTES, self.n, cute.size(mB) // (self.n * 32))
        target = (_K_BYTES, self.half, 1)
        view = cute.make_tensor(
            cute.recast_ptr(mB.iterator, dtype=Uint8), cute.make_layout(weight_shape)
        )
        dest = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0, cute.make_layout(target)
        )
        op = cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.TWO)
        b, _ = cpasync.make_tiled_tma_atom(op, view, dest, target)
        sf_view = cute.make_tensor(
            cute.recast_ptr(mS.iterator, dtype=Uint8),
            cute.make_layout((128, cute.size(mS) // 32)),
        )
        sf_tile = (128, self.sf_n * self.atoms * 4)
        sf, _ = cpasync.make_tiled_tma_atom(
            op, sf_view, cute.make_layout(sf_tile), sf_tile
        )
        return b, sf

    @cute.kernel
    def kernel(self, x_atom, mXS, mGain, b1, s1, b2, s2, mEnd, mCounter, mOut):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_tensor(
            Uint8, cute.make_layout((self.storage,)), byte_alignment=1024
        )
        base = shared_address(buf.iterator)
        bar = smem.allocate_tensor(
            Int64, cute.make_layout((len(self.counts),)), byte_alignment=16
        ).iterator
        meta = smem.allocate_tensor(
            Int32, cute.make_layout((self.meta_words + 2,)), byte_alignment=16
        )
        holder = shared_address(meta.iterator + self.meta_words + 1)
        if warp == 0:
            cpasync.prefetch_descriptor(x_atom)
            cpasync.prefetch_descriptor(b1)
            cpasync.prefetch_descriptor(s1)
            cpasync.prefetch_descriptor(b2)
            cpasync.prefetch_descriptor(s2)
        if warp == self.weight_warp:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(len(self.counts)):
                    cute.arch.mbarrier_init(bar + i, Int32(self.counts[i]))
                cute.arch.mbarrier_init_fence()
        if warp == self.mma_warp:
            _asm(
                "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], 512; "
                "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;",
                "r",
                holder,
            )
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        tbase = Int32(ld_shared_u32(holder))
        if warp == self.work_warp:
            self._schedule(
                _descriptor(x_atom), mXS, mEnd, mCounter, base, bar, meta, rank, lane
            )
        elif warp == self.weight_warp:
            self._load_weights(
                _descriptor(b1),
                _descriptor(s1),
                _descriptor(b2),
                _descriptor(s2),
                base,
                bar,
                meta,
                rank,
            )
        elif warp == self.mma_warp:
            if rank == 0:
                with cute.arch.elect_one():
                    self._compute(base, tbase, bar, meta, Int32(3))
        else:
            self._epilogue(mGain, mOut, base, tbase, bar, meta, warp, lane)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == self.mma_warp:
            _asm("tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, 512;", "r", tbase)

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
    def _schedule(self, desc, mXS, mEnd, mCounter, base, bar, meta, rank, lane):
        width = _M * 2
        total = cute.size(mEnd)
        seq = Int32(0)
        epoch = Int32(0)
        expert = Int32(-1)
        last = Int32(0)
        first = Int32(0)
        boundary = Int32(0)
        previous = Int32(0)
        done = Int32(0)
        while done == 0:
            start = cute.arch.block_idx()[0] // 2
            if epoch != 0:
                prefix = cute.arch.grid_dim()[0] // 2
                ticket = self._claim(
                    mCounter, bar, meta, rank, lane, epoch - 1, Int32(1)
                )
                start = prefix + ticket
            tile = start
            while (tile >= boundary) & (expert + 1 < total):
                expert += 1
                first = last
                last = mEnd[expert]
                previous = boundary
                length = last - first
                boundary += length // width + Int32(length % width != 0)
            if tile < boundary:
                origin = first + (tile - previous) * width
                begin = origin + cutlass.min(rank * _M, last - origin)
                valid = cutlass.min(Int32(_M), last - begin)
                self._publish(bar, meta, seq, expert, begin, valid)
                self._load_x(desc, mXS, base, bar, lane, begin, valid, seq)
                seq += 1
            else:
                done = Int32(1)
            epoch += 1
        if seq > 0:
            _cluster_acquire(bar + self.p_free, (seq - 1) & 1)
        self._publish(bar, meta, seq, Int32(-1), Int32(0), Int32(0))

    @cute.jit
    def _load_x(self, desc, mXS, base, bar, lane, first, valid, seq):
        _cluster_acquire(bar + self.p_free, (seq & 1) ^ 1)
        with cute.arch.elect_one():
            ready = _bar_address(bar + self.p_ready, Int32(0))
            for j in cutlass.range_constexpr(self.xt):
                _transfer(
                    base + j * _A_BYTES,
                    desc,
                    (j * _K_BYTES, first),
                    ready,
                    None,
                    _EVICT_FIRST,
                )
        for word in cutlass.range_constexpr(0, self.x_atoms, 4):
            vals = []
            for i in cutlass.range_constexpr(4):
                row = lane + i * 32
                src = cutlass.max(first + cutlass.min(row, valid - 1), Int32(0))
                vals.append(
                    _load_words(
                        mXS.iterator.toint() + (Int64(src) * self.x_atoms + word) * 4,
                        4,
                    )
                )
            for i in cutlass.range_constexpr(4):
                st_shared_v4_u32(
                    base + self.xs_base + (word + i) * _SF_BYTES + lane * 16,
                    vals[0][i],
                    vals[1][i],
                    vals[2][i],
                    vals[3][i],
                )
        _release_smem()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            _asm(
                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                "r,r",
                _bar_address(bar + self.p_ready, Int32(0)),
                Int32(self.xt * _A_BYTES),
            )

    @cute.jit
    def _fetch_inc(
        self,
        b,
        s,
        base,
        bar,
        rank,
        start_k: cutlass.Constexpr,
        begin,
        count: cutlass.Constexpr,
    ):
        with cute.arch.elect_one():
            slot = Int32(start_k % 6)
            phase = Int32((start_k // 6) & 1)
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
                _transfer(
                    dst, b, (0, rank * self.half, idx), ready, None, self.weight_hint
                )
                expected = self.b_bytes + Int32(rank == 0) * (2 * self.bs_bytes)
                _asm(
                    "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [$0], $1;",
                    "r,r",
                    ready,
                    expected,
                )
                slot += 1
                if slot == 6:
                    slot = Int32(0)
                    phase = phase ^ 1

    @cute.jit
    def _load_weights(self, b1, s1, b2, s2, base, bar, meta, rank):
        seq = Int32(0)
        expert, _, _ = self._read_item(bar, meta, seq)
        while expert >= 0:
            self._fetch_inc(b1, s1, base, bar, rank, 0, expert * self.b1, self.b1)
            self._fetch_inc(b2, s2, base, bar, rank, self.b1, expert * self.b2, self.b2)
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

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
    def _stage_b_desc(
        self, sf_bs_desc, tbase, bar, slot, phase, strip: cutlass.Constexpr
    ):
        _wait(bar + self.b_ready + slot, phase)
        tcgen05_fence_after()
        slot_desc = sf_bs_desc + Int64(slot * (self.bs_bytes >> 4))
        bank = (strip & 1) * 4
        for i in cutlass.range_constexpr(self.atoms):
            atom_slot = bank + i
            for side in cutlass.range_constexpr(self.sf_n):
                off16 = (side * self.atoms + i) * (_SF_BYTES >> 4)
                _copy_sf_desc(
                    tbase + _SFB_COL + 8 * atom_slot + 4 * side,
                    slot_desc + Int64(off16),
                )

    @cute.jit
    def _stage_fc2_desc(
        self,
        sf_zs_desc,
        sf_bs_desc,
        tbase,
        bar,
        slot,
        phase,
        seq,
        panel,
        strip: cutlass.Constexpr,
    ):
        self._wait_z_ready(bar, seq, panel, strip)
        bank = (strip & 1) * 4
        zs_strip = sf_zs_desc + Int64(strip * self.atoms * (_SF_BYTES >> 4))
        for i in cutlass.range_constexpr(self.atoms):
            _copy_sf_desc(
                tbase + _SFA_COL + 4 * (bank + i),
                zs_strip + Int64(i * (_SF_BYTES >> 4)),
            )
        self._stage_b_desc(sf_bs_desc, tbase, bar, slot, phase, strip)

    @cute.jit
    def _compute(self, base, tbase, bar, meta, mask):
        ad0 = Int64(((base >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
        ad1 = Int64((((base + _A_BYTES) >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
        bd_base = Int64((((base + self.b_base) >> 4) & 0x3FFF)) | Int64(_SW128_DESC)
        sf_xs_desc = Int64((((base + self.xs_base) >> 4) & 0x3FFF)) | Int64(_SF_DESC)
        sf_zs_desc = sf_xs_desc + Int64((self.zs_base - self.xs_base) >> 4)
        sf_bs_desc = sf_xs_desc + Int64((self.bs_base - self.xs_base) >> 4)

        seq = Int32(0)
        expert, _, _ = self._read_item(bar, meta, seq)
        while expert >= 0:
            _wait(bar + self.p_ready, seq & 1)
            _acquire_smem()
            tcgen05_fence_after()
            for j in cutlass.range_constexpr(self.x_atoms):
                _copy_sf_desc(
                    tbase + _SFA_COL + 4 * j, sf_xs_desc + Int64(j * (_SF_BYTES >> 4))
                )
            s0 = Int32(0)
            ph = Int32(0)
            for panel in cutlass.range(self.fc1_steps, unroll=2):
                s1 = s0 + 1
                self._stage_b_desc(sf_bs_desc, tbase, bar, s0, ph, 0)
                self._stage_b_desc(sf_bs_desc, tbase, bar, s1, ph, 1)
                bd0 = bd_base + Int64(s0 * (self.b_bytes >> 4))
                bd1 = bd0 + Int64(self.b_bytes >> 4)
                _wait(bar + self.acc_free, (panel & 1) ^ 1)
                tcgen05_fence_after()
                for k_step in cutlass.range_constexpr(4):
                    _tcgen05_gemm(
                        tbase,
                        ad0 + Int64(k_step * 2),
                        bd0 + Int64(k_step * 2),
                        tbase + _SFA_COL + 4 * k_step,
                        tbase + _SFB_COL + 8 * k_step,
                        k_step,
                        0,
                        self.n,
                        True,
                        False,
                    )
                _done(bar + self.b_free + s0, Int32(self.sender_mask))
                for k_step in cutlass.range_constexpr(4):
                    _tcgen05_gemm(
                        tbase,
                        ad1 + Int64(k_step * 2),
                        bd1 + Int64(k_step * 2),
                        tbase + _SFA_COL + 4 * (4 + k_step),
                        tbase + _SFB_COL + 8 * (4 + k_step),
                        4 + k_step,
                        0,
                        self.n,
                        True,
                        False,
                    )
                _done(bar + self.b_free + s1, Int32(self.sender_mask))
                _done(bar + self.acc_ready + (panel & 1), mask)
                s0 += 2
                if s0 == 6:
                    s0 = Int32(0)
                    ph = ph ^ 1
            _done(bar + self.p_free, mask)
            sl_p = Int32(self.b1 % 6)
            ph_p = Int32((self.b1 // 6) & 1)
            for panel in cutlass.range(self.fc2_steps, unroll=1):
                sl0, ph0 = sl_p, ph_p
                sl1 = sl0 + 1
                ph1 = ph0
                if sl1 == 6:
                    sl1 = Int32(0)
                    ph1 = ph0 ^ 1
                self._stage_fc2_desc(
                    sf_zs_desc, sf_bs_desc, tbase, bar, sl0, ph0, seq, panel, 0
                )
                self._stage_fc2_desc(
                    sf_zs_desc, sf_bs_desc, tbase, bar, sl1, ph1, seq, panel, 1
                )
                bd_pre0 = bd_base + Int64(sl0 * (self.b_bytes >> 4))
                bd_pre1 = bd_base + Int64(sl1 * (self.b_bytes >> 4))
                _wait(bar + self.acc_free, (panel & 1) ^ 1)
                tcgen05_fence_after()
                sl_cur = sl0
                ph_cur = ph0
                for strip in cutlass.range_constexpr(self.zt):
                    bank = (strip & 1) * 4
                    if cutlass.const_expr(strip >= 2):
                        self._stage_fc2_desc(
                            sf_zs_desc,
                            sf_bs_desc,
                            tbase,
                            bar,
                            sl_cur,
                            ph_cur,
                            seq,
                            panel,
                            strip,
                        )
                        bd_c = bd_base + Int64(sl_cur * (self.b_bytes >> 4))
                    elif cutlass.const_expr(strip == 0):
                        bd_c = bd_pre0
                    else:
                        bd_c = bd_pre1
                    for k_step in cutlass.range_constexpr(4):
                        j = strip * 4 + k_step
                        sa = tbase + _SFA_COL + 4 * (bank + k_step)
                        sb = tbase + _SFB_COL + 8 * (bank + k_step)
                        if cutlass.const_expr(strip < self.z_tmem):
                            ad_tm = tbase + self.z_tmem_col + strip * 32 + k_step * 8
                            _tcgen05_gemm(
                                tbase,
                                ad_tm,
                                bd_c + Int64(k_step * 2),
                                sa,
                                sb,
                                j,
                                0,
                                self.n,
                                True,
                                False,
                                ts=True,
                            )
                        else:
                            lo = base + self.z_base + (strip - self.z_tmem) * _A_BYTES
                            ad = Int64(((lo >> 4) & 0x3FFF) + k_step * 2) | Int64(
                                _SW128_DESC
                            )
                            _tcgen05_gemm(
                                tbase,
                                ad,
                                bd_c + Int64(k_step * 2),
                                sa,
                                sb,
                                j,
                                0,
                                self.n,
                                True,
                                False,
                            )
                    _done(bar + self.b_free + sl_cur, Int32(self.sender_mask))
                    sl_cur += 1
                    if sl_cur == 6:
                        sl_cur = Int32(0)
                        ph_cur = ph_cur ^ 1
                _done(bar + self.acc_ready + (panel & 1), mask)
                sl_p = sl_cur
                ph_p = ph_cur
            _done(bar + self.z_free, mask)
            seq += 1
            expert, _, _ = self._read_item(bar, meta, seq)

    @cute.jit
    def _epilogue(self, mGain, mOut, base, tbase, bar, meta, warp, lane):
        gain = mGain[0].to(Float32)
        restore = mGain[1].to(Float32)
        prob = restore * Float32(2.0**-15)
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
        col0 = wg * 64 + (lane >> 4) * 16
        out_base = mOut.iterator.toint()
        if cutlass.const_expr(self.int8_out):
            out_sf_base = out_base + (
                Int64(cute.size(mOut)) // Int64(INT8_OUT_ROW_BYTES)
            ) * Int64(self.dim)

        seq = Int32(0)
        expert, first, valid = self._read_item(bar, meta, seq)
        while expert >= 0:
            _cluster_acquire(bar + self.z_free, (seq & 1) ^ 1)
            for tile in cutlass.range(self.z_tmem, unroll=1):
                phase = (seq ^ tile) & 1
                _wait(bar + self.acc_ready, phase)
                tcgen05_fence_after()
                sc0 = scale_base + tile * (4 * _SF_BYTES)
                _swiglu_oai_x64_tanh(
                    tm,
                    tm_z_even + tile * 32,
                    sc0,
                    gain,
                    restore,
                    free_addr,
                    static_z_in_tmem=True,
                )
                _wait(bar + self.acc_ready + 1, phase)
                tcgen05_fence_after()
                _swiglu_oai_x64_tanh(
                    tm,
                    tm_z_odd + tile * 32,
                    sc0 + 2 * _SF_BYTES,
                    gain,
                    restore,
                    free_addr,
                    static_z_in_tmem=True,
                )
            for tile_off in cutlass.range(self.z_smem_strips, unroll=1):
                tile = self.z_tmem + tile_off
                phase = (seq ^ tile) & 1
                _wait(bar + self.acc_ready, phase)
                tcgen05_fence_after()
                sc0 = scale_base + tile * (4 * _SF_BYTES)
                _swiglu_oai_x64_tanh(
                    tm,
                    sm_z_even + tile_off * _A_BYTES,
                    sc0,
                    gain,
                    restore,
                    free_addr,
                    static_z_in_tmem=False,
                )
                _wait(bar + self.acc_ready + 1, phase)
                tcgen05_fence_after()
                _swiglu_oai_x64_tanh(
                    tm,
                    sm_z_odd + tile_off * _A_BYTES,
                    sc0 + 2 * _SF_BYTES,
                    gain,
                    restore,
                    free_addr,
                    static_z_in_tmem=False,
                )
                if tile_off == self.z_smem_strips - 2:
                    _release_smem()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        _notify(bar + self.z_ready, Int32(0))
                elif tile_off == self.z_smem_strips - 1:
                    _release_smem()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        _notify(bar + self.z_ready + 1, Int32(0))

            _wait(bar + self.acc_ready, seq & 1)
            tcgen05_fence_after()
            v0 = _read_16rows(tm)
            tcgen05_fence_before()
            with cute.arch.elect_one():
                _notify(bar + self.acc_free, Int32(0))
            if row0 < valid:
                if cutlass.const_expr(self.int8_out):
                    r_idx = Int64(first + first_row)
                    write_pair_oai_int8_b64_bf16(
                        v0,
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
            _wait(bar + self.acc_ready + 1, seq & 1)
            tcgen05_fence_after()
            v1 = _read_16rows(tm)
            tcgen05_fence_before()
            with cute.arch.elect_one():
                _notify(bar + self.acc_free, Int32(0))
            if row0 < valid:
                if cutlass.const_expr(self.int8_out):
                    r_idx = Int64(first + first_row)
                    write_pair_oai_int8_b64_bf16(
                        v1,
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
        if seq > 0:
            _wait(bar + self.z_free, (seq - 1) & 1)
