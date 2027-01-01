"""NVFP4 direct GEMM for M <= 4.

One CTA per (route, 128 weight rows). Warp 1 streams the operands while warp 0
issues the scale copies and MMAs. All four warps read the result from TMEM
and run the epilogue. Only the first column of the 128 x 16 accumulator is used.

When RouteInput runs first (H > 8192), and always in down, warp 1 issues
the first S stages of weights before the PDL wait. Otherwise gate/up also
handles routing: it waits before reading ids, then loads a single input row
with all four warps while the weight transfers are in flight. Each ready
barrier counts only bytes transferred through TMA. Down loads the gate/up's
NVFP4 intermediate through TMA or, with ``x_quant``, quantizes the BF16 row
per token into every stage.

Each stage has its own completion barrier. The load warp can reuse a stage
as soon as its MMA completes, independently of the following stage. A separate
commit after the K loop releases all four warps for the epilogue.
"""

import cutlass
import cutlass.cute as cute
import cutlass.memory
from cutlass import Float32, Int32, Int64, Uint16, Uint32
from cutlass._mlir import ir
from cutlass.cute.nvgpu import tcgen05, warp as nvwarp
from cutlass.experimental import primitives as prims

from .activation import as_activation
from .gemm import (
    LOG2E,
    OPERAND_DESC,
    SCALE_DESC,
    _encode,
    cvt_e2m1x2,
    cvt_e4m3x2,
    sel_if_pos,
    div_full,
    ex2_approx,
    fp4_unit_word,
    mma_idesc,
    prefetch_tensormap,
    gmem_bf16,
    smem_ptr,
    st_global,
    tcgen05_cp_32x128b_x4,
    tcgen05_mma_nvf4,
    tmem_load,
    ld_shared_v2_f32,
    use_pdl,
)
from .router import load_route_weight
from .scatter import ld_u32, ld_v4, zero_row


def max3_f32(a, b, c):
    """max(a, b, c): two ``max.f32``, which ptxas fuses into one FMNMX3."""
    return cute.arch.fmax(cute.arch.fmax(a, b), c)


# --------------------------------------------------------------------------------------------
# CuTeDSL building blocks (integer shared-memory addresses)
# --------------------------------------------------------------------------------------------
def stmatrix_x4(addr, words):
    """``stmatrix.m8n8.x4.b16`` of 4 packed words with this thread's row address."""
    src = cute.make_rmem_tensor((4,), Uint32)
    for i in range(4):
        src[i] = words[i]
    dst = cute.make_tensor(smem_ptr(Uint16, addr), cute.make_layout(8))
    cute.copy(
        cute.make_copy_atom(nvwarp.StMatrix8x8x16bOp(False, 4), Uint16),
        cute.recast_tensor(src, Uint16),
        dst,
    )


def ld_bf16x4(addr):
    """``ld.global.v2.b32`` of 4 BF16 at an 8-byte aligned address."""
    p = cute.make_ptr(cutlass.BFloat16, addr, cute.AddressSpace.gmem, assumed_align=8)
    return cute.TensorSSA(
        cute.arch.load(p, ir.VectorType.get([4], cutlass.BFloat16.mlir_type)),
        (4,),
        cutlass.BFloat16,
    )


GS_SCALE = 1.0 / 2688.0  # 0f39C30C31: global scale = amax / (448 * 6)


def make_direct_descriptors(gemm: "DirectGemm", a_q, a_sf, w_q, w_sf):
    """[W, A, W_SF, A_SF] descriptors (128 B each): W boxes of 128 rows, A boxes of 16 rows starting at
    the route's input row, block scales as 5-D [256, 2, K/64, tiles, 1] boxes of one 128-row tile (A: one
    tile per input row). With compact_sf the A scale box fetches the first 128 bytes of each 512-byte
    tile. The global strides are unchanged. A and A_SF have empty descriptor slots when the CTA
    reads the input directly or quantizes it in shared memory."""
    import torch

    k, bk = gemm.k, gemm.bk
    row_bytes = k // 64 * 512

    def operand(x, rows_per_box):
        cols = x.shape[-1]
        return _encode(
            x.data_ptr(),
            [cols, x.numel() // cols],
            [cols],
            [bk // 2, rows_per_box],
            True,
        )

    def scales(x, compact=False):
        tiles = x.numel() // row_bytes
        return _encode(
            x.data_ptr(),
            [256, 2, k // 64, tiles, 1],
            [256, 512, row_bytes, tiles * row_bytes],
            [128, 1, bk // 64, 1, 1] if compact else [256, 2, bk // 64, 1, 1],
            False,
        )

    descs = [
        operand(w_q, 128),
        operand(a_q, 16) if a_q is not None else [0] * 16,
        scales(w_sf),
        scales(a_sf, gemm.compact_sf) if a_sf is not None else [0] * 16,
    ]
    flat = [v - (1 << 64) if v >= (1 << 63) else v for d in descs for v in d]
    return torch.tensor(flat, dtype=torch.int64, device=w_q.device)


class DirectGemm:
    """One CTA per (route, 128 weight rows): ``W[expert rows] @ A[input row]``.

    Args:
        n: Weight rows per expert (2I for gate/up with SwiGLU, H for down).
        k: Reduction size.
        bk: K per stage (256).
        stages: Stages in flight.
        act: SwiGLU of the gate/up rows interleaved per 8 (output N / 2 columns), else BF16 [routes, N].
        routes_per_row: Routes sharing an input row (topk for gate/up, 1 for down).
        trigger_late: trigger PDL dependents after waiting for the previous kernel to finish.
        compact_sf: pack the activation block scales in the two-stage down GEMM.
        input_weights_dtype: if set, gate/up reads the caller's input directly
            and converts route weights of this type to FP32 for down or reduction.
        zero_output: gate/up also clears each output row for fused down.
    """

    def __init__(
        self,
        n,
        k,
        bk,
        stages,
        act,
        routes_per_row,
        *,
        x_quant=False,
        trigger_late=False,
        fused_out=0,
        unit_out=False,
        unit_a_gs=False,
        activation=None,
        num_experts=1,
        base=0,
        wsplit=False,
        compact_sf=False,
        input_weights_dtype=None,
        zero_output=False,
    ):
        # wsplit (locality.localize_weights(localize="split")): the weights and their block scales in the split layout
        # [2, E, N / 2, ...]: the CTA's 128-row weight tile (expert x, N tile nb) is tile locality.split_tile(x NT + nb)
        # of the split rows. The CTAs take the N tiles of the two halves in turn (blockIdx.y 2 j: tile j of the first
        # half, 2 j + 1: of the second), so that each wave reads both dies' memory: in blockIdx order the first half's
        # tiles all came first, all in die 0's memory (on B300 at M = 1 1.08-1.40x the time of the ordinary weights,
        # interleaved 0.99-1.00x)
        self.wsplit = wsplit
        # num_experts = E: a route whose id is outside [0, E) is computed with expert 0; the down GEMM stores a zero
        # row for it (ReduceRoutes then adds 0 times its zeroed weight) or, with fused_out, adds nothing
        self.E = num_experts
        self.base = base  # expert parallelism: local expert = id - base
        self.activation = as_activation(
            activation
        )  # gate/up (act): activation.py; None: the plain SwiGLU
        # unit_out (gate/up; M <= 4 of shapes outside 512 <= I <= 768): the SwiGLU output quantized to NVFP4 with block scales only (a unit second-level
        # scale: the grouped paths' intermediate, gemm.fp4_unit_word), FP4 [routes, N / 4] at out_ptr and the block
        # scales in the direct A layout [routes, N / 128, 512] (one 1-row tile per route) at x_ptr, for a down GEMM
        # that loads its A through the TMA (not x_quant) with unit_a_gs (no row scale). unit_a_gs on the gate/up: the
        # per-tensor input (moe.CuteMoE(per_token_scale=False)), no row scale either
        assert not unit_out or act
        assert not unit_a_gs or not x_quant
        self.unit_out, self.unit_a_gs = unit_out, unit_a_gs
        # fused_out (down; the topk, ``CuteMoE(use_fused_finalize=True)``): the CTA adds its route's output times the
        # route's routing weight (FP32 [routes] at rw_ptr) into the zeroed output row of its token (route //
        # fused_out) instead of storing a routed row (no ReduceRoutes): lane pairs combine two adjacent columns into one
        # ``red.global.add.noftz.bf16x2`` (cute.arch.atomic_add on a bf16x2 vector; a scalar BF16 atomic add compiles to a
        # CAS loop). Outputs: BF16 atomics in a varying order, not deterministic.
        assert not fused_out or not act
        self.fused_out = fused_out
        # Gate/up triggers down after its wait so down can prefetch weights
        # from the caller's ids before its own wait.
        self.trigger_late = trigger_late
        assert n % 128 == 0 and k % bk == 0 and bk == 256
        self.n, self.k, self.bk, self.stages, self.act = n, k, bk, stages, act
        # x_quant: quantize the BF16 input row into every K stage in shared memory (K <= 768; all
        # stages hold the whole row, so stages = K / bk) instead of loading prequantized FP4.
        self.x_quant = x_quant
        assert not x_quant or k <= 768, (
            f"intermediate size {k} > 768: the direct down GEMM stages the whole quantized row and its block scales "
            "in a 512-byte shared-memory scratch (row at 0, scales at 384), which a longer row overflows; "
            "schedule.select_schedule uses the grouped path instead"
        )
        assert not x_quant or stages == k // bk
        self.rpr = routes_per_row
        self.kt = k // bk
        assert stages > 1 and stages <= self.kt
        # row layout: thread t holds columns 4t..4t+3 and 512+4t..512+4t+3
        self.x_half = 512
        self.w_bytes = 128 * bk // 2
        self.a_bytes = 16 * bk // 2
        self.sf_bytes = bk // 64 * 512
        # compact_sf (two-stage down): only accumulator column 0 is used, i.e. the first four bytes of each 512-byte
        # scale tile. The box takes the first 128 bytes of each of a stage's four tiles into the first 512 bytes of a
        # 1 KiB slot; each tcgen05.cp still reads 512 bytes (through byte 895), whose later rows feed unused columns.
        # The FP4 tile keeps its full size.
        assert not compact_sf or (not act and unit_a_gs and stages == 2)
        self.compact_sf = compact_sf
        self.a_sf_bytes = 1024 if compact_sf else self.sf_bytes
        a_transfer = self.a_bytes + (512 if compact_sf else self.sf_bytes)
        self.input_weights_dtype = input_weights_dtype
        self.inline_input = input_weights_dtype is not None
        self.zero_output = zero_output
        if self.inline_input:
            assert act and not x_quant and trigger_late and k <= 8192
        assert not zero_output or self.inline_input
        self.stage_bytes = (
            self.w_bytes
            + self.sf_bytes
            + (0 if x_quant or self.inline_input else a_transfer)
        )
        self.tmem_cols = 64
        self.threads = 128

    @cute.jit
    def __call__(
        self,
        a_gs_ptr: cute.Pointer,
        w_gs_ptr: cute.Pointer,
        ids_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        desc_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        rw_ptr: cute.Pointer,
        q_in,
        sf_in,
        win,
        y_ptr,
        routes: Int32,
        num_experts: Int32,
        stream,
    ):
        S = self.stages
        # A is a single row when read directly. Include the unused part of the
        # last 16-row MMA and 512-byte scale copy in the allocation.
        a_size = self.k // 2 + 2048 if self.inline_input else S * self.a_bytes
        sf_size = self.k // 4 + 512 if self.inline_input else S * self.a_sf_bytes

        @cute.struct
        class Storage:
            sW: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, S * self.w_bytes], 1024
            ]
            sWSF: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, S * self.sf_bytes], 1024
            ]
            sA: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, a_size], 1024]
            sASF: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, sf_size], 1024]
            ready: cute.struct.MemRange[cutlass.Int64, S]
            # One barrier per reusable slot, then one for the final accumulator.
            mma_done: cute.struct.MemRange[cutlass.Int64, S + 1]
            tmem_holding: cute.struct.MemRange[cutlass.Int32, 1]
            # x_quant: the barriers are live while the row is quantized, so its scratch is separate
            qscr: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, 512 if self.x_quant else 16],
                16,
            ]

        self.storage = Storage
        rows = (routes + self.rpr - 1) // self.rpr
        a_gs = cute.make_tensor(a_gs_ptr, cute.make_layout(rows))
        w_gs = cute.make_tensor(w_gs_ptr, cute.make_layout(num_experts))
        ids = cute.make_tensor(ids_ptr, cute.make_layout(routes))
        descs = cute.make_tensor(desc_ptr, cute.make_layout(64))
        out_cols = self.n // 2 if self.act else self.n
        out = cute.make_tensor(
            out_ptr, cute.make_layout((routes, out_cols), stride=(out_cols, 1))
        )
        x = cute.make_tensor(
            x_ptr, cute.make_layout((rows, self.k), stride=(self.k, 1))
        )
        self.kernel(
            a_gs, w_gs, ids, out, descs, x, rw_ptr, q_in, sf_in, win, y_ptr
        ).launch(
            grid=[routes, self.n // 128, 1],
            block=[self.threads, 1, 1],
            stream=stream,
            use_pdl=use_pdl(self, True),
        )

    def _w_row(self, expert, nb):
        """The first row of the CTA's 128-row weight tile (wsplit: in the split layout)."""
        if not self.wsplit:
            return expert * self.n + nb * 128
        h = self.n // 256
        return (((nb // h) * self.E + expert) * h + nb % h) * 128

    @cute.jit
    def _load(
        self, st, desc, slot, kk, w_row, row, ready, part: cutlass.Constexpr = "all"
    ):
        """Issue one stage from the load warp's elected lane. part "w": arm ready for the whole stage (A bytes
        included) and load W / W_SF before the PDL wait; "a": A / A_SF after it; "all": both (refills). A is skipped
        when read directly (inline_input) or quantized in shared memory (x_quant)."""
        bar = ready + slot
        with cute.arch.elect_one():
            if cutlass.const_expr(part != "a"):
                cute.arch.mbarrier_arrive_and_expect_tx(bar, self.stage_bytes)
                prims.cp_async_bulk_tensor_shared_cta_global(
                    st.sW.data_ptr() + slot * self.w_bytes, desc, [kk // 2, w_row], bar
                )
                prims.cp_async_bulk_tensor_shared_cta_global(
                    st.sWSF.data_ptr() + slot * self.sf_bytes,
                    desc + 256,
                    [0, 0, kk // 64, w_row // 128, 0],
                    bar,
                )
            if cutlass.const_expr(
                not self.x_quant and not self.inline_input and part != "w"
            ):
                prims.cp_async_bulk_tensor_shared_cta_global(
                    st.sA.data_ptr() + slot * self.a_bytes,
                    desc + 128,
                    [kk // 2, row],
                    bar,
                )
                prims.cp_async_bulk_tensor_shared_cta_global(
                    st.sASF.data_ptr() + slot * self.a_sf_bytes,
                    desc + 384,
                    [0, 0, kk // 64, row, 0],
                    bar,
                )

    @cute.kernel
    def kernel(
        self,
        a_gs: cute.Tensor,
        w_gs: cute.Tensor,
        ids: cute.Tensor,
        out: cute.Tensor,
        descs: cute.Tensor,
        x: cute.Tensor,
        rw_ptr: cute.Pointer,
        q_in,
        sf_in,
        win,
        y_ptr,
    ):
        S, KT, BK = self.stages, self.kt, self.bk
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        route, nb, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.wsplit):
            nb = (nb % 2) * (self.n // 256) + nb // 2
        smem = cutlass.memory.SmemAllocator()
        st = smem.allocate(self.storage)
        if cutlass.const_expr(self.compact_sf):
            # The last three scale copies also read the padding past the box.
            for s in cutlass.range_constexpr(S):
                addr = st.sASF.data_ptr().toint() + s * self.a_sf_bytes + 512 + tidx * 4
                cute.arch.store(smem_ptr(Uint32, addr, 4), Uint32(0))
            cute.arch.fence_proxy("async.shared", space="cta")
        ready = st.ready.data_ptr()
        mma_done = st.mma_done.data_ptr()
        holding = st.tmem_holding.data_ptr()
        # The NVVM tensor load takes a generic pointer to the descriptor.
        desc = cute.make_ptr(
            cutlass.Uint8,
            descs.iterator.toint(),
            cute.AddressSpace.generic,
            assumed_align=64,
        )
        if warp == 0:
            with cute.arch.elect_one():
                # W, A, W scales, A scales. Inline gate/up uses only W and its scales.
                for d in cutlass.range_constexpr(2 if self.inline_input else 4):
                    prefetch_tensormap(
                        desc.toint() + (256 if self.inline_input else 128) * d
                    )
        if warp == 0:
            cute.arch.alloc_tmem(self.tmem_cols, holding)
        cute.arch.barrier()
        tmem_base = st.tmem_holding.get_tensor(cute.make_layout(1))[0]
        cute.arch.barrier()
        if warp == 0:
            cute.arch.relinquish_tmem_alloc_permit()
        row = route // self.rpr
        if cutlass.const_expr(not self.trigger_late):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.inline_input):
            # First kernel of the chain. Wait for the caller's ids before using
            # them, and before allowing down to read them ahead of its wait.
            cute.arch.griddepcontrol_wait()
        expert = ids[route] - self.base  # the caller's id, skipped outside [0, E)
        expert = Int32(
            cutlass.select_((expert >= 0) & (expert < self.E), expert, Int32(0))
        )
        if warp == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(ready + s, 1)
                    cute.arch.mbarrier_init(mma_done + s, 1)
                cute.arch.mbarrier_init(mma_done + S, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier()
        w_row = self._w_row(expert, nb)
        if warp == 1:
            for s in cutlass.range_constexpr(S):
                self._load(st, desc, s, s * BK, w_row, row, ready, part="w")
        if cutlass.const_expr(not self.inline_input):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.trigger_late):
            cute.arch.griddepcontrol_launch_dependents()
        a_scale = Float32(0.0)
        if cutlass.const_expr(self.x_quant):
            a_scale = self._quantize_row(st, x, row, tidx)
        elif cutlass.const_expr(self.unit_a_gs):
            a_scale = Float32(1.0)
        else:
            a_scale = a_gs[row]
        if cutlass.const_expr(self.inline_input):
            if cutlass.const_expr(self.zero_output):
                if (nb == 0) & (route % self.rpr == 0):
                    zero_row(y_ptr, row, tidx, self.k, 128)
            # One CTA per route (nb 0) writes its FP32 weight, and the token's first route has cleared its output
            # row (fused); down and ReduceRoutes read them only after their PDL wait.
            if (tidx == 0) & (nb == 0):
                weight = load_route_weight(win, Int64(route), self.input_weights_dtype)
                idx = ids[route] - self.base
                routes, _, _ = cute.arch.grid_dim()
                w = cute.make_tensor(rw_ptr, cute.make_layout(routes))
                w[route] = Float32(
                    cutlass.select_((idx >= 0) & (idx < self.E), weight, Float32(0.0))
                )
            self._read_input(st, q_in, sf_in, row, tidx)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier()
        if cutlass.const_expr(not self.x_quant):
            if warp == 1:
                if cutlass.const_expr(not self.inline_input):
                    for s in cutlass.range_constexpr(S):
                        self._load(st, desc, s, s * BK, w_row, row, ready, part="a")
                # Refill exactly KT - S slots. No predication at the tail, where
                # an extra TMA could overwrite the epilogue's shared scratch.
                for prev in cutlass.range(KT - S, unroll=1):
                    slot = prev % S
                    cute.arch.mbarrier_wait(mma_done + slot, (prev // S) % 2)
                    self._load(st, desc, slot, (prev + S) * BK, w_row, row, ready)

        sW = st.sW.data_ptr().toint()
        sWSF = st.sWSF.data_ptr().toint()
        sA = st.sA.data_ptr().toint()
        sASF = st.sASF.data_ptr().toint()
        wsf_col = tmem_base + 16
        asf_col = tmem_base + 32
        idesc = mma_idesc(128, 16)
        KC = BK // 64
        if warp == 0:
            for ki in cutlass.range(KT, unroll=1):
                slot = ki % S
                cute.arch.mbarrier_wait(ready + slot, (ki // S) % 2)
                prims.tcgen05_fence("after_thread_sync")
                wsf_desc = (
                    Int64(((sWSF + slot * self.sf_bytes) >> 4) & 0x3FFF) | SCALE_DESC
                )
                # Inline gate/up keeps every K tile in shared memory, independent of the W ring.
                sf_offset = ki * 64 if self.inline_input else slot * self.a_sf_bytes
                a_offset = ki * 128 if self.inline_input else slot * self.a_bytes
                asf_desc = Int64(((sASF + sf_offset) >> 4) & 0x3FFF) | SCALE_DESC
                offs = [
                    (kc * 32) | ((4 * kc) & 7) << 49 for kc in range(KC)
                ]  # 512 B per 64 K: (off >> 4) | (off >> 7 & 7) << 49
                w_desc = (
                    Int64(((sW + slot * self.w_bytes) >> 4) & 0x3FFF) | OPERAND_DESC
                )
                a_desc = Int64(((sA + a_offset) >> 4) & 0x3FFF) | OPERAND_DESC
                with cute.arch.elect_one():
                    for kc in cutlass.range_constexpr(KC):
                        tcgen05_cp_32x128b_x4(wsf_col + 4 * kc, wsf_desc + offs[kc])
                    for kc in cutlass.range_constexpr(KC):
                        # Stride in 16-byte units: one for inline gate/up, eight for compact down.
                        off = (
                            kc
                            if self.inline_input
                            else (8 * kc if self.compact_sf else offs[kc])
                        )
                        tcgen05_cp_32x128b_x4(asf_col + 4 * kc, asf_desc + off)
                    for kb in cutlass.range_constexpr(KC):
                        accumulate = (ki > 0) if kb == 0 else True
                        tcgen05_mma_nvf4(
                            tmem_base,
                            w_desc + 2 * kb,
                            a_desc + 2 * kb,
                            idesc,
                            wsf_col + 4 * kb,
                            asf_col + 4 * kb,
                            accumulate,
                        )
                    tcgen05.commit(mma_done + slot)
            # The epilogue warps can start waiting before the first stage. Waiting
            # on a recycled slot could observe an earlier pass of the ring.
            with cute.arch.elect_one():
                tcgen05.commit(mma_done + S)
        cute.arch.mbarrier_wait(mma_done + S, 0)
        prims.tcgen05_fence("after_thread_sync")

        lane = tidx % 32
        acc = tmem_load(tmem_base, 1, 1, 1, tidx)
        v = (acc[0] + Float32(0.0)) * (a_scale * w_gs[expert])
        out_base = out.iterator.toint()
        if cutlass.const_expr(self.act):
            # 128 values in TMEM-lane order through shared memory (rows interleaved per 8: row t is output
            # 8 (t / 16) + t % 8, its up row if t / 8 is odd): thread j < 64 gets gate j, up j as one ld.shared.v2
            cute.arch.store(
                smem_ptr(
                    Float32,
                    sW + 4 * (2 * (8 * (tidx // 16) + tidx % 8) + (tidx // 8) % 2),
                    4,
                ),
                v,
            )
            cute.arch.barrier()
            gu = ld_shared_v2_f32(sW + 8 * (tidx % 64))
            if cutlass.const_expr(self.activation.plain):
                o = (
                    div_full(
                        gu[0],
                        ex2_approx((Float32(0.0) - gu[0]) * Float32(LOG2E))
                        + Float32(1.0),
                    )
                    * gu[1]
                )
            else:
                o = self.activation.apply(gu[0], gu[1])
            half = self.n // 2
            if cutlass.const_expr(self.unit_out):
                # warps 0 / 1: outputs nb * 64 + 32 warp + lane, two 16-value blocks per warp
                if warp < 2:
                    word, sfw = fp4_unit_word(o, lane)
                    fb = nb * 64 + 32 * warp
                    if (lane & 7) == 0:
                        st_global(
                            out_base + Int64(route) * (half // 2) + (fb + lane) // 2,
                            word,
                            Uint32,
                            4,
                        )
                    if (lane & 15) == 0:
                        st_global(
                            x.iterator.toint()
                            + (Int64(route) * (half // 64) + nb) * 512
                            + 2 * warp
                            + lane // 16,
                            cutlass.Uint8(sfw & 0xFF),
                            cutlass.Uint8,
                            1,
                        )
            else:
                n_out = nb * 64 + (tidx & 63)
                ob = o.to(cutlass.BFloat16)
                po = gmem_bf16(out_base + (Int64(route) * half + n_out) * 2)
                if (nb < half // 64) & ((tidx & 64) == 0):
                    po[0] = ob
        elif cutlass.const_expr(self.fused_out):
            n_out = nb * 128 + warp * 32 + lane
            vw = v * cute.arch.load(
                cute.make_ptr(
                    Float32,
                    rw_ptr.toint() + Int64(route) * 4,
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                Float32,
            )
            f = cute.make_rmem_tensor((2,), Float32)
            f[0] = vw
            f[1] = cute.arch.shuffle_sync_bfly(
                vw, offset=1
            )  # the odd neighbour's column
            p = cute.make_ptr(
                cutlass.BFloat16,
                out_base + (Int64(route // self.fused_out) * self.n + n_out) * 2,
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            add = (lane & 1) == 0
            e = ids[route] - self.base
            add = add & (e >= 0) & (e < self.E)
            if add:
                cute.arch.atomic_add(p, f.load().to(cutlass.BFloat16).ir_value())
        else:
            n_out = nb * 128 + warp * 32 + lane
            e = ids[route] - self.base
            v = Float32(cutlass.select_((e >= 0) & (e < self.E), v, Float32(0.0)))
            vb = v.to(cutlass.BFloat16)
            po = gmem_bf16(out_base + (Int64(route) * self.n + n_out) * 2)
            n_cols = self.n  # (``self`` cannot be referenced inside a dynamic ``if``)
            if n_out < n_cols:
                po[0] = vb
        prims.tcgen05_fence("before_thread_sync")
        cute.arch.barrier()
        prims.tcgen05_fence("after_thread_sync")
        if warp == 0:
            cute.arch.dealloc_tmem(
                cute.make_ptr(
                    Float32, tmem_base, cute.AddressSpace.tmem, assumed_align=16
                ),
                self.tmem_cols,
            )

    @cute.jit
    def _read_input(self, st, q_in, sf_in, row, tidx):
        """Read one FP4 row and its linear block scales directly from the caller."""
        k = self.k
        a = st.sA.data_ptr().toint()
        sf = st.sASF.data_ptr().toint()
        # The MMA uses 16 rows and tcgen05.cp reads 512 bytes. Only the
        # first row is consumed. Clear the padding beyond the last K tile.
        for j in cutlass.range_constexpr(4):
            cute.arch.store(
                smem_ptr(Uint32, a + k // 2 + tidx * 4 + j * 512, 4), Uint32(0)
            )
        cute.arch.store(smem_ptr(Uint32, sf + k // 4 + tidx * 4, 4), Uint32(0))
        for j in cutlass.range_constexpr((k // 32 + 127) // 128):
            i = tidx + j * 128
            if i < k // 32:
                v = ld_v4(q_in.toint() + Int64(row) * (k // 2) + i * 16)
                # K tile j (128 bytes) at j * 128 with its 16-byte chunks XORed by j % 8 (the 128-byte swizzle of
                # row j % 8): the descriptor at ki * 128 reads tile ki as row 0; the later tiles in rows 1-15 feed
                # only unused columns.
                t = i ^ ((i >> 3) & 7)
                cute.arch.store(smem_ptr(Uint32, a + t * 16, 16), v)
        if tidx < k // 64:
            # Group g (64 K, four E4M3 scales) at g * 16, the rest zero: the copy at (4 ki + kc) * 16 reads it as
            # row 0.
            val = ld_u32(sf_in.toint() + Int64(row) * (k // 16) + 4 * tidx)
            r = cute.make_rmem_tensor((4,), Uint32)
            r.fill(0)
            r[0] = val
            cute.arch.store(smem_ptr(Uint32, sf + tidx * 16, 16), r.load().ir_value())

    @cute.jit
    def _quantize_row(self, st, x, row, tidx):
        """Quantize BF16 row ``row`` to per-token NVFP4 and store it into every stage of A / A_SF
        (16 identical FP4 rows, 128 identical scale rows); returns the row's global scale.

        Math and per-thread layout: thread t loads columns 4t..4t+3 and 512+4t..+3, amax over the CTA
        (redux.sync + shared memory), block max over 4 threads (shfl bfly 2, 1), E4M3 scales from
        rcp.approx(amax / 2688), FP4 with cvt.rn.satfinite.e2m1x2; each stage is written with two
        stmatrix.x4 (replicated registers, same addresses). The row is first gathered, in one pass, in a
        512-byte scratch (``qscr``).
        """
        K = self.k
        warp = tidx // 32
        lane = tidx % 32
        scratch = st.qscr.data_ptr().toint()
        sA = st.sA.data_ptr().toint()
        sASF = st.sASF.data_ptr().toint()
        xrow = x.iterator.toint() + Int64(row) * (K * 2)
        lo_t = ld_bf16x4(xrow + tidx * 8).to(Float32)
        hi_b = cute.make_rmem_tensor((4,), cutlass.BFloat16)
        hi_b.fill(0.0)
        if (4 * tidx + self.x_half) < K:
            hi_b.store(ld_bf16x4(xrow + (self.x_half + 4 * tidx) * 2))
        hi_t = hi_b.load().to(Float32)
        lo = [lo_t[i] for i in range(4)]
        hi = [hi_t[i] for i in range(4)]
        a = [abs(v) for v in lo + hi]
        blk_lo = max3_f32(cute.arch.fmax(a[0], a[1]), a[2], a[3])
        tmax = max3_f32(max3_f32(blk_lo, a[4], a[5]), a[6], a[7])
        wmax = cute.arch.warp_redux_sync(tmax, "fmax")
        if lane == 0:
            cute.arch.store(smem_ptr(Float32, scratch + 4 * warp, 4), wmax)
        cute.arch.barrier()
        m = Float32(0.0)
        if tidx < 4:
            m = cute.arch.load(smem_ptr(Float32, scratch + 4 * tidx, 4), Float32)
        m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=2))
        m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=1))
        if tidx == 0:
            cute.arch.store(smem_ptr(Float32, scratch, 4), m)
        cute.arch.barrier()
        amax = cute.arch.load(smem_ptr(Float32, scratch, 4), Float32)
        gs = amax * Float32(GS_SCALE)
        enc = sel_if_pos(amax, cute.arch.rcp_approx(gs))
        blk_hi = max3_f32(cute.arch.fmax(a[4], a[5]), a[6], a[7])
        b_lo = cute.arch.fmax(blk_lo, cute.arch.shuffle_sync_bfly(blk_lo, offset=2))
        b_lo = cute.arch.fmax(b_lo, cute.arch.shuffle_sync_bfly(b_lo, offset=1))
        b_hi = cute.arch.fmax(blk_hi, cute.arch.shuffle_sync_bfly(blk_hi, offset=2))
        b_hi = cute.arch.fmax(b_hi, cute.arch.shuffle_sync_bfly(b_hi, offset=1))
        sixth = Float32(1.0 / 6.0)
        sf2, sf_lo, sf_hi = cvt_e4m3x2(enc * (b_lo * sixth), enc * (b_hi * sixth))
        inv_lo = sel_if_pos(b_lo, cute.arch.rcp_approx(gs * sf_lo))
        inv_hi = sel_if_pos(b_hi, cute.arch.rcp_approx(gs * sf_hi))
        q = [
            cvt_e2m1x2(inv_lo * lo[0], inv_lo * lo[1]),
            cvt_e2m1x2(inv_lo * lo[2], inv_lo * lo[3]),
            cvt_e2m1x2(inv_hi * hi[0], inv_hi * hi[1]),
            cvt_e2m1x2(inv_hi * hi[2], inv_hi * hi[3]),
        ]
        cute.arch.barrier()  # everyone has read amax from the scratch
        # Packed row (K / 2 bytes) at scratch, block scales (K / 16) at scratch + 384.
        cute.arch.store(
            smem_ptr(Uint16, scratch + 2 * tidx, 2), Uint16(q[0] | (q[1] << 8))
        )
        if (4 * tidx + self.x_half) < K:
            cute.arch.store(
                smem_ptr(Uint16, scratch + 256 + 2 * tidx, 2),
                Uint16(q[2] | (q[3] << 8)),
            )
        if tidx % 4 == 0:
            cute.arch.store(
                smem_ptr(cutlass.Uint8, scratch + 384 + tidx // 4, 1),
                cutlass.Uint8(sf2 & 0xFF),
            )
            if (4 * tidx + self.x_half) < K:
                cute.arch.store(
                    smem_ptr(cutlass.Uint8, scratch + 384 + 32 + tidx // 4, 1),
                    cutlass.Uint8(sf2 >> 8),
                )
        cute.arch.barrier()
        t = tidx
        a_addr = (
            (((t << 4) & 112) | ((t & 96) << 2))
            ^ ((((t >> 3) & 1) * 576) | ((t & 96) >> 1))
        ) | ((t << 6) & 1024)
        s_addr = ((t << 4) & 112) | ((t & 96) << 2) | ((t << 6) & 1536)
        for s in cutlass.range_constexpr(self.kt):
            v = cute.arch.load(
                smem_ptr(Uint32, scratch + 128 * s + 4 * lane, 4), Uint32
            )
            w = [
                cute.arch.load(
                    smem_ptr(Uint32, scratch + 384 + 16 * s + 4 * i, 4), Uint32
                )
                for i in range(4)
            ]
            stmatrix_x4(sA + s * self.a_bytes + a_addr, [v, v, v, v])
            stmatrix_x4(sASF + s * self.a_sf_bytes + s_addr, w)
        # Each writer orders its stores before the async reads, then the
        # barrier publishes them to the thread that issues the MMAs.
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier()
        return gs
