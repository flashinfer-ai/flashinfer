# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""4-pair 1-to-1 Cross-NUMA P2P Bridge transport for p2p_split.

Eliminates NCCL GIN / RDMA completely on 2-NUMA single-node hosts (e.g. EP8:
Socket 0 = [0,1,2,3], Socket 1 = [4,5,6,7]) by pairing each GPU 1-to-1 with its
opposite-NUMA partner (0<->4, 1<->5, 2<->6, 3<->7):

- Dispatch (`bridge_sender`): CTAs 0..N-1 push the contiguous input span
  (activation, activation_sf, topk_idx, topk_weights) 1-to-1 via write-through
  128-bit P2P stores (`st.global.wt.v4.b32`) into partner's segment 1, then
  build compact route records for all N same-NUMA owners from the received
  partner `topk_idx` and write them via same-NUMA P2P (`inbox` + `dsig`).
  Concurrently, CTAs N..N+PF-1 run `t0_prefetch_fc1` to warm L2 with local
  FC1 weights (matching GIN sender's L2 prefetch).
- Compute (Fused-FC12 or Split K1/K2): completely unchanged; `peer_offsets` maps
  every cross-NUMA rank `p` to `proxy(p)`'s segment 1 (local HBM or same-NUMA
  P2P only).
- Combine:
  - Phase 1 (Fused-FC12, `stream_return=False`) and Phase 2 non-streaming:
    `bridge_return_k3` uses `N_PUSH` CTAs (4-8 CTAs for maximal PCIe Gen5 TLP
    write-combining) to reduce the partner's same-NUMA slots in segment 1 into
    1 BF16 row per token and push 1-to-1 via `st.global.wt.v4.b32` to the
    partner's `combine_rx`, exchanges completion flags, then wakes all `N_RET`
    CTAs for full-HBM local K3 reduction into `combine_reduced_output`.
  - Phase 2 streaming (`stream_return=True`): optional K2 per-slot streaming
    forwarder (`MEGAMOE_XNUMA_BRIDGE_STREAM=1`).
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import AddressSpace
from cutlass.cutlass_dsl import Int32, Int64, Float32, T, dsl_user_op

from .xnuma import XnumaK1Config, XnumaK2HeadPfConfig, XnumaK2TileFwdConfig


def _round_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


@dsl_user_op
def _load128_nc(addr: Int64, *, loc=None, ip=None):
    value = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), value, [i])) for i in range(4))


@dsl_user_op
def _store128_wt(
    addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [x.ir_value(loc=loc, ip=ip) for x in (addr, a, b, c, d)],
        "st.global.wt.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store128_cg(
    addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [x.ir_value(loc=loc, ip=ip) for x in (addr, a, b, c, d)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dataclass(frozen=True)
class XnumaBridgeLayout:
    """Reserved control-region layout (segment 0) for XnumaBridgeTransport."""

    world: int
    n_cross: int
    experts_per_rank: int
    tokens_per_rank: int
    topk: int
    hidden: int
    stream_return: bool = False

    # Compatibility flags inspected by mega_runner / green_context
    chunks: int = 0
    rlc: bool = False
    fsplit: int = 1
    pack: bool = False
    ocomb: bool = False
    rflags: bool = False
    compact_rec: bool = True

    @property
    def record_i32(self) -> int:
        return (
            2 * self.experts_per_rank
            + self.tokens_per_rank * min(self.topk, self.experts_per_rank)
        )

    @property
    def record_stride(self) -> int:
        return _round_up(self.record_i32 * 4, 256)

    @property
    def max_tile_slots(self) -> int:
        return max(
            self.world * self.tokens_per_rank * self.topk
            + self.experts_per_rank * 128,
            1024,
        )

    @property
    def offsets(self) -> dict[str, int]:
        off: dict[str, int] = {}
        cur = 0

        def alloc(name: str, nbytes: int) -> None:
            nonlocal cur
            off[name] = cur
            cur = _round_up(cur + max(nbytes, 8), 256)

        alloc("epoch", 8)
        alloc("rx_flag", 8)
        alloc("combine_all_flag", 8)
        alloc("epoch_ack", 8)
        alloc("local_done_send", 4)
        alloc("local_done_ret", 4)
        alloc("local_done_fwd", 4)
        alloc("local_phase_go", 8)
        alloc("same_numa_gsync", 4)
        alloc("xwait_done", 8)
        alloc("k2meta", 8)
        alloc("k2tot", self.experts_per_rank * 4)
        alloc("dsig", self.n_cross * 8)
        alloc("inbox", self.n_cross * self.record_stride)
        alloc("combine_rx", self.tokens_per_rank * self.hidden * 4)
        alloc("slot_done", self.tokens_per_rank * self.topk * 8)
        alloc("tile_done", self.max_tile_slots * 4)
        alloc("sscr", self.n_cross * self.experts_per_rank * 128 * 4)
        off["_total"] = cur
        return off

    @property
    def reserved_bytes(self) -> int:
        return self.offsets["_total"]


class XnumaBridgeTransport:
    """Drop-in replacement for XnumaTransport using 4-pair 1-to-1 P2P bridges."""

    def __init__(
        self,
        tester,
        session,
        layout: XnumaBridgeLayout,
        *,
        reserved_base_offset: int = 0,
        input_regions=None,
        zero_reserved: bool = True,
    ):
        if not getattr(session, "bridge_available", False):
            raise RuntimeError("XnumaBridgeTransport requires session.bridge_available=True")
        self.tester = tester
        self.session = session
        self.layout = layout
        self.rank = tester.rank
        self.cross = tuple(session.bridge_cross_ranks)
        self.same_ranks = tuple(session.bridge_same_ranks)
        self.same_bases = tuple(session.bridge_same_bases)
        self.local_idx = int(session.bridge_local_idx)
        self.partner = int(session.bridge_partner)
        self.partner_base = int(session.bridge_partner_base)
        self.stream_return = bool(layout.stream_return)
        self.is_bridge = True
        self.is_bridge_stream = self.stream_return

        k2 = tester._kernel_k2
        if layout.hidden % int(k2.mma_tiler[0]):
            raise RuntimeError("hidden must be a multiple of the K2 M tile")
        if layout.hidden % 8 != 0:
            raise RuntimeError("XnumaBridgeTransport requires hidden % 8 == 0")
        self.hidden_tiles = layout.hidden // int(k2.mma_tiler[0])

        arena = session.p2p.base
        self.arena = arena
        self.seg1_off = session.segment_offset(1)
        res_base_off = int(reserved_base_offset)
        self.res_off = session.reserved_offset + res_base_off
        self.reserved = arena + self.res_off
        if zero_reserved:
            session.reserved_view(res_base_off, layout.reserved_bytes).zero_()
        self.off = layout.offsets
        self.addr = {name: self.reserved + val for name, val in self.off.items()}

        inputs = (
            tuple(input_regions)
            if input_regions is not None
            else (
                tester.my_activation,
                tester.my_activation_sf,
                tester.my_topk_idx,
                tester.my_topk_weights,
            )
        )
        span_lo = min(int(t.data_ptr()) for t in inputs)
        span_hi = max(int(t.data_ptr()) + t.numel() * t.element_size() for t in inputs)
        combine = tester.combine_output
        co_lo = int(combine.data_ptr())
        co_hi = co_lo + combine.numel() * combine.element_size()
        if not (
            arena <= span_lo
            and span_hi <= arena + session.reserved_offset
            and (co_hi <= span_lo or co_lo >= span_hi)
        ):
            raise RuntimeError(
                "xnuma_bridge needs input buffers in segment 0, disjoint from combine_output"
            )
        if (
            tuple(combine.shape) != (layout.tokens_per_rank, layout.topk, layout.hidden)
            or combine.dtype != torch.bfloat16
        ):
            raise RuntimeError("xnuma_bridge expects a per-slot BF16 combine_output")
        if inputs[2].dtype != torch.int64:
            raise RuntimeError("xnuma_bridge expects int64 my_topk_idx")
        self.span_lo = span_lo
        self.span_bytes = _round_up(span_hi - span_lo, 16)
        # Copy each exact input tensor slice (handles FlashInfer max_tokens > bucket).
        self.input_spans = tuple(
            (
                int(t.data_ptr()),
                _round_up(int(t.numel()) * int(t.element_size()), 16) // 16,
            )
            for t in inputs
        )
        self.combine_addr = co_lo
        self.topk_addr = int(inputs[2].data_ptr())

        self.same_mask = sum(1 << r for r in self.same_ranks)
        self.cross_mask = sum(1 << r for r in self.cross)

        self.t0_pf_info = torch.zeros((2,), dtype=torch.int64, device="cuda")
        self.forward_stream = torch.cuda.Stream()
        self._fused_k3_output_ptr: int = 0
        self._scatter_index = None
        self._scatter_k3 = None
        self._forwarder = None
        self._forwarder_ctas = min(4, max(layout.tokens_per_rank, 1)) if self.stream_return else 0
        self._compile()

    # -- K1 / K2 hooks (matching XnumaTransport API) ----------------------------
    def k1_config(self) -> XnumaK1Config:
        L = self.layout
        return XnumaK1Config(
            epoch_addr=self.addr["epoch"],
            dsig_addr=self.addr["dsig"],
            inbox_addr=self.addr["inbox"],
            record_bytes=L.record_stride,
            cross_sources=self.cross,
            experts_per_rank=L.experts_per_rank,
            tokens_per_rank=L.tokens_per_rank,
            k2tot_addr=self.addr["k2tot"],
            k2meta_addr=self.addr["k2meta"],
            pack=False,
            cross_mask=self.cross_mask,
            chunks=0,
            record_stride=L.record_stride,
            csig_addr=0,
            map_off=0,
            aux_off=0,
            aux_row_bytes=0,
            chunk_wait_all=False,
            rflags=False,
            frx_addr=0,
            fstride=0,
            aux_words=0,
            xwait_done_addr=self.addr["xwait_done"],
            compact_rec=True,
            same_numa_gsync_addr=self.addr["same_numa_gsync"],
        )

    def set_rlc_counts(self, addr: int) -> None:
        return None

    def set_t0_prefetch_weight(self, addr: int, nbytes: int) -> None:
        self.t0_pf_info[0] = int(addr)
        self.t0_pf_info[1] = int(nbytes)

    def k2_head_pf_config(self, fc2_addr: int, fc2_bytes: int):
        L = self.layout
        mb_env = os.environ.get("MEGAMOE_K2_HEAD_PF_MB")
        if mb_env is not None:
            mb = float(mb_env)
            default_us = "12"
            default_ctas = "16"
        elif (
            L.world >= 8
            and 1 <= L.tokens_per_rank <= 64
            and getattr(
                getattr(self.tester, "kernel_config", None),
                "weight_eviction_policy",
                "default",
            )
            == "evict_first"
        ):
            if L.tokens_per_rank <= 32:
                mb, default_us, default_ctas = 36.0, "12", "16"
            else:
                mb, default_us, default_ctas = 24.0, "6", "16"
        else:
            return None
        E = int(L.experts_per_rank)
        if mb <= 0.0 or E > 250 or int(fc2_bytes) <= 0:
            return None
        fc2_per = int(fc2_bytes) // E
        if fc2_per <= 0:
            return None
        max_bytes = (int(mb * 1024 * 1024) // 128) * 128
        budget_ns = int(
            float(os.environ.get("MEGAMOE_K2_HEAD_PF_US", default_us)) * 1000.0
        )
        max_ctas = max(
            0, int(os.environ.get("MEGAMOE_K2_HEAD_PF_CTAS", default_ctas))
        )
        poll = max(1, int(os.environ.get("MEGAMOE_K2_HEAD_PF_POLL", "8")))
        return XnumaK2HeadPfConfig(
            epoch_addr=int(self.addr["epoch"]),
            k2meta_addr=int(self.addr["k2meta"]),
            k2tot_addr=int(self.addr["k2tot"]),
            fc2_addr=int(fc2_addr),
            fc2_per_exp=fc2_per,
            num_experts=E,
            max_bytes=max_bytes,
            max_ctas=max_ctas,
            budget_ns=budget_ns,
            check_stride=poll,
        )

    def k2_rlc_config(self):
        return None

    def k2_tile_fwd_config(self):
        if not self.stream_return:
            return None
        L = self.layout
        return XnumaK2TileFwdConfig(
            queue_addr=0,
            count_addr=0,
            tile_done_addr=self.addr["tile_done"],
            epoch_addr=self.addr["epoch"],
            cross_mask=self.cross_mask,
            hidden_tiles=self.hidden_tiles,
            max_routes=L.tokens_per_rank * L.topk,
            bridge_slot_done_addr=self.addr["slot_done"],
            bridge_seg1_offset=self.seg1_off,
        )

    @property
    def k2_progress_addr(self) -> int:
        return 0

    # -- compilation ------------------------------------------------------------
    def _compile(self) -> None:
        L = self.layout
        A = self.addr
        OFF = self.off
        N = len(self.same_ranks)
        E = L.experts_per_rank
        T_TOK = L.tokens_per_rank
        TOPK = L.topk
        H = L.hidden
        VEC_PER_TOK = H // 8
        TOTAL_VECS = T_TOK * VEC_PER_TOK
        ROW_BYTES = H * 2
        _fp32_env = os.environ.get("MEGAMOE_XNUMA_BRIDGE_FP32_RX", "").strip()
        FP32_RX = (_fp32_env == "1") if _fp32_env in ("0", "1") else (T_TOK <= 8)
        RX_ROW_BYTES = H * 4 if FP32_RX else H * 2
        REC_S = L.record_stride
        REC_I32 = L.record_i32
        CH = (T_TOK * TOPK + 127) // 128

        ARENA = self.arena
        SEG1_OFF = self.seg1_off
        RES_OFF = self.res_off
        PARTNER_BASE = self.partner_base
        LOCAL_IDX = self.local_idx
        SAME_RANKS = self.same_ranks
        SAME_BASES = self.same_bases
        SAME_MASK = self.same_mask
        ME_RANK = int(self.rank)

        IN_REGIONS = tuple(
            (lo, PARTNER_BASE + SEG1_OFF + (lo - ARENA), vec16)
            for lo, vec16 in self.input_spans
        )
        N_IN_REGIONS = len(IN_REGIONS)

        MY_TOPK_ADDR = self.topk_addr
        MY_PARTNER_TOPK_ADDR = ARENA + SEG1_OFF + (MY_TOPK_ADDR - ARENA)
        MY_COMBINE_ADDR = self.combine_addr
        MY_SEG1_COMBINE_ADDR = ARENA + SEG1_OFF + (MY_COMBINE_ADDR - ARENA)

        EPOCH_ADDR = A["epoch"]
        MY_RX_FLAG = A["rx_flag"]
        PARTNER_RX_FLAG = PARTNER_BASE + RES_OFF + OFF["rx_flag"]
        MY_COMBINE_ALL_FLAG = A["combine_all_flag"]
        PARTNER_COMBINE_ALL_FLAG = PARTNER_BASE + RES_OFF + OFF["combine_all_flag"]
        MY_EPOCH_ACK = A["epoch_ack"]
        PARTNER_EPOCH_ACK = PARTNER_BASE + RES_OFF + OFF["epoch_ack"]
        LOCAL_DONE_SEND = A["local_done_send"]
        LOCAL_DONE_RET = A["local_done_ret"]
        LOCAL_DONE_FWD = A["local_done_fwd"]
        LOCAL_PHASE_GO = A["local_phase_go"]
        MY_COMBINE_RX = A["combine_rx"]
        PARTNER_COMBINE_RX = PARTNER_BASE + RES_OFF + OFF["combine_rx"]
        MY_SLOT_DONE = A["slot_done"]
        SSCR_ADDR = A["sscr"]

        USE_SMEM_SCR = E <= 64
        SCR_STRIDE = 129 if USE_SMEM_SCR else 128

        # Co-schedule t=0 FC1 weight L2 prefetch alongside bridge_sender (matches XnumaTransport).
        _t0_pf_env = os.environ.get("MEGAMOE_XNUMA_T0_PF_MB")
        if _t0_pf_env is not None:
            _t0_pf_mb = float(_t0_pf_env)
        elif 1 <= T_TOK <= 64:
            _l2_mb = (
                float(
                    torch.cuda.get_device_properties(
                        torch.cuda.current_device()
                    ).L2_cache_size
                )
                / (1024.0 * 1024.0)
            )
            _evict = getattr(
                getattr(self.tester, "kernel_config", None),
                "weight_eviction_policy",
                "default",
            )
            if _l2_mb <= 0:
                _t0_pf_mb = 48.0
            elif (T_TOK >= 32 and _evict == "evict_first") or _l2_mb >= 120.0:
                _t0_pf_mb = 0.75 * _l2_mb if _l2_mb >= 120.0 else 1.0 * _l2_mb
            else:
                _t0_pf_mb = 0.5 * _l2_mb
        else:
            _t0_pf_mb = 0.0
        T0_PF_BYTES = (int(_t0_pf_mb * 1024 * 1024) // 128) * 128
        T0_PF_CTAS = max(1, int(os.environ.get("MEGAMOE_XNUMA_T0_PF_CTAS", "48")))
        T0_PF_INFO = int(self.t0_pf_info.data_ptr())
        _t0_pf_default = "active" if T_TOK <= 8 else ("active_fill" if T_TOK <= 16 else "linear")
        _t0_pf_mode = (
            os.environ.get("MEGAMOE_XNUMA_T0_PF_MODE", _t0_pf_default).strip().lower()
        )
        T0_PF_ACTIVE = bool(T0_PF_BYTES > 0 and E <= 64 and _t0_pf_mode != "linear")
        T0_PF_FILL = bool(_t0_pf_mode == "active_fill")
        SENDER_GRID = N + (T0_PF_CTAS if T0_PF_BYTES > 0 else 0)
        from ..sm120_ptx_helpers import prefetch_global_l2 as _pf_l2

        N_RET = min(max(T_TOK * 4, 8), 64)
        _push_env = os.environ.get("MEGAMOE_XNUMA_BRIDGE_PUSH_CTAS", "").strip()
        if _push_env:
            N_PUSH = max(1, min(int(_push_env), N_RET))
        else:
            # 4-8 CTAs give maximal PCIe Gen5 / UPI write-combining (28.9 GB/s/GPU).
            N_PUSH = min(4 if T_TOK <= 2 else 8, N_RET)
        N_K3 = min(max(T_TOK * 4, 8), 64)
        N_FWD = max(self._forwarder_ctas, 1)
        MAX_TOK_PER_CTA = (T_TOK + N_FWD - 1) // N_FWD
        STREAM_RET = self.stream_return

        def ptr(dtype, addr, align):
            return cute.make_ptr(dtype, addr, AddressSpace.gmem, assumed_align=align)

        @cute.jit
        def t0_prefetch_fc1(pf_bid, tid, pf_base: Int64, pf_bytes: Int64, s_pf=None):
            base = pf_base
            total_b = pf_bytes
            if base == Int64(0):
                base = cute.arch.load(
                    ptr(Int64, Int64(T0_PF_INFO), 8), Int64, sem="relaxed", scope="gpu"
                )
                total_b = cute.arch.load(
                    ptr(Int64, Int64(T0_PF_INFO) + Int64(8), 8),
                    Int64,
                    sem="relaxed",
                    scope="gpu",
                )
            if base != Int64(0):
                if cutlass.const_expr(T0_PF_ACTIVE):
                    if tid < Int32(E):
                        s_pf[tid] = Int32(0)
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    tk = cute.make_tensor(
                        ptr(Int64, Int64(MY_TOPK_ADDR), 8),
                        cute.make_layout(T_TOK * TOPK),
                    )
                    u = tid
                    while u < Int32(T_TOK * TOPK):
                        ex = tk[u]
                        if ex >= Int64(0):
                            if Int32(ex // Int64(E)) == Int32(ME_RANK):
                                s_pf[Int32(ex - Int64(ME_RANK * E))] = Int32(1)
                        u = u + Int32(128)
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    if tid == Int32(0):
                        cnt = Int32(0)
                        ee = Int32(0)
                        while ee < Int32(E):
                            if s_pf[ee] != Int32(0):
                                s_pf[Int32(E) + cnt] = ee
                                cnt = cnt + Int32(1)
                            ee = ee + Int32(1)
                        if cutlass.const_expr(T0_PF_FILL):
                            ee = Int32(0)
                            while ee < Int32(E):
                                if s_pf[ee] == Int32(0):
                                    s_pf[Int32(E) + cnt] = ee
                                    cnt = cnt + Int32(1)
                                ee = ee + Int32(1)
                        s_pf[Int32(2 * E)] = cnt
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    nk = s_pf[Int32(2 * E)]
                    per = total_b // Int64(E)
                    lines_per_exp = per // Int64(128)
                    if lines_per_exp > Int64(0) and nk > Int32(0):
                        lim_b = Int64(T0_PF_BYTES)
                        max_b = Int64(nk) * per
                        if max_b < lim_b:
                            lim_b = max_b
                        lim_lines = lim_b // Int64(128)
                        l = Int64(pf_bid) * Int64(128) + Int64(tid)
                        l_stride = Int64(T0_PF_CTAS) * Int64(128)
                        while l < lim_lines:
                            ki = Int32(l // lines_per_exp)
                            in_exp = l - Int64(ki) * lines_per_exp
                            el = s_pf[Int32(E) + ki]
                            _pf_l2(base + Int64(el) * per + in_exp * Int64(128))
                            l = l + l_stride
                else:
                    lim = Int64(T0_PF_BYTES)
                    if total_b < lim:
                        lim = total_b
                    stride = Int64(T0_PF_CTAS) * Int64(128 * 128)
                    off = (Int64(pf_bid) * Int64(128) + Int64(tid)) * Int64(128)
                    while off < lim:
                        _pf_l2(base + off)
                        off = off + stride

        # ---- Kernel 1: bridge_sender (N + T0_PF_CTAS CTAs x 128 threads) ------
        @cute.kernel
        def bridge_sender_kernel(pf_base: Int64, pf_bytes: Int64):
            _smem = cutlass.utils.SmemAllocator()
            smem_scr = None
            s_pf = None
            if cutlass.const_expr(USE_SMEM_SCR):
                smem_scr = _smem.allocate_array(Int32, E * 129)
            s_cnt = _smem.allocate_array(Int32, E)
            s_off = _smem.allocate_array(Int32, E)
            if cutlass.const_expr(T0_PF_ACTIVE):
                s_pf = _smem.allocate_array(Int32, 2 * E + 2)

            bid_u, _, _ = cute.arch.block_idx()
            tid_u, _, _ = cute.arch.thread_idx()
            bid = Int32(bid_u)
            tid = Int32(tid_u)

            if cutlass.const_expr(T0_PF_BYTES > 0) and bid >= Int32(N):
                t0_prefetch_fc1(bid - Int32(N), tid, pf_base, pf_bytes, s_pf=s_pf)
            else:
                old_epoch = cute.arch.load(
                    ptr(Int64, Int64(EPOCH_ADDR), 8), Int64, sem="relaxed", scope="gpu"
                )
                epoch = old_epoch + Int64(1)

                # Wait until opposite NUMA finished retiring previous epoch before
                # overwriting partner's segment 1.
                if tid == Int32(0):
                    ack = cute.arch.load(
                        ptr(Int64, Int64(MY_EPOCH_ACK), 8),
                        Int64,
                        sem="acquire",
                        scope="sys",
                    )
                    while ack < old_epoch:
                        ack = cute.arch.load(
                            ptr(Int64, Int64(MY_EPOCH_ACK), 8),
                            Int64,
                            sem="acquire",
                            scope="sys",
                        )
                cute.arch.barrier(barrier_id=0, number_of_threads=128)

                # Step 1: 1-to-1 write-through push of each exact input slice to partner seg 1.
                g_tid = bid * Int32(128) + tid
                g_stride = Int32(N * 128)
                for reg_i in cutlass.range_constexpr(N_IN_REGIONS):
                    reg_src = IN_REGIONS[reg_i][0]
                    reg_dst = IN_REGIONS[reg_i][1]
                    reg_vec16 = IN_REGIONS[reg_i][2]
                    v = g_tid
                    while v < Int32(reg_vec16):
                        boff = Int64(v) * Int64(16)
                        a, b, c, d = _load128_nc(Int64(reg_src) + boff)
                        _store128_wt(Int64(reg_dst) + boff, a, b, c, d)
                        v = v + g_stride

                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                cute.arch.fence_acq_rel_sys()

                if tid == Int32(0):
                    old_d = cute.arch.atomic_add(
                        ptr(Int32, Int64(LOCAL_DONE_SEND), 4),
                        Int32(1),
                        sem="acq_rel",
                        scope="gpu",
                    )
                    if old_d + Int32(1) == Int32(N):
                        cute.arch.store(
                            ptr(Int32, Int64(LOCAL_DONE_SEND), 4),
                            Int32(0),
                            sem="relaxed",
                            scope="gpu",
                        )
                        cute.arch.store(
                            ptr(Int64, Int64(EPOCH_ADDR), 8),
                            epoch,
                            sem="release",
                            scope="gpu",
                        )
                        cute.arch.store(
                            ptr(Int64, Int64(PARTNER_RX_FLAG), 8),
                            epoch,
                            sem="release",
                            scope="sys",
                        )

                # Step 2: Wait for partner's inputs to land in local seg 1.
                if tid == Int32(0):
                    rx = cute.arch.load(
                        ptr(Int64, Int64(MY_RX_FLAG), 8),
                        Int64,
                        sem="acquire",
                        scope="sys",
                    )
                    while rx < epoch:
                        rx = cute.arch.load(
                            ptr(Int64, Int64(MY_RX_FLAG), 8),
                            Int64,
                            sem="acquire",
                            scope="sys",
                        )
                cute.arch.barrier(barrier_id=0, number_of_threads=128)

                # Step 3: CTA `bid` builds compact_rec for same-NUMA owner SAME_RANKS[bid].
                owner = Int32(SAME_RANKS[0])
                owner_base = Int64(SAME_BASES[0])
                for idx in cutlass.range_constexpr(N):
                    if bid == Int32(idx):
                        owner = Int32(SAME_RANKS[idx])
                        owner_base = Int64(SAME_BASES[idx])

                rec_addr = (
                    owner_base + Int64(RES_OFF + OFF["inbox"] + LOCAL_IDX * REC_S)
                )
                dsig_addr = (
                    owner_base + Int64(RES_OFF + OFF["dsig"] + LOCAL_IDX * 8)
                )
                rec = cute.make_tensor(
                    ptr(Int32, rec_addr, 4), cute.make_layout(REC_I32)
                )
                topk = cute.make_tensor(
                    ptr(Int64, Int64(MY_PARTNER_TOPK_ADDR), 8),
                    cute.make_layout(T_TOK * TOPK),
                )
                if cutlass.const_expr(USE_SMEM_SCR):
                    scr = smem_scr
                else:
                    scr = cute.make_tensor(
                        ptr(
                            Int32,
                            Int64(SSCR_ADDR) + Int64(bid) * Int64(E * 128 * 4),
                            4,
                        ),
                        cute.make_layout(E * 128),
                    )

                for e in cutlass.range_constexpr(E):
                    scr[Int32(e * SCR_STRIDE) + tid] = Int32(0)

                lo = tid * Int32(CH)
                hi = lo + Int32(CH)
                if hi > Int32(T_TOK * TOPK):
                    hi = Int32(T_TOK * TOPK)
                i = lo
                while i < hi:
                    ex = topk[i]
                    if ex >= Int64(0):
                        if Int32(ex // Int64(E)) == owner:
                            slot_i = Int32(ex % Int64(E)) * Int32(SCR_STRIDE) + tid
                            scr[slot_i] = scr[slot_i] + Int32(1)
                    i = i + Int32(1)
                cute.arch.barrier(barrier_id=0, number_of_threads=128)

                if tid < Int32(E):
                    running = Int32(0)
                    base = tid * Int32(SCR_STRIDE)
                    t_i = Int32(0)
                    while t_i < Int32(128):
                        val = scr[base + t_i]
                        scr[base + t_i] = running
                        running = running + val
                        t_i = t_i + Int32(1)
                    s_cnt[tid] = running
                    rec[tid] = running
                cute.arch.barrier(barrier_id=0, number_of_threads=128)

                if tid == Int32(0):
                    off_run = Int32(0)
                    for ee in cutlass.range_constexpr(E):
                        c_e = s_cnt[Int32(ee)]
                        s_off[Int32(ee)] = off_run
                        rec[Int32(E + ee)] = off_run
                        off_run = off_run + c_e
                cute.arch.barrier(barrier_id=0, number_of_threads=128)

                i = lo
                while i < hi:
                    ex = topk[i]
                    if ex >= Int64(0):
                        if Int32(ex // Int64(E)) == owner:
                            le = Int32(ex % Int64(E))
                            slot_i = le * Int32(SCR_STRIDE) + tid
                            pos = scr[slot_i]
                            rec[Int32(2 * E) + s_off[le] + pos] = i
                            scr[slot_i] = pos + Int32(1)
                    i = i + Int32(1)

                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                cute.arch.fence_acq_rel_sys()
                if tid == Int32(0):
                    cute.arch.store(
                        ptr(Int64, dsig_addr, 8), epoch, sem="release", scope="sys"
                    )

        @cute.jit
        def bridge_sender(stream: cuda.CUstream, pf_base: Int64, pf_bytes: Int64):
            bridge_sender_kernel(pf_base, pf_bytes).launch(
                grid=[SENDER_GRID, 1, 1], block=[128, 1, 1], stream=stream
            )

        # ---- Kernel 2 (Non-streaming): fused bridge_return + K3 ---------------
        @cute.kernel
        def bridge_return_k3_kernel(reduced_addr: Int64, topk_rt: Int32):
            copy_atom_bf16 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.BFloat16,
                num_bits_per_copy=128,
            )
            bid_u, _, _ = cute.arch.block_idx()
            tid_u, _, _ = cute.arch.thread_idx()
            bid = Int32(bid_u)
            tid = Int32(tid_u)

            epoch = cute.arch.load(
                ptr(Int64, Int64(EPOCH_ADDR), 8), Int64, sem="relaxed", scope="gpu"
            )
            partner_topk = cute.make_tensor(
                ptr(Int64, Int64(MY_PARTNER_TOPK_ADDR), 8),
                cute.make_layout(T_TOK * TOPK),
            )
            my_topk = cute.make_tensor(
                ptr(Int64, Int64(MY_TOPK_ADDR), 8),
                cute.make_layout(T_TOK * TOPK),
            )

            in_regs = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            out_regs = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            out_i32 = cute.recast_tensor(out_regs, Int32)
            acc = cute.make_rmem_tensor((8,), cutlass.Float32)
            acc_i32 = cute.recast_tensor(acc, Int32)
            copy_atom_f32 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.Float32,
                num_bits_per_copy=128,
            )

            # Phase A: Only N_PUSH CTAs (4-8 CTAs) push partner's reduced rows
            # 1-to-1 cross-NUMA with contiguous 2048B-coalesced st.global.wt.v4.b32
            # bursts and hoisted per-token slot masks.
            if bid < Int32(N_PUSH):
                if cutlass.const_expr(T_TOK >= N_PUSH):
                    # Each push CTA owns a contiguous block of tokens.
                    toks_per_cta = (T_TOK + N_PUSH - 1) // N_PUSH
                    t_lo = bid * Int32(toks_per_cta)
                    t_hi = t_lo + Int32(toks_per_cta)
                    if t_hi > Int32(T_TOK):
                        t_hi = Int32(T_TOK)
                    t = t_lo
                    while t < t_hi:
                        sl_mask = Int32(0)
                        sl = Int32(0)
                        while sl < topk_rt:
                            ex = partner_topk[t * topk_rt + sl]
                            if ex >= Int64(0):
                                own = Int32(ex // Int64(E))
                                if ((Int32(SAME_MASK) >> own) & Int32(1)) != Int32(0):
                                    sl_mask = sl_mask | (Int32(1) << sl)
                            sl = sl + Int32(1)
                        if sl_mask != Int32(0):
                            v = tid
                            while v < Int32(VEC_PER_TOK):
                                h_boff = Int64(v) * Int64(16)
                                for ii in cutlass.range_constexpr(8):
                                    acc[ii] = Float32(0.0)
                                sl = Int32(0)
                                while sl < topk_rt:
                                    if ((sl_mask >> sl) & Int32(1)) != Int32(0):
                                        saddr = (
                                            Int64(MY_SEG1_COMBINE_ADDR)
                                            + Int64(t * topk_rt + sl)
                                            * Int64(ROW_BYTES)
                                            + h_boff
                                        )
                                        in_t = cute.make_tensor(
                                            ptr(cutlass.BFloat16, saddr, 16),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(copy_atom_bf16, in_t, in_regs)
                                        for ii in cutlass.range_constexpr(8):
                                            acc[ii] = acc[ii] + Float32(in_regs[ii])
                                    sl = sl + Int32(1)
                                if cutlass.const_expr(FP32_RX):
                                    dst = (
                                        Int64(PARTNER_COMBINE_RX)
                                        + Int64(t) * Int64(RX_ROW_BYTES)
                                        + h_boff * Int64(2)
                                    )
                                    _store128_wt(
                                        dst, acc_i32[0], acc_i32[1], acc_i32[2], acc_i32[3]
                                    )
                                    _store128_wt(
                                        dst + Int64(16), acc_i32[4], acc_i32[5], acc_i32[6], acc_i32[7]
                                    )
                                else:
                                    for ii in cutlass.range_constexpr(8):
                                        out_regs[ii] = acc[ii].to(cutlass.BFloat16)
                                    dst = (
                                        Int64(PARTNER_COMBINE_RX)
                                        + Int64(t) * Int64(ROW_BYTES)
                                        + h_boff
                                    )
                                    _store128_wt(
                                        dst, out_i32[0], out_i32[1], out_i32[2], out_i32[3]
                                    )
                                v = v + Int32(128)
                        t = t + Int32(1)
                else:
                    # Small T (< N_PUSH): split each token's hidden dim contiguously across CTAs.
                    ctas_per_tok = N_PUSH // T_TOK
                    t = bid // Int32(ctas_per_tok)
                    sub = bid - t * Int32(ctas_per_tok)
                    if t < Int32(T_TOK):
                        sl_mask = Int32(0)
                        sl = Int32(0)
                        while sl < topk_rt:
                            ex = partner_topk[t * topk_rt + sl]
                            if ex >= Int64(0):
                                own = Int32(ex // Int64(E))
                                if ((Int32(SAME_MASK) >> own) & Int32(1)) != Int32(0):
                                    sl_mask = sl_mask | (Int32(1) << sl)
                            sl = sl + Int32(1)
                        if sl_mask != Int32(0):
                            v_per = (VEC_PER_TOK + ctas_per_tok - 1) // ctas_per_tok
                            v_lo = sub * Int32(v_per)
                            v_hi = v_lo + Int32(v_per)
                            if v_hi > Int32(VEC_PER_TOK):
                                v_hi = Int32(VEC_PER_TOK)
                            v = v_lo + tid
                            while v < v_hi:
                                h_boff = Int64(v) * Int64(16)
                                for ii in cutlass.range_constexpr(8):
                                    acc[ii] = Float32(0.0)
                                sl = Int32(0)
                                while sl < topk_rt:
                                    if ((sl_mask >> sl) & Int32(1)) != Int32(0):
                                        saddr = (
                                            Int64(MY_SEG1_COMBINE_ADDR)
                                            + Int64(t * topk_rt + sl)
                                            * Int64(ROW_BYTES)
                                            + h_boff
                                        )
                                        in_t = cute.make_tensor(
                                            ptr(cutlass.BFloat16, saddr, 16),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(copy_atom_bf16, in_t, in_regs)
                                        for ii in cutlass.range_constexpr(8):
                                            acc[ii] = acc[ii] + Float32(in_regs[ii])
                                    sl = sl + Int32(1)
                                if cutlass.const_expr(FP32_RX):
                                    dst = (
                                        Int64(PARTNER_COMBINE_RX)
                                        + Int64(t) * Int64(RX_ROW_BYTES)
                                        + h_boff * Int64(2)
                                    )
                                    _store128_wt(
                                        dst, acc_i32[0], acc_i32[1], acc_i32[2], acc_i32[3]
                                    )
                                    _store128_wt(
                                        dst + Int64(16), acc_i32[4], acc_i32[5], acc_i32[6], acc_i32[7]
                                    )
                                else:
                                    for ii in cutlass.range_constexpr(8):
                                        out_regs[ii] = acc[ii].to(cutlass.BFloat16)
                                    dst = (
                                        Int64(PARTNER_COMBINE_RX)
                                        + Int64(t) * Int64(ROW_BYTES)
                                        + h_boff
                                    )
                                    _store128_wt(
                                        dst, out_i32[0], out_i32[1], out_i32[2], out_i32[3]
                                    )
                                v = v + Int32(128)

                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                cute.arch.fence_acq_rel_sys()

                if tid == Int32(0):
                    old_d = cute.arch.atomic_add(
                        ptr(Int32, Int64(LOCAL_DONE_RET), 4),
                        Int32(1),
                        sem="acq_rel",
                        scope="gpu",
                    )
                    if old_d + Int32(1) == Int32(N_PUSH):
                        cute.arch.store(
                            ptr(Int32, Int64(LOCAL_DONE_RET), 4),
                            Int32(0),
                            sem="relaxed",
                            scope="gpu",
                        )
                        cute.arch.store(
                            ptr(Int64, Int64(PARTNER_COMBINE_ALL_FLAG), 8),
                            epoch,
                            sem="release",
                            scope="sys",
                        )
                        cute.arch.store(
                            ptr(Int64, Int64(PARTNER_EPOCH_ACK), 8),
                            epoch,
                            sem="release",
                            scope="sys",
                        )
                        cf = cute.arch.load(
                            ptr(Int64, Int64(MY_COMBINE_ALL_FLAG), 8),
                            Int64,
                            sem="acquire",
                            scope="sys",
                        )
                        while cf < epoch:
                            cf = cute.arch.load(
                                ptr(Int64, Int64(MY_COMBINE_ALL_FLAG), 8),
                                Int64,
                                sem="acquire",
                                scope="sys",
                            )
                        cute.arch.store(
                            ptr(Int64, Int64(LOCAL_PHASE_GO), 8),
                            epoch,
                            sem="release",
                            scope="gpu",
                        )

            # All N_RET CTAs wait on local GPU flag, then execute Phase B local K3.
            if tid == Int32(0):
                go = cute.arch.load(
                    ptr(Int64, Int64(LOCAL_PHASE_GO), 8),
                    Int64,
                    sem="acquire",
                    scope="gpu",
                )
                while go < epoch:
                    go = cute.arch.load(
                        ptr(Int64, Int64(LOCAL_PHASE_GO), 8),
                        Int64,
                        sem="acquire",
                        scope="gpu",
                    )
            cute.arch.barrier(barrier_id=0, number_of_threads=128)

            # Phase B: Local K3 reduction (same-NUMA seg 0 slots + local combine_rx).
            g = bid * Int32(128) + tid
            g_stride = Int32(N_RET * 128)
            while g < Int32(TOTAL_VECS):
                t = g // Int32(VEC_PER_TOK)
                v = g - t * Int32(VEC_PER_TOK)
                h_boff = Int64(v) * Int64(16)
                for ii in cutlass.range_constexpr(8):
                    acc[ii] = Float32(0.0)
                has_cross = Int32(0)
                sl = Int32(0)
                while sl < topk_rt:
                    ex = my_topk[t * topk_rt + sl]
                    if ex >= Int64(0):
                        own = Int32(ex // Int64(E))
                        if ((Int32(SAME_MASK) >> own) & Int32(1)) != Int32(0):
                            saddr = (
                                Int64(MY_COMBINE_ADDR)
                                + Int64(t * topk_rt + sl) * Int64(ROW_BYTES)
                                + h_boff
                            )
                            in_t = cute.make_tensor(
                                ptr(cutlass.BFloat16, saddr, 16), cute.make_layout(8)
                            )
                            cute.copy(copy_atom_bf16, in_t, in_regs)
                            for ii in cutlass.range_constexpr(8):
                                acc[ii] = acc[ii] + Float32(in_regs[ii])
                        else:
                            has_cross = Int32(1)
                    sl = sl + Int32(1)
                if has_cross != Int32(0):
                    if cutlass.const_expr(FP32_RX):
                        rx_addr = (
                            Int64(MY_COMBINE_RX)
                            + Int64(t) * Int64(RX_ROW_BYTES)
                            + h_boff * Int64(2)
                        )
                        rx_t0 = cute.make_tensor(
                            ptr(cutlass.Float32, rx_addr, 16), cute.make_layout(4)
                        )
                        rx_t1 = cute.make_tensor(
                            ptr(cutlass.Float32, rx_addr + Int64(16), 16), cute.make_layout(4)
                        )
                        r0 = cute.make_rmem_tensor((4,), cutlass.Float32)
                        r1 = cute.make_rmem_tensor((4,), cutlass.Float32)
                        cute.copy(copy_atom_f32, rx_t0, r0)
                        cute.copy(copy_atom_f32, rx_t1, r1)
                        for ii in cutlass.range_constexpr(4):
                            acc[ii] = acc[ii] + r0[ii]
                            acc[ii + 4] = acc[ii + 4] + r1[ii]
                    else:
                        rx_addr = (
                            Int64(MY_COMBINE_RX) + Int64(t) * Int64(ROW_BYTES) + h_boff
                        )
                        in_t = cute.make_tensor(
                            ptr(cutlass.BFloat16, rx_addr, 16), cute.make_layout(8)
                        )
                        cute.copy(copy_atom_bf16, in_t, in_regs)
                        for ii in cutlass.range_constexpr(8):
                            acc[ii] = acc[ii] + Float32(in_regs[ii])
                for ii in cutlass.range_constexpr(8):
                    out_regs[ii] = acc[ii].to(cutlass.BFloat16)
                out_addr = reduced_addr + Int64(t) * Int64(ROW_BYTES) + h_boff
                _store128_cg(
                    out_addr, out_i32[0], out_i32[1], out_i32[2], out_i32[3]
                )
                g = g + g_stride

        @cute.jit
        def bridge_return_k3(stream: cuda.CUstream, reduced_addr: Int64, topk_rt: Int32):
            bridge_return_k3_kernel(reduced_addr, topk_rt).launch(
                grid=[N_RET, 1, 1], block=[128, 1, 1], stream=stream
            )

        # ---- Kernel 3 & 4 (Phase 2 Streaming): bridge_forwarder + bridge_k3 ---
        @cute.kernel
        def bridge_forwarder_kernel(topk_rt: Int32):
            copy_atom_bf16 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.BFloat16,
                num_bits_per_copy=128,
            )
            _smem = cutlass.utils.SmemAllocator()
            s_done = _smem.allocate_array(Int32, MAX_TOK_PER_CTA)
            s_ready = _smem.allocate_array(Int32, 2)

            bid_u, _, _ = cute.arch.block_idx()
            tid_u, _, _ = cute.arch.thread_idx()
            bid = Int32(bid_u)
            tid = Int32(tid_u)

            epoch = cute.arch.load(
                ptr(Int64, Int64(EPOCH_ADDR), 8), Int64, sem="acquire", scope="gpu"
            )
            partner_topk = cute.make_tensor(
                ptr(Int64, Int64(MY_PARTNER_TOPK_ADDR), 8),
                cute.make_layout(T_TOK * TOPK),
            )

            if tid == Int32(0):
                rem = Int32(0)
                k = Int32(0)
                while k < Int32(MAX_TOK_PER_CTA):
                    t = bid + k * Int32(N_FWD)
                    if t < Int32(T_TOK):
                        has_same = Int32(0)
                        sl = Int32(0)
                        while sl < topk_rt:
                            ex = partner_topk[t * topk_rt + sl]
                            if ex >= Int64(0):
                                own = Int32(ex // Int64(E))
                                if ((Int32(SAME_MASK) >> own) & Int32(1)) != Int32(0):
                                    has_same = Int32(1)
                            sl = sl + Int32(1)
                        if has_same != Int32(0):
                            s_done[k] = Int32(0)
                            rem = rem + Int32(1)
                        else:
                            s_done[k] = Int32(1)
                    else:
                        s_done[k] = Int32(1)
                    k = k + Int32(1)
                s_ready[1] = rem
            cute.arch.barrier(barrier_id=0, number_of_threads=128)

            in_regs = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            out_regs = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            out_i32 = cute.recast_tensor(out_regs, Int32)
            acc = cute.make_rmem_tensor((8,), cutlass.Float32)

            remaining = s_ready[1]
            while remaining > Int32(0):
                if tid == Int32(0):
                    found_t = Int32(-1)
                    k = Int32(0)
                    while k < Int32(MAX_TOK_PER_CTA):
                        if s_done[k] == Int32(0):
                            t = bid + k * Int32(N_FWD)
                            all_ok = Int32(1)
                            sl = Int32(0)
                            while sl < topk_rt:
                                ex = partner_topk[t * topk_rt + sl]
                                if ex >= Int64(0):
                                    own = Int32(ex // Int64(E))
                                    if ((Int32(SAME_MASK) >> own) & Int32(1)) != Int32(
                                        0
                                    ):
                                        fl = cute.arch.load(
                                            ptr(
                                                Int64,
                                                Int64(MY_SLOT_DONE)
                                                + Int64(t * topk_rt + sl)
                                                * Int64(8),
                                                8,
                                            ),
                                            Int64,
                                            sem="acquire",
                                            scope="sys",
                                        )
                                        if fl < epoch:
                                            all_ok = Int32(0)
                                sl = sl + Int32(1)
                            if all_ok != Int32(0):
                                s_done[k] = Int32(1)
                                found_t = t
                                k = Int32(MAX_TOK_PER_CTA)
                        k = k + Int32(1)
                    s_ready[0] = found_t
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                t_go = s_ready[0]
                if t_go >= Int32(0):
                    v = tid
                    while v < Int32(VEC_PER_TOK):
                        h_boff = Int64(v) * Int64(16)
                        for ii in cutlass.range_constexpr(8):
                            acc[ii] = Float32(0.0)
                        sl = Int32(0)
                        while sl < topk_rt:
                            ex = partner_topk[t_go * topk_rt + sl]
                            if ex >= Int64(0):
                                own = Int32(ex // Int64(E))
                                if ((Int32(SAME_MASK) >> own) & Int32(1)) != Int32(0):
                                    saddr = (
                                        Int64(MY_SEG1_COMBINE_ADDR)
                                        + Int64(t_go * topk_rt + sl)
                                        * Int64(ROW_BYTES)
                                        + h_boff
                                    )
                                    in_t = cute.make_tensor(
                                        ptr(cutlass.BFloat16, saddr, 16),
                                        cute.make_layout(8),
                                    )
                                    cute.copy(copy_atom_bf16, in_t, in_regs)
                                    for ii in cutlass.range_constexpr(8):
                                        acc[ii] = acc[ii] + Float32(in_regs[ii])
                            sl = sl + Int32(1)
                        for ii in cutlass.range_constexpr(8):
                            out_regs[ii] = acc[ii].to(cutlass.BFloat16)
                        dst = (
                            Int64(PARTNER_COMBINE_RX)
                            + Int64(t_go) * Int64(ROW_BYTES)
                            + h_boff
                        )
                        _store128_wt(
                            dst, out_i32[0], out_i32[1], out_i32[2], out_i32[3]
                        )
                        v = v + Int32(128)
                    remaining = remaining - Int32(1)
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)

            cute.arch.fence_acq_rel_sys()
            if tid == Int32(0):
                old_d = cute.arch.atomic_add(
                    ptr(Int32, Int64(LOCAL_DONE_FWD), 4),
                    Int32(1),
                    sem="acq_rel",
                    scope="gpu",
                )
                if old_d + Int32(1) == Int32(N_FWD):
                    cute.arch.store(
                        ptr(Int32, Int64(LOCAL_DONE_FWD), 4),
                        Int32(0),
                        sem="relaxed",
                        scope="gpu",
                    )
                    cute.arch.store(
                        ptr(Int64, Int64(PARTNER_COMBINE_ALL_FLAG), 8),
                        epoch,
                        sem="release",
                        scope="sys",
                    )

        @cute.jit
        def bridge_forwarder(stream: cuda.CUstream, topk_rt: Int32):
            bridge_forwarder_kernel(topk_rt).launch(
                grid=[N_FWD, 1, 1], block=[128, 1, 1], stream=stream
            )

        @cute.kernel
        def bridge_k3_kernel(reduced_addr: Int64, topk_rt: Int32):
            copy_atom_bf16 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                cutlass.BFloat16,
                num_bits_per_copy=128,
            )
            bid_u, _, _ = cute.arch.block_idx()
            tid_u, _, _ = cute.arch.thread_idx()
            bid = Int32(bid_u)
            tid = Int32(tid_u)

            epoch = cute.arch.load(
                ptr(Int64, Int64(EPOCH_ADDR), 8), Int64, sem="relaxed", scope="gpu"
            )
            if tid == Int32(0):
                if bid == Int32(0):
                    cute.arch.store(
                        ptr(Int64, Int64(PARTNER_EPOCH_ACK), 8),
                        epoch,
                        sem="release",
                        scope="sys",
                    )
                    cf = cute.arch.load(
                        ptr(Int64, Int64(MY_COMBINE_ALL_FLAG), 8),
                        Int64,
                        sem="acquire",
                        scope="sys",
                    )
                    while cf < epoch:
                        cf = cute.arch.load(
                            ptr(Int64, Int64(MY_COMBINE_ALL_FLAG), 8),
                            Int64,
                            sem="acquire",
                            scope="sys",
                        )
                    cute.arch.store(
                        ptr(Int64, Int64(LOCAL_PHASE_GO), 8),
                        epoch,
                        sem="release",
                        scope="gpu",
                    )
                else:
                    go = cute.arch.load(
                        ptr(Int64, Int64(LOCAL_PHASE_GO), 8),
                        Int64,
                        sem="acquire",
                        scope="gpu",
                    )
                    while go < epoch:
                        go = cute.arch.load(
                            ptr(Int64, Int64(LOCAL_PHASE_GO), 8),
                            Int64,
                            sem="acquire",
                            scope="gpu",
                        )
            cute.arch.barrier(barrier_id=0, number_of_threads=128)

            my_topk = cute.make_tensor(
                ptr(Int64, Int64(MY_TOPK_ADDR), 8),
                cute.make_layout(T_TOK * TOPK),
            )
            in_regs = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            out_regs = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            out_i32 = cute.recast_tensor(out_regs, Int32)
            acc = cute.make_rmem_tensor((8,), cutlass.Float32)

            g = bid * Int32(128) + tid
            g_stride = Int32(N_K3 * 128)
            while g < Int32(TOTAL_VECS):
                t = g // Int32(VEC_PER_TOK)
                v = g - t * Int32(VEC_PER_TOK)
                h_boff = Int64(v) * Int64(16)
                for ii in cutlass.range_constexpr(8):
                    acc[ii] = Float32(0.0)
                has_cross = Int32(0)
                sl = Int32(0)
                while sl < topk_rt:
                    ex = my_topk[t * topk_rt + sl]
                    if ex >= Int64(0):
                        own = Int32(ex // Int64(E))
                        if ((Int32(SAME_MASK) >> own) & Int32(1)) != Int32(0):
                            saddr = (
                                Int64(MY_COMBINE_ADDR)
                                + Int64(t * topk_rt + sl) * Int64(ROW_BYTES)
                                + h_boff
                            )
                            in_t = cute.make_tensor(
                                ptr(cutlass.BFloat16, saddr, 16), cute.make_layout(8)
                            )
                            cute.copy(copy_atom_bf16, in_t, in_regs)
                            for ii in cutlass.range_constexpr(8):
                                acc[ii] = acc[ii] + Float32(in_regs[ii])
                        else:
                            has_cross = Int32(1)
                    sl = sl + Int32(1)
                if has_cross != Int32(0):
                    rx_addr = (
                        Int64(MY_COMBINE_RX) + Int64(t) * Int64(ROW_BYTES) + h_boff
                    )
                    in_t = cute.make_tensor(
                        ptr(cutlass.BFloat16, rx_addr, 16), cute.make_layout(8)
                    )
                    cute.copy(copy_atom_bf16, in_t, in_regs)
                    for ii in cutlass.range_constexpr(8):
                        acc[ii] = acc[ii] + Float32(in_regs[ii])
                for ii in cutlass.range_constexpr(8):
                    out_regs[ii] = acc[ii].to(cutlass.BFloat16)
                out_addr = reduced_addr + Int64(t) * Int64(ROW_BYTES) + h_boff
                _store128_cg(
                    out_addr, out_i32[0], out_i32[1], out_i32[2], out_i32[3]
                )
                g = g + g_stride

        @cute.jit
        def bridge_k3(stream: cuda.CUstream, reduced_addr: Int64, topk_rt: Int32):
            bridge_k3_kernel(reduced_addr, topk_rt).launch(
                grid=[N_K3, 1, 1], block=[128, 1, 1], stream=stream
            )

        dummy_stream = cuda.CUstream(0)
        self._sender = cute.compile(bridge_sender, dummy_stream, Int64(0), Int64(0))
        if STREAM_RET:
            _fwd_raw = cute.compile(bridge_forwarder, dummy_stream, Int32(TOPK))
            self._forwarder = lambda st, _f=_fwd_raw, _tk=Int32(TOPK): _f(st, _tk)
            self._post_k3 = cute.compile(bridge_k3, dummy_stream, Int64(0), Int32(TOPK))
        else:
            self._forwarder = None
            self._post_k3 = cute.compile(bridge_return_k3, dummy_stream, Int64(0), Int32(TOPK))

    # -- orchestration (matching XnumaTransport API) ----------------------------
    @staticmethod
    def _raw(stream):
        return cuda.CUstream(stream.cuda_stream)

    @property
    def forwarder_ctas(self) -> int:
        return int(self._forwarder_ctas) if self._forwarder is not None else 0

    @property
    def forwarder_ctas_per_sm(self) -> int:
        return 2

    @property
    def compiled_sender(self):
        return self._sender

    @property
    def has_split_sender(self) -> bool:
        return False

    @property
    def compiled_sender_stage(self):
        return None

    @property
    def compiled_sender_pace(self):
        return None

    @property
    def compiled_forwarder(self):
        return self._forwarder

    def before_compute(
        self,
        stream: torch.cuda.Stream,
        t0_pf: tuple[int, int] | None = None,
    ) -> None:
        pf_base, pf_bytes = t0_pf if t0_pf is not None else (0, 0)
        self._sender(self._raw(stream), Int64(pf_base), Int64(pf_bytes))

    def launch_forwarder_from(self, ready: torch.cuda.Event) -> torch.cuda.Event | None:
        if self._forwarder is None:
            return None
        self.forward_stream.wait_event(ready)
        self._forwarder(self._raw(self.forward_stream))
        done = torch.cuda.Event()
        done.record(self.forward_stream)
        return done

    def launch_forwarder_after(
        self, k1_stream: torch.cuda.Stream
    ) -> torch.cuda.Event | None:
        if self._forwarder is None:
            return None
        k1_launched = torch.cuda.Event()
        k1_launched.record(k1_stream)
        self.forward_stream.wait_event(k1_launched)
        self._forwarder(self._raw(self.forward_stream))
        done = torch.cuda.Event()
        done.record(self.forward_stream)
        return done

    @property
    def can_fuse_k3(self) -> bool:
        return True

    @property
    def fused_k3_enabled(self) -> bool:
        return self._fused_k3_output_ptr != 0

    def bind_fused_k3(self, reduced_output: torch.Tensor) -> None:
        if reduced_output.dtype != torch.bfloat16:
            raise TypeError("xnuma_bridge fused K3 expects a BF16 reduced_output")
        self._fused_k3_output_ptr = int(reduced_output.data_ptr())

    def before_k3(
        self, stream: torch.cuda.Stream, *, fused_k3_out_addr: int = 0
    ) -> None:
        out_ptr = int(fused_k3_out_addr) if fused_k3_out_addr else self._fused_k3_output_ptr
        if out_ptr == 0:
            raise RuntimeError("xnuma_bridge bind_fused_k3 or fused_k3_out_addr is required")
        self._post_k3(self._raw(stream), Int64(out_ptr), Int32(self.layout.topk))


__all__ = ["XnumaBridgeLayout", "XnumaBridgeTransport"]
