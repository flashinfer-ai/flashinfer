"""Cross-NUMA (xnuma) transport for the p2p_split backend.

Productized form of the qualified V10 experiment. Same-NUMA peers use the
unchanged p2p_direct path. A cross-NUMA peer is represented on every rank by a
local *shadow segment* (see ``transport/shadow.py``); this module keeps the
shadows in sync with GIN:

* ``bump``      (caller stream, before compute): epoch += 1, clear the K2
                 per-expert progress counters.
* ``sender``    (caller stream, after ``bump`` and before the compute graph):
                 chunked dispatch (``XnumaLayout.chunks``, scheme A): per
                 cross owner one CTA builds the record plus map/aux rows and
                 puts it first with its own commit (K1 needs only these to
                 pass its dispatch barrier), and ``chunks`` CTAs stage the
                 rows routed to that owner ordered by their smallest
                 owner-local expert and put one chunk each with a commit per
                 chunk (``csig``); K1's pull waits for the chunk of each cross
                 row it reads. Otherwise:
                 per cross owner, one span put of this rank's activation |
                 scale | topk-weight buffers into the owner's shadow-of-me, a
                 record (per-expert counts + ``token * topk + slot`` lists,
                 built in O(routes)) into the owner's inbox, then a
                 non-blocking strong commit (value = epoch); its local flush
                 is deferred to the next call. K1 on the owner waits for the
                 commit and installs the record (``token_comm.xnuma``). The
                 sender must precede K1 in stream order: K1 spins on the
                 commits, and persistent K1/K2 CTAs can otherwise occupy every
                 SM before an unordered sender is scheduled.
* ``forwarder`` (forked after K1 inside the compute graph, beside K2, or at
                 graph start on K2's Green Context with K2 tail reclaim at
                 prefill sizes, ``heuristic.select_xnuma_early_forwarder``): per
                 cross source, ``fsplit`` CTAs (experts split by id modulo fsplit) poll the
                 K2 per-expert progress counters; each newly completed expert's
                 rows are packed in completion order (16 B header + row) and
                 sent with one contiguous put to the source's return region;
                 a non-blocking strong commit counts completion. The local
                 flush of the previous epoch is deferred to the next call.
* ``scatter``   (after compute, before K3): wait until every cross owner has
                 committed ``fsplit`` times this epoch, then copy each returned
                 row to ``combine_output[token, slot]``.

Cross-call reuse: a source's next send happens after its previous call
completed, which needed every owner's completion commit, which an owner only
issues after its K2 consumed the inputs. An owner's next forward needs the
source's next dispatch, i.e. after the source finished its previous K3.

Rank-local combine (``layout.rlc``): an owner returns one BF16 partial per
(source token, owner) instead of one row per route. K1 counts each cross
source's routes per token from the record (the source cannot peer-store
them); the K2 contributor that
completes a partial writes it to the shadow's ``combine_output[token, s]``
(``s`` = first top-k slot of the token on this owner) and appends the
epoch-tagged entry ``epoch << 32 | token * topk + s`` to the source's queue
``rlcq``. The forwarder counts the source's tokens with a nonzero
route count (D partials; ``set_rlc_counts`` gives it the count array) and
CTA ``h`` sends queue positions h, h + fsplit, ... (< D) in queue order as
soon as they are tagged; the scatter recomputes D
from the source's own top-k and copies its rows into ``combine_output``; K3
does not wait on ready flags of cross owners.

Forwarder-side owner combine (``layout.ocomb``, K2 unchanged): forwarder
CTA ``h`` of a source owns that source's tokens t with t % fsplit == h. It
maps each local route (record entry) to its expert, and once every expert of
a token is complete it sums the token's shadow rows in ascending top-k slot
order in FP32, rounds to BF16 and sends that one partial with header
``token * topk + s`` (s = the token's first slot here). The scatter counts
this rank's tokens routed to the owner per fsplit class. K3 sums the owner
partials in ascending owner order, forming the same-NUMA owners' partials
from their route rows with the same rounding (rank-local contract).

Requirements: 8-warp K2 (``Sm120Fc2CombineKernel``), non-streaming K3,
``experts_per_rank <= 64``, inputs allocated contiguously in segment 0.
"""

import os
from dataclasses import dataclass
from typing import Tuple

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass.cutlass_dsl import Int32, Int64

from .xnuma_layout import CSCR_SMALL, MAX_SCATTER_Q, SENDER_THREADS, TXC_STRIDE, XnumaLayout


def _up4k(value: int) -> int:
    return (value + 4095) // 4096 * 4096


@dataclass(frozen=True)
class XnumaK1Config:
    """Compile-time constants for the K1 hooks in ``token_comm``."""

    epoch_addr: int
    dsig_addr: int
    inbox_addr: int
    record_bytes: int
    cross_sources: Tuple[int, ...]
    experts_per_rank: int
    tokens_per_rank: int
    k2tot_addr: int
    k2meta_addr: int
    # Packed dispatch (``XnumaLayout.pack``): the shadow of a cross source holds
    # only the rows it routed here: activation row p at the shadow activation
    # base, and map[T] i32 | weights[T][topk] | scales[T][sf_row] (rows by
    # packed index p) at the shadow scale base; map[token] = p.
    pack: bool = False
    cross_mask: int = 0
    # Chunked dispatch (``XnumaLayout.chunks``): the inbox record of source j
    # (stride ``record_stride``) is followed by map[T] i32 at ``map_off``
    # (packed row | chunk << 24) and aux rows (scales | top-k weights,
    # ``aux_row_bytes`` each) by packed row at ``aux_off``; activation row p
    # lands at the shadow activation base once csig[j][chunk] reaches the epoch.
    chunks: int = 0
    record_stride: int = 0
    csig_addr: int = 0
    map_off: int = 0
    aux_off: int = 0
    aux_row_bytes: int = 0
    # Diagnostic (MEGAMOE_XNUMA_CHUNK_WAIT_ALL=1): K1 CTA 0 also waits for every
    # non-empty chunk before the dispatch barrier (the old serialization with
    # the chunked format).
    chunk_wait_all: bool = False


@dataclass(frozen=True)
class XnumaK2RlcConfig:
    """Compile-time constants of the K2 rank-local return queue."""

    queue_addr: int
    count_addr: int
    epoch_addr: int
    cross_mask: int
    tokens_per_rank: int


# Forwarder / scatter rows in flight per CTA from this many tokens per rank
# (see ``copy_rows`` in ``XnumaTransport._compile``).
COPY_ROWS_PREFILL = 4
COPY_ROWS_MIN_TOKENS = 512

_TABLE_FIELDS = 8  # per cross peer j: peer, send_span_dst, inbox_dst, dsig_dst, shadow_comb, ret_dst, done_dst, csig_dst


class XnumaTransport:
    def __init__(self, tester, session, layout: XnumaLayout, *, region: XnumaLayout = None,
                 epoch: torch.Tensor = None, input_regions=None, zero_reserved: bool = True):
        """``layout`` is this call shape. Optional FlashInfer arguments:

        * ``region``: layout whose offsets/strides place the reserved control
          region (default ``layout``). Transports of different token buckets
          sharing one workspace pass the same, largest region so every signal
          word and commit-source word keeps a fixed address.
        * ``epoch``: shared device epoch (default: a private one). GIN commits
          are signal-adds keyed by source word, so transports sharing a region
          must also share the epoch.
        * ``input_regions``: input tensors sent as separate puts (default: one
          span from the first to the last input buffer).
        * ``zero_reserved``: clear the control region (only before first use).
        """
        self.tester = tester
        self.session = session
        self.layout = layout
        region = layout if region is None else region
        if (region.world, region.n_cross, region.experts_per_rank, region.topk, region.hidden,
                region.fsplit) != (layout.world, layout.n_cross, layout.experts_per_rank,
                                   layout.topk, layout.hidden, layout.fsplit) or (
                region.tokens_per_rank < layout.tokens_per_rank):
            raise ValueError("xnuma region layout does not cover the call layout")
        # Every bucket sharing the region uses the region's placement: a packed or
        # chunked call needs the region laid out the same way (equal chunk count:
        # the csig / txc strides are per chunk), an owner-combine call needs its
        # regions. Rank-local combine queues are not shared (p2p_split + RLC is
        # not supported by the FlashInfer frontend).
        if ((layout.pack and not region.pack) or (layout.chunks and layout.chunks != region.chunks)
                or (layout.ocomb and not region.ocomb) or layout.rlc or region.rlc):
            raise ValueError("xnuma region layout does not cover the call's dispatch / combine mode")
        self.region = region
        shadow = session.shadow
        me = tester.rank
        self.rank = me
        self.cross = shadow.cross_peers(me)
        if len(self.cross) != layout.n_cross:
            raise ValueError("layout n_cross differs from the topology")
        k2 = tester._kernel_k2
        from ..kernel_fc2_combine import Sm120Fc2CombineKernel

        if type(k2) is not Sm120Fc2CombineKernel:
            raise RuntimeError("p2p_split needs the 8-warp K2 (Sm120Fc2CombineKernel)")
        if layout.hidden % int(k2.mma_tiler[0]):
            raise RuntimeError("hidden must be a multiple of the K2 M tile")
        self.hidden_tiles = layout.hidden // int(k2.mma_tiler[0])
        self.compute_warps = len(k2.compute_warp_id)

        arena = session.p2p.base
        self.reserved = arena + session.reserved_offset
        if region.reserved_bytes > session.reserved_bytes:
            raise RuntimeError("p2p_split reserved region is smaller than the xnuma layout")
        if zero_reserved:
            session.reserved_view(0, region.reserved_bytes).zero_()
        off = region.offsets
        self.addr = {name: self.reserved + value for name, value in off.items()}

        inputs = (tester.my_activation, tester.my_activation_sf, tester.my_topk_idx, tester.my_topk_weights)
        span_lo = min(int(t.data_ptr()) for t in inputs)
        span_hi = max(int(t.data_ptr()) + t.numel() * t.element_size() for t in inputs)
        combine = tester.combine_output
        co_lo = int(combine.data_ptr())
        co_hi = co_lo + combine.numel() * combine.element_size()
        # Shadow segments may cover only a prefix of segment 0.
        shadow_end = arena + int(getattr(session, "shadow_limit", session.reserved_offset))
        if not (arena <= span_lo and span_hi <= self.reserved and (co_hi <= span_lo or co_lo >= span_hi)):
            raise RuntimeError("xnuma needs the input buffers contiguous in segment 0, disjoint from combine_output")
        if span_hi > shadow_end or co_hi > shadow_end:
            raise RuntimeError("xnuma inputs/combine_output lie outside the shadow segment")
        if tuple(combine.shape) != (layout.tokens_per_rank, layout.topk, layout.hidden) or combine.dtype != torch.bfloat16:
            raise RuntimeError("xnuma expects a per-slot BF16 combine_output")
        if input_regions is None:
            regions = ((span_lo, span_hi - span_lo),)
        else:
            regions = []
            for t in input_regions:
                if not t.is_contiguous():
                    raise RuntimeError("xnuma input regions must be contiguous")
                lo = int(t.data_ptr())
                regions.append((lo, t.numel() * t.element_size()))
            if any(not (span_lo <= lo and lo + n <= span_hi) for lo, n in regions):
                raise RuntimeError("xnuma input regions must lie inside the input span")
        # (source address, offset inside segment 0, bytes).
        self.input_regions = tuple((lo, lo - arena, n) for lo, n in regions if n > 0)
        self.span_lo, self.span_bytes = span_lo, span_hi - span_lo
        # FlashInfer: sender-table field 1 is the owner's shadow-of-me segment
        # base; the packed dispatch addresses the input span inside it.
        self.span_seg_off = span_lo - arena
        self.combine_addr = co_lo
        self.sf_addr = int(tester.my_activation_sf.data_ptr())
        self.w_addr = int(tester.my_topk_weights.data_ptr())
        if layout.pack or layout.chunks:
            sf = tester.my_activation_sf
            sf_off = self.sf_addr - span_lo
            act = tester.my_activation
            if not (int(act.data_ptr()) == span_lo
                    and act.view(torch.uint8).shape[-1] == layout.act_row_bytes
                    and sf.view(torch.uint8).shape[-1] == layout.sf_row_bytes
                    and layout.act_row_bytes % 8 == 0
                    and sf_off % 16 == 0 and sf_off >= layout.tokens_per_rank * layout.act_row_bytes
                    and sf_off + layout.pack_small_bytes <= self.span_bytes):
                raise RuntimeError("xnuma pack: unsupported input span layout")

        stride = region.max_routes * region.slot_bytes
        rows = []
        for j, peer in enumerate(self.cross):
            mine_on_peer = shadow.segment_of(peer, me) - 1  # my slot index on that peer
            rows.append([
                peer,
                arena + session.segment_offset(mine_on_peer + 1),  # owner's shadow-of-me (segment base)
                self.addr["inbox"] + mine_on_peer * region.record_stride,
                self.addr["dsig"] + mine_on_peer * 8,
                arena + session.segment_offset(j + 1) + (co_lo - arena),  # local shadow of source peer
                self.addr["ret"] + mine_on_peer * region.fsplit * stride,  # source's return region for me
                self.addr["done"] + mine_on_peer * 8,
                self.addr["csig"] + mine_on_peer * region.chunks * 8 if region.chunks else 0,
            ])
        self.table = torch.tensor([v for row in rows for v in row], dtype=torch.int64, device="cuda")
        self.epoch = torch.zeros((1,), dtype=torch.int64, device="cuda") if epoch is None else epoch
        self.forward_stream = torch.cuda.Stream()
        # Diagnostics only: per-stage %globaltimer marks of the sender CTAs.
        import os as _os
        self.sender_trace = (torch.zeros((layout.n_cross * 8,), dtype=torch.int64, device="cuda")
                             if _os.environ.get("MEGAMOE_XNUMA_SENDER_TRACE", "0") == "1" else None)
        # Scatter CTAs per cross source (MEGAMOE_XNUMA_SCATTER_Q, default 4) and its
        # diagnostics trace (start / commit seen / end per CTA, with the sender trace).
        self.scatter_q = max(1, int(_os.environ.get("MEGAMOE_XNUMA_SCATTER_Q", "4")))
        if (layout.rlc or layout.ocomb) and self.scatter_q > MAX_SCATTER_Q:
            raise RuntimeError(f"xnuma rlc / owner combine scatter scratch covers {MAX_SCATTER_Q} CTAs per source")
        self.scatter_trace = (torch.zeros((layout.n_cross * self.scatter_q * 4,), dtype=torch.int64, device="cuda")
                              if self.sender_trace is not None else None)
        # Rank-local combine: device address of K1's per-(source, token) route
        # counts (shared workspace, allocated after this transport compiles).
        self.rlc_counts = torch.zeros((1,), dtype=torch.int64, device="cuda")
        self._compile()

    # -- configs for the K1/K2 hooks ------------------------------------------
    def k1_config(self) -> XnumaK1Config:
        L = self.layout
        return XnumaK1Config(
            epoch_addr=int(self.epoch.data_ptr()), dsig_addr=self.addr["dsig"], inbox_addr=self.addr["inbox"],
            record_bytes=L.record_bytes, cross_sources=tuple(self.cross), experts_per_rank=L.experts_per_rank,
            tokens_per_rank=L.tokens_per_rank, k2tot_addr=self.addr["k2tot"], k2meta_addr=self.addr["k2meta"],
            pack=L.pack, cross_mask=sum(1 << p for p in self.cross),
            chunks=L.chunks, record_stride=self.region.record_stride,  # FlashInfer: shared-region slot stride
            csig_addr=self.addr.get("csig", 0), map_off=L.record_bytes, aux_off=L.record_bytes + L.map_bytes,
            aux_row_bytes=L.aux_row_bytes,
            chunk_wait_all=os.environ.get("MEGAMOE_XNUMA_CHUNK_WAIT_ALL", "0") == "1",
        )

    def set_rlc_counts(self, addr: int) -> None:
        """Rank-local combine: address of the int32 route counts
        ``[world * tokens_per_rank]`` (K1's ``rank_combine_route_count``).
        The K2 finalizer resets only same-NUMA sources' counts; ``bump``
        resets the cross-NUMA sources' ones before the next K1."""
        self.rlc_counts.fill_(int(addr))

    def k2_rlc_config(self):
        """K2 return-queue constants for rank-local combine (None if off)."""
        L = self.layout
        if not L.rlc:
            return None
        return XnumaK2RlcConfig(
            queue_addr=self.addr["rlcq"], count_addr=self.addr["rlcn"],
            epoch_addr=int(self.epoch.data_ptr()),
            cross_mask=sum(1 << p for p in self.cross), tokens_per_rank=L.tokens_per_rank,
        )

    @property
    def k2_progress_addr(self) -> int:
        return self.addr["k2cnt"]

    # -- kernels ----------------------------------------------------------------
    def _compile(self) -> None:
        if self.layout.ocomb and (self.layout.row_bytes // 8) % 128:
            raise RuntimeError("xnuma owner combine needs hidden * 2 / 8 to be a multiple of 128")
        from . import gin_bridge as gin

        L = self.layout
        RG = self.region  # control-region placement (== L unless shared)
        E, T, TOPK = L.experts_per_rank, L.tokens_per_rank, L.topk
        N, FS = L.n_cross, L.fsplit
        REC_I32, REC_B = L.record_i32, L.record_bytes  # record content bytes
        REC_S = RG.record_stride  # inbox / txrec slot stride (shared-region placement)
        ROW, SLOT, MAXR = L.row_bytes, L.slot_bytes, L.max_routes
        STRIDE = RG.max_routes * SLOT  # return / stage slot stride (shared-region placement)
        REGIONS = self.input_regions
        SPAN_LO, SPAN_B = self.span_lo, self.span_bytes
        SPAN_SEG_OFF = self.span_seg_off
        HTNW = self.hidden_tiles * self.compute_warps
        A = dict(self.addr)
        TABLE = int(self.table.data_ptr())
        EPOCH = int(self.epoch.data_ptr())
        import os as _os2
        QUIET_EVERY = max(1, int(_os2.environ.get("MEGAMOE_XNUMA_QUIET_EVERY", "32")))
        FUSED_COMMIT = _os2.environ.get("MEGAMOE_XNUMA_FUSED_COMMIT", "1") != "0"
        STRACE = self.sender_trace is not None
        from ..split_timestamp import read_globaltimer
        STR_ADDR = int(self.sender_trace.data_ptr()) if STRACE else 0
        SQ = self.scatter_q
        SCT_ADDR = int(self.scatter_trace.data_ptr()) if STRACE else 0
        TOPK_ADDR = int(self.tester.my_topk_idx.data_ptr())
        from .. import phase_stamps as _ps
        CO = self.combine_addr
        RLC_COUNTS = int(self.rlc_counts.data_ptr())
        RLC = bool(L.rlc)
        OC = bool(L.ocomb)
        TL = L.ocomb_tokens
        CTL = (TL + 127) // 128
        OC_PAIR = 2  # ocomb tokens reduced per pass
        OC_B = L.scratch_bytes // 4 - 8  # ocomb batch: scr[0:2] done mask, [2:6] warp counts, [8:] batch
        WORLD = L.world
        RLC_B = L.scratch_bytes // 4 - 5  # rlc forwarder batch (entries per put) | count | 4 warp sums
        CH = (T * TOPK + 127) // 128  # sender: routes per thread
        ROW8 = ROW // 8
        UNROLL = ROW8 // 128 if ROW8 % 128 == 0 else 0
        half_masks = [sum(1 << e for e in range(E) if e % FS != h) for h in range(FS)]
        cross_mask = sum(1 << p for p in self.cross)

        class _Obj:
            pass

        tx, fw, rx = _Obj(), _Obj(), _Obj()
        # FlashInfer sessions own their GIN state; the standalone runner uses
        # the gin_bridge module session.
        bind = getattr(self.session, "bind_network_kernel", None) or gin.bind
        for obj, role in ((tx, "dispatch_tx"), (fw, "return_tx"), (rx, "return_rx")):
            obj.hybrid_force_ibgda_mask = cross_mask
            bind(obj, role)

        def ptr(dtype, addr, align):
            return cute.make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align)

        def u8(addr, n):
            return cute.make_tensor(ptr(cutlass.Uint8, addr, 16), cute.make_layout(Int32(n)))

        @cute.jit
        def smark(j, tid, k: cutlass.Constexpr):
            if cutlass.const_expr(STRACE):
                if tid == Int32(0):
                    t = cute.make_tensor(ptr(Int64, Int64(STR_ADDR), 8), cute.make_layout(N * 8))
                    t[j * Int32(8) + Int32(k)] = read_globaltimer()

        @cute.jit
        def pstamp(tid, name: cutlass.Constexpr):
            # Diagnostics (MEGA_SPLIT_PHASE_STAMPS): one thread per CTA.
            if cutlass.const_expr(_ps.ENABLED):
                if tid == Int32(0):
                    _ps.stamp(name, read_globaltimer())

        @cute.jit
        def tbl(j, field: cutlass.Constexpr):
            t = cute.make_tensor(ptr(Int64, Int64(TABLE), 8), cute.make_layout(N * _TABLE_FIELDS))
            return t[j * Int32(_TABLE_FIELDS) + Int32(field)]

        @cute.jit
        def copy_row(dst, src, tid):
            d = cute.make_tensor(ptr(Int64, dst, 16), cute.make_layout(ROW8))
            s = cute.make_tensor(ptr(Int64, src, 16), cute.make_layout(ROW8))
            if cutlass.const_expr(UNROLL > 0):
                vals = [s[tid + Int32(128 * k)] for k in range(UNROLL)]
                for k in cutlass.range_constexpr(UNROLL):
                    d[tid + Int32(128 * k)] = vals[k]
            else:
                x = tid
                while x < Int32(ROW8):
                    d[x] = s[x]
                    x = x + Int32(128)

        # Rows in flight per CTA in the forwarder / scatter copies (the loads
        # of RB_COPY rows are issued before their stores). One BF16 hidden row
        # (10 KB at H5120) per 128-thread CTA leaves both copies latency bound
        # at prefill sizes; decode calls keep one row (W4A8: four rows +0.9 %
        # at EP8 T64). MEGAMOE_XNUMA_COPY_ROWS (diagnostic) overrides.
        RB_COPY = int(_os2.environ.get("MEGAMOE_XNUMA_COPY_ROWS", "0")) or (
            COPY_ROWS_PREFILL if T >= COPY_ROWS_MIN_TOKENS else 1)
        RB_COPY = max(1, RB_COPY) if UNROLL > 0 else 1

        def copy_rows(dsts, srcs, tid):
            """Trace-time helper: copy len(srcs) rows (RB_COPY > 1 needs UNROLL)."""
            if len(srcs) == 1:
                copy_row(dsts[0], srcs[0], tid)
                return
            vals = []
            for s_addr in srcs:
                s = cute.make_tensor(ptr(Int64, s_addr, 16), cute.make_layout(ROW8))
                for k in range(UNROLL):
                    vals.append(s[tid + Int32(128 * k)])
            for r, d_addr in enumerate(dsts):
                d = cute.make_tensor(ptr(Int64, d_addr, 16), cute.make_layout(ROW8))
                for k in range(UNROLL):
                    d[tid + Int32(128 * k)] = vals[r * UNROLL + k]

        @cute.kernel
        def bump_kernel():
            tid, _, _ = cute.arch.thread_idx()
            if tid == Int32(0):
                p = ptr(Int64, Int64(EPOCH), 8)
                v = cute.arch.load(p, Int64, sem="relaxed", scope="gpu")
                cute.arch.store(p, v + Int64(1), sem="release", scope="gpu")
            cnt = cute.make_tensor(ptr(Int32, Int64(A["k2cnt"]), 4), cute.make_layout(E))
            e = tid
            while e < Int32(E):
                cnt[e] = Int32(0)
                e = e + Int32(128)
            if cutlass.const_expr(RLC):
                qn = cute.make_tensor(ptr(Int32, Int64(A["rlcn"]), 4), cute.make_layout(WORLD))
                e = tid
                while e < Int32(WORLD):
                    qn[e] = Int32(0)
                    e = e + Int32(128)
                # Cross-NUMA sources' route counts (K1 installs them from the
                # record; the K2 finalizer leaves them for the forwarder).
                counts_base = cute.arch.load(ptr(Int64, Int64(RLC_COUNTS), 8), Int64, sem="relaxed", scope="gpu")
                for jj in cutlass.range_constexpr(N):
                    cc = cute.make_tensor(ptr(Int32, counts_base + Int64(self.cross[jj] * T * 4), 4),
                                          cute.make_layout(T))
                    e = tid
                    while e < Int32(T):
                        cc[e] = Int32(0)
                        e = e + Int32(128)
            cute.arch.fence_acq_rel_gpu()

        @cute.jit
        def bump(stream: cuda.CUstream):
            bump_kernel().launch(grid=[1, 1, 1], block=[128, 1, 1], stream=stream)

        # Packed dispatch constants (layout.pack).
        PACK = L.pack
        CT = (T + 127) // 128  # 128-token scan rounds
        HB = L.act_row_bytes
        H8 = HB // 8
        WPT = (H8 + 127) // 128  # 8-byte words per thread per activation row
        RB = 8  # activation rows in flight per pass
        SFB = L.sf_row_bytes
        SF4 = SFB // 4
        SMALL_FIX = T * 4 + T * TOPK * 4
        ACT_REG = L.pack_act_bytes
        PSTRIDE = L.pack_stride
        SF_SRC, W_SRC = self.sf_addr, self.w_addr
        SF_OFF = self.sf_addr - SPAN_LO
        CSTAGE = _up4k(T * HB)

        @cute.jit
        def routed(t, owner):
            tk = cute.make_tensor(ptr(Int64, Int64(TOPK_ADDR), 8), cute.make_layout(T * TOPK))
            hit = Int32(0)
            for k in cutlass.range_constexpr(TOPK):
                ex = tk[t * Int32(TOPK) + Int32(k)]
                if ex >= Int64(0):
                    if Int32(ex // Int64(E)) == owner:
                        hit = Int32(1)
            return hit

        @cute.jit
        def pack_send(j, tid, owner):
            """Stage the rows routed to ``owner`` (ascending token order) and put
            them: activation rows to the owner's shadow-of-me activation base,
            map | weights | scales to its scale base."""
            pst = Int64(A["pstage"]) + Int64(j) * Int64(PSTRIDE)
            small = pst + Int64(ACT_REG)
            pscr = cute.make_tensor(ptr(Int32, Int64(A["pscr"]) + Int64(j) * Int64((SENDER_THREADS + T) * 4), 4),
                                    cute.make_layout(SENDER_THREADS + T))
            mp = cute.make_tensor(ptr(Int32, small, 4), cute.make_layout(T))
            # Ballot scan over rounds of 128 tokens (token r*128 + tid), so the
            # packed order is the token order.
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            below_mask = (Int32(1) << lane) - Int32(1)
            n = Int32(0)
            r = Int32(0)
            while r < Int32(CT):
                t = r * Int32(128) + tid
                hit = Int32(0)
                if t < Int32(T):
                    hit = routed(t, owner)
                mask = Int32(cute.arch.vote_ballot_sync(hit == Int32(1)))
                if lane == Int32(0):
                    pscr[warp] = Int32(cute.arch.popc(mask))
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                woff = Int32(0)
                tot = Int32(0)
                for w in cutlass.range_constexpr(4):
                    cw = pscr[Int32(w)]
                    if Int32(w) < warp:
                        woff = woff + cw
                    tot = tot + cw
                if hit == Int32(1):
                    q = n + woff + Int32(cute.arch.popc(mask & below_mask))
                    mp[t] = q
                    pscr[Int32(128) + q] = t
                n = n + tot
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                r = r + Int32(1)
            src = cute.make_tensor(ptr(Int64, Int64(SPAN_LO), 16), cute.make_layout(T * H8))
            dst = cute.make_tensor(ptr(Int64, pst, 16), cute.make_layout(T * H8))
            p0 = Int32(0)
            while p0 < n:
                rows = []
                for rr in cutlass.range_constexpr(RB):
                    pr = p0 + Int32(rr)
                    if pr >= n:
                        pr = n - Int32(1)
                    rows.append(pr)
                vals = []
                for rr in cutlass.range_constexpr(RB):
                    ts = pscr[Int32(128) + rows[rr]]
                    for k in cutlass.range_constexpr(WPT):
                        v = Int64(0)
                        if cutlass.const_expr(H8 % 128 == 0 or k < WPT - 1):
                            v = src[ts * Int32(H8) + tid + Int32(128 * k)]
                        else:
                            if tid + Int32(128 * k) < Int32(H8):
                                v = src[ts * Int32(H8) + tid + Int32(128 * k)]
                        vals.append(v)
                for rr in cutlass.range_constexpr(RB):
                    for k in cutlass.range_constexpr(WPT):
                        if cutlass.const_expr(H8 % 128 == 0 or k < WPT - 1):
                            dst[rows[rr] * Int32(H8) + tid + Int32(128 * k)] = vals[rr * WPT + k]
                        else:
                            if tid + Int32(128 * k) < Int32(H8):
                                dst[rows[rr] * Int32(H8) + tid + Int32(128 * k)] = vals[rr * WPT + k]
                p0 = p0 + Int32(RB)
            sfs = cute.make_tensor(ptr(Int32, Int64(SF_SRC), 4), cute.make_layout(T * SF4))
            sfd = cute.make_tensor(ptr(Int32, small + Int64(SMALL_FIX), 4), cute.make_layout(T * SF4))
            x = tid
            while x < n * Int32(SF4):
                pr = x // Int32(SF4)
                sfd[x] = sfs[pscr[Int32(128) + pr] * Int32(SF4) + (x - pr * Int32(SF4))]
                x = x + Int32(128)
            ws = cute.make_tensor(ptr(Int32, Int64(W_SRC), 4), cute.make_layout(T * TOPK))
            wd = cute.make_tensor(ptr(Int32, small + Int64(T * 4), 4), cute.make_layout(T * TOPK))
            x = tid
            while x < n * Int32(TOPK):
                pr = x // Int32(TOPK)
                wd[x] = ws[pscr[Int32(128) + pr] * Int32(TOPK) + (x - pr * Int32(TOPK))]
                x = x + Int32(128)
            cute.arch.fence_acq_rel_sys()
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            if n > Int32(0):
                gin.put_nbi_block(tx, u8(tbl(j, 1) + Int64(SPAN_SEG_OFF), n * Int32(HB)), u8(pst, n * Int32(HB)), owner)
            gin.put_nbi_block(tx, u8(tbl(j, 1) + Int64(SPAN_SEG_OFF + SF_OFF), Int32(SMALL_FIX) + n * Int32(SFB)),
                              u8(small, Int32(SMALL_FIX) + n * Int32(SFB)), owner)

        @cute.jit
        def build_record(j, tid, owner):
            """O(routes) record build into txrec[j]; ends with a sys fence and a CTA barrier."""
            rec_addr = Int64(A["txrec"]) + Int64(j) * Int64(REC_S)
            rec = cute.make_tensor(ptr(Int32, rec_addr, 4), cute.make_layout(REC_I32))
            topk = cute.make_tensor(ptr(Int64, Int64(TOPK_ADDR), 8), cute.make_layout(T * TOPK))
            # O(routes) record build. Thread t owns the contiguous route chunk
            # [t*CH, (t+1)*CH): per-thread counts per expert, an exclusive scan
            # over threads per expert, then in-order writes, so every expert
            # list is ascending in token*topk+slot (same as a serial build).
            scr = cute.make_tensor(ptr(Int32, Int64(A["sscr"]) + Int64(j) * Int64(E * 128 * 4), 4),
                                   cute.make_layout(E * 128))
            for e in cutlass.range_constexpr(E):
                scr[Int32(e * 128) + tid] = Int32(0)
            lo = tid * Int32(CH)
            hi = lo + Int32(CH)
            if hi > Int32(T * TOPK):
                hi = Int32(T * TOPK)
            i = lo
            while i < hi:
                ex = topk[i]
                if ex >= Int64(0):
                    if Int32(ex // Int64(E)) == owner:
                        slot_i = Int32(ex % Int64(E)) * Int32(128) + tid
                        scr[slot_i] = scr[slot_i] + Int32(1)
                i = i + Int32(1)
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            smark(j, tid, 3)
            if tid < Int32(E):
                running = Int32(0)
                base = tid * Int32(128)
                t = Int32(0)
                while t < Int32(128):
                    v = scr[base + t]
                    scr[base + t] = running
                    running = running + v
                    t = t + Int32(1)
                rec[tid] = running
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            i = lo
            while i < hi:
                ex = topk[i]
                if ex >= Int64(0):
                    if Int32(ex // Int64(E)) == owner:
                        le = Int32(ex % Int64(E))
                        slot_i = le * Int32(128) + tid
                        pos = scr[slot_i]
                        rec[Int32(E) + le * Int32(T) + pos] = i
                        scr[slot_i] = pos + Int32(1)
                i = i + Int32(1)
            cute.arch.fence_acq_rel_sys()
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            smark(j, tid, 4)
            return rec_addr

        # Chunked dispatch constants (layout.chunks, scheme A).
        G = L.chunks
        MAPB = L.map_bytes
        AUXB = L.aux_row_bytes
        AUX4 = AUXB // 4
        CSCR_B = L.cscr_bytes
        CSMALL = CSCR_SMALL
        # Chunk CTAs wait up to this long for their owner's record put
        # (MEGAMOE_XNUMA_RECORD_FIRST_US, 0 = no ordering). NVFP4 default 0:
        # K1 is stream-ordered after the whole sender kernel, so chunk CTAs
        # waiting for the record put delay K1's launch (EP8 T128: sender end
        # 33 -> 45 us with W4A8's 30 us; without the wait the record still
        # lands before or with the first chunks).
        RECORD_FIRST_NS = int(float(os.environ.get("MEGAMOE_XNUMA_RECORD_FIRST_US", "0")) * 1000)

        @cute.jit
        def chunk_of(t, owner):
            """Chunk of token ``t`` for ``owner``: that of its smallest
            owner-local expert (-1 if no route reaches the owner)."""
            tk = cute.make_tensor(ptr(Int64, Int64(TOPK_ADDR), 8), cute.make_layout(T * TOPK))
            m = Int32(E)
            for k in cutlass.range_constexpr(TOPK):
                ex = tk[t * Int32(TOPK) + Int32(k)]
                if ex >= Int64(0):
                    if Int32(ex // Int64(E)) == owner:
                        le = Int32(ex % Int64(E))
                        if le < m:
                            m = le
            c = Int32(-1)
            if m < Int32(E):
                c = (m * Int32(G)) // Int32(E)
            return c

        @cute.jit
        def record_send_chunked(j, tid, owner, epoch):
            """Record CTA of owner j: the record, then map[token] (packed row |
            chunk << 24; rows ordered by chunk, then token) and the aux rows
            (scales | weights) by packed row, all put with one commit (dsig)."""
            rec_addr = build_record(j, tid, owner)
            mp = cute.make_tensor(ptr(Int32, rec_addr + Int64(REC_B), 4), cute.make_layout(T))
            aux = cute.make_tensor(ptr(Int32, rec_addr + Int64(REC_B + MAPB), 4), cute.make_layout(T * AUX4))
            sc = cute.make_tensor(ptr(Int32, Int64(A["cscr"]) + Int64(j) * Int64(CSCR_B), 4), cute.make_layout(CSMALL))
            sfs = cute.make_tensor(ptr(Int32, Int64(SF_SRC), 4), cute.make_layout(T * SF4))
            ws = cute.make_tensor(ptr(Int32, Int64(W_SRC), 4), cute.make_layout(T * TOPK))
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            below_mask = (Int32(1) << lane) - Int32(1)
            # sc[w*G + g]: this round's count of chunk g in warp w;
            # sc[64 + g]: chunk totals; sc[96 + g]: rows placed so far.
            if tid < Int32(G):
                sc[Int32(64) + tid] = Int32(0)
                sc[Int32(96) + tid] = Int32(0)
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            # Pass A: per-chunk totals.
            r = Int32(0)
            while r < Int32(CT):
                t = r * Int32(128) + tid
                c = Int32(-1)
                if t < Int32(T):
                    c = chunk_of(t, owner)
                for g in cutlass.range_constexpr(G):
                    mg = Int32(cute.arch.vote_ballot_sync(c == Int32(g)))
                    if lane == Int32(0):
                        sc[warp * Int32(G) + Int32(g)] = Int32(cute.arch.popc(mg))
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                if tid < Int32(G):
                    acc = sc[Int32(64) + tid]
                    for w in cutlass.range_constexpr(4):
                        acc = acc + sc[Int32(w * G) + tid]
                    sc[Int32(64) + tid] = acc
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                r = r + Int32(1)
            # Chunk bases (exclusive prefix) into sc[64 + g]; total in sc[127];
            # rows per chunk after the map.
            cnt = cute.make_tensor(ptr(Int32, rec_addr + Int64(REC_B + T * 4), 4), cute.make_layout(G))
            if tid == Int32(0):
                run = Int32(0)
                for g in cutlass.range_constexpr(G):
                    v = sc[Int32(64 + g)]
                    cnt[Int32(g)] = v
                    sc[Int32(64 + g)] = run
                    run = run + v
                sc[Int32(CSMALL - 1)] = run
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            # Pass B: packed rows, map and aux rows.
            r = Int32(0)
            while r < Int32(CT):
                t = r * Int32(128) + tid
                c = Int32(-1)
                if t < Int32(T):
                    c = chunk_of(t, owner)
                mymask = Int32(0)
                for g in cutlass.range_constexpr(G):
                    mg = Int32(cute.arch.vote_ballot_sync(c == Int32(g)))
                    if lane == Int32(0):
                        sc[warp * Int32(G) + Int32(g)] = Int32(cute.arch.popc(mg))
                    if c == Int32(g):
                        mymask = mg
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                if c >= Int32(0):
                    woff = Int32(0)
                    for w in cutlass.range_constexpr(4):
                        if Int32(w) < warp:
                            woff = woff + sc[Int32(w * G) + c]
                    p = sc[Int32(64) + c] + sc[Int32(96) + c] + woff + Int32(cute.arch.popc(mymask & below_mask))
                    mp[t] = p | (c << Int32(24))
                    for k in cutlass.range_constexpr(SF4):
                        aux[p * Int32(AUX4) + Int32(k)] = sfs[t * Int32(SF4) + Int32(k)]
                    for k in cutlass.range_constexpr(TOPK):
                        aux[p * Int32(AUX4) + Int32(SF4 + k)] = ws[t * Int32(TOPK) + Int32(k)]
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                if tid < Int32(G):
                    acc = sc[Int32(96) + tid]
                    for w in cutlass.range_constexpr(4):
                        acc = acc + sc[Int32(w * G) + tid]
                    sc[Int32(96) + tid] = acc
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                r = r + Int32(1)
            n = sc[Int32(CSMALL - 1)]
            word = Int64(A["txd"]) + Int64(j) * Int64(8)
            if tid == Int32(0):
                cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
            cute.arch.fence_acq_rel_sys()
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            nbytes = Int32(REC_B + MAPB) + n * Int32(AUXB)
            gin.put_fused(
                tx, u8(tbl(j, 2), nbytes), u8(rec_addr, nbytes),
                cute.make_tensor(ptr(Int64, tbl(j, 3), 8), cute.make_layout(1)),
                cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                owner,
            )
            # Let this owner's chunk CTAs queue their puts behind the record.
            if tid == Int32(0):
                cute.arch.store(ptr(Int64, Int64(A["rflag"]) + Int64(j) * Int64(8), 8), epoch,
                                sem="release", scope="gpu")

        @cute.jit
        def chunk_send(b, j, cc, tid, owner, epoch):
            """Chunk CTA (owner j, chunk cc): stage the rows of chunk cc at their
            packed rows and put them with the chunk's commit (csig[.][cc])."""
            sc = cute.make_tensor(ptr(Int32, Int64(A["cscr"]) + Int64(b) * Int64(CSCR_B), 4),
                                  cute.make_layout(CSMALL + T))
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            below_mask = (Int32(1) << lane) - Int32(1)
            n_eq = Int32(0)
            n_lt = Int32(0)
            r = Int32(0)
            while r < Int32(CT):
                t = r * Int32(128) + tid
                c = Int32(-1)
                if t < Int32(T):
                    c = chunk_of(t, owner)
                eq = Int32(0)
                if c == cc:
                    eq = Int32(1)
                lt = Int32(0)
                if c >= Int32(0):
                    if c < cc:
                        lt = Int32(1)
                meq = Int32(cute.arch.vote_ballot_sync(eq == Int32(1)))
                mlt = Int32(cute.arch.vote_ballot_sync(lt == Int32(1)))
                if lane == Int32(0):
                    sc[warp] = Int32(cute.arch.popc(meq))
                    sc[Int32(4) + warp] = Int32(cute.arch.popc(mlt))
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                woff = Int32(0)
                tot_eq = Int32(0)
                tot_lt = Int32(0)
                for w in cutlass.range_constexpr(4):
                    ce = sc[Int32(w)]
                    if Int32(w) < warp:
                        woff = woff + ce
                    tot_eq = tot_eq + ce
                    tot_lt = tot_lt + sc[Int32(4 + w)]
                if eq == Int32(1):
                    sc[Int32(CSMALL) + n_eq + woff + Int32(cute.arch.popc(meq & below_mask))] = t
                n_eq = n_eq + tot_eq
                n_lt = n_lt + tot_lt
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                r = r + Int32(1)
            cst = Int64(A["cstage"]) + Int64(j) * Int64(CSTAGE)
            src = cute.make_tensor(ptr(Int64, Int64(SPAN_LO), 16), cute.make_layout(T * H8))
            dst = cute.make_tensor(ptr(Int64, cst, 16), cute.make_layout(T * H8))
            q0 = Int32(0)
            while q0 < n_eq:
                rows = []
                for rr in cutlass.range_constexpr(RB):
                    q = q0 + Int32(rr)
                    if q >= n_eq:
                        q = n_eq - Int32(1)
                    rows.append(q)
                vals = []
                for rr in cutlass.range_constexpr(RB):
                    ts = sc[Int32(CSMALL) + rows[rr]]
                    for k in cutlass.range_constexpr(WPT):
                        # NVFP4 rows (hidden / 2 bytes) need not be a multiple
                        # of 128 words (DSv4.1: 320): mask the last word.
                        v = Int64(0)
                        if cutlass.const_expr(H8 % 128 == 0 or k < WPT - 1):
                            v = src[ts * Int32(H8) + tid + Int32(128 * k)]
                        else:
                            if tid + Int32(128 * k) < Int32(H8):
                                v = src[ts * Int32(H8) + tid + Int32(128 * k)]
                        vals.append(v)
                for rr in cutlass.range_constexpr(RB):
                    for k in cutlass.range_constexpr(WPT):
                        if cutlass.const_expr(H8 % 128 == 0 or k < WPT - 1):
                            dst[(n_lt + rows[rr]) * Int32(H8) + tid + Int32(128 * k)] = vals[rr * WPT + k]
                        else:
                            if tid + Int32(128 * k) < Int32(H8):
                                dst[(n_lt + rows[rr]) * Int32(H8) + tid + Int32(128 * k)] = vals[rr * WPT + k]
                q0 = q0 + Int32(RB)
            if cutlass.const_expr(RECORD_FIRST_NS > 0):
                # Issue after the owner's record put (bounded: ordering is a
                # latency preference only, every commit stands alone).
                if tid == Int32(0):
                    rf = ptr(Int64, Int64(A["rflag"]) + Int64(j) * Int64(8), 8)
                    w0 = read_globaltimer()
                    v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                    while v < epoch:
                        v = cute.arch.load(rf, Int64, sem="acquire", scope="gpu")
                        if read_globaltimer() - w0 > Int64(RECORD_FIRST_NS):
                            v = epoch
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
            if n_eq > Int32(0):
                word = Int64(A["txc"]) + (Int64(j) * Int64(G) + Int64(cc)) * Int64(TXC_STRIDE)
                if tid == Int32(0):
                    cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                off = Int64(n_lt) * Int64(HB)
                nbytes = n_eq * Int32(HB)
                gin.put_fused(
                    tx, u8(tbl(j, 1) + Int64(SPAN_SEG_OFF) + off, nbytes), u8(cst + off, nbytes),
                    cute.make_tensor(ptr(Int64, tbl(j, 7) + Int64(cc) * Int64(8), 8), cute.make_layout(1)),
                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                    owner,
                )

        @cute.kernel
        def sender_chunked_kernel():
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            pstamp(tid, "sender_in")
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            if cutlass.const_expr(QUIET_EVERY == 1):
                gin.quiet(tx)
            else:
                if epoch % Int64(QUIET_EVERY) == Int64(0):
                    gin.quiet(tx)
            if b < Int32(N):
                smark(b, tid, 0)
                record_send_chunked(b, tid, Int32(tbl(b, 0)), epoch)
                pstamp(tid, "sender_rec_out")
            else:
                j = (b - Int32(N)) // Int32(G)
                cc = (b - Int32(N)) - j * Int32(G)
                chunk_send(b, j, cc, tid, Int32(tbl(j, 0)), epoch)
            pstamp(tid, "sender_out")

        @cute.kernel
        def sender_kernel():
            j, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            j = Int32(j)
            owner = Int32(tbl(j, 0))
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            smark(j, tid, 0)
            pstamp(tid, "sender_in")
            # Retire earlier calls' puts from this CTA's GIN slot (deferred
            # flush: by the time a call returns, every owner consumed them, so
            # only completion entries remain; QUIET_EVERY calls share one flush).
            if cutlass.const_expr(QUIET_EVERY == 1):
                gin.quiet(tx)
            else:
                if epoch % Int64(QUIET_EVERY) == Int64(0):
                    gin.quiet(tx)
            smark(j, tid, 1)
            if cutlass.const_expr(PACK):
                pack_send(j, tid, owner)
            else:
                # Data first; the record build overlaps the transfer.
                # FlashInfer: one put per input tensor, sized to the bucket; the
                # table holds the owner's shadow-of-me segment base.
                for r in cutlass.range_constexpr(len(REGIONS)):
                    gin.put_nbi_block(tx, u8(tbl(j, 1) + Int64(REGIONS[r][1]), REGIONS[r][2]),
                                      u8(Int64(REGIONS[r][0]), REGIONS[r][2]), owner)
            smark(j, tid, 2)
            rec_addr = build_record(j, tid, owner)
            word = Int64(A["txd"]) + Int64(j) * Int64(8)
            if cutlass.const_expr(FUSED_COMMIT):
                # One put carries the record and the commit: NCCL delivers the
                # strong VA signal-add after the payload.
                if tid == Int32(0):
                    cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                smark(j, tid, 5)
                gin.put_fused(
                    tx, u8(tbl(j, 2), REC_B), u8(rec_addr, REC_B),
                    cute.make_tensor(ptr(Int64, tbl(j, 3), 8), cute.make_layout(1)),
                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                    owner,
                )
            else:
                gin.put_nbi_block(tx, u8(tbl(j, 2), REC_B), u8(rec_addr, REC_B), owner)
                smark(j, tid, 5)
                gin.fence()
                if tid == Int32(0):
                    cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
                cute.arch.fence_acq_rel_sys()
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                gin.put_nbi_block(  # 8-byte put = strong VA signal-add commit record
                    tx,
                    cute.make_tensor(ptr(Int64, tbl(j, 3), 8), cute.make_layout(1)),
                    cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                    owner,
                )
            smark(j, tid, 6)
            pstamp(tid, "sender_out")

        @cute.jit
        def sender(stream: cuda.CUstream):
            if cutlass.const_expr(G > 0):
                sender_chunked_kernel().launch(grid=[N * (1 + G), 1, 1], block=[128, 1, 1], stream=stream)
            else:
                sender_kernel().launch(grid=[N, 1, 1], block=[128, 1, 1], stream=stream)

        @cute.kernel
        def forwarder_kernel():
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            j = b // Int32(FS)
            h = b % Int32(FS)
            source = Int32(tbl(j, 0))
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            gin.quiet(fw)  # previous call's puts from this CTA's stage are retired before reuse
            if tid == Int32(0):
                mp = ptr(Int64, Int64(A["k2meta"]), 8)
                m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
                while m < epoch:
                    m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            rec = cute.make_tensor(ptr(Int32, Int64(A["inbox"]) + Int64(j) * Int64(REC_S), 4), cute.make_layout(REC_I32))
            tot = cute.make_tensor(ptr(Int32, Int64(A["k2tot"]), 4), cute.make_layout(E))
            scr = cute.make_tensor(ptr(Int32, Int64(A["fscr"]) + Int64(b) * Int64(L.scratch_bytes), 4), cute.make_layout(E + 2))
            shadow_comb = tbl(j, 4)
            stage = Int64(A["stage"]) + Int64(b) * Int64(STRIDE)
            ret_base = tbl(j, 5) + Int64(h) * Int64(STRIDE)
            sent = Int64(half_masks[0])
            for hh in cutlass.range_constexpr(1, FS):
                if h == Int32(hh):
                    sent = Int64(half_masks[hh])
            go = Int32(1)
            wpos = Int32(0)
            while go == Int32(1):
                if tid == Int32(0):
                    nnew = Int32(0)
                    for e in cutlass.range_constexpr(E):
                        f = Int32(0)
                        if (sent >> Int64(e)) & Int64(1) == Int64(0):
                            c = cute.arch.load(ptr(Int32, Int64(A["k2cnt"] + 4 * e), 4), Int32, sem="acquire", scope="gpu")
                            if c >= tot[e] * Int32(HTNW):
                                f = Int32(1)
                                sent = sent | Int64(1 << e)
                                nnew = nnew + Int32(1)
                        scr[e] = f
                    scr[E] = nnew
                    done_all = Int32(0)
                    if sent == Int64((1 << E) - 1):
                        done_all = Int32(1)
                    scr[E + 1] = done_all
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                nnew_all = scr[E]
                done_all = scr[E + 1]
                if nnew_all > Int32(0):
                    w0 = wpos
                    for e in cutlass.range_constexpr(E):
                        if scr[e] == Int32(1):
                            ne = rec[e]
                            pos = Int32(0)
                            while pos < ne:
                                # RB_COPY rows per pass; rows past the end
                                # repeat row ``pos`` (identical rewrite).
                                srcs = []
                                dsts = []
                                for r in cutlass.range_constexpr(RB_COPY):
                                    pr = pos + Int32(r)
                                    if pr >= ne:
                                        pr = pos
                                    v = Int64(rec[Int32(E + e * T) + pr])
                                    slot = stage + Int64(wpos + pr - pos) * Int64(SLOT)
                                    if tid == Int32(0):
                                        cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                                    srcs.append(shadow_comb + v * Int64(ROW))
                                    dsts.append(slot + Int64(16))
                                copy_rows(dsts, srcs, tid)
                                nb = ne - pos
                                if nb > Int32(RB_COPY):
                                    nb = Int32(RB_COPY)
                                wpos = wpos + nb
                                pos = pos + nb
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    if wpos > w0:
                        pstamp(tid, "fwd_first_put")
                        pstamp(tid, "fwd_last_put")
                        nbytes = Int64(wpos - w0) * Int64(SLOT)
                        gin.put_nbi_block(fw, u8(ret_base + Int64(w0) * Int64(SLOT), nbytes),
                                          u8(stage + Int64(w0) * Int64(SLOT), nbytes), source)
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                go = Int32(1) - done_all
            gin.fence()
            word = Int64(A["txf"]) + Int64(b) * Int64(8)
            if tid == Int32(0):
                cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
            cute.arch.fence_acq_rel_sys()
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            gin.put_nbi_block(  # 8-byte put = strong VA signal-add commit record
                fw,
                cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                source,
            )
            pstamp(tid, "fwd_out")

        @cute.kernel
        def forwarder_rlc_kernel():
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            j = b // Int32(FS)
            h = b % Int32(FS)
            source = Int32(tbl(j, 0))
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            gin.quiet(fw)  # previous call's puts from this CTA's stage are retired before reuse
            if tid == Int32(0):
                mp = ptr(Int64, Int64(A["k2meta"]), 8)
                m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
                while m < epoch:
                    m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            scr = cute.make_tensor(ptr(Int32, Int64(A["fscr"]) + Int64(b) * Int64(L.scratch_bytes), 4),
                                   cute.make_layout(RLC_B + 5))
            shadow_comb = tbl(j, 4)
            stage = Int64(A["stage"]) + Int64(b) * Int64(STRIDE)
            ret_base = tbl(j, 5) + Int64(h) * Int64(STRIDE)
            tag = epoch & Int64(0xFFFFFFFF)
            # D = this source's tokens with a route here (K1 installed the
            # counts before publishing k2meta).
            counts_base = cute.arch.load(ptr(Int64, Int64(RLC_COUNTS), 8), Int64, sem="relaxed", scope="gpu")
            counts = cute.make_tensor(ptr(Int32, counts_base + Int64(source) * Int64(T * 4), 4),
                                      cute.make_layout(T))
            dc = Int32(0)
            r = Int32(0)
            while r < Int32(CT):
                t = r * Int32(128) + tid
                hit = Int32(0)
                if t < Int32(T):
                    if counts[t] > Int32(0):
                        hit = Int32(1)
                dc = dc + Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(hit == Int32(1)))))
                r = r + Int32(1)
            if tid % Int32(32) == Int32(0):
                scr[Int32(RLC_B + 1) + tid // Int32(32)] = dc
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            D = (scr[RLC_B + 1] + scr[RLC_B + 2]) + (scr[RLC_B + 3] + scr[RLC_B + 4])
            nmine = Int32(0)
            if D > h:
                nmine = (D - h + Int32(FS - 1)) // Int32(FS)
            i = Int32(0)
            while i < nmine:
                if tid == Int32(0):
                    n = Int32(0)
                    go = Int32(1)
                    while go == Int32(1):
                        e = cute.arch.load(
                            ptr(Int64, Int64(A["rlcq"]) + (Int64(source) * Int64(T)
                                + Int64(h + Int32(FS) * (i + n))) * Int64(8), 8),
                            Int64, sem="acquire", scope="gpu")
                        if (e >> Int64(32)) == tag:
                            scr[n] = Int32(e & Int64(0xFFFFFFFF))
                            n = n + Int32(1)
                            if i + n >= nmine:
                                go = Int32(0)
                            if n >= Int32(RLC_B):
                                go = Int32(0)
                        else:
                            go = Int32(0)
                    scr[RLC_B] = n
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                n_all = scr[RLC_B]
                k = Int32(0)
                while k < n_all:
                    v = Int64(scr[k])
                    slot = stage + Int64(i + k) * Int64(SLOT)
                    if tid == Int32(0):
                        cute.arch.store(ptr(Int64, slot, 8), v, sem="relaxed", scope="gpu")
                    copy_row(slot + Int64(16), shadow_comb + v * Int64(ROW), tid)
                    k = k + Int32(1)
                if n_all > Int32(0):  # CTA-uniform
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    pstamp(tid, "fwd_first_put")
                    pstamp(tid, "fwd_last_put")
                    nbytes = Int64(n_all) * Int64(SLOT)
                    gin.put_nbi_block(fw, u8(ret_base + Int64(i) * Int64(SLOT), nbytes),
                                      u8(stage + Int64(i) * Int64(SLOT), nbytes), source)
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                i = i + n_all
            gin.fence()
            word = Int64(A["txf"]) + Int64(b) * Int64(8)
            if tid == Int32(0):
                cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
            cute.arch.fence_acq_rel_sys()
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            gin.put_nbi_block(  # 8-byte put = strong VA signal-add commit record
                fw,
                cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                source,
            )
            pstamp(tid, "fwd_out")

        @cute.jit
        def reduce_rows(dsts, srcs, press, tid):
            """dst[:] = bf16(sum_s fp32(src + s * ROW)) over present slots s
            (ascending) for len(dsts) tokens at once (trace-time list).

            Per present slot all of this thread's words are loaded before any
            is used, and the tokens' loads are interleaved (one memory latency
            per slot round, not per word or token)."""
            NR = len(dsts)
            raws = [cute.make_rmem_tensor((UNROLL,), Int64) for _ in range(NR)]
            accs = [cute.make_rmem_tensor((UNROLL * 4,), cutlass.Float32) for _ in range(NR)]
            for r in cutlass.range_constexpr(NR):
                accs[r].fill(cutlass.Float32(0.0))
            for sl in cutlass.range_constexpr(TOPK):
                for r in cutlass.range_constexpr(NR):
                    if press[r][sl] != Int32(0):
                        srow = cute.make_tensor(ptr(Int64, srcs[r] + Int64(sl * ROW), 16), cute.make_layout(ROW8))
                        for k in cutlass.range_constexpr(UNROLL):
                            raws[r][k] = srow[tid + Int32(128 * k)]
                for r in cutlass.range_constexpr(NR):
                    if press[r][sl] != Int32(0):
                        raw_bf = cute.recast_tensor(raws[r], cutlass.BFloat16)
                        for x in cutlass.range_constexpr(UNROLL * 4):
                            accs[r][x] = accs[r][x] + cutlass.Float32(raw_bf[x])
            for r in cutlass.range_constexpr(NR):
                out = cute.make_rmem_tensor((UNROLL * 4,), cutlass.BFloat16)
                out_w = cute.recast_tensor(out, Int64)
                for x in cutlass.range_constexpr(UNROLL * 4):
                    out[x] = accs[r][x].to(cutlass.BFloat16)
                d = cute.make_tensor(ptr(Int64, dsts[r], 16), cute.make_layout(ROW8))
                for k in cutlass.range_constexpr(UNROLL):
                    d[tid + Int32(128 * k)] = out_w[k]

        @cute.jit
        def oc_has_route(es, i):
            hit = Int32(0)
            if i < Int32(TL):
                for sl in cutlass.range_constexpr(TOPK):
                    if es[i * Int32(TOPK) + Int32(sl)] >= Int32(0):
                        hit = Int32(1)
            return hit

        @cute.kernel
        def forwarder_oc_kernel():
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            b = Int32(b)
            j = b // Int32(FS)
            h = b % Int32(FS)
            source = Int32(tbl(j, 0))
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            below_mask = (Int32(1) << lane) - Int32(1)
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            gin.quiet(fw)
            es = cute.make_tensor(ptr(Int32, Int64(A["oslot"]) + Int64(b) * Int64(TL * TOPK * 4), 4),
                                  cute.make_layout(TL * TOPK))
            st = cute.make_tensor(ptr(Int32, Int64(A["ostate"]) + Int64(b) * Int64(TL * 4), 4),
                                  cute.make_layout(TL))
            x = tid
            while x < Int32(TL * TOPK):
                es[x] = Int32(-1)
                x = x + Int32(128)
            x = tid
            while x < Int32(TL):
                st[x] = Int32(0)
                x = x + Int32(128)
            if tid == Int32(0):
                mp = ptr(Int64, Int64(A["k2meta"]), 8)
                m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
                while m < epoch:
                    m = cute.arch.load(mp, Int64, sem="acquire", scope="gpu")
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            rec = cute.make_tensor(ptr(Int32, Int64(A["inbox"]) + Int64(j) * Int64(REC_S), 4), cute.make_layout(REC_I32))
            tot = cute.make_tensor(ptr(Int32, Int64(A["k2tot"]), 4), cute.make_layout(E))
            scr = cute.make_tensor(ptr(Int32, Int64(A["fscr"]) + Int64(b) * Int64(L.scratch_bytes), 4),
                                   cute.make_layout(OC_B + 8))
            shadow_comb = tbl(j, 4)
            stage = Int64(A["stage"]) + Int64(b) * Int64(STRIDE)
            ret_base = tbl(j, 5) + Int64(h) * Int64(STRIDE)
            # Expert of every local route of my tokens (unique per (token, slot)).
            for e in cutlass.range_constexpr(E):
                ne = rec[e]
                pos = tid
                while pos < ne:
                    v = rec[Int32(E + e * T) + pos]
                    t = v // Int32(TOPK)
                    if t % Int32(FS) == h:
                        es[(t // Int32(FS)) * Int32(TOPK) + v % Int32(TOPK)] = Int32(e)
                    pos = pos + Int32(128)
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            cnt = Int32(0)
            r = Int32(0)
            while r < Int32(CTL):
                cnt = cnt + Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(
                    oc_has_route(es, r * Int32(128) + tid) == Int32(1)))))
                r = r + Int32(1)
            if lane == Int32(0):
                scr[Int32(2) + warp] = cnt
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            total = (scr[2] + scr[3]) + (scr[4] + scr[5])
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            press = [cute.make_rmem_tensor((TOPK,), Int32) for _ in range(OC_PAIR)]
            done = Int64(0)
            wpos = Int32(0)
            while wpos < total:
                if tid == Int32(0):
                    for e in cutlass.range_constexpr(E):
                        if (done >> Int64(e)) & Int64(1) == Int64(0):
                            c = cute.arch.load(ptr(Int32, Int64(A["k2cnt"] + 4 * e), 4), Int32, sem="acquire", scope="gpu")
                            if c >= tot[e] * Int32(HTNW):
                                done = done | Int64(1 << e)
                    scr[0] = Int32(done & Int64(0xFFFFFFFF))
                    scr[1] = Int32(done >> Int64(32))
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                done = (Int64(scr[1]) << Int64(32)) | (Int64(scr[0]) & Int64(0xFFFFFFFF))
                # Claim ready tokens (every expert of their local routes done),
                # compacted in token order into scr[8:8+n].
                n = Int32(0)
                r = Int32(0)
                while r < Int32(CTL):
                    i = r * Int32(128) + tid
                    ready = Int32(0)
                    if i < Int32(TL):
                        if st[i] == Int32(0):
                            anyr = Int32(0)
                            ok = Int32(1)
                            for sl in cutlass.range_constexpr(TOPK):
                                e = es[i * Int32(TOPK) + Int32(sl)]
                                if e >= Int32(0):
                                    anyr = Int32(1)
                                    if (done >> Int64(e)) & Int64(1) == Int64(0):
                                        ok = Int32(0)
                            ready = anyr & ok
                    mask = Int32(cute.arch.vote_ballot_sync(ready == Int32(1)))
                    if lane == Int32(0):
                        scr[Int32(2) + warp] = Int32(cute.arch.popc(mask))
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    woff = Int32(0)
                    rt = Int32(0)
                    for w in cutlass.range_constexpr(4):
                        cw = scr[2 + w]
                        if Int32(w) < warp:
                            woff = woff + cw
                        rt = rt + cw
                    if ready == Int32(1):
                        q = n + woff + Int32(cute.arch.popc(mask & below_mask))
                        if q < Int32(OC_B):
                            scr[Int32(8) + q] = i
                            st[i] = Int32(1)
                    n = n + rt
                    if n > Int32(OC_B):
                        n = Int32(OC_B)
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    r = r + Int32(1)
                k = Int32(0)
                while k < n:
                    # OC_PAIR tokens per pass; past the end repeat token k
                    # (identical rewrite of its slot).
                    dsts = []
                    srcs = []
                    for rr in cutlass.range_constexpr(OC_PAIR):
                        kk = k + Int32(rr)
                        if kk >= n:
                            kk = k
                        i = scr[Int32(8) + kk]
                        t = h + Int32(FS) * i
                        first = Int32(TOPK)
                        for rsl in cutlass.range_constexpr(TOPK):
                            sl = TOPK - 1 - rsl
                            press[rr][sl] = Int32(0)
                            if es[i * Int32(TOPK) + Int32(sl)] >= Int32(0):
                                press[rr][sl] = Int32(1)
                                first = Int32(sl)
                        slot = stage + Int64(wpos + kk) * Int64(SLOT)
                        if tid == Int32(0):
                            cute.arch.store(ptr(Int64, slot, 8), Int64(t * Int32(TOPK) + first), sem="relaxed", scope="gpu")
                        dsts.append(slot + Int64(16))
                        srcs.append(shadow_comb + Int64(t * Int32(TOPK)) * Int64(ROW))
                    reduce_rows(dsts, srcs, press, tid)
                    k = k + Int32(OC_PAIR)
                if n > Int32(0):  # CTA-uniform
                    cute.arch.fence_acq_rel_sys()
                    cute.arch.barrier(barrier_id=0, number_of_threads=128)
                    pstamp(tid, "fwd_first_put")
                    pstamp(tid, "fwd_last_put")
                    nbytes = Int64(n) * Int64(SLOT)
                    gin.put_nbi_block(fw, u8(ret_base + Int64(wpos) * Int64(SLOT), nbytes),
                                      u8(stage + Int64(wpos) * Int64(SLOT), nbytes), source)
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                wpos = wpos + n
            gin.fence()
            word = Int64(A["txf"]) + Int64(b) * Int64(8)
            if tid == Int32(0):
                cute.arch.store(ptr(Int64, word, 8), epoch, sem="relaxed", scope="gpu")
            cute.arch.fence_acq_rel_sys()
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            gin.put_nbi_block(  # 8-byte put = strong VA signal-add commit record
                fw,
                cute.make_tensor(ptr(Int64, tbl(j, 6), 8), cute.make_layout(1)),
                cute.make_tensor(ptr(Int64, word, 8), cute.make_layout(1)),
                source,
            )
            pstamp(tid, "fwd_out")

        @cute.jit
        def forwarder(stream: cuda.CUstream):
            if cutlass.const_expr(OC):
                forwarder_oc_kernel().launch(grid=[N * FS, 1, 1], block=[128, 1, 1], stream=stream)
            elif cutlass.const_expr(RLC):
                forwarder_rlc_kernel().launch(grid=[N * FS, 1, 1], block=[128, 1, 1], stream=stream)
            else:
                forwarder_kernel().launch(grid=[N * FS, 1, 1], block=[128, 1, 1], stream=stream)

        @cute.kernel
        def scatter_kernel():
            b, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            j = Int32(b) // Int32(SQ)
            q4 = Int32(b) % Int32(SQ)
            pstamp(tid, "scatter_in")
            if cutlass.const_expr(STRACE):
                if tid == Int32(0):
                    st = cute.make_tensor(ptr(Int64, Int64(SCT_ADDR), 8), cute.make_layout(N * SQ * 4))
                    st[Int32(b) * Int32(4)] = read_globaltimer()
            # Branch-local names (s_*): the plain path's copy loop below must
            # not see variables first bound only inside these compile-time
            # branches.
            D = Int32(0)
            DH = [Int32(0) for _ in range(FS)]
            if cutlass.const_expr(OC):
                # Partials owner j returns per forwarder CTA hh = this rank's
                # tokens t % FS == hh routed to it.
                s_owner = Int32(tbl(j, 0))
                s_lane = tid % Int32(32)
                s_rs = cute.make_tensor(ptr(Int32, Int64(A["rscr"]) + Int64(b) * Int64(64), 4), cute.make_layout(16))
                for hh in cutlass.range_constexpr(FS):
                    s_cnt = Int32(0)
                    s_r = Int32(0)
                    while s_r < Int32(CT):
                        s_t = s_r * Int32(128) + tid
                        s_hit = Int32(0)
                        if s_t < Int32(T):
                            if s_t % Int32(FS) == Int32(hh):
                                s_hit = routed(s_t, s_owner)
                        s_cnt = s_cnt + Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(s_hit == Int32(1)))))
                        s_r = s_r + Int32(1)
                    if s_lane == Int32(0):
                        s_rs[Int32(hh * 4) + tid // Int32(32)] = s_cnt
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                for hh in cutlass.range_constexpr(FS):
                    DH[hh] = (s_rs[hh * 4] + s_rs[hh * 4 + 1]) + (s_rs[hh * 4 + 2] + s_rs[hh * 4 + 3])
            if cutlass.const_expr(RLC):
                # Partials owner j returns = this rank's tokens routed to it
                # (computed before the wait, overlapping the return).
                s_owner = Int32(tbl(j, 0))
                s_lane = tid % Int32(32)
                s_cnt = Int32(0)
                s_r = Int32(0)
                while s_r < Int32(CT):
                    s_t = s_r * Int32(128) + tid
                    s_hit = Int32(0)
                    if s_t < Int32(T):
                        s_hit = routed(s_t, s_owner)
                    s_cnt = s_cnt + Int32(cute.arch.popc(Int32(cute.arch.vote_ballot_sync(s_hit == Int32(1)))))
                    s_r = s_r + Int32(1)
                s_rs = cute.make_tensor(ptr(Int32, Int64(A["rscr"]) + Int64(b) * Int64(64), 4), cute.make_layout(4))
                if s_lane == Int32(0):
                    s_rs[tid // Int32(32)] = s_cnt
                cute.arch.barrier(barrier_id=0, number_of_threads=128)
                D = s_rs[0] + s_rs[1] + s_rs[2] + s_rs[3]
            epoch = cute.arch.load(ptr(Int64, Int64(EPOCH), 8), Int64, sem="acquire", scope="gpu")
            if tid == Int32(0):
                gin.wait_commit64(rx, Int32(tbl(j, 0)), ptr(Int64, Int64(A["done"]) + Int64(j) * Int64(8), 8),
                                  Int64(FS) * epoch)
                if cutlass.const_expr(STRACE):
                    st = cute.make_tensor(ptr(Int64, Int64(SCT_ADDR), 8), cute.make_layout(N * SQ * 4))
                    st[Int32(b) * Int32(4) + Int32(1)] = read_globaltimer()
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            pstamp(tid, "scatter_wait")
            cute.arch.fence_acq_rel_sys()
            rec = cute.make_tensor(ptr(Int32, Int64(A["txrec"]) + Int64(j) * Int64(REC_S), 4), cute.make_layout(REC_I32))
            for hh in cutlass.range_constexpr(FS):
                n = Int32(0)
                if cutlass.const_expr(OC):
                    n = DH[hh]
                elif cutlass.const_expr(RLC):
                    if D > Int32(hh):
                        n = (D - Int32(hh) + Int32(FS - 1)) // Int32(FS)
                else:
                    for e in cutlass.range_constexpr(E):
                        if cutlass.const_expr(e % FS == hh):
                            n = n + rec[e]
                ret = Int64(A["ret"]) + (Int64(j) * Int64(FS) + Int64(hh)) * Int64(STRIDE)
                k = q4
                while k < n:
                    # RB_COPY rows (k, k + SQ, ...) per pass; rows past the
                    # end repeat row k (identical rewrite).
                    srcs = []
                    dsts = []
                    for r in cutlass.range_constexpr(RB_COPY):
                        kk = k + Int32(SQ * r)
                        if kk >= n:
                            kk = k
                        rslot = ret + Int64(kk) * Int64(SLOT)
                        vv = cute.arch.load(ptr(Int64, rslot, 8), Int64, sem="relaxed", scope="gpu")
                        srcs.append(rslot + Int64(16))
                        dsts.append(Int64(CO) + vv * Int64(ROW))
                    copy_rows(dsts, srcs, tid)
                    k = k + Int32(SQ * RB_COPY)
            cute.arch.fence_acq_rel_gpu()
            cute.arch.barrier(barrier_id=0, number_of_threads=128)
            pstamp(tid, "scatter_out")
            if cutlass.const_expr(STRACE):
                if tid == Int32(0):
                    st = cute.make_tensor(ptr(Int64, Int64(SCT_ADDR), 8), cute.make_layout(N * SQ * 4))
                    st[Int32(b) * Int32(4) + Int32(2)] = read_globaltimer()

        @cute.jit
        def scatter(stream: cuda.CUstream):
            scatter_kernel().launch(grid=[N * SQ, 1, 1], block=[128, 1, 1], stream=stream)

        stream0 = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        link = f"--link-libraries={gin.device_bitcode()}"
        self._bump = cute.compile(bump, stream0)
        self._sender = cute.compile(sender, stream0, options=link)
        self._forwarder = cute.compile(forwarder, stream0, options=link)
        self._scatter = cute.compile(scatter, stream0, options=link)
        _preload_kernels((self._bump, self._sender, self._forwarder, self._scatter))

    # -- debugging ------------------------------------------------------------------
    def debug_snapshot(self) -> dict:
        """Read the control region on a separate non-blocking stream (works
        while a transport wait is stuck): epoch, signals, per-expert K2
        progress versus the K1 totals the forwarder waits for."""
        L = self.region
        device = self.epoch.device
        # Copy-engine transfers only: a stuck transport keeps the SMs busy, so
        # nothing here may launch a kernel.
        with torch.cuda.device(device):
            stream = torch.cuda.Stream(device=device)
            src = self.session.reserved_view(0, L.offsets["ret"])
            raw = torch.empty(src.numel(), dtype=src.dtype, pin_memory=True)
            epoch_host = torch.empty(1, dtype=torch.int64, pin_memory=True)
            with torch.cuda.stream(stream):
                raw.copy_(src, non_blocking=True)
                epoch_host.copy_(self.epoch, non_blocking=True)
            stream.synchronize()
        epoch = epoch_host
        off = L.offsets

        def i64(name, n):
            return raw[off[name]:off[name] + 8 * n].view(torch.int64).tolist()

        def i32(name, n):
            return raw[off[name]:off[name] + 4 * n].view(torch.int32).tolist()

        E = L.experts_per_rank
        cnt, tot = i32("k2cnt", E), i32("k2tot", E)
        need = [t * self.hidden_tiles * self.compute_warps for t in tot]
        return dict(
            epoch=int(epoch[0]), dsig=i64("dsig", L.world), done=i64("done", L.world),
            txd=i64("txd", L.world), txf=i64("txf", L.n_cross * L.fsplit), k2meta=i64("k2meta", 1)[0],
            k2tot=tot, k2cnt=cnt, k2cnt_needed=need,
            unfinished_experts=[e for e in range(E) if cnt[e] < need[e]],
        )

    def report_sender_trace(self) -> None:
        """Diagnostics: per-stage sender times of the last call (median / max over CTAs)."""
        if self.sender_trace is None:
            return
        import statistics

        torch.cuda.synchronize()
        t = self.sender_trace.view(-1, 8).cpu().tolist()
        names = ("quiet", "span_put", "pass1", "scan+pass2", "rec_put", "fence+commit")
        cols = [[(row[k + 1] - row[k]) / 1000.0 for row in t] for k in range(6)]
        total = [(row[6] - row[0]) / 1000.0 for row in t]
        print(f"[sender trace] rank={self.rank} " + " ".join(
            f"{n}={statistics.median(c):.1f}/{max(c):.1f}us" for n, c in zip(names, cols))
            + f" total={statistics.median(total):.1f}/{max(total):.1f}us", flush=True)
        if self.scatter_trace is not None:
            r = self.scatter_trace.view(-1, 4).cpu().tolist()
            t0 = min(x[0] for x in r)
            wait = [(x[1] - x[0]) / 1000.0 for x in r]
            copy = [(x[2] - x[1]) / 1000.0 for x in r]
            print(f"[scatter trace] rank={self.rank} q={self.scatter_q} wait={statistics.median(wait):.1f}/{max(wait):.1f}us "
                  f"copy={statistics.median(copy):.1f}/{max(copy):.1f}us last_commit={(max(x[1] for x in r) - t0) / 1000.0:.1f}us "
                  f"span={(max(x[2] for x in r) - t0) / 1000.0:.1f}us", flush=True)

    def start_debug_watchdog(self, seconds: float) -> None:
        """Debug only (MEGAMOE_XNUMA_WATCHDOG=seconds): if the process is still
        running after ``seconds``, print a snapshot every 10 s."""
        import json
        import sys
        import threading
        import time

        def watch():
            time.sleep(seconds)
            while True:
                try:
                    snap = self.debug_snapshot()
                except Exception as exc:  # noqa: BLE001 - debugging aid
                    snap = dict(error=repr(exc))
                print(f"[xnuma watchdog rank {self.rank}] {json.dumps(snap)}", file=sys.stderr, flush=True)
                time.sleep(10)

        threading.Thread(target=watch, daemon=True).start()

    # -- orchestration ------------------------------------------------------------
    @staticmethod
    def _raw(stream):
        return cuda.CUstream(stream.cuda_stream)

    def before_compute(self, stream: torch.cuda.Stream) -> None:
        """Epoch bump, then the sender, both in ``stream`` order *before* the
        compute graph: K1 spins until every cross source's record arrived,
        and persistent K1/K2 CTAs could otherwise occupy every SM before an
        unordered sender is scheduled (observed as a deadlock)."""
        self._bump(self._raw(stream))
        self._sender(self._raw(stream))

    def launch_forwarder_from(self, ready: torch.cuda.Event) -> torch.cuda.Event:
        """Early forwarder: fork it from ``ready`` (graph start) instead of after
        K1; the caller binds it to K2's Green Context, where it co-resides with
        the K2 workers, so cross-NUMA returns overlap K1."""
        self.forward_stream.wait_event(ready)
        self._forwarder(self._raw(self.forward_stream))
        done = torch.cuda.Event()
        done.record(self.forward_stream)
        return done

    @property
    def compiled_forwarder(self):
        return self._forwarder

    def launch_forwarder_after(self, k1_stream: torch.cuda.Stream) -> torch.cuda.Event:
        """Fork the forwarder from the K1 stream (call right after K1's launch)."""
        k1_launched = torch.cuda.Event()
        k1_launched.record(k1_stream)
        self.forward_stream.wait_event(k1_launched)
        from ..runtime.green_context import JITTER_US, spin_us

        if JITTER_US > 0:  # diagnostics: per-rank late returns (fixed in the captured graph)
            spin_us(self.forward_stream, JITTER_US * (self.rank % 4) / 3.0)
        self._forwarder(self._raw(self.forward_stream))
        done = torch.cuda.Event()
        done.record(self.forward_stream)
        return done

    def before_k3(self, stream: torch.cuda.Stream) -> None:
        """Scatter the returned rows into combine_output (the sender, whose
        record the scatter reads, already ran in stream order)."""
        self._scatter(self._raw(stream))


def _preload_kernels(compiled_kernels) -> None:
    """Load every function of each compiled library before persistent
    launches: a first-use module load may synchronize the context behind a
    receiver that waits for this very sender."""
    def checked(result):
        if int(result[0]):
            raise RuntimeError(f"kernel preload failed: {result}")
        return result[1] if len(result) == 2 else result[1:]

    loaded = set()
    for compiled in compiled_kernels:
        lib = int(compiled.library)
        if lib in loaded:
            continue
        loaded.add(lib)
        module = checked(cuda.cuLibraryGetModule(cuda.CUlibrary(lib)))
        count = checked(cuda.cuModuleGetFunctionCount(module))
        for fun in checked(cuda.cuModuleEnumerateFunctions(count, module)):
            checked(cuda.cuFuncLoad(fun))


__all__ = ["XnumaK1Config", "XnumaTransport"]
